# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/facebookresearch/DiT
# which is released under NonCommercial-4.0 license
# Part of this implementation is adapted from https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
# which is released under MIT license

import math

import torch
from torch import nn, Tensor

# Pure-Python IEEE-754 float32 bounds (no struct.pack so torch.compile fullgraph
# traces cleanly across PyTorch 2.x releases).
_FP32_MAX = float(torch.finfo(torch.float32).max)
_FP32_MIN_NORMAL = float(torch.finfo(torch.float32).tiny)
_SAFE_FP32_PHASE_MAX = _FP32_MAX * (1.0 - 1e-5)
_LOG_SAFE_FP32_PHASE_MAX = math.log(_SAFE_FP32_PHASE_MAX)


def _validate_positive_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a positive number, got {type(value).__name__}."
        )
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value}.")
    return float(value)


def _validate_embedding_params(
    dim: int, max_period: float, time_factor: float
) -> tuple[float, float]:
    if type(dim) is not int:
        raise TypeError(f"dim must be a positive int, got {type(dim).__name__}.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    max_period_f = _validate_positive_number(max_period, "max_period")
    time_factor_f = _validate_positive_number(time_factor, "time_factor")

    if time_factor_f < _FP32_MIN_NORMAL or time_factor_f > _FP32_MAX:
        raise ValueError(
            f"time_factor must be a normal finite float32 value, got {time_factor}."
        )

    half = dim // 2
    if half > 0:
        max_log_freq = max(0.0, -math.log(max_period_f) * (half - 1) / half)
        if (
            max_log_freq > _LOG_SAFE_FP32_PHASE_MAX
            or (math.log(time_factor_f) + max_log_freq) > _LOG_SAFE_FP32_PHASE_MAX
        ):
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            )
    return max_period_f, time_factor_f


def _timestep_embedding_unchecked(
    time: Tensor, dim: int, max_period: float, time_factor: float
) -> Tensor:
    if time.ndim != 1:
        raise ValueError(
            f"Expected 1-D time tensor of shape (N,), got shape {tuple(time.shape)}."
        )
    half = dim // 2
    compute_dtype = torch.float64 if time.dtype == torch.float64 else torch.float32
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=compute_dtype, device=time.device)
        / half
    )
    args = (time[:, None].to(dtype=compute_dtype) * time_factor) * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [
                embedding,
                torch.zeros(
                    (time.shape[0], 1), device=embedding.device, dtype=embedding.dtype
                ),
            ],
            dim=-1,
        )
    return embedding


def _is_own_pre_hook(hook_obj, own_hooks: tuple) -> bool:
    raw = getattr(hook_obj, "hook", hook_obj)
    return any(raw is h for h in own_hooks)


def _has_user_pre_hooks_in_subtree(
    root: nn.Module, own_hooks: tuple, include_root: bool = True
) -> bool:
    if include_root:
        for h in root._load_state_dict_pre_hooks.values():
            if not _is_own_pre_hook(h, own_hooks):
                return True
    for child in root._modules.values():
        if child is not None and _has_user_pre_hooks_in_subtree(
            child, own_hooks, include_root=True
        ):
            return True
    return False


def _is_swap_module_params_enabled() -> bool:
    get_swap = getattr(
        getattr(torch, "__future__", None),
        "get_swap_module_params_on_conversion",
        None,
    )
    return bool(callable(get_swap) and get_swap())


class _ScopedModules(dict):
    """One-shot wrapper around module._modules whose items() generator cleans up on exit or exception."""

    def __init__(self, orig_modules: dict, owner: nn.Module, on_exit) -> None:
        super().__init__(orig_modules)
        self._orig = orig_modules
        self._owner = owner
        self._on_exit = on_exit

    def items(self):
        self._owner._modules = self._orig
        try:
            yield from self._orig.items()
        finally:
            self._on_exit()


def _cleanup_temp_handles(module: nn.Module, attr: str = "_temp_obs_handles") -> None:
    if isinstance(module._modules, _ScopedModules):
        module._modules = module._modules._orig
    handles = getattr(module, attr, None)
    if handles is not None:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        delattr(module, attr)


def _attach_param_load_observers(
    root: nn.Module,
    param_names: tuple[str, ...],
    observed: set[str],
    skip_root: bool = True,
) -> list:
    """Attach temporary end-of-chain pre-hooks to child modules owning param_names."""
    by_submod: dict[nn.Module, list[tuple[str, str]]] = {}
    for dotted in param_names:
        parts = dotted.split(".")
        parent: nn.Module = root
        for part in parts[:-1]:
            child = parent._modules[part]
            if child is None:
                raise RuntimeError(f"Missing submodule {part!r} for {dotted!r}")
            parent = child
        if skip_root and parent is root:
            continue
        by_submod.setdefault(parent, []).append((dotted, parts[-1]))

    handles = []
    for submod, entries in by_submod.items():

        def _make_obs(sub_entries: list[tuple[str, str]], target_mod: nn.Module):
            def _obs(state_dict, prefix, *_rest) -> None:
                for dotted_name, local_name in sub_entries:
                    key = f"{prefix}{local_name}"
                    if key in state_dict:
                        val = state_dict[key]
                        cur = target_mod._parameters.get(local_name)
                        if (
                            isinstance(val, Tensor)
                            and isinstance(cur, Tensor)
                            and val.shape == cur.shape
                        ):
                            observed.add(dotted_name)

            return _obs

        handles.append(
            submod._register_load_state_dict_pre_hook(_make_obs(entries, submod))
        )
    return handles


def _set_submodule_attr(root: nn.Module, dotted_name: str, value, is_param: bool):
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        child = parent._modules[part]
        if child is None:
            raise RuntimeError(f"Missing submodule {part!r} for {dotted_name!r}")
        parent = child
    if is_param:
        parent._parameters[parts[-1]] = value
    else:
        parent._buffers[parts[-1]] = value


def _clone_cpu_snapshot(tensor: Tensor) -> Tensor:
    with torch.inference_mode(False), torch.no_grad():
        return tensor.detach().to(device="cpu", copy=True)


def _snapshot_module_for_rollback(root: nn.Module, state_dict, swap_active: bool):
    seen_ids: set[int] = set()
    saved_params = []
    for name, p in root.named_parameters(remove_duplicate=False):
        clone_val = None if (id(p) in seen_ids or p.is_meta) else _clone_cpu_snapshot(p)
        seen_ids.add(id(p))
        saved_params.append(
            (
                name,
                p,
                clone_val,
                p.device,
                p.dtype,
                p.shape,
                p.stride() if p.layout == torch.strided else None,
                p.is_inference(),
                p.requires_grad,
            )
        )
    saved_buffers = []
    for name, b in root.named_buffers(remove_duplicate=False):
        if b is None:
            saved_buffers.append((name, None, None, None, None, None, None, False))
            continue
        clone_val = None if (id(b) in seen_ids or b.is_meta) else _clone_cpu_snapshot(b)
        seen_ids.add(id(b))
        saved_buffers.append(
            (
                name,
                b,
                clone_val,
                b.device,
                b.dtype,
                b.shape,
                b.stride() if b.layout == torch.strided else None,
                b.is_inference(),
            )
        )
    sd_snap = []
    if swap_active and isinstance(state_dict, dict):
        sd_seen: set[int] = set()
        for val in state_dict.values():
            if isinstance(val, Tensor) and not val.is_meta and id(val) not in sd_seen:
                sd_seen.add(id(val))
                sd_snap.append(
                    (
                        val,
                        _clone_cpu_snapshot(val),
                        val.device,
                        val.dtype,
                        val.shape,
                        val.stride() if val.layout == torch.strided else None,
                        val.is_inference(),
                        val.requires_grad,
                    )
                )
    return saved_params, saved_buffers, sd_snap


def _restore_single_tensor(
    orig: Tensor,
    saved_cpu,
    orig_dev,
    orig_dt,
    orig_sh,
    orig_stride,
    orig_inf: bool,
    use_swap: bool,
    orig_rg=None,
) -> None:
    swap_fn = getattr(torch.utils, "swap_tensors", None)
    if saved_cpu is None:
        if (
            use_swap
            and orig_dev is not None
            and orig_dev.type == "meta"
            and not orig.is_meta
            and callable(swap_fn)
        ):
            with torch.inference_mode(orig_inf), torch.no_grad():
                meta_t = (
                    torch.empty_strided(
                        orig_sh, orig_stride, dtype=orig_dt, device="meta"
                    )
                    if orig_stride is not None
                    else torch.empty(orig_sh, dtype=orig_dt, device="meta")
                )
                repl = (
                    nn.Parameter(meta_t, requires_grad=bool(orig_rg))
                    if isinstance(orig, nn.Parameter)
                    else meta_t
                )
            swap_fn(orig, repl)
        return
    if use_swap and callable(swap_fn):
        with torch.inference_mode(orig_inf), torch.no_grad():
            restored = saved_cpu.to(device=orig_dev, dtype=orig_dt, copy=True)
            if orig_stride is not None and restored.stride() != orig_stride:
                buf = torch.empty_strided(
                    orig_sh, orig_stride, dtype=orig_dt, device=orig_dev
                )
                buf.copy_(restored)
                restored = buf
            repl = (
                nn.Parameter(restored, requires_grad=bool(orig_rg))
                if isinstance(orig, nn.Parameter)
                else restored
            )
        swap_fn(orig, repl)
        return
    with torch.inference_mode(orig.is_inference()), torch.no_grad():
        orig.copy_(saved_cpu.to(device=orig_dev, dtype=orig_dt))


def _restore_module_after_failed_load(
    root: nn.Module, snapshot, use_swap: bool
) -> None:
    saved_params, saved_buffers, sd_snap = snapshot
    for name, p, cpu_v, dev, dt, sh, stride, inf, rg in saved_params:
        _set_submodule_attr(root, name, p, is_param=True)
        _restore_single_tensor(p, cpu_v, dev, dt, sh, stride, inf, use_swap, rg)
    for name, b, cpu_v, dev, dt, sh, stride, inf in saved_buffers:
        if b is not None:
            _set_submodule_attr(root, name, b, is_param=False)
            _restore_single_tensor(b, cpu_v, dev, dt, sh, stride, inf, use_swap)
    for val, cpu_v, dev, dt, sh, stride, inf, rg in sd_snap:
        _restore_single_tensor(val, cpu_v, dev, dt, sh, stride, inf, True, rg)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    _TIME_FACTOR_STATE_KEY = "_time_factor"
    _LEGACY_MLP_KEYS = (
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
    )

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: float = 10000,
        time_factor: float = 1.0,
    ):
        super().__init__()
        self.max_period, self.time_factor = _validate_embedding_params(
            dim=frequency_embedding_size,
            max_period=max_period,
            time_factor=time_factor,
        )
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        # Register unbound function with with_module=True so the hook dict never
        # captures a bound reference cycle to self (allowing immediate `del model` free).
        self._register_load_state_dict_pre_hook(
            type(self)._validate_time_factor_pre_hook, with_module=True
        )
        self.register_load_state_dict_post_hook(
            type(self)._validate_time_factor_post_hook
        )

    def _check_time_factor_state_dict(
        self, state_dict, prefix: str, strict: bool
    ) -> None:
        key = prefix + self._TIME_FACTOR_STATE_KEY
        if key in state_dict:
            loaded_val = state_dict[key]
            if (
                not isinstance(loaded_val, Tensor)
                or loaded_val.numel() != 1
                or loaded_val.dtype == torch.bool
                or loaded_val.dtype.is_complex
            ):
                raise RuntimeError(
                    f"Invalid {key} in state_dict: expected numeric scalar tensor."
                )
            if loaded_val.is_meta:
                has_real_weights = any(
                    isinstance(state_dict.get(prefix + k), Tensor)
                    and not state_dict[prefix + k].is_meta
                    for k in self._LEGACY_MLP_KEYS
                )
                if has_real_weights:
                    raise RuntimeError(
                        f"Invalid {key} in state_dict: meta metadata cannot accompany materialized weights."
                    )
                return
            loaded_tf = float(loaded_val.item())
            _, validated_tf = _validate_embedding_params(
                dim=self.frequency_embedding_size,
                max_period=self.max_period,
                time_factor=loaded_tf,
            )
            if validated_tf != self.time_factor:
                raise ValueError(
                    f"Checkpoint time_factor ({validated_tf}) does not match "
                    f"configured TimestepEmbedder time_factor ({self.time_factor})."
                )
            return

        if strict and self.time_factor != 1.0:
            has_full_legacy_mlp = all(
                (prefix + k) in state_dict for k in self._LEGACY_MLP_KEYS
            )
            if has_full_legacy_mlp:
                raise RuntimeError(
                    f"Missing key(s) in state_dict: {key!r} "
                    f"(legacy checkpoint cannot load strictly with time_factor={self.time_factor})."
                )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        own_hooks = (type(self)._validate_time_factor_pre_hook,)
        has_user_hooks = _has_user_pre_hooks_in_subtree(
            self, own_hooks, include_root=True
        )
        # Validate explicit metadata early; when no user pre-hooks exist, reject
        # missing legacy _time_factor upfront with zero snapshot cost. When user
        # pre-hooks exist, never replay them — observe PyTorch's actual single
        # load and roll back direct calls atomically if validation fails.
        self._check_time_factor_state_dict(
            state_dict, "", strict=(strict and not has_user_hooks)
        )
        if not has_user_hooks:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        swap_active = bool(assign and _is_swap_module_params_enabled())
        snapshot = _snapshot_module_for_rollback(self, state_dict, swap_active)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except BaseException:
            _restore_module_after_failed_load(self, snapshot, swap_active)
            raise
        finally:
            _cleanup_temp_handles(self)
            if hasattr(self, "_pending_tf_load"):
                delattr(self, "_pending_tf_load")

    @staticmethod
    def _validate_time_factor_pre_hook(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        _cleanup_temp_handles(module)
        # Validate explicit metadata BEFORE attaching any temporary observers so
        # rejected checkpoints never touch child hook dicts.
        module._check_time_factor_state_dict(state_dict, prefix, strict=False)
        own_hooks = (type(module)._validate_time_factor_pre_hook,)
        if not _has_user_pre_hooks_in_subtree(module, own_hooks, include_root=False):
            module._pending_tf_load = None
            return
        observed_mlp: set[str] = set()
        module._temp_obs_handles = _attach_param_load_observers(
            module, module._LEGACY_MLP_KEYS, observed_mlp, skip_root=True
        )
        orig_mlp_children = (module.mlp[0], module.mlp[2])
        module._pending_tf_load = [prefix, observed_mlp, False, orig_mlp_children]

    @staticmethod
    def _validate_time_factor_post_hook(module, incompatible_keys) -> None:
        _cleanup_temp_handles(module)
        pending = getattr(module, "_pending_tf_load", None)
        if hasattr(module, "_pending_tf_load"):
            delattr(module, "_pending_tf_load")
        if pending is None:
            return
        prefix, observed_mlp, saw_tf, orig_mlp_children = pending
        if saw_tf or module.time_factor == 1.0:
            return
        children_replaced = (
            module.mlp[0] is not orig_mlp_children[0]
            or module.mlp[2] is not orig_mlp_children[1]
        )
        missing_set = set(incompatible_keys.missing_keys)
        all_mlp_loaded = all(k in observed_mlp for k in module._LEGACY_MLP_KEYS) or (
            children_replaced
            and all((prefix + k) not in missing_set for k in module._LEGACY_MLP_KEYS)
        )
        key = prefix + module._TIME_FACTOR_STATE_KEY
        if all_mlp_loaded and key not in incompatible_keys.missing_keys:
            incompatible_keys.missing_keys.append(key)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # Emit float64 scalar on CPU directly from authoritative Python float so
        # module dtype casts (.half(), .bfloat16()) never corrupt saved time_factor
        # and calling state_dict() inside `with torch.device("meta"):` never creates
        # a meta-only metadata entry for real weights.
        destination[prefix + self._TIME_FACTOR_STATE_KEY] = torch.tensor(
            self.time_factor, dtype=torch.float64, device="cpu"
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + self._TIME_FACTOR_STATE_KEY
        try:
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            # Validate effective _time_factor AFTER TimestepEmbedder's own user
            # pre-hooks ran (never replaying hooks) and record whether _time_factor
            # was supplied so _validate_time_factor_post_hook enforces strict legacy
            # rejection even if descendant hooks (e.g. mlp[2]) renamed MLP keys.
            self._check_time_factor_state_dict(state_dict, prefix, strict=False)
        except BaseException:
            _cleanup_temp_handles(self)
            if hasattr(self, "_pending_tf_load"):
                delattr(self, "_pending_tf_load")
            raise
        if key in state_dict:
            pending = getattr(self, "_pending_tf_load", None)
            if pending is not None:
                pending[2] = True
            if key in unexpected_keys:
                unexpected_keys.remove(key)
        else:
            has_full_legacy_mlp = all(
                (prefix + k) in state_dict for k in self._LEGACY_MLP_KEYS
            )
            if has_full_legacy_mlp and self.time_factor != 1.0:
                missing_keys.append(key)
        # Arm _ScopedModules ONLY after all root pre-hooks have finished so a
        # root pre-hook inspecting list(module.named_children()) never consumes
        # _modules.items() prematurely before PyTorch's child recursion begins.
        if getattr(self, "_temp_obs_handles", None) is not None and not isinstance(
            self._modules, _ScopedModules
        ):
            orig_modules = self._modules
            self._modules = _ScopedModules(
                orig_modules, self, lambda: _cleanup_temp_handles(self)
            )

    @staticmethod
    def timestep_embedding(
        time: Tensor,
        dim: int,
        max_period: float = 10000,
        time_factor: float = 1.0,
    ) -> Tensor:
        """
        Create sinusoidal timestep embeddings for continuous timesteps in ``[0, 1]``.

        :param time: a 1-D Tensor of N timesteps, one per batch element.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :param time_factor: multiplier applied to ``time`` before sinusoidal encoding
            so continuous ``[0, 1]`` timesteps span the full frequency spectrum.
        :return: an (N, D) Tensor of positional embeddings.
        """
        max_period_f, time_factor_f = _validate_embedding_params(
            dim=dim, max_period=max_period, time_factor=time_factor
        )
        return _timestep_embedding_unchecked(
            time=time, dim=dim, max_period=max_period_f, time_factor=time_factor_f
        )

    def forward(self, time: Tensor) -> Tensor:
        first_layer = self.mlp[0]
        weight_dtype = (
            first_layer.weight.dtype
            if isinstance(first_layer, nn.Linear)
            else time.dtype
        )
        t_freq = _timestep_embedding_unchecked(
            time=time,
            dim=self.frequency_embedding_size,
            max_period=self.max_period,
            time_factor=self.time_factor,
        ).to(dtype=weight_dtype)
        t_emb = self.mlp(t_freq)
        return t_emb

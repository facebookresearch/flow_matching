# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _is_compiling,
    _promoted_float_dtype,
    _TrackedOverrideMixin,
)


def _promoted_sphere_geodesic_dtype(
    x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
) -> torch.dtype:
    """Promote endpoint and coefficient dtypes; integer coefficients do not widen the endpoint dtype."""
    point_dtype = _promoted_float_dtype(x_0, x_1)
    for t in (alpha_t, d_alpha_t):
        if t.dtype.is_complex:
            raise TypeError("Manifold operations do not support complex tensors.")
    dtypes = [point_dtype] + [
        t.dtype for t in (alpha_t, d_alpha_t) if t.dtype.is_floating_point
    ]
    if torch.float64 in dtypes:
        return torch.float64
    return point_dtype if all(dt == point_dtype for dt in dtypes) else torch.float32


def _are_functorch_transforms_active() -> bool:
    """Return True when inside a functorch transform (``vmap``, ``grad``, ``jvp``)."""
    return bool(torch._C._are_functorch_transforms_active())


def _is_fake_or_proxy(tensor: Tensor) -> bool:
    """Return True when ``tensor`` is a FakeTensor/meta tensor or inside a Python dispatch mode (e.g. ``make_fx``)."""
    if tensor.device.type == "meta" or isinstance(tensor, torch._subclasses.FakeTensor):
        return True
    get_mode = getattr(torch.utils._python_dispatch, "_get_current_dispatch_mode", None)
    return get_mode is not None and get_mode() is not None


def _is_eager_no_grad(*tensors: Tensor) -> bool:
    """Return True for eager, untraced calls on concrete tensors that build no autograd graph."""
    if _is_compiling() or torch.jit.is_tracing() or _are_functorch_transforms_active():
        return False
    if any(_is_fake_or_proxy(t) for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    return all(
        torch.autograd.forward_ad.unpack_dual(t).tangent is None for t in tensors
    )


def _nonfinite_rows(t: Tensor) -> Tensor:
    """Return a detached ``(..., 1)`` mask of rows with a non-finite entry.

    Uses one NaN-propagating reduction without full-size temporaries (fused
    ``aminmax`` on CPU, fused ``vector_norm(..., ord=inf)`` on CUDA) instead of
    full-size ``isfinite`` masks; other devices (e.g. MPS, where ``ord=inf``
    ignores ``NaN``) use explicit ``isfinite`` reductions.
    """
    t = t.detach()
    last = t.ndim - 1
    if t.device.type == "cpu":
        row_min, row_max = torch.aminmax(t, dim=last, keepdim=True)
        return ~(torch.isfinite(row_min) & torch.isfinite(row_max))
    if t.device.type == "cuda":
        return ~torch.isfinite(
            torch.linalg.vector_norm(t, ord=float("inf"), dim=last, keepdim=True)
        )
    return (~torch.isfinite(t)).any(dim=last, keepdim=True)


class Sphere(_TrackedOverrideMixin, Manifold):
    r"""Represents the unit hypersphere :math:`\mathbb{S}^{D-1} \subset \mathbb{R}^D`.

    Note:
        On PyTorch 2.1–2.3, instantiate ``Sphere()`` outside a ``torch.compile``
        region rather than constructing it inside the compiled function.
    """

    EPS = {
        torch.float16: 1e-2,
        torch.bfloat16: 1e-2,
        torch.float32: 1e-4,
        torch.float64: 1e-7,
    }
    """Per-dtype small-angle threshold mapping used by ``expmap``, ``logmap``, and ``geodesic_and_velocity``."""
    # Dynamo before PyTorch 2.5 cannot index a dtype-keyed class dict on an nn.Module,
    # while instance-level m.EPS overrides trace cleanly on all versions.
    _DYNAMO_CANNOT_INDEX_EPS: bool = tuple(
        int(v) for v in torch.__version__.split("+")[0].split(".")[:2]
    ) < (2, 5)
    _TRACKED_ATTR = "EPS"
    _TRACKED_FLAG = "_has_instance_eps"
    _eps_is_default: bool = True
    _has_instance_eps: bool = False
    _has_instance_expmap: bool = False
    _has_instance_logmap: bool = False
    _has_instance_dist: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "expmap":
            object.__setattr__(self, "_has_instance_expmap", True)
        elif name == "logmap":
            object.__setattr__(self, "_has_instance_logmap", True)
        elif name == "dist":
            object.__setattr__(self, "_has_instance_dist", True)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "expmap" and "_has_instance_expmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_expmap")
        elif name == "logmap" and "_has_instance_logmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_logmap")
        elif name == "dist" and "_has_instance_dist" in self.__dict__:
            object.__delattr__(self, "_has_instance_dist")

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._eps_is_default = cls.EPS is Sphere.EPS

    def _get_eps(self, dtype: torch.dtype) -> float:
        if (
            self._DYNAMO_CANNOT_INDEX_EPS
            and _is_compiling()
            and not self._has_instance_eps
            and self._eps_is_default
        ):
            return self._eps_for_dtype(dtype)
        return self.EPS[dtype]

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the spherical exponential map :math:`\exp_x(u)`.

        Uses normalized retraction for :math:`\|u\| \le \varepsilon`, an even
        Taylor series for :math:`\varepsilon < \|u\| \le 0.02`, and
        :math:`\cos(\|u\|) x + \operatorname{sinc}(\|u\| / \pi) u` for larger
        norms, keeping 1st- and 2nd-order derivatives finite at :math:`u = 0`.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Resulting point on :math:`\mathbb{S}^{D-1}` (``NaN`` on rows
            where ``x`` or ``u`` is non-finite or :math:`\|u\|^2` overflows).

        Note:
            Raises ``TypeError`` if ``x`` or ``u`` has a complex dtype.
        """
        out_dtype = _promoted_float_dtype(x, u)
        if (x.ndim > 0 and x.shape[-1] == 0) or (u.ndim > 0 and u.shape[-1] == 0):
            return (x + u).to(dtype=out_dtype)
        eps = self._get_eps(out_dtype)
        # Promote fp16/bf16 intermediates to fp32 so large tangents, small-angle
        # second derivatives, and large upstream gradients do not overflow, and
        # broadcast (x, u) before norm evaluation so singleton event-axis
        # tangents (e.g. x=(1, 3), u=(1, 1)) have consistent norms across both
        # no_grad and differentiable paths.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_acc, u_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), u.to(dtype=acc_dtype)
        )

        # Eager non-differentiated fast path on CPU/CUDA with D > 1: uses exact
        # same sum-of-squares norm_u reduction as the differentiable path,
        # exact sin(r)/r phase alignment with cos(r), and in-place retraction
        # and selection (~2x faster, 1.5x less HBM).
        use_fast_expmap = (
            not _is_compiling()
            and not torch.jit.is_tracing()
            and x_acc.device.type in ("cpu", "cuda")
            and x_acc.ndim > 0
            and x_acc.shape[-1] > 1
            and not (
                torch.is_grad_enabled() and (x_acc.requires_grad or u_acc.requires_grad)
            )
            and not (
                (x_acc.is_inference() or u_acc.is_inference())
                and not torch.is_inference_mode_enabled()
            )
            and not _are_functorch_transforms_active()
            and torch.autograd.forward_ad.unpack_dual(x_acc).tangent is None
            and torch.autograd.forward_ad.unpack_dual(u_acc).tangent is None
        )
        if use_fast_expmap:
            last_dim = x_acc.ndim - 1
            u_norm_sq = (u_acc * u_acc).sum(dim=last_dim, keepdim=True)
            norm_u = torch.sqrt(u_norm_sq)
            del u_norm_sq
            bad = (~torch.isfinite(norm_u)) | _nonfinite_rows(x_acc)
            cond = (~bad) & (norm_u > eps)
            safe_norm_u = torch.where(cond, norm_u, norm_u.new_ones(()))
            retr = x_acc + u_acc
            retr.div_(torch.linalg.vector_norm(retr, dim=last_dim, keepdim=True))
            exp = x_acc * torch.cos(safe_norm_u)
            exp.addcmul_(u_acc, torch.sin(safe_norm_u) / safe_norm_u)
            torch.where(cond, exp, retr, out=retr)
            del exp
            retr.masked_fill_(bad, float("nan"))
            return retr.to(dtype=out_dtype)

        # Detect non-finite x/u or norm-square-overflowing rows on detached tensors
        # and mask safe_u BEFORE squaring, trig, or retraction so bad rows return
        # NaN without leaking 0 * inf = NaN into shared broadcast gradients in
        # 1st/2nd order AD. Use an even-power Taylor series in ||u||^2 for
        # r <= 0.02 so second-order derivatives match -sin(r) without 1/r^3 cancellation.
        u_det = u_acc.detach()
        bad = (~torch.isfinite((u_det * u_det).sum(dim=-1, keepdim=True))) | (
            _nonfinite_rows(x_acc)
        )
        safe_u = torch.where(bad, u_acc.new_zeros(()), u_acc)
        u_norm_sq = (safe_u * safe_u).sum(dim=-1, keepdim=True)
        r_det = torch.sqrt(u_norm_sq.detach())
        cond = (~bad) & (r_det > eps)
        use_trig = cond & (r_det > 2e-2)
        norm_u = torch.sqrt(torch.where(use_trig, u_norm_sq, u_norm_sq.new_ones(())))
        r2 = torch.where(cond & (~use_trig), u_norm_sq, u_norm_sq.new_zeros(()))
        cos_c = torch.where(
            use_trig,
            torch.cos(norm_u),
            1.0 - r2 * (0.5 - r2 * (1.0 / 24.0 - r2 / 720.0)),
        )
        sinc_c = torch.where(
            use_trig,
            torch.where(
                r_det < 1.0,
                torch.sinc(norm_u / torch.pi),
                torch.sin(norm_u) / norm_u,
            ),
            1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 / 5040.0)),
        )
        exp = x_acc * cos_c + safe_u * sinc_c

        # Guard unselected retraction against x + u == 0 (0 / 0) and non-finite
        # rows (0 * inf) in backward so valid broadcast sibling gradients stay exact.
        x_plus_u = torch.where(cond | bad, x_acc.new_zeros(()), x_acc + safe_u)
        xpu_sq = (x_plus_u * x_plus_u).sum(dim=-1, keepdim=True)
        retr = x_plus_u / torch.sqrt(
            torch.where(cond | bad, xpu_sq.new_ones(()), xpu_sq)
        )
        del x_plus_u

        out = torch.where(cond, exp, retr)
        del exp, retr
        out = torch.where(bad, x_acc.new_full((), float("nan")), out)
        return out.to(dtype=out_dtype)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Compute the spherical logarithmic map :math:`\log_x(y) \in T_x \mathbb{S}^{D-1}`.

        Returns exact zero at antipodes and ``NaN`` on non-finite or
        intermediate-overflowing rows without poisoning valid broadcast sibling
        gradients.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            y (Tensor): Target point on :math:`\mathbb{S}^{D-1}`.

        Returns:
            Tensor: Tangent vector at ``x`` pointing toward ``y``.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
        orig_dtype = _promoted_float_dtype(x, y)
        if (x.ndim > 0 and x.shape[-1] == 0) or (y.ndim > 0 and y.shape[-1] == 0):
            return (x + y).to(dtype=orig_dtype)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc = x.to(dtype=acc_dtype)
        y_acc = y.to(dtype=acc_dtype)

        # Detect non-finite inputs and rows whose intermediates could overflow in
        # one detached inf-norm pass so bad rows return NaN instead of silent
        # zeros without poisoning broadcast sibling gradients.
        dim = max(x_acc.shape[-1], y_acc.shape[-1])
        limit = (torch.finfo(acc_dtype).max / (4.0 * dim**3)) ** (1.0 / 6.0)
        scale = self._inf_norm_max(x_acc, y_acc)
        bad = ~(scale <= limit)
        if x_acc.device.type not in ("cpu", "cuda"):
            bad = (
                bad
                | (~torch.isfinite(x_acc)).any(dim=x_acc.ndim - 1, keepdim=True)
                | (~torch.isfinite(y_acc)).any(dim=y_acc.ndim - 1, keepdim=True)
            )
        zero = x_acc.new_zeros(())
        safe_x = torch.where(bad, zero, x_acc)
        safe_y = torch.where(bad, zero, y_acc)

        # Use y + x near the opposite pole to avoid cancellation in y - x while
        # preserving proju(x, y - x) == proju(x, y + x) mathematically.
        inner = (safe_x * safe_y).sum(dim=-1, keepdim=True)
        raw = torch.where(inner >= 0, safe_y - safe_x, safe_y + safe_x)
        u = self.proju(safe_x, raw)
        del raw
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        dist = self._angle(safe_x, safe_y, keepdim=True)
        del safe_x, safe_y

        eps = self._get_eps(orig_dtype)
        is_coincident = (~bad) & (dist <= eps)
        has_dir = (~bad) & (u_norm_sq > 0)
        scale_mask = (~is_coincident) & has_dir
        safe_u_norm = torch.sqrt(
            torch.where(scale_mask, u_norm_sq, u_norm_sq.new_ones(()))
        )
        scaled = u * dist / safe_u_norm
        # Coincident points use u (~ y - x tangent, exact Jacobian proju(x, I));
        # exact antipodes (has_dir == False) have non-unique log and return 0;
        # non-finite or overflowing inputs return NaN instead of silent zeros.
        result = torch.where(
            bad,
            x_acc.new_full((), float("nan")),
            torch.where(scale_mask, scaled, torch.where(is_coincident, u, zero)),
        )
        return result.to(dtype=orig_dtype)

    def projx(self, x: Tensor) -> Tensor:
        r"""Project ``x`` onto the unit hypersphere :math:`\mathbb{S}^{D-1}` by L2 normalization.

        Args:
            x (Tensor): Ambient point tensor (integer inputs promote to the
                default floating-point dtype; complex inputs raise
                ``TypeError``).

        Returns:
            Tensor: Unit-norm projection along the last dimension for inputs
            with finite nonzero representable L2 norms (full representable range
            in ``float16``/``bfloat16``/``float32``; approximately
            ``1e-154`` to ``1e154`` in ``float64`` where direct squared norms
            stay finite and normal).
        """
        if not x.is_floating_point():
            x = x.to(dtype=_promoted_float_dtype(x, x))
        if x.shape[-1] == 0:
            return x.clone()
        # Lean wider-dtype accumulation:
        # - float16 -> float32 (all finite fp16 norms fit in fp32 with zero rescaling ops)
        # - bfloat16 / float32 off MPS -> float64 vector_norm (all finite bf16/fp32 norms
        #   including 1e25, 1e-25, and subnormal 1e-44 fit in fp64 cleanly!)
        # - float64 -> native x / x.norm() (2 kernels, bitwise equal to main; overflow
        #   only occurs above |x| ~ 1e154)
        # - MPS bfloat16/float32 -> threshold-gated L-inf scaling (MPS has no float64).
        if x.dtype == torch.float16:
            x32 = x.to(dtype=torch.float32)
            return (x32 / x32.norm(dim=-1, keepdim=True)).to(dtype=torch.float16)
        if x.device.type != "mps" and x.dtype in (torch.bfloat16, torch.float32):
            n64 = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float64)
            if (
                x.device.type == "cuda"
                and not _is_compiling()
                and x.numel() >= 1 << 20
                and _is_eager_no_grad(x)
            ):
                # Same float64 division as below, rounded once into the float32/bfloat16
                # output inside the kernel: avoids a full (B, D) float64 quotient buffer.
                return torch.div(x, n64, out=torch.empty_like(x))
            return (x / n64).to(dtype=x.dtype)
        if x.dtype == torch.float64:
            return x / x.norm(dim=-1, keepdim=True)
        scale = x.detach().abs().amax(dim=-1, keepdim=True)
        tiny = float(torch.finfo(x.dtype).tiny)
        need_scale = (
            ((scale > 1e18) | (scale < 1e-18)) & (scale > 0.0) & torch.isfinite(scale)
        )
        safe_s = torch.where(need_scale, scale.clamp_min(tiny), x.new_ones(()))
        x_s = x / safe_s
        return x_s / x_s.norm(dim=-1, keepdim=True)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Project ambient vector ``u`` onto the tangent space :math:`T_x \mathbb{S}^{D-1}`.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            u (Tensor): Ambient vector to project.

        Returns:
            Tensor: Orthogonal projection :math:`u - \langle x, u \rangle x`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        dim = u.shape[-1]
        if x.shape[-1] == 0 or dim == 0:
            return (u - (x * u).sum(dim=-1, keepdim=True) * x).to(dtype=out_dtype)
        eager_ng = _is_eager_no_grad(x, u)
        if out_dtype == torch.float16:
            x32 = x.to(dtype=torch.float32)
            u32 = u.to(dtype=torch.float32)
            if not eager_ng:
                bad = _nonfinite_rows(x32) | _nonfinite_rows(u32)
                sx = torch.where(bad, x32.new_zeros(()), x32)
                su = torch.where(bad, u32.new_zeros(()), u32)
                res = su - (sx * su).sum(dim=-1, keepdim=True) * sx
                return torch.where(bad, res.new_full((), float("nan")), res).to(
                    dtype=torch.float16
                )
            dot32 = (x32 * u32).sum(dim=-1, keepdim=True)
            # Propagate any non-finite dot (+inf/-inf/NaN) to all-NaN across the row
            # in a single fused kernel (inf + 0 * inf = NaN) without full-size masks
            # so eager no_grad matches grad/compile/vmap/make_fx.
            dot32 = torch.add(dot32, dot32, alpha=0.0)
            return (u32 - dot32 * x32).to(dtype=torch.float16)
        if x.device.type != "mps" and out_dtype in (torch.bfloat16, torch.float32):
            x32 = x if x.dtype == torch.float32 else x.to(dtype=torch.float32)
            u32 = u if u.dtype == torch.float32 else u.to(dtype=torch.float32)
            if not eager_ng:
                bad = _nonfinite_rows(x32) | _nonfinite_rows(u32)
                sx = torch.where(bad, x32.new_zeros(()), x32)
                su = torch.where(bad, u32.new_zeros(()), u32)
                dot64 = (sx * su).sum(dim=-1, keepdim=True, dtype=torch.float64)
                bad_dot = bad | (~torch.isfinite(dot64.detach()))
                safe_dot = torch.where(bad_dot, dot64.new_zeros(()), dot64)
                res = su - safe_dot * sx
                return torch.where(bad_dot, res.new_full((), float("nan")), res).to(
                    dtype=out_dtype
                )
            dot64 = (x32 * u32).sum(dim=-1, keepdim=True, dtype=torch.float64)
            dot64 = torch.add(dot64, dot64, alpha=0.0)
            if (
                x32.device.type == "cuda"
                and not _is_compiling()
                and max(x32.numel(), u32.numel()) >= 1 << 20
            ):
                # Same float64 product and subtraction as below, rounded once into the
                # output dtype inside the kernel (avoids one full float64 buffer).
                out = torch.empty(
                    torch.broadcast_shapes(u32.shape, x32.shape),
                    dtype=out_dtype,
                    device=u32.device,
                )
                return torch.sub(u32, dot64 * x32, out=out)
            return (u32 - dot64 * x32).to(dtype=out_dtype)
        if out_dtype == torch.float64:
            x64 = x if x.dtype == torch.float64 else x.to(dtype=torch.float64)
            u64 = u if u.dtype == torch.float64 else u.to(dtype=torch.float64)
            if not eager_ng:
                bad = _nonfinite_rows(x64) | _nonfinite_rows(u64)
                sx = torch.where(bad, x64.new_zeros(()), x64)
                su = torch.where(bad, u64.new_zeros(()), u64)
                dot64 = (sx * su).sum(dim=-1, keepdim=True)
                bad_dot = bad | (~torch.isfinite(dot64.detach()))
                safe_dot = torch.where(bad_dot, dot64.new_zeros(()), dot64)
                res = su - safe_dot * sx
                return torch.where(bad_dot, res.new_full((), float("nan")), res)
            dot64 = (x64 * u64).sum(dim=-1, keepdim=True)
            dot64 = torch.add(dot64, dot64, alpha=0.0)
            return u64 - dot64 * x64
        # MPS bfloat16/float32 fallback (MPS has no float64): power-of-2 scaling on overflowing rows.
        x_acc = x.to(dtype=out_dtype)
        u_acc = u.to(dtype=out_dtype)
        fmax = float(torch.finfo(out_dtype).max)
        dim_t = torch.full((), dim, device=u_acc.device, dtype=out_dtype).clamp_min(2.0)
        pow2_d = torch.pow(2.0, torch.ceil(torch.log2(dim_t)))
        if not eager_ng:
            bad = _nonfinite_rows(x_acc) | _nonfinite_rows(u_acc)
            sx = torch.where(bad, x_acc.new_zeros(()), x_acc)
            su_clean = torch.where(bad, u_acc.new_zeros(()), u_acc)
            su = su_clean.detach().abs().amax(dim=-1, keepdim=True)
            need_scale = (su > (fmax / (2.0 * pow2_d))) & torch.isfinite(su)
            safe_su = torch.where(need_scale, pow2_d, u_acc.new_ones(()))
            u_s = su_clean / safe_su
            dot_s = (sx * u_s).sum(dim=-1, keepdim=True)
            bad_dot = bad | (~torch.isfinite(dot_s.detach()))
            safe_dot = torch.where(bad_dot, dot_s.new_zeros(()), dot_s)
            res = (u_s - safe_dot * sx) * safe_su
            return torch.where(bad_dot, res.new_full((), float("nan")), res)
        su = u_acc.detach().abs().amax(dim=-1, keepdim=True)
        need_scale = (su > (fmax / (2.0 * pow2_d))) & torch.isfinite(su)
        safe_su = torch.where(need_scale, pow2_d, u_acc.new_ones(()))
        u_s = u_acc / safe_su
        dot_s = (x_acc * u_s).sum(dim=-1, keepdim=True)
        dot_s = torch.add(dot_s, dot_s, alpha=0.0)
        return (u_s - dot_s * x_acc) * safe_su

    @staticmethod
    def _inf_norm_max(x_acc: Tensor, y_acc: Tensor) -> Tensor:
        """Return detached ``max(||x||_inf, ||y||_inf)`` along each operand's last axis.

        Uses each tensor's own canonical non-negative final dimension so mixed-rank
        broadcast operands (e.g. ``(2, 3)`` with ``(3,)``) reduce along their own
        event axis and Inductor/export decompositions handle empty ``(0, D)``
        batches. On CPU, ``abs().amax()`` is ~10-100x faster than eager
        ``torch.linalg.vector_norm(..., ord=inf)`` across PyTorch 2.1.2-2.16
        and propagates ``NaN``; on CUDA and other devices, ``vector_norm``
        avoids allocating full-size ``abs()`` buffers.
        """
        x_dim = x_acc.ndim - 1
        y_dim = y_acc.ndim - 1
        if x_acc.device.type == "cpu":
            return torch.maximum(
                x_acc.detach().abs().amax(dim=x_dim, keepdim=True),
                y_acc.detach().abs().amax(dim=y_dim, keepdim=True),
            )
        return torch.maximum(
            torch.linalg.vector_norm(
                x_acc.detach(), ord=float("inf"), dim=x_dim, keepdim=True
            ),
            torch.linalg.vector_norm(
                y_acc.detach(), ord=float("inf"), dim=y_dim, keepdim=True
            ),
        )

    @classmethod
    def _scale_and_nonfinite(
        cls, x_acc: Tensor, y_acc: Tensor, acc_dtype: torch.dtype
    ) -> Tuple[Tensor, Tensor]:
        """Return ``(safe_s, non_finite)`` without extra full-size temporaries.

        Uses ``abs().amax()`` on CPU (avoiding slow eager CPU ``ord=inf``
        ``vector_norm``) and fused ``vector_norm(..., ord=inf)`` on CUDA with
        canonical non-negative final dimensions so Inductor/export decompositions
        handle empty batch shapes ``(0, D)``. Falls back to explicit
        ``torch.isfinite`` reductions off CPU/CUDA (e.g. MPS on PyTorch 2.1-2.12
        where ``ord=inf`` ignores ``NaN``).
        """
        scale = cls._inf_norm_max(x_acc, y_acc)
        if x_acc.device.type in ("cpu", "cuda"):
            non_finite = ~torch.isfinite(scale)
        else:
            non_finite = (~torch.isfinite(x_acc)).any(
                dim=x_acc.ndim - 1, keepdim=True
            ) | (~torch.isfinite(y_acc)).any(dim=y_acc.ndim - 1, keepdim=True)
        huge = (1e150 if acc_dtype == torch.float64 else 1e18) / (
            x_acc.shape[-1] ** 0.5
        )
        safe_s = torch.where((scale > huge) & (~non_finite), scale, x_acc.new_ones(()))
        return safe_s, non_finite

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        # Smooth vector c(x, y) with ||c(x, y)||_2 == 2 * atan2(||y - x||, ||y + x||)
        # everywhere, including exact antipodes (||c|| == pi) and coincident points
        # (smooth polynomial in r^2 / s^2 with no sqrt(0) kink so product-manifold
        # partial-coincidence Hessians remain exact).
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64
            or not (x.is_floating_point() and y.is_floating_point())
            else torch.float32
        )
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )
        if x_acc.shape[-1] == 0:
            return (x_acc + y_acc) * 0.0

        safe_s, non_finite = self._scale_and_nonfinite(x_acc, y_acc, acc_dtype)
        one = x_acc.new_ones(())
        zero = x_acc.new_zeros(())
        safe_x = torch.where(non_finite, zero, x_acc / safe_s)
        safe_y = torch.where(non_finite, zero, y_acc / safe_s)

        diff = safe_y - safe_x
        diff_sq = diff.square().sum(dim=-1, keepdim=True)
        sum_sq = (safe_y + safe_x).square().sum(dim=-1, keepdim=True)
        has_sum = sum_sq > 0
        is_small = has_sum & (diff_sq <= 1e-6 * sum_sq)

        safe_sum_sq = torch.where(has_sum, sum_sq, one)
        # Sanitize BOTH numerator and denominator of the inactive small-angle branch
        # before division so near-antipode tiny sum_sq never overflows in backward.
        small_sum_sq = torch.where(is_small, safe_sum_sq, one)
        small_diff_sq = torch.where(is_small, diff_sq, zero)
        ratio_sq = small_diff_sq / small_sum_sq
        ratio_small = (2.0 / torch.sqrt(small_sum_sq)) * (
            1.0 - ratio_sq / 3.0 + (ratio_sq * ratio_sq) / 5.0
        )

        safe_diff_sq = torch.where(~is_small & (diff_sq > 0), diff_sq, one)
        norm_diff = torch.sqrt(safe_diff_sq)
        norm_sum = torch.where(has_sum, torch.sqrt(safe_sum_sq), zero)
        ratio_large = (2.0 * torch.atan2(norm_diff, norm_sum)) / norm_diff

        ratio = torch.where(is_small, ratio_small, ratio_large)
        out = diff * ratio
        return torch.where(non_finite, out.new_full((), float("nan")), out)

    @staticmethod
    def _angle(x: Tensor, y: Tensor, keepdim: bool) -> Tensor:
        diff_sq = (x - y).square().sum(dim=-1, keepdim=keepdim)
        sum_sq = (x + y).square().sum(dim=-1, keepdim=keepdim)
        has_diff = diff_sq > 0
        has_sum = sum_sq > 0
        one = diff_sq.new_ones(())
        zero = diff_sq.new_zeros(())
        norm_diff = torch.where(
            has_diff,
            torch.sqrt(torch.where(has_diff, diff_sq, one)),
            zero,
        )
        norm_sum = torch.where(
            has_sum,
            torch.sqrt(torch.where(has_sum, sum_sq, one)),
            zero,
        )
        return 2.0 * torch.atan2(norm_diff, norm_sum)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute the geodesic arc-length distance :math:`2 \operatorname{atan2}(\|x - y\|, \|x + y\|)`.

        Handles coincident points and antipodes (:math:`d = \pi`) without NaN
        gradients (returning finite zero subgradients at those cusps), rescales
        large finite inputs to prevent overflow, and returns ``NaN`` for
        non-finite rows.

        Args:
            x (Tensor): First point on :math:`\mathbb{S}^{D-1}`.
            y (Tensor): Second point on :math:`\mathbb{S}^{D-1}`.
            keepdim (bool): Whether to retain the reduced last dimension of size 1.
                Defaults to ``False``.

        Returns:
            Tensor: Non-negative geodesic distances in :math:`[0, \pi]`.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
        orig_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )
        compiling = _is_compiling()
        default_angle = type(self)._angle is Sphere._angle and (
            compiling or "_angle" not in self.__dict__
        )
        if x_acc.shape[-1] == 0:
            if default_angle:
                return ((x_acc + y_acc).sum(dim=-1, keepdim=keepdim) * 0.0).to(
                    dtype=orig_dtype
                )
            return self._angle(x_acc, y_acc, keepdim=keepdim).to(dtype=orig_dtype)

        safe_s, non_finite = self._scale_and_nonfinite(x_acc, y_acc, acc_dtype)

        # Fused L2 vector_norm fast path for eager non-differentiated calls with
        # D > 1 (avoids D == 1 abs-vs-square divergence on sub-square inputs and
        # keeps tracing/compiling/functorch/forward-AD/subclass hooks on _angle).
        use_vector_norm = (
            not compiling
            and not torch.jit.is_tracing()
            and default_angle
            and x_acc.shape[-1] > 1
            and not (
                torch.is_grad_enabled() and (x_acc.requires_grad or y_acc.requires_grad)
            )
            and not _are_functorch_transforms_active()
            and torch.autograd.forward_ad.unpack_dual(x_acc).tangent is None
            and torch.autograd.forward_ad.unpack_dual(y_acc).tangent is None
        )
        if use_vector_norm:
            last_dim = x_acc.ndim - 1
            x_s = x_acc / safe_s
            y_s = y_acc / safe_s
            norm_diff = torch.linalg.vector_norm(
                x_s - y_s, dim=last_dim, keepdim=keepdim
            )
            norm_sum = torch.linalg.vector_norm(
                x_s + y_s, dim=last_dim, keepdim=keepdim
            )
            out = 2.0 * torch.atan2(norm_diff, norm_sum)
        else:
            zero = x_acc.new_zeros(())
            safe_x = torch.where(non_finite, zero, x_acc / safe_s)
            safe_y = torch.where(non_finite, zero, y_acc / safe_s)
            out = self._angle(safe_x, safe_y, keepdim=keepdim)

        non_finite_out = non_finite if keepdim else non_finite.squeeze(-1)
        out = torch.where(non_finite_out, out.new_full((), float("nan")), out)
        return out.to(dtype=orig_dtype)

    @staticmethod
    def _eps_for_dtype(dtype: torch.dtype) -> float:
        if dtype == torch.float64:
            return 1e-7
        if dtype == torch.float32:
            return 1e-4
        return 1e-2

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        r"""Compute the closed-form great-circle geodesic point and velocity on :math:`\mathbb{S}^{D-1}`.

        Evaluates :math:`x_t = \cos(\theta) x_0 + \alpha_t \operatorname{sinc}(\theta / \pi) u`
        and its time derivative :math:`\dot{x}_t` where :math:`u = \log_{x_0}(x_1)`
        and :math:`\theta = \alpha_t \|u\|` (delegating to
        ``super().geodesic_and_velocity`` for subclasses or instance ``EPS`` or
        ``expmap`` overrides).

        Args:
            x_0 (Tensor): Source point on :math:`\mathbb{S}^{D-1}`.
            x_1 (Tensor): Target point on :math:`\mathbb{S}^{D-1}`.
            alpha_t (Tensor): Scalar-per-point schedule value.
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative.

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` on :math:`\mathbb{S}^{D-1}`
            and its tangent space.

        Note:
            Raises ``TypeError`` for complex ``x_0`` or ``x_1`` and
            ``ValueError`` if ``alpha_t`` or ``d_alpha_t`` is not a scalar per
            manifold point or does not broadcast cleanly to the point batch
            shape.
        """
        # The closed form below calls self.logmap, so it is exact for instance logmap
        # overrides; only expmap overrides need the generic jvp path.
        if (
            type(self) is not Sphere
            or self._has_instance_eps
            or self._has_instance_expmap
        ):
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        out_dtype = _promoted_sphere_geodesic_dtype(x_0, x_1, alpha_t, d_alpha_t)
        # Promote half-precision endpoints BEFORE logmap so the shooting tangent u
        # is not quantized to fp16/bf16 prior to float32/float64 geodesic evaluation.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_0_acc = x_0.to(dtype=acc_dtype)
        x_1_acc = x_1.to(dtype=acc_dtype)
        alpha_acc = alpha_t.to(dtype=acc_dtype)
        d_alpha_acc = d_alpha_t.to(dtype=acc_dtype)
        # Branch on the flag so torch.compile re-traces after a late instance logmap
        # override; both branches call the active logmap.
        if self._has_instance_logmap:
            u_acc = self.logmap(x_0_acc, x_1_acc)
        else:
            u_acc = Sphere.logmap(self, x_0_acc, x_1_acc)
        u_norm_sq_raw = (u_acc * u_acc).sum(dim=-1, keepdim=True)

        # Sphere.logmap returns NaN rows for non-finite or overflowing endpoints, so
        # one (..., 1)-sized check of theta^2 = alpha^2 * ||u||^2 flags every bad row
        # (non-finite endpoints or alpha_t, and overflow such as alpha_t = 2e19 in
        # fp32) without full-size masks. Masking only the (..., 1) factors keeps all
        # bad-row intermediates finite, so bad rows return NaN without poisoning
        # broadcast sibling gradients. Use a 3-term even Taylor series for theta <= 0.02.
        a_det = alpha_acc.detach()
        bad_pos = ~torch.isfinite((a_det * a_det) * u_norm_sq_raw.detach())
        bad_vel = bad_pos | (~torch.isfinite(d_alpha_acc.detach()))

        zero = u_norm_sq_raw.new_zeros(())
        nan_val = u_norm_sq_raw.new_full((), float("nan"))
        u_norm_sq = torch.where(bad_pos, zero, u_norm_sq_raw)
        safe_a = torch.where(bad_pos, zero, alpha_acc)
        safe_da = torch.where(bad_vel, zero, d_alpha_acc)
        nan_pos = torch.where(bad_pos, nan_val, zero)
        nan_vel = torch.where(bad_vel, nan_val, zero)

        theta_sq = (safe_a * safe_a) * u_norm_sq
        eps = self._get_eps(out_dtype)
        thresh = max(eps, 2e-2)
        is_small = theta_sq.detach() <= (thresh * thresh)

        r2 = torch.where(is_small, theta_sq, zero)
        safe_theta_sq = torch.where(is_small, theta_sq.new_ones(()), theta_sq)
        theta = torch.sqrt(safe_theta_sq)
        sinc_theta = torch.where(
            is_small,
            1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 / 5040.0)),
            torch.sinc(theta / torch.pi),
        )
        cos_theta = torch.where(
            is_small,
            1.0 - r2 * (0.5 - r2 * (1.0 / 24.0 - r2 / 720.0)),
            torch.cos(theta),
        )

        # Exact great-circle geodesic and its derivative w.r.t. t:
        #   x_t  = cos(theta) * x_0 + alpha * sinc(theta/pi) * u
        #   dx_t = d_alpha * (-alpha * ||u||^2 * sinc(theta/pi) * x_0 + cos(theta) * u)
        # Add the (..., 1) NaN row markers inside fused multiply-adds, so bad rows
        # return NaN without extra full-size kernels.
        x_t = torch.addcmul(nan_pos, cos_theta, x_0_acc) + (safe_a * sinc_theta) * u_acc
        dx_t = safe_da * (
            torch.addcmul(nan_vel, -(safe_a * u_norm_sq * sinc_theta), x_0_acc)
            + cos_theta * u_acc
        )
        return x_t.to(dtype=out_dtype), dx_t.to(dtype=out_dtype)

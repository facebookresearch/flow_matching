# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""This is an ad-hoc sampling schedule that was proposed in https://arxiv.org/abs/2206.00364 it works very well for cifar 10 so we added its implementation here. It did not yield an improvement on ImageNet."""

import math
from typing import Any, Mapping

import torch


def _parse_integral_nfes(nfes: Any) -> int:
    if (
        isinstance(nfes, bool)
        or not isinstance(nfes, (int, float))
        or not math.isfinite(nfes)
        or not float(nfes).is_integer()
        or int(nfes) < 2
    ):
        raise ValueError(f"nfes must be an integer >= 2, got {nfes!r}.")
    return int(nfes)


def validate_edm_options(ode_options: Mapping[str, Any]) -> int:
    """Validate --ode_options for --edm_schedule and return integral nfe >= 2."""
    if not isinstance(ode_options, Mapping) or "nfe" not in ode_options:
        raise ValueError(
            "When --edm_schedule is enabled, --ode_options must specify 'nfe' "
            "(for example --ode_options '{\"nfe\": 50}')."
        )
    if ode_options.get("step_size") is not None:
        raise ValueError(
            "Cannot specify 'step_size' in --ode_options together with --edm_schedule "
            "(pass only '{\"nfe\": ...}')."
        )
    unknown_keys = sorted(
        set(ode_options.keys()) - {"nfe", "atol", "rtol", "step_size"}
    )
    if unknown_keys:
        raise ValueError(
            f"Unsupported key(s) in --ode_options with --edm_schedule: {unknown_keys}. "
            "Supported keys are 'nfe', 'atol', and 'rtol'."
        )
    for key in ("atol", "rtol"):
        if key in ode_options:
            val = ode_options[key]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or float(val) <= 0.0
            ):
                raise ValueError(
                    f"'{key}' in --ode_options must be a positive finite number, got {val!r}."
                )
    return _parse_integral_nfes(ode_options["nfe"])


def get_time_discretization(nfes: int, rho=7):
    nfes_int = _parse_integral_nfes(nfes)
    if (
        isinstance(rho, bool)
        or not isinstance(rho, (int, float))
        or not math.isfinite(rho)
        or float(rho) <= 0.0
    ):
        raise ValueError(f"rho must be a positive finite number, got {rho!r}.")
    rho_f = float(rho)
    step_indices = torch.arange(nfes_int, dtype=torch.float64)
    sigma_min = 0.002
    sigma_max = 80.0
    try:
        inv_rho = 1.0 / rho_f
        sigma_max_root = sigma_max**inv_rho
        sigma_min_root = sigma_min**inv_rho
    except OverflowError as exc:
        raise ValueError(
            f"rho={rho!r} overflows EDM discretization computation."
        ) from exc
    if not (math.isfinite(sigma_max_root) and math.isfinite(sigma_min_root)):
        raise ValueError(f"rho={rho!r} overflows EDM discretization computation.")
    denom = float(nfes_int - 1)
    # Complementary integer fractions avoid catastrophic cancellation when
    # sigma_max**(1/rho) >> sigma_min**(1/rho) (small rho) and guarantee exact
    # endpoints on both CPU and CUDA (where arange / denom uses reciprocal mul).
    w_max = (nfes_int - 1 - step_indices) / denom
    w_min = step_indices / denom
    root_vec = w_max * sigma_max_root + w_min * sigma_min_root
    root_vec[0] = sigma_max_root
    root_vec[-1] = sigma_min_root
    sigma_vec = root_vec**rho_f
    sigma_vec[0] = sigma_max
    sigma_vec[-1] = sigma_min
    if not bool(torch.isfinite(sigma_vec).all()):
        raise ValueError(f"rho={rho!r} produces non-finite EDM sigmas.")
    sigma_vec = torch.cat([sigma_vec, torch.zeros_like(sigma_vec[:1])])
    time_vec = (sigma_vec / (1 + sigma_vec)).squeeze()
    t_samples = 1.0 - torch.clip(time_vec, min=0.0, max=1.0)
    if not (
        bool(torch.isfinite(t_samples).all())
        and bool((t_samples[1:] > t_samples[:-1]).all())
    ):
        raise ValueError(
            f"rho={rho!r} produces a degenerate non-monotonic EDM time grid for nfes={nfes_int}."
        )
    return t_samples

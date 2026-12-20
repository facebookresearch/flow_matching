# Math, Numerics, and Performance Rules

Apply these rules to all changes in `flow_matching/` and numerical code in `examples/`.

## 1. Conventions & Dimensionality
- Time runs $t \in [0, 1]$ from source $X_0$ ($t = 0$) to target $X_1$ ($t = 1$).
- Support arbitrary non-batch event shapes `(B, D)`, `(B, L, D)`, and `(B, C, H, W)`. Never assume states are 2-D `(B, D)`.
- Always align 1-D per-example time/schedule tensors of shape `(B,)` along trailing singleton axes (e.g., via `unsqueeze_to_match(coeff, x)`) before multiplying `(B, ...)`, so `B == D` never broadcasts across feature columns.

## 2. Numerical Stability & Boundary Behavior
- Avoid catastrophic cancellation near $t \to 0$ and $t \to 1$:
  - Prefer `-torch.expm1(-T)` over `1 - torch.exp(-T)`.
  - Prefer `torch.expm1(log_p)` over `torch.exp(log_p) - 1`.
  - Prefer `torch.log1p(...)` / `F.softplus(...)` over `log(1 + ...)` and avoid squaring extreme `snr` values (`snr**2 / (1 + snr**2)` overflows to `NaN`).
  - Avoid `0 * (-inf) = NaN` in discrete losses by masking with `torch.where(mask, term, 0)`.
  - Avoid `sin(r) / r` at `r = 0` (`torch.sinc(r / torch.pi)` fixes 1st-order gradients; verify 2nd-order derivatives separately).
  - Never pass unclamped dot products to `torch.acos`; prefer `torch.atan2` or clamped safe arguments on `Sphere`.
- Verify both forward values **and** reverse-mode autograd gradients at $t = 0$, $t = 1$, coincident points ($x = y$), and zero tangents ($u = 0$), because `torch.where` backpropagates through unselected `NaN` branches.

## 3. Autograd, Dtype, and Device Safety
- Preserve input `dtype` (`float16`, `bfloat16`, `float32`, `float64`) and `device` (`cpu`, `cuda`, `mps`) across `z`, `y_init`, `time_grid`, and `t_discretization`.
- Register persistent tensor attributes on `nn.Module` / `Solver` subclasses with `register_buffer` (for example `source_distribution_p`) so `.to(device)` moves them.
- In `ODESolver.compute_likelihood`:
  - Only construct higher-order graphs (`create_graph=True`) when `enable_grad=True`; use `retain_graph` when only multiple 1st-order Jacobian rows are needed.
  - Never silently treat detached or `@torch.no_grad()` non-constant models as zero-divergence unless explicitly opted in.

## 4. GPU Memory, Host Syncs, and `torch.compile`
- Never materialize full `(B, L, V)` probability or one-hot tensors when only indexed entries are needed (e.g., gather `log_p_1t` before `torch.exp` in `MixturePathGeneralizedKL`; avoid `(B, L, V)` `F.one_hot` in discrete sampling when `div_free == 0`).
- Avoid per-step GPU-CPU synchronizations (`.item()`, `if tensor.sum() > 0:`, `t in time_grid`) inside sampling loops.
- Keep core `ProbPath`, `Scheduler`, and `Loss` forward paths compatible with `torch.compile(..., fullgraph=True)`.

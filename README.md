<div align="center">

# Flow Matching

[![arXiv](https://raw.githubusercontent.com/facebookresearch/flow_matching/main/assets/arXiv-2412.06264-red.svg)](https://arxiv.org/abs/2412.06264)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://facebookresearch.github.io/flow_matching/)
[![CI](https://github.com/facebookresearch/flow_matching/actions/workflows/ci.yaml/badge.svg)](https://github.com/facebookresearch/flow_matching/actions/workflows/ci.yaml)
[![Coverage](https://github.com/facebookresearch/flow_matching/raw/refs/heads/gh-pages/coverage/coverage-badge.svg)](https://facebookresearch.github.io/flow_matching/coverage/)
[![License: CC BY-NC 4.0](https://raw.githubusercontent.com/facebookresearch/flow_matching/main/assets/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![PyPI](https://img.shields.io/pypi/v/flow-matching)](https://pypi.org/project/flow-matching/)

</div>

`flow_matching` is a PyTorch library for Flow Matching algorithms, featuring continuous, discrete, and Riemannian implementations along with image and text training examples. It accompanies [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264).

Browse the full documentation: [User Guide](https://facebookresearch.github.io/flow_matching/user_guide.html), [API Reference](https://facebookresearch.github.io/flow_matching/modules.html), [Numerics & Precision Guarantees](https://facebookresearch.github.io/flow_matching/numerics_and_dtypes.html), [Migration Guide (v1.x → v2.0)](https://facebookresearch.github.io/flow_matching/migration_v2.html), and [Rendered Notebooks](https://facebookresearch.github.io/flow_matching/notebooks.html).

![](https://raw.githubusercontent.com/facebookresearch/flow_matching/main/assets/teaser.png)

## Highlights

- **Continuous, Discrete, and Riemannian Flow Matching:** composable probability paths (`AffineProbPath`, `CondOTProbPath`, `MixtureDiscreteProbPath`, `GeodesicProbPath`), schedulers (`CondOT`, `PolynomialConvex`, `VP`, `LinearVP`, `Cosine`), and `ScheduleTransformedModel`.
- **Losses & Coupling:** `ConditionalFlowMatchingLoss` (velocity/`x_1`/`x_0`, `uniform`/`velocity_equivalent`/`min_snr` weighting, masks, exact Riemannian metric norms), `MixturePathGeneralizedKL` (`>= float32` output), and pure-PyTorch minibatch OT coupling (`sinkhorn_plan`, `sample_ot_coupling`).
- **Solvers, Guidance & Time Grids:** `ODESolver` (forward/backward exact & Hutchinson likelihoods, batched VJPs), `SDESolver` (with `velocity_to_score` / `score_to_velocity`), `MixtureDiscreteEulerSolver` (CTMC + divergence-free term), `RiemannianODESolver`, `CFGModelWrapper`, and logit-normal / U-shaped / EDM / log-SNR samplers and grids.
- **Riemannian Manifolds:** `Euclidean`, `Sphere`, `FlatTorus`, `SO3`, `PoincareBall`, and `ProductManifold`, with closed-form `geodesic_and_velocity()`, gradient-safe `dist()`, and `torch.compile` / `vmap` / `jvp` support.

## Installation

This repository requires Python 3.10 or later, PyTorch 2.1.2 or later (if using PyTorch 2.1.2–2.2.x, pin `numpy<2` for PyTorch NumPy interop and `scipy_solver`; PyTorch 2.3+ supports NumPy 2.x), and `torchdiffeq>=0.2.4` (`tqdm` is optional unless `verbose=True`). To install the latest release from PyPI:

```bash
pip install flow-matching
```

## Quickstart

Minimal continuous Flow Matching training step and ODE sampling with `CondOTProbPath` and `ODESolver`:

```python
import torch
from flow_matching.path import CondOTProbPath
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class VelocityNet(ModelWrapper):
    def __init__(self, dim: int) -> None:
        super().__init__(
            torch.nn.Sequential(
                torch.nn.Linear(dim + 1, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, dim),
            )
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        t_in = t.expand(x.shape[0], 1) if t.ndim == 0 else t.reshape(-1, 1)
        return self.model(torch.cat([x, t_in], dim=-1))


# 1. Sample a conditional path X_t = t * X_1 + (1 - t) * X_0 and compute velocity loss
path = CondOTProbPath()
velocity_model = VelocityNet(dim=2)
optimizer = torch.optim.Adam(velocity_model.parameters(), lr=1e-3)
x_0 = torch.randn(32, 2)  # source (noise)
x_1 = torch.randn(32, 2) + 2.0  # target (data)
t = torch.rand(32)
sample = path.sample(x_0=x_0, x_1=x_1, t=t)
optimizer.zero_grad()
loss = torch.nn.functional.mse_loss(velocity_model(sample.x_t, sample.t), sample.dx_t)
loss.backward()
optimizer.step()

# 2. Demonstrate sampling after one update. Train for more steps for useful samples.
solver = ODESolver(velocity_model=velocity_model)
with torch.no_grad():
    generated = solver.sample(x_init=torch.randn(16, 2), step_size=0.05, method="midpoint")
```

## Repository structure

The repository is organized as follows:

```bash
.
├── flow_matching                  # Core PyTorch library
│   ├── loss                       # Continuous/Riemannian CFM loss and discrete generalized KL loss
│   ├── path                       # Affine, discrete mixture, Riemannian geodesic paths, and minibatch OT coupling
│   │   └── scheduler              # Schedulers, schedule transformations, and time samplers/grids
│   ├── solver                     # ODE, SDE, discrete Euler CTMC, and Riemannian ODE solvers
│   └── utils                      # ModelWrapper, CFGModelWrapper, manifolds (incl. SO3 & PoincareBall), and tensor utilities
├── examples                       # 2D notebooks, image trainer, and text trainer
│   ├── *.ipynb                    # Standalone, 2D continuous/discrete/multimodal/Riemannian/CNF-MLE/MeanFlows/Reflow notebooks
│   ├── image                      # CIFAR-10 and face-blurred ImageNet training (continuous & discrete)
│   └── text                       # FineWeb-EDU / WikiText-103 discrete flow matching Transformer
├── tests                          # Unit, analytic oracle, CUDA parity, and example smoke tests
└── docs                           # Sphinx API reference and notebook gallery
```

## Development

Install in editable mode with development tools:

```bash
pip install -e ".[dev]"
```

Or create the conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate flow_matching
pip install -e .
```

Install pre-commit hooks to run formatting and lint checks on commit:

```bash
pre-commit install
```

Run tests and linters locally:

```bash
python -m unittest discover tests -v
pytest -q tests  # optional, if pytest is installed
git ls-files -z -- '*.py' | xargs -0 ufmt check
flake8 flow_matching tests
pydoclint --style=google flow_matching
```

## FAQ

#### I want to train a Flow Matching model, where can I find the training code?

See [examples/](https://github.com/facebookresearch/flow_matching/blob/main/examples/README.md). It includes 2D synthetic notebooks for [continuous](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_flow_matching.ipynb), [discrete](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_discrete_flow_matching.ipynb), [multimodal](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_multimodal_flow_matching.ipynb), [maximum-likelihood CNF](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_cnf_maximum_likelihood.ipynb), [MeanFlows](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_mean_flows.ipynb), [Reflow](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_rectified_flows.ipynb), and Riemannian ([flat torus](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_riemannian_flow_matching_flat_torus.ipynb), [sphere](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_riemannian_flow_matching_sphere.ipynb), and [product manifold](https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_riemannian_flow_matching_product_manifold.ipynb)) Flow Matching, plus standalone notebooks ([continuous](https://github.com/facebookresearch/flow_matching/blob/main/examples/standalone_flow_matching.ipynb), [discrete](https://github.com/facebookresearch/flow_matching/blob/main/examples/standalone_discrete_flow_matching.ipynb)). It also includes full training pipelines for [images](https://github.com/facebookresearch/flow_matching/tree/main/examples/image) (continuous and discrete on CIFAR-10 and face-blurred ImageNet) and [text](https://github.com/facebookresearch/flow_matching/tree/main/examples/text) (discrete Flow Matching on FineWeb-EDU / WikiText-103).

#### Do you release pre-trained models?

In this version, we do not release pre-trained models. All models under [examples/](https://github.com/facebookresearch/flow_matching/tree/main/examples) can be trained from scratch with a single command.

#### How to contribute to this codebase?

Please follow the [contribution guide](https://github.com/facebookresearch/flow_matching/blob/main/CONTRIBUTING.md).

## License

The code in this repository is CC BY-NC 4.0 licensed. See [LICENSE](https://github.com/facebookresearch/flow_matching/blob/main/LICENSE) for details.

## Citation

If you found this repository useful, please cite the following:

```bibtex
@misc{lipman2024flowmatchingguidecode,
      title={Flow Matching Guide and Code},
      author={Yaron Lipman and Marton Havasi and Peter Holderrieth and Neta Shaul and Matt Le and Brian Karrer and Ricky T. Q. Chen and David Lopez-Paz and Heli Ben-Hamu and Itai Gat},
      year={2024},
      eprint={2412.06264},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2412.06264},
}
```

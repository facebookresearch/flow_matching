# AGENTS.md — `examples/`

Guide for navigating and editing the notebooks, image training pipeline, and text training pipeline in `examples/`.

## Structure

```
examples/
├── *.ipynb                     # 2D continuous, discrete, CNF MLE, Riemannian (sphere/torus), standalone notebooks
├── image/                      # CIFAR-10 & face-blurred ImageNet (32/64) continuous & discrete UNet training
│   ├── train.py                # Main DDP training & evaluation entrypoint
│   ├── submitit_train.py       # SLURM multi-node launcher
│   ├── train_arg_parser.py     # CLI arguments
│   ├── load_model_checkpoint.ipynb
│   ├── requirements.txt        # submitit, torchmetrics[image], torchvision
│   ├── models/                 # unet.py, discrete_unet.py, ema.py, model_configs.py, nn.py
│   └── training/               # train_loop.py, eval_loop.py, load_and_save.py, grad_scaler.py,
│                               # edm_time_discretization.py, distributed_mode.py, data_transform.py
└── text/                       # FineWeb-EDU / WikiText-103 discrete flow matching Transformer (DDiT)
    ├── run_train.py            # Hydra + torch.multiprocessing entrypoint
    ├── train.py                # DDP training loop
    ├── configs/config.yaml     # Hydra config (defaults, optim, flow, model, submitit_slurm)
    ├── environment.yml         # Python 3.10, torch>=2.5, hydra, datasets, transformers, wandb, einops
    ├── data/                   # data.py (HF datasets), tokenizer.py (wt_detokenizer), utils.py (StatefulDistributedSampler)
    ├── logic/                  # flow.py, training.py, evaluate.py, generate.py, state.py
    ├── model/                  # transformer.py (Transformer, DDiTBlock, TimestepEmbedder), rotary.py
    ├── scripts/                # run_eval.py, eval.py (generative perplexity & ELBO)
    └── utils/                  # checkpointing.py, logging.py
```

## Notebooks (`examples/*.ipynb`)

- **GPU CI contract:** On `push` to `main` and on `pull_request` touching `flow_matching/**`, `examples/*.ipynb`, or `.github/workflows/notebooks.yaml`, `.github/workflows/notebooks.yaml` runs the top-level `examples/*.ipynb` files sequentially on `4-core-ubuntu-gpu-t4`, asserts CUDA availability, and enforces a 600-second timeout per executed cell.
- **Rules for notebook edits:**
  - Always use `device = "cuda:0" if torch.cuda.is_available() else "cpu"` — **never** hardcode `cuda:6` or multi-GPU indices.
  - Keep end-to-end runtime well under 600s on a single T4 GPU.
  - Wrap sampling/evaluation loops in `torch.no_grad()` unless demonstrating `enable_grad=True` MLE training.
  - Follow the repo convention (`x_0` = source/noise, `x_1` = target/data) unless explicitly documented.
  - Update `examples/README.md` (and `docs/Makefile`, `docs/source/notebooks.rst`, and `docs/source/dummy.rst` when adding featured notebooks).

## Image Example (`examples/image/`)

- **Import style:** Scripts assume `examples/image/` is on `sys.path` (`from models...`, `from training...`). Note `models/` and `training/` are PEP 420 namespace packages (no `__init__.py`).
- **Model constraints:**
  - `UNetModel` uses `GroupNorm32(32, channels)` (`models/nn.py:104`), so `model_channels * mult` must be divisible by `32`.
  - `DiscreteUNetModel` additionally asserts `(model_channels * channel_mult[0]) % in_channels == 0` (`models/discrete_unet.py:55`), so for RGB (`in_channels=3`), `model_channels * channel_mult[0]` must be divisible by `lcm(32, 3) = 96`.
  - `zero_module` (`models/nn.py:73`) zeros residual/attention/output projections at init; gradients reach early layers only after weights move off zero.
  - `MODEL_CONFIGS` (`models/model_configs.py`) defines `imagenet`, `imagenet_discrete`, `cifar10`, `cifar10_discrete`; note existing parameter spelling `architechture` in `instantiate_model`.
- **Known traps to be aware of before editing:**
  - `training/eval_loop.py:162`: checks `"atol" in ode_opts` instead of `"rtol" in ode_opts`.
  - `training/load_and_save.py:38-44,60`: `else:` branch calls non-existent `model.save_checkpoint` (Issue #92), line 60 checks `args.eval` instead of `args.eval_only`, and line 54 calls `torch.load` without `weights_only=`.
  - `models/ema.py:33`: `EMA.train(mode)` lacks default `mode=True` and returns `None` instead of `self`.
  - `models/unet.py:686`: mutates caller's `extra` dict in place when `"label"` is absent.
  - `models/nn.py:107`: `timestep_embedding` feeds raw $t \in [0, 1]$ into `max_period=10000` (same timestep-scale issue as Issue #17).
  - `load_model_checkpoint.ipynb`: passes removed kwarg `p=p` to `MixtureDiscreteEulerSolver` and `atol=None` to `ODESolver`.

## Text Example (`examples/text/`)

- **Import style:** Scripts assume `examples/text/` is on `sys.path` (`from data...`, `from logic...`, `from model...`, `from utils...`). Note `data/__init__.py` imports `.data`, which pulls in `datasets` at package import time.
- **Precision & ELBO traps:**
  - `model/transformer.py:251` uses CUDA autocast with `bfloat16`. Near-one probabilities can round to `1.0` and hide terms in `MixturePathGeneralizedKL`. `logic/evaluate.py:29` casts logits to `float32` before computing the loss. Compare the same logits and times in both dtypes.
  - `scripts/eval.py:149` labels `torch.exp(elbo / num_elements)` as ELBO. This is an exponentiated per-token generalized KL estimate, not raw ELBO in nats. A finite, truncated estimate need not bound the true perplexity on each run.
- **Known traps to be aware of before editing:**
  - `logic/state.py:62`: calls `self._data_state.test.load_state_dict(...)` (missing `.sampler` -> `AttributeError` on resume).
  - `logic/evaluate.py:105-109`: each batch shifts and scales the previous grid instead of starting from the original grid. This can make the gaps uneven.
  - `run_train.py:27`: calls non-existent `checkpointing.load_hydra_config_from_run` (actual function: `load_cfg_from_path`).
  - `train.py:194`: `if state.step == num_train_steps` after `while state.step <= num_train_steps` is always `False` (final checkpoint skipped).
  - `utils/checkpointing.py:51`: unconditionally overwrites `ckpt_dir` with `checkpoints/checkpoint.pth`.
  - `model/transformer.py:66`: `TimestepEmbedder` passes unscaled $t \in [0, 1]$ with `max_period=10000` (Issue #17).

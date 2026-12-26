# AGENTS.md — `examples/`

Guide for navigating and editing the notebooks, image training pipeline, and text training pipeline in `examples/`.

## Structure

```
examples/
├── *.ipynb                     # 2D continuous, discrete, multimodal, CNF MLE, MeanFlows, Reflow, Riemannian (sphere/torus/product manifold), standalone notebooks
├── image/                      # CIFAR-10 & face-blurred ImageNet (32/64) continuous & discrete UNet training
│   ├── train.py                # Main DDP training & evaluation entrypoint
│   ├── submitit_train.py       # SLURM multi-node launcher
│   ├── train_arg_parser.py     # CLI arguments
│   ├── load_model_checkpoint.ipynb
│   ├── requirements.txt        # submitit, torchmetrics[image], torchvision
│   ├── models/                 # unet.py, discrete_unet.py, ema.py, model_configs.py, nn.py
│   └── training/               # train_loop.py, eval_loop.py, load_and_save.py, checkpoint_download.py, grad_scaler.py,
│                               # edm_time_discretization.py, distributed_mode.py, data_transform.py
└── text/                       # FineWeb-EDU / WikiText-103 discrete flow matching Transformer (DDiT)
    ├── run_train.py            # Hydra + torch.multiprocessing entrypoint
    ├── train.py                # DDP training loop
    ├── configs/config.yaml     # Hydra config (defaults, optim, flow, model, submitit_slurm)
    ├── environment.yml         # Python 3.10, torch>=2.5, editable -e ../.., hydra, datasets, transformers, wandb, einops
    ├── data/                   # data.py (HF datasets), tokenizer.py (wt_detokenizer), utils.py (StatefulDistributedSampler)
    ├── logic/                  # flow.py, training.py, evaluate.py, generate.py, state.py
    ├── model/                  # transformer.py (Transformer, DDiTBlock), timestep_embedder.py (TimestepEmbedder), rotary.py
    ├── scripts/                # run_eval.py, eval.py (generative perplexity & ELBO)
    └── utils/                  # checkpointing.py, config_validation.py, dist_utils.py, logging.py
```

## Notebooks (`examples/*.ipynb`)

- **GPU CI contract:** On `push` to `main` or `pull_request` when any of `flow_matching/**`, `examples/*.ipynb`, `.github/workflows/notebooks.yaml`, or `.github/ci-constraints.txt` changes (plus `workflow_dispatch`), `.github/workflows/notebooks.yaml` runs the top-level `examples/*.ipynb` files sequentially on `4-core-ubuntu-gpu-t4` (pinned via `.github/ci-constraints.txt` to `torch==2.16.0` `cu132`), verifies CUDA availability and GPU architecture support, and enforces a 600-second timeout per executed cell (60-minute job timeout).
- **Rules for notebook edits:**
  - Always use `device = "cuda:0" if torch.cuda.is_available() else "cpu"` — **never** hardcode `cuda:6` or multi-GPU indices.
  - Keep end-to-end runtime well under 600s on a single T4 GPU.
  - Wrap sampling/evaluation loops in `torch.no_grad()` unless demonstrating `enable_grad=True` MLE training.
  - Follow the repo convention (`x_0` = source/noise, `x_1` = target/data) unless explicitly documented.
  - Update `examples/README.md` (and `docs/Makefile`, `docs/source/notebooks.rst`, and `docs/source/dummy.rst` when adding featured notebooks).

## Image Example (`examples/image/`)

- **Import style:** Scripts assume `examples/image/` is on `sys.path` (`from models...`, `from training...`). Note `models/` and `training/` are PEP 420 namespace packages (no `__init__.py`).
- **PyTorch version note:** `examples/image/training/grad_scaler.py` uses `torch.amp.GradScaler(device_type, ...)` (absent on the `2.1.2` core floor; CI verifies the image trainer with `torch==2.5.1` + `torchvision==0.20.1` in `.github/workflows/ci-extended.yaml`).
- **Model constraints:**
  - `UNetModel` uses `GroupNorm32(32, channels)` (`models/nn.py:normalization`), so `model_channels * mult` must be divisible by `32`.
  - `DiscreteUNetModel` additionally raises `ValueError` unless `(model_channels * channel_mult[0]) % in_channels == 0` (`models/discrete_unet.py:DiscreteUNetModel.__post_init__`), so for RGB (`in_channels=3`), `model_channels * channel_mult[0]` must be divisible by `lcm(32, 3) = 96`; `model_channels` defaults to `None` (resolving to `128` when `(128 * channel_mult[0]) % in_channels == 0`, else `96`) and supports `dims` in `{1, 2, 3}` (`#235`).
  - `zero_module` (`models/nn.py:zero_module`) zeros residual/attention/output projections at init; gradients reach early layers only after weights move off zero.
  - `MODEL_CONFIGS` (`models/model_configs.py`) defines `imagenet`, `imagenet_discrete`, `cifar10`, `cifar10_discrete`; `instantiate_model` accepts `architecture=` (plus legacy `architechture=` alias).
- **Known traps to be aware of before editing:**
  - `models/nn.py` / `UNetModel`: `timestep_embedding` and `UNetModel` accept optional `time_factor` (default `1.0` for released image checkpoints; pass `--time_factor 1000.0` for scaled continuous `[0, 1]` runs). If a checkpoint's `_time_factor` differs from the configured `time_factor`, loading raises `ValueError` (also with `strict=False`); a strict load of a checkpoint without `_time_factor` into a model with `time_factor != 1.0` raises `RuntimeError` (missing key).

## Text Example (`examples/text/`)

- **Import style:** Scripts assume `examples/text/` is on `sys.path` (`from data...`, `from logic...`, `from model...`, `from utils...`). Note `data/__init__.py` imports `.data`, which pulls in `datasets` at package import time.
- **Precision & ELBO notes:**
  - `Transformer.forward` (`model/transformer.py`) uses CUDA `bfloat16` autocast on FP32 models (preserving explicit half/bfloat16/float64 dtypes and any outer CPU or CUDA autocast context). Both `logic/training.py` (hook-preserving `CrossEntropyLoss` upcast and temporary-copy `MixturePathGeneralizedKL` upcast) and `WrappedModel.forward` (`logic/evaluate.py`) upcast `float16`/`bfloat16` logits to `float32` while preserving `float64`, and `train.py` disables `GradScaler` (`enabled=False`) under CUDA `bfloat16` autocast (`#237`).
  - `run_eval` (`scripts/eval.py`) prints both the mean generalized KL (`nats/token`) and `exp(KL)` (an exponentiated per-token generalized KL estimate; a finite, truncated estimate need not upper-bound true perplexity on every run).
- **Known traps to be aware of before editing:**
  - `--elbo_data` in `scripts/run_eval.py` defaults to `wikitext103` regardless of `cfg.data.valid`.
  - `model/timestep_embedder.py`: `TimestepEmbedder` defaults to `time_factor=1.0` for direct callers and saved configs without `model.time_factor`, while `configs/config.yaml` sets `model.time_factor: 1000.0` (Issue #17). If a checkpoint's `_time_factor` differs from the configured `time_factor`, loading raises `ValueError` (also with `strict=False`); a strict load of a checkpoint without `_time_factor` into a model with `time_factor != 1.0` raises `RuntimeError` (missing key).

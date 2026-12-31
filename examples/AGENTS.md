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
│   ├── requirements.txt        # Pillow, submitit, torch>=2.5.0, torchdiffeq>=0.2.4, torchmetrics[image], torchvision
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

- **GPU CI contract:** `.github/workflows/notebooks.yaml` runs top-level `examples/*.ipynb` files sequentially on a T4 GPU (pinned via `.github/ci-constraints.txt`) with a 600s per-cell timeout when `flow_matching/**`, `examples/*.ipynb`, `.github/workflows/notebooks.yaml`, or `.github/ci-constraints.txt` changes.
- **Rules for notebook edits:**
  - Use `device = "cuda:0" if torch.cuda.is_available() else "cpu"` — never hardcode non-zero CUDA ordinals.
  - Keep end-to-end runtime well under 600s on a single T4 GPU and wrap sampling/evaluation loops in `torch.no_grad()` unless demonstrating `enable_grad=True` MLE training.
  - Follow the repo convention (`x_0` = source/noise, `x_1` = target/data) unless explicitly documented.
  - Update `examples/README.md` (and `docs/Makefile`, `docs/source/notebooks.rst`, `docs/source/dummy.rst` for featured notebooks).

## Image Example (`examples/image/`)

- **Import style:** Scripts assume `examples/image/` is on `sys.path`; `models/` and `training/` are PEP 420 namespace packages.
- **PyTorch floor note:** `examples/image/training/grad_scaler.py` uses `torch.amp.GradScaler(device_type, ...)`; CI tests the image trainer with `torch==2.5.1` + `torchvision==0.20.1` in `.github/workflows/ci-extended.yaml`.
- **Model & runtime contracts:**
  - `UNetModel` uses `GroupNorm32(32, channels)` (`model_channels * mult` divisible by `32`), uses `torch.amp.is_autocast_available` for device autocast guards, keeps `_math_sdpa` softmax/matmul in `acc_dtype`, supports `B = 0`, and keeps `ignore_time=True` picklable.
  - `DiscreteUNetModel` requires `(model_channels * channel_mult[0]) % in_channels == 0` (`model_channels=None` resolves to `128` when `(128 * channel_mult[0]) % in_channels == 0`, else `96`), supports `dims` in `{1, 2, 3}` and `B = 0`.
  - `zero_module` zeros residual/attention/output projections at init; `MODEL_CONFIGS` defines `imagenet`, `imagenet_discrete`, `cifar10`, `cifar10_discrete`.
  - `load_model()` returns the checkpoint `epoch` so `--eval_only` logs and snapshots use the checkpoint epoch; `checkpoint_download.py` enforces case-insensitive SHA-256 verification, single-FD TOCTOU-free verification, and SSRF/redirect/symlink protections.
  - `timestep_embedding` and `UNetModel` default `time_factor=1.0` (pass `--time_factor 1000.0` for scaled `[0, 1]` runs); mismatched `_time_factor` buffers raise `ValueError` even with `strict=False`, and a strict load of a legacy checkpoint without `_time_factor` into a model with `time_factor != 1.0` raises `RuntimeError` (missing key).
  - `--edm_schedule` rejects adaptive ODE solvers; fixed-step Adams solvers remain allowed with EDM at reduced accuracy due to uniform history weights.

## Text Example (`examples/text/`)

- **Import style:** Scripts assume `examples/text/` is on `sys.path`; `data/__init__.py` imports `.data` (`datasets` at package import time).
- **Defaults & validation:**
  - `configs/config.yaml` defaults to `logging.enable_wandb: False` and `logging.entity: null` for out-of-the-box open-source runs; `cfg.optim.optimizer` requires exact `"AdamW"`; `run_train.py` validates OmegaConf resolvers strictly (including same-dir relaunches).
  - `StatefulDistributedSampler` validates `dataset_len` and state dicts; DDP checkpointing gathers and restores per-rank RNG state; `cycle_loader` cleans up worker iterators on exit.
- **Precision & ELBO notes:**
  - `Transformer.forward` uses CUDA `bfloat16` autocast on FP32 models while preserving explicit half/bfloat16/float64 dtypes and outer autocast contexts; `logic/training.py` and `WrappedModel.forward` upcast `float16`/`bfloat16` logits to `float32` while preserving `float64`; `train.py` disables `GradScaler` (`enabled=False`) under CUDA `bfloat16` autocast; `generate.py` preserves `float64` logits.
  - `run_eval` (`scripts/eval.py`) prints mean generalized KL (`nats/token`) and `exp(KL)`; `--elbo_data` in `scripts/run_eval.py` defaults to `wikitext103` regardless of `cfg.data.valid`.
  - `TimestepEmbedder` defaults to `time_factor=1.0` (`configs/config.yaml` sets `1000.0`); mismatched `_time_factor` buffers raise `ValueError` even with `strict=False`, and a strict load of a legacy checkpoint without `_time_factor` into a model with `time_factor != 1.0` raises `RuntimeError` (missing key).

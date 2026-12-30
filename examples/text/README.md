# Discrete Flow Matching on Text

This example trains and evaluates a discrete Flow Matching Transformer (DDiT) on text data (`FineWeb-EDU` or `WikiText-103`).

**Note:** This example requires PyTorch `>= 2.5.0` and Python `>= 3.10`. Full-scale training (1M steps on `FineWeb-EDU`) was benchmarked on a single 8× H100 node (~380k steps in 24 hours). `model.compile=true` requires a C++ compiler and works best on Ampere (`sm_80+`) GPUs; pass `model.compile=false` on compiler-free hosts (note that `model/transformer.py` separately enables CUDA `bfloat16` autocast for FP32 models, which also targets Ampere `sm_80+` hardware).

## Installation

From the repository root, create the Conda environment from `examples/text/` (so `-e ../..` resolves to the repository root):

```bash
cd examples/text
conda env create -f environment.yml
conda activate discrete_flow_matching
```

Or install into an existing Python `>= 3.10` environment with `pip`:

```bash
pip install -e .
pip install "torch>=2.5.0" hydra-core hydra-submitit-launcher datasets transformers wandb einops tqdm
cd examples/text
```

## Quickstart (single GPU, WikiText-103)

The default `configs/config.yaml` is sized for an 8-GPU node (`compute.ngpus=8`, global `batch_size=512`, and `FineWeb-EDU`, which downloads >100 GB of data). For a quick single-GPU run on `WikiText-103` (writes to `./data_cache` and `./outputs` by default):

```bash
python run_train.py \
  compute.ngpus=1 \
  data.train=wikitext103 \
  training.batch_size=16 \
  eval.batch_size=16 \
  optim.n_iters=100 \
  logging.log_freq=10 \
  eval.perplexity=False
```

> **Note:** `eval.perplexity=True` loads `gpt2-large` (~3.2 GB in FP32) during evaluation. Keep `eval.perplexity=False` on 16–24 GB GPUs or offline runs.

## Full-scale training (FineWeb-EDU)

Specify data cache and output directories (defaults: `./data_cache` and `./outputs`). Datasets download automatically into `data.cache_dir`. The run config stores `data.cache_dir` as given and `data.*` cannot change on resume, so use absolute paths for long runs: a relative path is resolved again against the current directory of every later resume and of `scripts/run_eval.py` (`scripts/run_eval.py --cache_dir` overrides it for evaluation):

```bash
CACHE_DIR="$PWD/data_cache"
HYDRA_RUN_DIR="$PWD/outputs"
python run_train.py data.cache_dir=${CACHE_DIR} hydra_dir=${HYDRA_RUN_DIR}
```

- **Optimizer:** `optim.optimizer` must be exact-case `"AdamW"` (the default in `configs/config.yaml`). When resuming a run whose saved `checkpoints/run_config.yaml` spells it differently (for example `adamw`), pass `optim.optimizer=AdamW`.
- **Resuming a run:** pass `+load_dir=/path/to/existing/run_dir` (or a `.pth` checkpoint path) to resume training from the saved checkpoint and run config.
- **Weights & Biases:** W&B logging is off by default (`logging.enable_wandb=False`). To enable it, pass `logging.enable_wandb=True` (and optionally `logging.entity=<your W&B entity>` for a team; `null` uses your default entity). With W&B enabled, OmegaConf resolver interpolations such as `${oc.env:VAR}` are rejected anywhere in the config.
- **SLURM:** edit the `hydra.launcher` section of `configs/config.yaml` (`partition`, `qos`, `mem_gb`, `cpus_per_task`) for your cluster and launch with Hydra's `-m` multirun flag:

```bash
python run_train.py data.cache_dir=${CACHE_DIR} hydra_dir=${HYDRA_RUN_DIR} -m
```

## Evaluation and Results

We trained models with the linear scheduler (`PolynomialConvexScheduler(n=1.0)`) for one million steps on FineWeb-EDU. Evaluate a trained experiment directory (or `.pth` checkpoint) with `scripts/run_eval.py` (pass `--ngpus 1` on a single-GPU machine; pass `--cache_dir <path>` if evaluating on a different machine than where the model was trained):

```bash
python scripts/run_eval.py --work_dir "/path/to/exp/folder" --ngpus 8 --eval_elbo --eval_perplexity
```

Run `python scripts/run_eval.py --help` to see all options (`--elbo_data`, `--sampling_steps`, `--perplexity_n_samples`, `--n_discretization`, `--cache_dir`).

<table>
    <thead>
        <tr>
            <th>Scheduler</th>
            <th>Source distribution</th>
            <th>Loss</th>
            <th>Generative perplexity</th>
            <th>exp(mean KL)<sup>*</sup></th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan=4>Linear</td>
            <td rowspan=2>Mask</td>
            <td>Cross-entropy</td>
            <td><center>128.9</center></td>
            <td><center>53.2</center></td>
        </tr>
        <tr>
            <td>Generalized KL</td>
            <td><center>132.2</center></td>
            <td><center>47.9</center></td>
        </tr>
        <tr>
            <td rowspan=2>Uniform</td>
            <td>Cross-entropy</td>
            <td><center>90.9</center></td>
            <td><center>71.7</center></td>
        </tr>
        <tr>
            <td>Generalized KL</td>
            <td><center>82.1</center></td>
            <td><center>71.3</center></td>
        </tr>
    </tbody>
</table>

<sub><sup>*</sup> Reported by `scripts/eval.py` as `torch.exp((elbo / num_elements).double())` (printed alongside `Generalized KL (nats/token)` as `exp(KL) (perplexity estimate)`). In expectation, the generalized KL bounds the negative log-likelihood (arXiv:2412.06264, Eq. 7.32).</sub>

## Folder structure

```text
.
├── configs        # Train configs
│   └── ...
├── data           # Data loading and preprocessing
│   └── ...
├── logic          # Logic components, such as flow related classes
│   └── ...
├── model          # Transformer implementation
│   └── ...
├── scripts        # Evaluation scripts
│   └── ...
├── utils          # Utility functions
│   └── ...
├── README.md
├── environment.yml
├── train.py
└── run_train.py   # Run training script
```

## Implemented methods

This example implements the following papers:
- [Discrete Flow Matching](https://arxiv.org/abs/2407.15595)
- [Flow Matching with General Discrete Paths: A Kinetic-Optimal Perspective](https://arxiv.org/abs/2412.03487)
- [Generative Flows on Discrete State-Spaces: Enabling Multimodal Flows with Applications to Protein Co-Design](https://arxiv.org/abs/2402.04997)
- [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329)

## Acknowledgements

This example partially uses code from:
- [Flash attention](https://github.com/Dao-AILab/flash-attention)
- [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion)
- [GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models](https://github.com/openai/glide-text2im/)
- [TorchData](https://github.com/pytorch/data/tree/main)

## License

The majority of the code in this example is licensed under CC-BY-NC, however portions of the project are available under separate license terms:
- Flash attention and TorchData are under BSD 3 license.
- Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution and GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models are under MIT license.

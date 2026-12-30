# Flow Matching on Images

Pixel-space image generation on CIFAR-10 and face-blurred ImageNet using continuous and discrete Flow Matching.

## Setup

First, install `flow_matching` with PyTorch `>= 2.5.0` (the image trainer uses `torch.amp.GradScaler`, which is not available on the `2.1.2` core floor; CI verifies this example with `torch==2.5.1` and `torchvision==0.20.1`). For example, from the repository root:

```bash
pip install -e .
cd examples/image
pip install -r requirements.txt
```

> If you install PyTorch with a specific CUDA build, install matching `torch` and `torchvision` wheels first and then run `pip install -r requirements.txt`. For `load_model_checkpoint.ipynb`, also install `matplotlib`.

## Quickstart (CIFAR-10, single GPU)

CIFAR-10 downloads automatically to `--data_path` (no manual dataset preparation required).

1. Run a 1-step smoke test (one training update followed by one evaluation batch):

```bash
python train.py --dataset cifar10 --num_workers 4 --test_run
```

2. Train an unconditional continuous CIFAR-10 model on a single GPU (adjust `--batch_size` and `--num_workers` to fit your GPU and CPU cores):

```bash
python train.py \
  --dataset cifar10 \
  --batch_size 64 \
  --epochs 3000 \
  --eval_frequency 100 \
  --class_drop_prob 1.0 \
  --cfg_scale 0.0 \
  --use_ema \
  --edm_schedule \
  --skewed_timesteps \
  --ode_method heun2 \
  --ode_options '{"nfe": 50}' \
  --num_workers 4 \
  --compute_fid
```

3. Evaluate a saved checkpoint locally (repeat the model flags used during training — `--dataset`, `--discrete_flow_matching`, `--use_ema`, and `--time_factor` — and pass either `checkpoint.pth` for the latest checkpoint or `checkpoint-<epoch>.pth`):

```bash
python train.py \
  --dataset cifar10 \
  --class_drop_prob 1.0 \
  --cfg_scale 0.0 \
  --use_ema \
  --edm_schedule \
  --ode_method heun2 \
  --ode_options '{"nfe": 50}' \
  --resume ./output_dir/checkpoint.pth \
  --compute_fid \
  --eval_only
```

Snapshots are saved under `<output_dir>/snapshots`, and evaluation metrics (including FID) are printed to stdout and appended to `<output_dir>/log.txt`. For interactive checkpoint loading and sampling, see [load_model_checkpoint.ipynb](load_model_checkpoint.ipynb).

## ImageNet setup and multi-GPU training

1. Download and unpack face-blurred ImageNet from the [official website](https://image-net.org/download.php):

```bash
export IMAGENET_DIR="$HOME/flow_matching/examples/image/data"
export IMAGENET_RES=64
mkdir -p "$IMAGENET_DIR"
tar -xf ~/Downloads/train_blurred.tar.gz -C "$IMAGENET_DIR"
```

2. Downsample ImageNet to the desired resolution (note: the upstream repository spells the script filename `image_resizer_imagent.py`):

```bash
git clone https://github.com/PatrykChrabaszcz/Imagenet32_Scripts.git ~/Imagenet32_Scripts
python ~/Imagenet32_Scripts/image_resizer_imagent.py -i "${IMAGENET_DIR}/train_blurred" -o "${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}" -s "$IMAGENET_RES" -a box -r -j 10
```

3. [Optional] Test-run ImageNet training locally from `examples/image` (one training update followed by one evaluation batch):

```bash
python train.py --data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/" --test_run
```

4. Launch multi-GPU training with `torchrun` (single or multi-node, no SLURM required):

```bash
torchrun --standalone --nproc_per_node=8 train.py --data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/"
```

   Or launch on a SLURM cluster with `submitit` (create `--shared_dir`, which defaults to `./checkpoints`, first; note that `submitit_train.py` defaults to `--nodes 8 --ngpus 8`):

```bash
mkdir -p ./checkpoints
python submitit_train.py --data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/"
```

5. Evaluate a SLURM checkpoint with `--eval_only` (pass the same model flags used during training; for `submitit_train.py`, checkpoints are stored under `<shared_dir>/<user>/experiments/<job_id>/`):

```bash
JOB_ID=12345  # replace with your SLURM job ID
python submitit_train.py \
  --nodes 1 \
  --data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/" \
  --resume="./checkpoints/$USER/experiments/$JOB_ID/checkpoint-899.pth" \
  --compute_fid \
  --eval_only
```

## Results

| Data | Model type | Reported epoch<sup>*</sup> | FID | Command |
| --- | --- | --- | --- | --- |
| CIFAR-10 | Unconditional UNet | 1800 | 2.07 | `python submitit_train.py \`<br>`--dataset=cifar10 \`<br>`--batch_size=64 \`<br>`--nodes=1 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--epochs=3000 \`<br>`--class_drop_prob=1.0 \`<br>`--cfg_scale=0.0 \`<br>`--compute_fid \`<br>`--ode_method heun2 \`<br>`--ode_options '{"nfe": 50}' \`<br>`--use_ema \`<br>`--edm_schedule \`<br>`--skewed_timesteps` |
| ImageNet-32 (Blurred) | Class-conditional UNet | 900 | 1.14 | `export IMAGENET_RES=32`<br>`python submitit_train.py \`<br>`--data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/" \`<br>`--batch_size=32 \`<br>`--nodes=8 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--decay_lr \`<br>`--compute_fid \`<br>`--ode_method dopri5 \`<br>`--ode_options '{"atol": 1e-5, "rtol": 1e-5}'` |
| ImageNet-64 (Blurred) | Class-conditional UNet | 900 | 1.64 | `export IMAGENET_RES=64`<br>`python submitit_train.py \`<br>`--data_path="${IMAGENET_DIR}/train_blurred_${IMAGENET_RES}/box/" \`<br>`--batch_size=32 \`<br>`--nodes=8 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--decay_lr \`<br>`--compute_fid \`<br>`--ode_method dopri5 \`<br>`--ode_options '{"atol": 1e-5, "rtol": 1e-5}'` |
| CIFAR-10 (Discrete Flow) | Unconditional UNet | 2500 | 3.58 | `python submitit_train.py \`<br>`--dataset=cifar10 \`<br>`--nodes=1 \`<br>`--discrete_flow_matching \`<br>`--batch_size=32 \`<br>`--accum_iter=1 \`<br>`--cfg_scale=0.0 \`<br>`--use_ema \`<br>`--epochs=3000 \`<br>`--class_drop_prob=1.0 \`<br>`--compute_fid \`<br>`--sym_func` |

<sub><sup>*</sup> Reported epoch is the checkpoint at which the listed FID was evaluated; `--epochs` sets the full training horizon (default `921` for ImageNet).</sub>

> Note: `--ode_method heun2` in the CIFAR-10 continuous recipe requires `torchdiffeq >= 0.2.5`. On `torchdiffeq == 0.2.4`, use `--ode_method midpoint` or `--ode_method heun3`.

## Acknowledgements

This example partially uses code from:
- [Guided diffusion](https://github.com/openai/guided-diffusion/)
- [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)

## License

The majority of the code in this example is licensed under CC-BY-NC, however portions of the project are available under separate license terms:
- The UNet model is under MIT license.
- The distributed computing and the grad scaler code is under MIT license.

## Citations

Deng, Jia, et al. "Imagenet: A large-scale hierarchical image database." 2009 IEEE conference on computer vision and pattern recognition. IEEE, 2009.

Karras, Tero, et al. "Elucidating the design space of diffusion-based generative models." Advances in neural information processing systems 35 (2022): 26565-26577.

Ronneberger, Olaf, Philipp Fischer, and Thomas Brox. "U-net: Convolutional networks for biomedical image segmentation." Medical image computing and computer-assisted intervention–MICCAI 2015: 18th international conference, Munich, Germany, October 5-9, 2015, proceedings, part III 18. Springer International Publishing, 2015.

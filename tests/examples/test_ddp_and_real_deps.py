# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_IMAGE_DIR = os.path.join(_REPO_ROOT, "examples", "image")
_TEXT_DIR = os.path.join(_REPO_ROOT, "examples", "text")

_HAS_TEXT_MODEL_DEPS = (
    importlib.util.find_spec("einops") is not None
    and importlib.util.find_spec("omegaconf") is not None
)


def _run_ddp_unet_worker(rank: int, world_size: int, store_path: str) -> None:
    """Two-rank CPU Gloo DDP smoke worker on real UNetModel."""
    sys.path.insert(0, _IMAGE_DIR)
    from models.unet import UNetModel  # type: ignore[import-not-found]

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        base = UNetModel(
            in_channels=3,
            model_channels=32,
            out_channels=3,
            num_res_blocks=1,
            attention_resolutions=(),
            channel_mult=(1,),
            use_scale_shift_norm=True,
        )
        # Populate non-zero output head so step-1 backward flows across all layers.
        with torch.no_grad():
            for param in base.parameters():
                if param.abs().max().item() == 0.0:
                    param.normal_(0.0, 0.1)

        ddp_model = DDP(base)
        opt = torch.optim.SGD(ddp_model.parameters(), lr=1e-2)

        torch.manual_seed(100 + rank)
        x = torch.randn(2, 3, 8, 8)
        t = torch.tensor([0.25, 0.75])
        target = torch.randn(2, 3, 8, 8)

        loss = (ddp_model(x, t) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Every rank must hold identical synchronized weights after DDP step.
        w_local = next(ddp_model.module.parameters()).detach().clone()
        gathered = [torch.zeros_like(w_local) for _ in range(world_size)]
        dist.all_gather(gathered, w_local)
        if not torch.allclose(gathered[0], gathered[1], rtol=0.0, atol=1e-6):
            raise AssertionError("DDP parameters diverged across ranks after step.")
    finally:
        dist.destroy_process_group()


@contextmanager
def _scoped_sys_path(directory: str, shadowed: tuple) -> Iterator[None]:
    prev_modules = dict(sys.modules)
    stashed = {}
    for name in list(sys.modules.keys()):
        if name in shadowed or any(name.startswith(f"{pkg}.") for pkg in shadowed):
            stashed[name] = sys.modules.pop(name)
    sys.path.insert(0, directory)
    try:
        yield
    finally:
        if directory in sys.path:
            sys.path.remove(directory)
        for name in list(sys.modules.keys()):
            if name not in prev_modules:
                mod = sys.modules.get(name)
                mod_file = getattr(mod, "__file__", None)
                if (
                    name in shadowed
                    or any(name.startswith(f"{pkg}.") for pkg in shadowed)
                    or (isinstance(mod_file, str) and mod_file.startswith(directory))
                ):
                    sys.modules.pop(name, None)
        sys.modules.update(stashed)


class TestDDPAndRealExampleDeps(unittest.TestCase):
    def test_two_rank_cpu_gloo_ddp_unet_synchronizes_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = os.path.join(tmpdir, "gloo_store")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        os.path.abspath(__file__),
                        "--ddp-worker",
                        str(rank),
                        "2",
                        store_path,
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for rank in range(2)
            ]
            try:
                outputs = [p.communicate(timeout=120) for p in procs]
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            for rank, (p, (out, err)) in enumerate(zip(procs, outputs)):
                self.assertEqual(
                    p.returncode,
                    0,
                    f"DDP rank {rank} failed (rc={p.returncode}):\n{out}\n{err}",
                )

    @unittest.skipUnless(_HAS_TEXT_MODEL_DEPS, "Requires optional einops and omegaconf")
    def test_text_transformer_real_deps_forward_backward_and_state_dict(self) -> None:
        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        cfg = OmegaConf.create(
            {
                "hidden_size": 32,
                "cond_dim": 16,
                "n_blocks": 1,
                "n_heads": 4,
                "dropout": 0.0,
            }
        )
        with _scoped_sys_path(_TEXT_DIR, ("model",)):
            transformer_mod = importlib.import_module("model.transformer")
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(512)
                model = transformer_mod.Transformer(
                    vocab_size=16, masked=True, config=cfg
                )
                x_t = torch.randint(0, 17, (2, 8))
                targets = torch.randint(0, 17, (2, 8))
                t = torch.tensor([0.2, 0.8])

                logits = model(x_t=x_t, time=t)
                self.assertEqual(logits.shape, (2, 8, 17))
                self.assertTrue(torch.isfinite(logits).all())

                # Real cross-entropy training loss drives non-zero gradients even with
                # DDitFinalLayer's zero-initialized output projection.
                loss = F.cross_entropy(logits.reshape(-1, 17), targets.reshape(-1))
                loss.backward()
                grad_norms = [
                    p.grad.abs().sum().item()
                    for p in model.parameters()
                    if p.grad is not None
                ]
                self.assertGreater(len(grad_norms), 0)
                self.assertGreater(sum(grad_norms), 0.0)

                # State dict round-trip reproduces identical outputs.
                reloaded = transformer_mod.Transformer(
                    vocab_size=16, masked=True, config=cfg
                )
                reloaded.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(
                        reloaded(x_t=x_t, time=t), logits.detach(), rtol=0.0, atol=1e-6
                    )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--ddp-worker":
        _run_ddp_unet_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        unittest.main()

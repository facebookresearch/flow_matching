# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import os
import socket

import torch.multiprocessing as mp


def find_free_port() -> int:
    """Return validated MASTER_PORT from env or bind an ephemeral loopback port."""
    env_port = os.environ.get("MASTER_PORT", "").strip()
    if env_port:
        if not (env_port.isascii() and env_port.isdigit()):
            raise ValueError(f"Invalid MASTER_PORT environment variable: {env_port!r}.")
        port = int(env_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"MASTER_PORT must be in [1, 65535], got {port}.")
        return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def ensure_forkserver_start_method() -> None:
    """Set torch.multiprocessing start method to forkserver safely across repeated calls."""
    if mp.get_start_method(allow_none=True) != "forkserver":
        mp.set_start_method("forkserver", force=True)

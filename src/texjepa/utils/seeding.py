"""Random seed control for reproducible CPU/GPU runs."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy and PyTorch RNGs.

    Parameters
    ----------
    seed:
        Non-negative integer seed.
    deterministic:
        If True, request deterministic cuDNN/algorithm settings. Note that some
        CUDA operations are inherently non-deterministic and may raise or be
        slower when this is enabled.

    Returns
    -------
    int
        The seed that was set.
    """
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:  # pragma: no cover - older torch
                pass
        else:
            torch.backends.cudnn.benchmark = False
    except ImportError:  # numpy-only environments (demo data generation)
        pass
    return seed

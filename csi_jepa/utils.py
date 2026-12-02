"""Small shared helpers: seeding and device selection."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# Repo root = parent of the csi_jepa package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python / numpy / torch. Call once at the top of every entry point."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # cuDNN autotuning picks different algorithms per run, which perturbs
        # results in the last digits. Off by default so runs are comparable.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def pick_device(prefer: str = "auto") -> torch.device:
    """'auto' -> cuda when available, else cpu. 'cpu'/'cuda' force the choice."""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(prefer)

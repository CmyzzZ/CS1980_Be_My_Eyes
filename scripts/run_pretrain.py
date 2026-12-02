"""JEPA pretraining entry point.

    python scripts/run_pretrain.py --config configs/uthar_base.yaml
    python scripts/run_pretrain.py --config configs/smoke_cpu.yaml
    python scripts/run_pretrain.py --config configs/uthar_base.yaml --set train.lr=5e-4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.config import load_config
from csi_jepa.engine import pretrain


def main() -> int:
    p = argparse.ArgumentParser(description="JEPA pretraining on WiFi CSI")
    p.add_argument("--config", type=Path, default=None, help="path to a YAML config")
    p.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config overrides, e.g. train.lr=5e-4 mask.n_target_blocks=2; "
             "repeatable",
    )
    args = p.parse_args()

    # Echo what was applied. Plain nargs="*" without action="extend" makes a
    # second --set *overwrite* the first, silently dropping an override -- a
    # run then looks fine and answers a different question than intended.
    for item in args.overrides:
        print(f"override       : {item}")

    cfg = load_config(args.config, args.overrides)
    pretrain(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

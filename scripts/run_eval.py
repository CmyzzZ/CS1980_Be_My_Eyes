"""Downstream evaluation entry point.

    python scripts/run_eval.py --config configs/eval_uthar.yaml \
        --set eval.checkpoint=runs/uthar_jepa_base/ckpt_last.pt

    # label-efficiency sweep
    for f in 0.01 0.05 0.1 0.25 1.0; do
        python scripts/run_eval.py --config configs/eval_uthar.yaml \
            --set eval.label_fraction=$f run.name=lf_$f
    done
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.config import load_config
from csi_jepa.engine import evaluate


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate a CSI-JEPA encoder")
    p.add_argument("--config", type=Path, default=None)
    # action="extend" is required: with plain nargs="*" a second --set
    # overwrites the first and the dropped override fails silently.
    p.add_argument("--set", dest="overrides", nargs="*", action="extend",
                   default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    for item in args.overrides:
        print(f"override       : {item}")

    cfg = load_config(args.config, args.overrides)
    rows = evaluate(cfg)

    print()
    print(f"{'protocol':<14}{'test_acc':>10}{'macro_f1':>10}{'balanced':>10}")
    print("-" * 44)
    for r in rows:
        print(f"{r['protocol']:<14}{r['test_acc']:>10.2f}{r['test_macro_f1']:>10.2f}"
              f"{r['test_balanced_acc']:>10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

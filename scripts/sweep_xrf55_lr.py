"""Per-protocol learning-rate sweep on XRF55, at 100% labels, one seed.

    python scripts/sweep_xrf55_lr.py --checkpoint runs/xrf55_jepa_base/ckpt_last.pt

This runs before any pretrained-vs-random comparison is reported, because on
UT-HAR skipping it produced the wrong sign. There, ``lr_finetune`` was left at
its default 1e-4 -- a tenth of what ``scratch`` used -- and finetuning from
pretrained weights came out 11.95 macro-F1 *behind* random initialisation. With
both protocols at their own optimum the gap reversed to +1.96. The measured
pretraining gain at 10% labels was +0.31 at lr 1e-4 against +3.15 at lr 1e-3:
an order of magnitude, from the learning rate alone.

So each protocol gets its own optimum here, chosen on **validation** macro-F1,
and only then does the label-efficiency study run. Linear probe needs a much
wider grid than the end-to-end protocols: it trains one linear layer on frozen
features, where the usable rates sit orders of magnitude higher.

Writes every run to results/xrf55_lr_sweep.csv and prints the winners as the
`--set` flags to paste into the study.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
CSV = "results/xrf55_lr_sweep.csv"

# Frozen features tolerate -- and need -- far larger steps than a full network.
LINEAR_PROBE_LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
# 1e-2 was added after 3e-3 won on validation (91.40 against 90.50 at 1e-3),
# which left the optimum sitting on the grid's upper boundary rather than
# bracketed by it. That matters asymmetrically: pretrained weights usually
# prefer a smaller rate than random initialisation, so a truncated upper edge
# penalises `scratch` more than `finetune` -- it biases *towards* the
# conclusion that pretraining helps, which is the direction this sweep exists
# to guard against.
END_TO_END_LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def done_runs(epochs: int) -> set[tuple[str, float]]:
    """(protocol, lr) pairs already measured at this epoch budget.

    Without this, extending the grid means repeating every run already on
    disk. ``epochs`` is part of the key because a rate ranked at one budget
    says nothing about another, so rows from a different budget must not count
    as done.
    """
    path = ROOT / CSV
    if not path.is_file():
        return set()
    import csv
    out = set()
    for r in csv.DictReader(path.open(encoding="utf-8")):
        try:
            if int(r["epochs"]) == epochs:
                out.add((r["protocol"], float(r["lr"])))
        except (KeyError, ValueError):
            continue
    return out


def run(protocol: str, lr: float, checkpoint: str, epochs: int) -> bool:
    key = {"linear_probe": "lr_linear_probe",
           "finetune": "lr_finetune",
           "scratch": "lr_scratch"}[protocol]
    cmd = [
        sys.executable, "-u", "scripts/run_eval.py",
        "--config", "configs/eval_xrf55.yaml",
        "--set",
        f"eval.protocols=['{protocol}']",
        f"eval.{key}={lr}",
        f"eval.checkpoint={checkpoint}",
        f"eval.epochs={epochs}",
        f"eval.results_csv={CSV}",
        f"run.name=lrsweep_{protocol}_{lr:g}",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    ok = proc.returncode == 0
    print(f"  {protocol:<13} lr {lr:<8g} {'ok' if ok else 'FAILED'}  "
          f"{time.time() - t0:5.1f}s", flush=True)
    if not ok:
        print("    " + (proc.stderr or proc.stdout or "").strip()[-600:])
    return ok


def summarize() -> None:
    import csv
    import statistics as st
    path = ROOT / CSV
    if not path.is_file():
        print("no results yet")
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by: dict[str, list[tuple[float, float, float]]] = {}
    for r in rows:
        by.setdefault(r["protocol"], []).append(
            (float(r["lr"]), float(r["val_acc"]), float(r["test_macro_f1"]))
        )
    print()
    print(f"{'protocol':<14}{'lr':>10}{'val_acc':>10}{'test_macroF1':>14}")
    print("-" * 48)
    best: dict[str, float] = {}
    for proto, items in by.items():
        items.sort()
        # Selection on validation accuracy, never on test.
        top = max(items, key=lambda t: t[1])
        best[proto] = top[0]
        for lr, va, tf in items:
            mark = "  <-- picked" if lr == top[0] else ""
            print(f"{proto:<14}{lr:>10g}{va:>10.2f}{tf:>14.2f}{mark}")
        print()
    if best:
        key = {"linear_probe": "lr_linear_probe",
               "finetune": "lr_finetune",
               "scratch": "lr_scratch"}
        flags = " ".join(f"eval.{key[p]}={lr:g}" for p, lr in sorted(best.items()))
        print("paste into the study:")
        print(f"  --set {flags}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default="runs/xrf55_jepa_base/ckpt_last.pt")
    p.add_argument("--epochs", type=int, default=40,
                   help="shorter than the study; this ranks rates, it does not "
                        "produce the headline numbers (default 40)")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()

    if args.summary_only:
        summarize()
        return 0

    if not (ROOT / args.checkpoint).is_file():
        print(f"checkpoint not found: {args.checkpoint}")
        return 1

    plan = ([("linear_probe", lr) for lr in LINEAR_PROBE_LRS]
            + [("finetune", lr) for lr in END_TO_END_LRS]
            + [("scratch", lr) for lr in END_TO_END_LRS])
    have = done_runs(args.epochs)
    todo = [t for t in plan if (t[0], t[1]) not in have]
    print(f"{len(plan)} runs at {args.epochs} epochs, 100% labels, seed 0")
    print(f"{len(have)} already in {CSV}, {len(todo)} to go")
    print()
    t0 = time.time()
    failed = 0
    for protocol, lr in todo:
        if not run(protocol, lr, args.checkpoint, args.epochs):
            failed += 1
    print(f"\n{len(todo) - failed}/{len(todo)} ok in {(time.time() - t0) / 60:.1f} min")
    summarize()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

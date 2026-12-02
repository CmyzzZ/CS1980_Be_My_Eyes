"""Learning-rate sweep on XRF55 at 1% labels, one seed per rate.

    python scripts/sweep_xrf55_lr_lowlabel.py --checkpoint runs/xrf55_jepa_base/ckpt_last.pt

Why this exists. The label-efficiency study ran every fraction at the rates
picked by `sweep_xrf55_lr.py`, which swept at **100% labels** (finetune 3e-3,
scratch 3e-3). At 1% labels that is 55 training samples -- one per class -- and
the study reported finetune - scratch = -0.05 +- 0.60, a null result.

A fixed rate chosen on the easiest cell is a candidate explanation for that
null. Pretrained weights have something to destroy and random initialisation
does not, so a rate that is too large does not cost the two protocols equally.
The study's own logs are consistent with that: at 1% labels, finetune peaked at
epoch 120/135/105 out of 1500 and then declined for the remaining 1300+, while
scratch peaked at 210/720/195. Early peak then decay is what an over-large rate
looks like on pretrained features.

That is a hypothesis, not a finding, and it is cheap to falsify -- which is the
point. The project has already been burned once by an untuned rate: on UT-HAR
`lr_finetune` left at its 1e-4 default put finetuning 11.95 macro-F1 *behind*
random init, and the gap reversed to +1.96 once both protocols were at their
own optimum. Until this sweep comes back, "pretraining does not help XRF55 at
1% labels" is not a reportable conclusion.

Two deliberate choices:

* **A separate CSV.** `summarize()` in `sweep_xrf55_lr.py` groups rows by
  protocol alone and ignores `label_fraction`, so 1%-label rows written into
  `results/xrf55_lr_sweep.csv` would be pooled with the 100% rows when
  `run_night.py --lrs-from-sweep` picks the study's rates. That would silently
  change the main study's recipe. Nothing here touches that file.

* **The grid extends downward, not sideways.** `END_TO_END_LRS` in the 100%
  sweep is [1e-4 .. 1e-2] and the hypothesis is that the 1% optimum sits below
  3e-3, so 3e-5 is added at the bottom. The top stays at 1e-2: truncating the
  upper edge would penalise `scratch` more than `finetune`, because pretrained
  weights prefer smaller rates, and that biases *towards* "pretraining helps"
  -- the direction this sweep is here to guard against.

`eval.epochs` is deliberately not set, so the run inherits the study's own
schedule: 100 config epochs, which `min_steps=1500` expands to 1500 epochs of
one step. A rate ranked under a different budget would not transfer.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = "results/xrf55_lr_sweep_f001.csv"
FRACTION = 0.01
SEED = 0

# Same grid as the 100% sweep, extended one step down. See the module docstring
# for why the top is left where it is.
END_TO_END_LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
# Unchanged from the 100% sweep: a linear layer on frozen features needs rates
# orders of magnitude higher. Included because it costs ~0.4 min per run and
# answers the same question for the frozen-representation protocol.
LINEAR_PROBE_LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

KEY = {"linear_probe": "lr_linear_probe",
       "finetune": "lr_finetune",
       "scratch": "lr_scratch"}


def done_runs() -> set[tuple[str, float]]:
    """(protocol, lr) pairs already in this sweep's CSV.

    Every row in this file is the same fraction, seed and budget, so the pair
    is a complete key. The 100% sweep keys on ``epochs`` as well, which would
    not work here: ``min_steps`` rewrites the epoch count to 1500 before it is
    recorded, so it never matches the value passed in.
    """
    path = ROOT / CSV
    if not path.is_file():
        return set()
    out: set[tuple[str, float]] = set()
    for r in csv.DictReader(path.open(encoding="utf-8")):
        try:
            out.add((r["protocol"], float(r["lr"])))
        except (KeyError, ValueError):
            continue
    return out


def run(protocol: str, lr: float, checkpoint: str) -> bool:
    cmd = [
        sys.executable, "-u", "scripts/run_eval.py",
        "--config", "configs/eval_xrf55.yaml",
        "--set",
        f"eval.protocols=['{protocol}']",
        f"eval.label_fraction={FRACTION}",
        f"run.seed={SEED}",
        f"eval.checkpoint={checkpoint}",
        f"eval.{KEY[protocol]}={lr}",
        f"eval.results_csv={CSV}",
        f"run.name=lrsweep_f{FRACTION:g}_{protocol}_{lr:g}",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    ok = proc.returncode == 0
    print(f"  {protocol:<13} lr {lr:<8g} {'ok' if ok else 'FAILED'}  "
          f"{(time.time() - t0) / 60:5.1f} min", flush=True)
    if not ok:
        print("    " + (proc.stderr or proc.stdout or "").strip()[-700:])
    return ok


def summarize() -> None:
    path = ROOT / CSV
    if not path.is_file():
        print("no results yet")
        return
    by: dict[str, list[tuple[float, float, float, float, int]]] = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        by.setdefault(r["protocol"], []).append((
            float(r["lr"]), float(r["val_acc"]), float(r["test_acc"]),
            float(r["test_macro_f1"]), int(r["best_epoch"]),
        ))
    print()
    print(f"{'protocol':<14}{'lr':>10}{'val_acc':>10}{'test_acc':>10}"
          f"{'test_F1':>10}{'best_ep/1500':>14}")
    print("-" * 68)
    best: dict[str, float] = {}
    for proto in ("linear_probe", "finetune", "scratch"):
        items = by.get(proto)
        if not items:
            continue
        items.sort()
        # Selection on validation accuracy, never on test. `max` returns the
        # first maximal element of an lr-ascending list, so ties break towards
        # the smaller rate -- the same rule the 100% sweep ends up applying.
        top = max(items, key=lambda t: t[1])
        best[proto] = top[0]
        for lr, va, ta, tf, be in items:
            mark = "  <-- picked" if lr == top[0] else ""
            print(f"{proto:<14}{lr:>10g}{va:>10.2f}{ta:>10.2f}{tf:>10.2f}"
                  f"{be:>14d}{mark}")
        print()

    # The question this sweep was built to answer.
    if {"finetune", "scratch"} <= best.keys():
        print(f"1%-label optimum: finetune {best['finetune']:g}, "
              f"scratch {best['scratch']:g}   (the study used 0.003 for both)")
        tops = {p: max(v, key=lambda t: t[1]) for p, v in by.items()}
        if {"finetune", "scratch"} <= tops.keys():
            d_acc = tops["finetune"][2] - tops["scratch"][2]
            d_f1 = tops["finetune"][3] - tops["scratch"][3]
            print(f"each at its own optimum, one seed: "
                  f"finetune - scratch = {d_acc:+.2f} acc, {d_f1:+.2f} macro-F1")
            print("  (the study's 3-seed figure at a shared 0.003 was "
                  "-0.05 +- 0.60 acc, -0.03 +- 0.43 macro-F1)")
            print("  One seed per rate locates the optimum; it does not settle "
                  "the comparison.\n  If these optima differ from 0.003, rerun "
                  "those two cells with 3 seeds before concluding.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default="runs/xrf55_jepa_base/ckpt_last.pt")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and exit without training")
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
    have = done_runs()
    todo = [t for t in plan if t not in have]
    print(f"{len(plan)} runs at {FRACTION:g} labels (55 samples, 1 per class), "
          f"seed {SEED}, study schedule")
    print(f"{len(have)} already in {CSV}, {len(todo)} to go")
    # Measured on this machine: 4.4 min per end-to-end run at 1% labels,
    # 0.4 min per probe run. Not a model -- these are times from the study.
    est = sum(0.4 if p_ == "linear_probe" else 4.4 for p_, _ in todo)
    print(f"predicted {est:.0f} min from measured 1%-label run times")
    print()
    if args.dry_run:
        for p_, lr in todo:
            print(f"  would run {p_:<13} lr {lr:g}")
        return 0

    t0 = time.time()
    failed = 0
    for protocol, lr in todo:
        if not run(protocol, lr, args.checkpoint):
            failed += 1
    print(f"\n{len(todo) - failed}/{len(todo)} ok in "
          f"{(time.time() - t0) / 60:.1f} min")
    summarize()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

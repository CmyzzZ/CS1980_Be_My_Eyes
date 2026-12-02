"""Label-efficiency study on XRF55: 3 protocols x 5 label fractions x 3 seeds.

    python scripts/study_xrf55_labels.py --checkpoint runs/xrf55_jepa_base/ckpt_last.pt \
        --lr-linear-probe 0.1 --lr-finetune 1e-3 --lr-scratch 1e-3

Mirrors the UT-HAR study so the two tables can be read side by side. Three
things it keeps from that experience:

* **Each protocol uses its own tuned rate.** Run ``sweep_xrf55_lr.py`` first.
  An untuned finetune rate is what made pretraining look harmful on UT-HAR.
* **``finetune`` and ``scratch`` share every setting but the weights.** Within
  a label fraction they get identical epochs, steps and learning rate, so the
  per-seed difference is attributable to initialisation alone.
* **It is resumable.** Each (protocol, fraction, seed) already present in the
  results CSV is skipped, so an interrupted overnight run continues.

Note on 55 classes: ``stratified_subset`` rounds *per class*, not globally --
``max(1, round(132 * fraction))`` of each class's 132 training samples. So the
1% point is 1 sample per class, 55 in total, and not the 73 a global 1% would
give. That makes it strictly one-shot; it is reported as the extreme rather
than as a solid measurement, and the per-class count is printed with every row.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = "results/xrf55_label_efficiency.csv"

PROTOCOLS = ("linear_probe", "finetune", "scratch")
FRACTIONS = (0.01, 0.05, 0.10, 0.25, 1.0)
SEEDS = (0, 1, 2)
N_TRAIN = 7260
N_CLASSES = 55
PER_CLASS = N_TRAIN // N_CLASSES        # 132 training samples per class


def subset_size(frac: float) -> int:
    """Samples ``stratified_subset`` will actually keep at this fraction.

    It rounds per class and floors at one, so the total is a multiple of 55 and
    is not ``round(N_TRAIN * frac)``: at 1% that is 55 rather than 73.
    """
    if frac >= 1.0:
        return N_TRAIN
    return N_CLASSES * max(1, round(PER_CLASS * frac))


SWEEP_CSV = "results/xrf55_lr_sweep.csv"
DEADLINE_FILE = ROOT / "runs/study_deadline.txt"

# Mirrors configs/eval_xrf55.yaml; used only to predict a run's cost so the
# deadline can refuse a run it cannot finish. If the config changes the
# prediction drifts -- it never changes what is actually trained.
BATCH = 128
CONFIG_EPOCHS = 100
MIN_STEPS = 1500
SETUP_SECONDS = 70.0            # interpreter start, data open, checkpoint load

# Cost scales with samples processed, not with optimizer steps: at 1% labels a
# "step" is a batch of 55, at 100% it is 128. Fitted on this machine from the
# two measured points above (0.00283 s/sample, i.e. 0.362 s per full batch,
# which matches the sweep's measured 0.363). Forward-only validation is folded
# in, which is why it reproduces the 1% run -- dominated by 100 validation
# passes -- as well as the 100% one.
SEC_PER_SAMPLE = 0.00283
# Applied only to cells never measured on this machine. A prediction that is
# too low lets a run overshoot the deadline; too high only defers it to the
# next session, so the asymmetry is deliberate.
SAFETY = 1.3
PROBE_SECONDS = 180.0           # feature extraction dominates; 1.3 s of training


def planned_epochs(frac: float) -> int:
    """Epoch count ``_schedule`` will resolve for this fraction."""
    spe = math.ceil(subset_size(frac) / BATCH)
    epochs = CONFIG_EPOCHS
    planned = spe * epochs
    if planned < MIN_STEPS:
        epochs *= math.ceil(MIN_STEPS / max(planned, 1))
    return epochs


def planned_samples(frac: float) -> int:
    """Training samples the run will push through, counting repeats."""
    return planned_epochs(frac) * subset_size(frac)


def measured_cost(path: Path) -> dict[tuple[str, float], float]:
    """Real ``train_time_s`` per (protocol, fraction) from previous runs.

    Rows written before the persistent-workers fix are discarded: one of them
    recorded 15,982 s for a run that now takes 254, and seeding the model with
    it would make the guard refuse everything. The threshold is deliberately
    crude -- anything above 3x the per-sample model is not a cost, it is a bug.
    """
    out: dict[tuple[str, float], float] = {}
    if not path.is_file():
        return out
    for r in csv.DictReader(path.open(encoding="utf-8")):
        try:
            proto = r["protocol"]
            frac = round(float(r["label_fraction"]), 4)
            t = float(r["train_time_s"])
        except (KeyError, ValueError):
            continue
        if proto == "linear_probe":
            continue
        if t > 3.0 * planned_samples(frac) * SEC_PER_SAMPLE:
            continue
        out[(proto, frac)] = max(out.get((proto, frac), 0.0), t)
    return out


def predict_seconds(protocol: str, frac: float,
                    measured: dict[tuple[str, float], float]) -> float:
    """How long this run will take, measured where possible."""
    if protocol == "linear_probe":
        return PROBE_SECONDS
    seen = measured.get((protocol, frac))
    if seen is None:
        # The other end-to-end protocol is the same architecture on the same
        # data, so its time transfers; only the initial weights differ.
        other = "scratch" if protocol == "finetune" else "finetune"
        seen = measured.get((other, frac))
    if seen is not None:
        return seen + SETUP_SECONDS
    return planned_samples(frac) * SEC_PER_SAMPLE * SAFETY + SETUP_SECONDS


def planned_steps(frac: float) -> int:
    """Total optimizer steps ``evaluate.py`` will take at this fraction.

    Reproduces ``_schedule``: ``min_steps`` raises the epoch count by an
    integer factor, so the step count lands at or just above 1500 for every
    fraction except 100%, where 100 epochs already exceed it.
    """
    return math.ceil(subset_size(frac) / BATCH) * planned_epochs(frac)


def resolve_deadline(spec: str | None) -> float | None:
    """Wall clock after which no *new* run is launched, as local ``HH:MM``.

    Taken from ``--deadline``, else from ``runs/study_deadline.txt``. The file
    exists because the supervisor process that calls this script may already be
    running with its argument list fixed, so a flag added later cannot reach
    it; dropping a time into the file does.

    A run already in flight is never killed -- it would write nothing and the
    whole run would be wasted. The deadline only refuses to *start* one that is
    predicted not to finish in time.
    """
    if spec is None and DEADLINE_FILE.is_file():
        # utf-8-sig, not utf-8: PowerShell 5.1's `Out-File -Encoding utf8`
        # prepends a BOM, which the plain utf-8 codec keeps, and int() then
        # chokes on '\ufeff08'. That crashed this script on startup and left
        # the GPU idle for 51 minutes.
        spec = DEADLINE_FILE.read_text(encoding="utf-8-sig").strip()
    if not spec:
        return None
    try:
        hh, mm = (int(x) for x in spec.split(":"))
        if not (0 <= hh < 24 and 0 <= mm < 60):
            raise ValueError(f"out of range: {hh}:{mm}")
    except ValueError as exc:
        # Loud, and before anything is trained -- running unguarded is what
        # let one bad prediction consume a whole night.
        raise SystemExit(
            f"cannot read a deadline from {spec!r}: {exc}\n"
            f"expected HH:MM in {DEADLINE_FILE} or --deadline") from exc
    now = time.localtime()
    ts = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hh, mm, 0, 0, 0, -1))
    if ts <= time.time():
        ts += 86400.0
    return ts


def lrs_from_sweep(path: Path) -> dict[str, str]:
    """Best rate per protocol from the sweep, chosen on validation accuracy.

    Selection never looks at test. Lets the whole night chain together:
    pretrain -> sweep -> study, with the study reading the sweep's answer
    instead of a human pasting it.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found -- run sweep_xrf55_lr.py first")
    best: dict[str, tuple[float, float]] = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        proto, lr, va = r["protocol"], float(r["lr"]), float(r["val_acc"])
        if proto not in best or va > best[proto][1]:
            best[proto] = (lr, va)
    missing = [p for p in PROTOCOLS if p not in best]
    if missing:
        raise ValueError(f"sweep has no rows for {missing}")
    return {p: f"{lr:g}" for p, (lr, _) in best.items()}


def done_runs(path: Path) -> set[tuple[str, float, int]]:
    if not path.is_file():
        return set()
    out = set()
    for r in csv.DictReader(path.open(encoding="utf-8")):
        try:
            out.add((r["protocol"], round(float(r["label_fraction"]), 4),
                     int(r["seed"])))
        except (KeyError, ValueError):
            continue
    return out


def run(protocol: str, frac: float, seed: int, args,
        measured: dict[tuple[str, float], float] | None = None) -> bool:
    cmd = [
        sys.executable, "-u", "scripts/run_eval.py",
        "--config", "configs/eval_xrf55.yaml",
        "--set",
        f"eval.protocols=['{protocol}']",
        f"eval.label_fraction={frac}",
        f"run.seed={seed}",
        f"eval.checkpoint={args.checkpoint}",
        f"eval.lr_linear_probe={args.lr_linear_probe}",
        f"eval.lr_finetune={args.lr_finetune}",
        f"eval.lr_scratch={args.lr_scratch}",
        f"eval.results_csv={CSV_PATH}",
        f"run.name=study_{protocol}_f{frac:g}_s{seed}",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.time() - t0
    ok = proc.returncode == 0
    print(f"  {protocol:<13} frac {frac:<6g} seed {seed}  "
          f"{'ok' if ok else 'FAILED'}  {elapsed / 60:5.1f} min", flush=True)
    if not ok:
        print("    " + (proc.stderr or proc.stdout or "").strip()[-700:])
    elif measured is not None and protocol != "linear_probe":
        # Keyed by (protocol, fraction). The old code kept a single rate per
        # protocol, so a cheap fraction's measurement silently became the
        # prediction for an expensive one.
        key = (protocol, round(frac, 4))
        measured[key] = max(measured.get(key, 0.0), elapsed - SETUP_SECONDS)
    return ok


def summarize(path: Path) -> None:
    if not path.is_file():
        print("no results yet")
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    cell: dict[tuple[str, float], list[tuple[int, float, float]]] = {}
    for r in rows:
        key = (r["protocol"], round(float(r["label_fraction"]), 4))
        cell.setdefault(key, []).append(
            (int(r["seed"]), float(r["test_acc"]), float(r["test_macro_f1"])))

    print()
    print("macro-F1 (%), mean of available seeds")
    head = (f"{'fraction':>9}{'n_train':>9}{'per class':>10}"
            f"{'linear':>9}{'finetune':>10}{'random':>9}{'ft - rand':>11}")
    print(head)
    print("-" * len(head))
    for f in FRACTIONS:
        n = subset_size(f)
        line = f"{f:>9g}{n:>9}{n / N_CLASSES:>10.1f}"
        got = {}
        for p in PROTOCOLS:
            v = cell.get((p, round(f, 4)))
            got[p] = st.mean(x[2] for x in v) if v else None
            line += f"{got[p]:>9.2f}" if got[p] is not None else f"{'-':>9}"
        if got["finetune"] is not None and got["scratch"] is not None:
            line += f"{got['finetune'] - got['scratch']:>+11.2f}"
        else:
            line += f"{'-':>11}"
        print(line)

    # Paired per-seed differences: the claim rests on these, not on the means.
    print()
    print("paired finetune - random init, per seed (macro-F1)")
    pos = tot = 0
    for f in FRACTIONS:
        ft = {s: m for s, _, m in cell.get(("finetune", round(f, 4)), [])}
        sc = {s: m for s, _, m in cell.get(("scratch", round(f, 4)), [])}
        shared = sorted(set(ft) & set(sc))
        if not shared:
            continue
        diffs = [ft[s] - sc[s] for s in shared]
        pos += sum(d > 0 for d in diffs)
        tot += len(diffs)
        detail = "  ".join(f"s{s}: {ft[s] - sc[s]:+.2f}" for s in shared)
        print(f"  frac {f:<6g} mean {st.mean(diffs):+6.2f}   {detail}")
    if tot:
        print(f"\n  positive in {pos}/{tot} paired comparisons")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default="runs/xrf55_jepa_base/ckpt_last.pt")
    p.add_argument("--lr-linear-probe", default="1e-1")
    p.add_argument("--lr-finetune", default="1e-3")
    p.add_argument("--lr-scratch", default="1e-3")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--deadline", default=None,
                   help="local HH:MM after which no new run starts; "
                        "defaults to runs/study_deadline.txt if present")
    p.add_argument("--lrs-from-sweep", action="store_true",
                   help="take each protocol's rate from results/xrf55_lr_sweep.csv")
    args = p.parse_args()

    path = ROOT / CSV_PATH
    if args.summary_only:
        summarize(path)
        return 0

    if not (ROOT / args.checkpoint).is_file():
        print(f"checkpoint not found: {args.checkpoint}")
        return 1

    if args.lrs_from_sweep:
        try:
            picked = lrs_from_sweep(ROOT / SWEEP_CSV)
        except (FileNotFoundError, ValueError) as exc:
            print(f"cannot read sweep: {exc}")
            return 1
        args.lr_linear_probe = picked["linear_probe"]
        args.lr_finetune = picked["finetune"]
        args.lr_scratch = picked["scratch"]
        print(f"rates taken from {SWEEP_CSV} (selected on val_acc)")

    have = done_runs(path)
    # Fractions ascending, and within a fraction all three protocols of one
    # seed before moving to the next seed. Both reasons are about what
    # survives an early stop: the low-label cells -- the point of the study --
    # finish first, and ``finetune`` and ``scratch`` of the same seed sit next
    # to each other, so a stop costs a whole pair instead of leaving an
    # unpairable run behind. The headline claim is the paired per-seed
    # difference, to which an unpaired run contributes nothing.
    plan = [(p_, f, s) for f in FRACTIONS for s in SEEDS for p_ in PROTOCOLS]
    todo = [t for t in plan if (t[0], round(t[1], 4), t[2]) not in have]
    print(f"{len(plan)} runs planned, {len(have)} already in {CSV_PATH}, "
          f"{len(todo)} to go")
    print(f"rates: probe {args.lr_linear_probe}  finetune {args.lr_finetune}  "
          f"scratch {args.lr_scratch}")
    measured = measured_cost(path)
    if measured:
        shown = "  ".join(f"{p[:2]}/{f:g}:{t / 60:.0f}m"
                          for (p, f), t in sorted(measured.items()))
        print(f"measured costs on disk: {shown}")
    deadline = resolve_deadline(args.deadline)
    if deadline is not None:
        print(f"deadline {time.strftime('%H:%M', time.localtime(deadline))} "
              f"({(deadline - time.time()) / 3600:.2f} h from now); a run "
              f"starts only if it is predicted to finish by then")
    print()

    t0 = time.time()
    failed = 0
    skipped: list[tuple[str, float, int]] = []
    for protocol, frac, seed in todo:
        if deadline is not None:
            est = predict_seconds(protocol, frac, measured)
            left = deadline - time.time()
            if est > left:
                print(f"  {protocol:<13} frac {frac:<6g} seed {seed}  "
                      f"SKIPPED  needs {est / 60:.0f} min, "
                      f"{left / 60:.0f} min left", flush=True)
                skipped.append((protocol, frac, seed))
                continue
        if not run(protocol, frac, seed, args, measured):
            failed += 1
    done = len(todo) - failed - len(skipped)
    print(f"\n{done}/{len(todo)} ok, {failed} failed, {len(skipped)} skipped "
          f"on the deadline, in {(time.time() - t0) / 60:.1f} min")
    if skipped:
        print("not run:")
        for protocol, frac, seed in skipped:
            print(f"  {protocol} frac {frac:g} seed {seed}")
    summarize(path)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the whole XRF55 chain unattended: pretrain, sweep, study.

    python scripts/run_night.py                 # run it here
    python scripts/run_night.py --status         # read the log's stage markers

Launch it **detached** so it outlives the shell that started it:

    Start-Process -WindowStyle Hidden -FilePath "<python>" `
      -ArgumentList "-u","scripts/run_night.py" `
      -WorkingDirectory "<repo>" `
      -RedirectStandardOutput "<log>" -RedirectStandardError "<log>.err"

Why. The first attempt chained these as a background shell job, which is tied
to the parent process: the session ended at epoch 123 of 150, the job died
with it, and the evaluation chain -- which was waiting for epoch 150 -- never
started. Nothing was stuck; the supervisor just went away. A detached process
has no such parent.

Each stage is skipped when its output already exists, so rerunning after an
interruption continues rather than restarting. The study stage is itself
resumable per run.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_METRICS = ROOT / "runs/xrf55_jepa_base/metrics.csv"
CKPT = ROOT / "runs/xrf55_jepa_base/ckpt_last.pt"
SWEEP_CSV = ROOT / "results/xrf55_lr_sweep.csv"
STUDY_CSV = ROOT / "results/xrf55_label_efficiency.csv"

PRETRAIN_EPOCHS = 150
SWEEP_RUNS = 17                      # 7 probe rates + 5 finetune + 5 scratch
STUDY_RUNS = 45                      # 3 protocols x 5 fractions x 3 seeds


def stage(name: str) -> None:
    print(f"\n########## {name}  {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


def rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def call(args: list[str]) -> int:
    print("  $ " + " ".join(args), flush=True)
    proc = subprocess.run([sys.executable, "-u", *args], cwd=ROOT)
    print(f"  exit {proc.returncode}", flush=True)
    return proc.returncode


def cmd_status() -> int:
    print(f"pretrain : {rows(PRETRAIN_METRICS)}/{PRETRAIN_EPOCHS} epochs"
          f"   checkpoint: {CKPT.is_file()}")
    print(f"sweep    : {rows(SWEEP_CSV)}/{SWEEP_RUNS} runs")
    print(f"study    : {rows(STUDY_CSV)}/{STUDY_RUNS} runs")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--status", action="store_true")
    p.add_argument("--skip-pretrain", action="store_true",
                   help="use the checkpoint already on disk")
    args = p.parse_args()
    if args.status:
        return cmd_status()

    t_start = time.time()
    print(f"repo   : {ROOT}")
    print(f"python : {sys.executable}")
    cmd_status()

    # --- 1. pretrain ---------------------------------------------------
    have = rows(PRETRAIN_METRICS)
    if args.skip_pretrain or have >= PRETRAIN_EPOCHS:
        stage(f"PRETRAIN skipped ({have} epochs on disk)")
    else:
        stage(f"PRETRAIN {PRETRAIN_EPOCHS} epochs (had {have})")
        # Restarts from scratch rather than resuming: pretrain.py has no
        # resume path, and 150 epochs is 24 minutes, which is not worth the
        # risk of getting the LR and EMA schedules wrong by hand.
        if call(["scripts/run_pretrain.py", "--config", "configs/xrf55_base.yaml"]):
            print("pretrain failed; stopping")
            return 1

    if not CKPT.is_file():
        print(f"no checkpoint at {CKPT}; stopping")
        return 1

    # --- 2. learning-rate sweep ----------------------------------------
    if rows(SWEEP_CSV) >= SWEEP_RUNS:
        stage(f"SWEEP skipped ({rows(SWEEP_CSV)} runs on disk)")
    else:
        stage("LR SWEEP")
        call(["scripts/sweep_xrf55_lr.py",
              "--checkpoint", "runs/xrf55_jepa_base/ckpt_last.pt",
              "--epochs", "40"])
        if rows(SWEEP_CSV) == 0:
            print("sweep produced no rows; stopping")
            return 1

    # --- 3. label-efficiency study -------------------------------------
    stage("LABEL-EFFICIENCY STUDY")
    before = rows(STUDY_CSV)
    study_rc = call(["scripts/study_xrf55_labels.py",
                     "--checkpoint", "runs/xrf55_jepa_base/ckpt_last.pt",
                     "--lrs-from-sweep"])
    written = rows(STUDY_CSV) - before
    if study_rc != 0 and written == 0:
        # The delta, not the total: the results CSV accumulates across nights,
        # so `rows(...) == 0` could never fire again after the first night and
        # a startup crash would have been reported as a finished stage.
        print(f"study exited {study_rc} without writing a row "
              f"({before} already on disk); stopping")
        return 1
    print(f"study wrote {written} new row(s)")

    stage("SUMMARIES")
    call(["scripts/sweep_xrf55_lr.py", "--summary-only"])
    call(["scripts/study_xrf55_labels.py", "--summary-only"])

    done = rows(STUDY_CSV)
    verdict = "ALL DONE" if done >= STUDY_RUNS else f"PARTIAL ({done}/{STUDY_RUNS})"
    stage(f"{verdict} in {(time.time() - t_start) / 3600:.2f} h")
    cmd_status()
    return 0 if done >= STUDY_RUNS else 2


if __name__ == "__main__":
    raise SystemExit(main())

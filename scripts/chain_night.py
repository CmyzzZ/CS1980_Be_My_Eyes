"""Wait for an already-running stage to finish, then take over as supervisor.

    python scripts/chain_night.py --wait-pid 26180

Why this exists. The overnight supervisor was launched before the learning-rate
grid was extended, so its plan was fixed at the old 15 runs: it would have gone
straight to the label-efficiency study without measuring lr 1e-2. Restarting it
outright would have thrown away the sweep run in flight at the time.

So the supervisor is killed while its sweep child keeps running -- on Windows a
child outlives its parent -- and this script waits for that child to exit before
starting a fresh supervisor. The fresh one sees 15 of 17 sweep rows on disk,
runs only the two that are missing, and chains into the study. Nothing already
computed is repeated, and the GPU never has two trainers on it.

It writes to its own log so it cannot interleave with the inherited handle the
orphaned child is still writing to.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def alive(pid: int) -> bool:
    """True while `pid` is running.

    tasklist is used rather than os.kill(pid, 0) because on Windows the latter
    raises for a process that exists but is not signalable, which would read as
    "gone" and start a second trainer on the same GPU.
    """
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True, text=True).stdout
    return str(pid) in out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wait-pid", type=int, required=True)
    p.add_argument("--poll", type=int, default=30)
    p.add_argument("--max-wait-hours", type=float, default=3.0)
    args = p.parse_args()

    t0 = time.time()
    print(f"waiting for pid {args.wait_pid} to exit "
          f"(poll {args.poll}s, give up after {args.max_wait_hours} h)",
          flush=True)
    while alive(args.wait_pid):
        if time.time() - t0 > args.max_wait_hours * 3600:
            print(f"pid {args.wait_pid} still alive after "
                  f"{args.max_wait_hours} h; not starting a second trainer")
            return 1
        time.sleep(args.poll)
    print(f"pid {args.wait_pid} gone after {(time.time() - t0) / 60:.1f} min; "
          f"taking over at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    proc = subprocess.run([sys.executable, "-u", "scripts/run_night.py"],
                          cwd=ROOT)
    print(f"run_night exit {proc.returncode}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

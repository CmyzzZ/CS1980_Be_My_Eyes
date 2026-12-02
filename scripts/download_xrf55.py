"""Fetch the XRF55 WiFi subset from Kaggle and pack it for training.

    python scripts/download_xrf55.py fetch     # one .npy per sample, resumable
    python scripts/download_xrf55.py pack      # consolidate into split arrays
    python scripts/download_xrf55.py status    # how far along

Why two stages. Kaggle serves one file per request, wrapped in its own zip, so
``fetch`` is 12,100 small requests -- slow, interruptible, and worth making
resumable. Training then wants the opposite: a few large arrays the OS can page
cache, because the evaluation study reopens the dataset dozens of times and
12,100 file opens per run would cost more than the training steps. ``pack``
builds those arrays once.

Why not the ``kaggle`` CLI
-------------------------
``kaggle datasets download -f`` calls ``_print_dataset_url_and_license`` before
every file, which hits ``GetDatasetMetadata`` purely to print the dataset URL
and licence. That doubles the API calls per file, and in practice that endpoint
starts returning ``404 Not Found`` partway through a long run: a first attempt
failed 383 of its first 800 files, while the files themselves were still
perfectly fetchable. Going through the SDK client directly skips the cosmetic
call, keeps one connection open per worker, and measured 0/20 failures at
0.40 s/file sequential against the CLI's 1.21 s/file.

Storage. Kaggle stores these as float64, which is 2.16 MB per sample for
amplitudes that live in [0, 26] -- float32 holds that to seven significant
digits and halves the footprint to 13 GB for the subset. The on-disk layout
stays the raw ``(270, 1000)`` rather than the ``(9, 1000, 30)`` the encoder
wants, so the channel layout remains a decision the loader makes and not one
baked into 13 GB of files.

Splits. XRF55 publishes repetitions 1-14 as train and 15-20 as test. The
evaluation code also needs a validation split for model selection, so this
carves it out of the published *train* range and leaves test exactly as
published: train 1-12, val 13-14, test 15-20.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.utils import DATA_ROOT

OWNER, SLUG = "xrfdataset", "xrf55"
REMOTE_DIR = "Scene1/Scene1/WiFi"

SUBJECTS = range(1, 12)   # Scene 1 Part 1 is subjects 01-11
ACTIONS = range(1, 56)    # 55 action classes
REPS = range(1, 21)       # 20 repetitions each

SPLIT_REPS = {
    "train": range(1, 13),
    "val": range(13, 15),
    "test": range(15, 21),
}

RAW_SHAPE = (270, 1000)
WORKERS = 4
RETRIES = 5
BACKOFF_BASE = 1.5        # seconds; grows as BACKOFF_BASE ** attempt


def sample_name(subject: int, action: int, rep: int) -> str:
    return f"{subject:02d}_{action:02d}_{rep:02d}.npy"


def all_samples() -> list[str]:
    return [sample_name(s, a, r) for s in SUBJECTS for a in ACTIONS for r in REPS]


def _convert(zip_path: Path, dest: Path) -> str:
    """Unwrap Kaggle's per-file zip, cast to float32, verify, rename into place."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".npy")]
        if not members:
            return "no-npy-in-zip"
        with zf.open(members[0]) as fh:
            arr = np.load(fh)
    if arr.shape != RAW_SHAPE:
        return f"bad-shape {arr.shape}"
    if not np.isfinite(arr).all():
        return "non-finite"
    # np.save appends ".npy" to any path that does not already end in it, which
    # would turn "x.npy.part" into "x.npy.part.npy" and break the rename, so
    # write through an open handle to keep the name exactly as given.
    staging = dest.with_name(dest.name + ".part")
    with open(staging, "wb") as out:
        np.save(out, arr.astype(np.float32, copy=False))
    staging.replace(dest)
    return "ok"


def _worker(names: list[str], out_dir: Path, report) -> list[tuple[str, str]]:
    """Fetch a slice of the list over one long-lived client connection."""
    from kaggle.api.kaggle_api_extended import KaggleApi, _resolve_download_path
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    api = KaggleApi()
    api.authenticate()
    problems: list[tuple[str, str]] = []

    with api.build_kaggle_client() as client:
        for name in names:
            dest = out_dir / name
            if dest.exists():
                report("skip")
                continue

            status = "failed"
            for attempt in range(RETRIES):
                zip_path = None
                try:
                    req = ApiDownloadDatasetRequest()
                    req.owner_slug = OWNER
                    req.dataset_slug = SLUG
                    req.dataset_version_number = None
                    req.file_name = f"{REMOTE_DIR}/{name}"
                    resp = client.datasets.dataset_api_client.download_dataset(req)
                    zip_path = Path(_resolve_download_path(
                        str(out_dir), req.file_name, resp.request.url))
                    api.download_file(resp, str(zip_path), client.http_client(),
                                      True, False)
                    status = _convert(zip_path, dest)
                    if status == "ok":
                        break
                except Exception as exc:
                    status = f"{type(exc).__name__}: {str(exc)[:80]}"
                finally:
                    if zip_path is not None and zip_path.exists():
                        try:
                            zip_path.unlink()
                        except OSError:
                            pass
                # Back off rather than hammering: a burst of retries with no
                # delay is what turned a transient failure into 383 of them.
                if attempt < RETRIES - 1:
                    time.sleep(BACKOFF_BASE ** attempt)

            report(status)
            if status != "ok":
                problems.append((name, status))
    return problems


def cmd_fetch(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = all_samples()
    todo = [n for n in names if not (out_dir / n).exists()]
    print(f"target     : {out_dir}")
    print(f"samples    : {len(names)} total, {len(todo)} to fetch, "
          f"{len(names) - len(todo)} already present")
    if not todo:
        print("nothing to do")
        return 0
    print(f"workers    : {WORKERS}  (one persistent client each)")
    print()

    t0 = time.time()
    state = {"done": 0, "ok": 0, "skip": 0, "bad": 0}

    def report(status: str) -> None:
        state["done"] += 1
        if status == "ok":
            state["ok"] += 1
        elif status == "skip":
            state["skip"] += 1
        else:
            state["bad"] += 1
        d = state["done"]
        if d % 250 == 0 or d == len(todo):
            rate = d / max(time.time() - t0, 1e-9)
            eta = (len(todo) - d) / max(rate, 1e-9)
            print(f"  {d:>6}/{len(todo)}  {rate:5.2f} files/s  "
                  f"eta {eta / 60:5.1f} min  ok {state['ok']} bad {state['bad']}",
                  flush=True)

    # Contiguous slices rather than interleaved, so each worker's connection
    # stays busy and a partial run leaves whole subjects complete.
    chunks = [todo[i::WORKERS] for i in range(WORKERS)]
    problems: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for part in pool.map(lambda c: _worker(c, out_dir, report), chunks):
            problems.extend(part)

    elapsed = time.time() - t0
    print()
    print(f"done in {elapsed / 60:.1f} min   ok {state['ok']}  "
          f"skipped {state['skip']}  problems {len(problems)}")
    if problems:
        print(f"\nfirst 10 problems:")
        for n, s in problems[:10]:
            print(f"  {n}: {s}")
        print("rerun the same command -- it skips what is already on disk")
        return 1
    return 0


def cmd_bulk(root: Path) -> int:
    """One request for the whole dataset zip, instead of 12,100 small ones.

    Kaggle rate-limits per account, not per dataset: a per-file run degraded
    from 6.5 files/s to 1.1 files/s and then returned ``429 Too Many Requests``
    even for an unrelated dataset. More concurrency cannot help that -- only
    fewer requests can, and the bulk endpoint needs exactly one.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / f"{SLUG}.zip"
    print(f"target : {zip_path}")
    print("note   : ~86 GB; download_file resumes via its .kaggle-partial marker,")
    print("         so an interrupted run continues rather than restarting.")
    print()

    for attempt in range(8):
        try:
            api = KaggleApi()
            api.authenticate()
            with api.build_kaggle_client() as client:
                req = ApiDownloadDatasetRequest()
                req.owner_slug = OWNER
                req.dataset_slug = SLUG
                req.dataset_version_number = None
                # No file_name -> the whole-dataset archive.
                resp = client.datasets.dataset_api_client.download_dataset(req)
                api.download_file(resp, str(zip_path), client.http_client(),
                                  quiet=False, resume=True)
            print(f"\ndone: {zip_path.stat().st_size / 1e9:.2f} GB")
            return 0
        except Exception as exc:
            msg = str(exc)
            if "429" in msg and attempt < 7:
                wait = 120 * (attempt + 1)
                print(f"rate limited; waiting {wait}s then retry "
                      f"{attempt + 2}/8", flush=True)
                time.sleep(wait)
                continue
            print(f"failed: {type(exc).__name__}: {msg[:200]}")
            return 1
    return 1


def cmd_extract(root: Path, out_dir: Path, prefix: str = REMOTE_DIR) -> int:
    """Pull just the WiFi members out of the bulk zip, as float32."""
    zip_path = root / f"{SLUG}.zip"
    if not zip_path.is_file():
        print(f"{zip_path} not found -- run the 'bulk' stage first")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # What else is in here is worth knowing: Scene 2-4 WiFi would make the
        # cross-environment experiment possible without another download.
        tops: dict[str, int] = {}
        for n in names:
            key = "/".join(n.split("/")[:3])
            tops[key] = tops.get(key, 0) + 1
        print(f"archive holds {len(names)} members; groups with >100 files:")
        for k, v in sorted(tops.items(), key=lambda kv: -kv[1]):
            if v > 100:
                print(f"  {k:<40} {v:>7}")
        print()

        members = sorted(n for n in names
                         if n.startswith(prefix + "/") and n.endswith(".npy"))
        print(f"extracting {len(members)} members under {prefix}/")
        if not members:
            print("nothing matched -- check the prefix against the groups above")
            return 1

        t0 = time.time()
        ok = skip = bad = 0
        problems: list[tuple[str, str]] = []
        for i, m in enumerate(members, 1):
            dest = out_dir / Path(m).name
            if dest.exists():
                skip += 1
            else:
                try:
                    with zf.open(m) as fh:
                        arr = np.load(fh)
                    if arr.shape != RAW_SHAPE:
                        raise ValueError(f"bad-shape {arr.shape}")
                    if not np.isfinite(arr).all():
                        raise ValueError("non-finite")
                    staging = dest.with_name(dest.name + ".part")
                    with open(staging, "wb") as out:
                        np.save(out, arr.astype(np.float32, copy=False))
                    staging.replace(dest)
                    ok += 1
                except Exception as exc:
                    bad += 1
                    problems.append((m, f"{type(exc).__name__}: {str(exc)[:70]}"))
            if i % 500 == 0 or i == len(members):
                rate = i / max(time.time() - t0, 1e-9)
                print(f"  {i:>6}/{len(members)}  {rate:5.1f} files/s  "
                      f"eta {(len(members) - i) / max(rate, 1e-9) / 60:5.1f} min  "
                      f"ok {ok} skip {skip} bad {bad}", flush=True)

    print(f"\nextracted {ok}, already had {skip}, problems {bad}")
    for m, s in problems[:10]:
        print(f"  {m}: {s}")
    return 1 if bad else 0


def cmd_pack(out_dir: Path, pack_dir: Path) -> int:
    pack_dir.mkdir(parents=True, exist_ok=True)
    for split, reps in SPLIT_REPS.items():
        names = [sample_name(s, a, r) for s in SUBJECTS for a in ACTIONS for r in reps]
        missing = [n for n in names if not (out_dir / n).exists()]
        if missing:
            print(f"{split}: {len(missing)} of {len(names)} samples missing -- "
                  f"run 'fetch' first (e.g. {missing[0]})")
            return 1

        x_path = pack_dir / f"X_{split}.npy"
        y_path = pack_dir / f"y_{split}.npy"
        if x_path.exists() and y_path.exists():
            print(f"{split}: already packed, skipping")
            continue

        print(f"{split}: packing {len(names)} samples -> "
              f"{len(names) * np.prod(RAW_SHAPE) * 4 / 1e9:.2f} GB", flush=True)
        # open_memmap writes straight to disk, so a 7.8 GB array never has to
        # fit in RAM all at once.
        staging = x_path.with_name(x_path.name + ".part")
        X = np.lib.format.open_memmap(
            staging, mode="w+", dtype=np.float32, shape=(len(names), *RAW_SHAPE),
        )
        y = np.empty(len(names), dtype=np.int64)
        for i, n in enumerate(names):
            X[i] = np.load(out_dir / n)
            y[i] = int(n.split("_")[1]) - 1      # action id 1-55 -> label 0-54
            if (i + 1) % 1000 == 0:
                print(f"    {i + 1}/{len(names)}", flush=True)
        X.flush()
        del X
        staging.replace(x_path)
        np.save(y_path, y)
        print(f"    wrote {x_path.name} and {y_path.name}")

    print("\npacked arrays:")
    for p in sorted(pack_dir.glob("*.npy")):
        print(f"  {p.name:<16} {p.stat().st_size / 1e9:7.2f} GB")
    return 0


def cmd_status(out_dir: Path, pack_dir: Path) -> int:
    names = all_samples()
    present = [n for n in names if (out_dir / n).exists()]
    size = sum((out_dir / n).stat().st_size for n in present)
    print(f"fetched : {len(present)}/{len(names)} samples  ({size / 1e9:.2f} GB)")
    for split, reps in SPLIT_REPS.items():
        want = [sample_name(s, a, r) for s in SUBJECTS for a in ACTIONS for r in reps]
        have = sum(1 for n in want if (out_dir / n).exists())
        packed = (pack_dir / f"X_{split}.npy").exists()
        print(f"  {split:<6} {have:>5}/{len(want)} fetched   packed: {packed}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["bulk", "extract", "fetch", "pack", "status"])
    p.add_argument("--prefix", default=REMOTE_DIR,
                   help=f"zip prefix to extract (default {REMOTE_DIR})")
    p.add_argument("--root", type=Path, default=DATA_ROOT / "XRF55",
                   help="dataset root (default: <project>/data/XRF55)")
    p.add_argument("--workers", type=int, default=None,
                   help=f"override the worker count (default {WORKERS})")
    args = p.parse_args()

    if args.workers:
        globals()["WORKERS"] = args.workers

    out_dir = args.root / "wifi_scene1"
    pack_dir = args.root / "packed"
    if args.stage == "bulk":
        return cmd_bulk(args.root)
    if args.stage == "extract":
        return cmd_extract(args.root, out_dir, args.prefix)
    if args.stage == "fetch":
        return cmd_fetch(out_dir)
    if args.stage == "pack":
        return cmd_pack(out_dir, pack_dir)
    return cmd_status(out_dir, pack_dir)


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU smoke test for the UT-HAR data module.

    python scripts/smoke_data.py

Checks shapes, the train-fitted normalizer, the label-free pretraining mode,
both antenna layouts, DataLoader behaviour with num_workers=0, and
reproducibility under a fixed seed. Exits non-zero on the first failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.data import UT_HAR_NUM_CLASSES, build_ut_har, load_ut_har_arrays
from csi_jepa.utils import set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def main() -> int:
    set_seed(0)

    print("\n1. raw arrays")
    arrays = load_ut_har_arrays()
    expected = {"train": 3977, "val": 496, "test": 500}
    for split, n in expected.items():
        x, y = arrays[f"X_{split}"], arrays[f"y_{split}"]
        check(f"X_{split} shape", x.shape == (n, 250, 90), str(x.shape))
        check(f"y_{split} shape", y.shape == (n,), str(y.shape))
        check(f"X_{split} dtype float32", x.dtype == np.float32, str(x.dtype))
        check(f"X_{split} finite", bool(np.isfinite(x).all()))
        check(
            f"y_{split} in [0,{UT_HAR_NUM_CLASSES - 1}]",
            int(y.min()) >= 0 and int(y.max()) < UT_HAR_NUM_CLASSES,
            f"min={y.min()} max={y.max()}",
        )

    print("\n2. normalizer fitted on train only")
    ds, norm = build_ut_har(normalize="zscore")
    check("kind is zscore", norm.kind == "zscore")
    # Statistics must come from train, so train normalizes to ~N(0,1) exactly
    # while val/test land close but not exactly on it.
    stats = {}
    for split in ("train", "val", "test"):
        batch = torch.stack([ds[split][i][0] for i in range(len(ds[split]))])
        stats[split] = (batch.mean().item(), batch.std().item())
        print(f"       {split}: mean={stats[split][0]:+.4f} std={stats[split][1]:.4f}")
    check("train mean ~ 0", abs(stats["train"][0]) < 1e-3, f"{stats['train'][0]:+.2e}")
    check("train std ~ 1", abs(stats["train"][1] - 1) < 1e-3, f"{stats['train'][1]:.6f}")
    check(
        "test not identically renormalized (train stats really reused)",
        abs(stats["test"][0]) > 1e-6,
        f"{stats['test'][0]:+.2e}",
    )

    print("\n3. sample shape and layouts")
    x0, y0 = ds["train"][0]
    check("flat sample is (1,250,90)", tuple(x0.shape) == (1, 250, 90), str(tuple(x0.shape)))
    check("flat map_shape agrees", ds["train"].map_shape == (1, 250, 90))
    check("x float32", x0.dtype == torch.float32, str(x0.dtype))
    check("y scalar long", y0.dtype == torch.long and y0.ndim == 0)

    ds_st, _ = build_ut_har(antenna_layout="stacked")
    xs = ds_st["train"][0][0]
    check("stacked sample is (3,250,30)", tuple(xs.shape) == (3, 250, 30), str(tuple(xs.shape)))
    check("stacked map_shape agrees", ds_st["train"].map_shape == (3, 250, 30))
    check(
        "stacked is a reshape of flat (same values, same order)",
        torch.allclose(xs.permute(1, 0, 2).reshape(250, 90), x0[0]),
    )

    print("\n4. pretraining mode drops labels on train only")
    ds_pre, _ = build_ut_har(pretrain=True)
    item = ds_pre["train"][0]
    check("train item is a bare tensor", isinstance(item, torch.Tensor), type(item).__name__)
    check("val still yields (x, y)", isinstance(ds_pre["val"][0], tuple))
    check("test still yields (x, y)", isinstance(ds_pre["test"][0], tuple))

    print("\n5. DataLoader, num_workers=0")
    loader = DataLoader(ds["train"], batch_size=16, shuffle=True, num_workers=0, drop_last=True)
    xb, yb = next(iter(loader))
    check("batch x (16,1,250,90)", tuple(xb.shape) == (16, 1, 250, 90), str(tuple(xb.shape)))
    check("batch y (16,)", tuple(yb.shape) == (16,), str(tuple(yb.shape)))
    check("batch finite", bool(torch.isfinite(xb).all()))

    pre_loader = DataLoader(ds_pre["train"], batch_size=8, shuffle=False, num_workers=0)
    pb = next(iter(pre_loader))
    check("pretrain batch is a bare tensor", isinstance(pb, torch.Tensor), type(pb).__name__)
    check("pretrain batch (8,1,250,90)", tuple(pb.shape) == (8, 1, 250, 90), str(tuple(pb.shape)))

    print("\n6. reproducibility")

    def first_batch_labels(seed: int) -> list[int]:
        set_seed(seed)
        dl = DataLoader(ds["train"], batch_size=16, shuffle=True, num_workers=0)
        return next(iter(dl))[1].tolist()

    a, b, c = first_batch_labels(0), first_batch_labels(0), first_batch_labels(1)
    check("same seed -> same shuffle", a == b)
    check("different seed -> different shuffle", a != c)

    print("\n7. per-sample normalization option")
    ds_ps, _ = build_ut_har(normalize="per_sample")
    s = ds_ps["train"][0][0]
    check("per-sample mean ~ 0", abs(s.mean().item()) < 1e-4, f"{s.mean().item():+.2e}")
    check("per-sample std ~ 1", abs(s.std().item() - 1) < 1e-3, f"{s.std().item():.6f}")

    print()
    if failures:
        print(f"FAILED ({len(failures)}): " + ", ".join(failures))
        return 1
    print("all data smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

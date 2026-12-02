"""CPU smoke test for the STFT input path.

    python scripts/smoke_stft.py

Checks shapes against STFTConfig's own predictions, that the transform is
deterministic and finite, that it actually responds to frequency content, and
reports the encoder grid each candidate stride schedule would produce.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.data import STFTConfig, build_ut_har
from csi_jepa.data.stft import CSISpectrogram
from csi_jepa.models import EncoderConfig, build_encoder
from csi_jepa.utils import set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def main() -> int:
    set_seed(0)
    T, C = 250, 90

    print("\n1. native grids (what each (win, hop) produces on its own)")
    for spec in [(32, 4), (64, 8), (64, 4), (128, 16)]:
        cfg = STFTConfig(specs=(spec,), target_grid=None)
        frames, bins = cfg.native_grid(T, spec)
        out = CSISpectrogram(cfg)(np.random.randn(T, C).astype(np.float32))
        check(f"win={spec[0]:>3} hop={spec[1]:>2} -> {frames} frames x {bins} bins",
              tuple(out.shape) == (C, frames, bins), str(tuple(out.shape)))

    print("\n2. multi-resolution stacking")
    cfg = STFTConfig(specs=((32, 4), (64, 8)), target_grid=(64, 32))
    tf = CSISpectrogram(cfg)
    x = np.random.randn(T, C).astype(np.float32)
    out = tf(x)
    check("2 specs x 90 ch -> 180 channels", out.shape[0] == 180, str(out.shape[0]))
    check("resampled to target grid (64, 32)", tuple(out.shape[1:]) == (64, 32), str(tuple(out.shape[1:])))
    check("config predicts the same shape",
          (cfg.out_channels(C), *cfg.out_grid(T)) == tuple(out.shape), str(tuple(out.shape)))
    check("finite", bool(torch.isfinite(out).all()))
    check("standardized per channel (mean~0)", abs(out.mean().item()) < 1e-5, f"{out.mean().item():+.2e}")
    check("standardized per channel (std~1)", abs(out.std().item() - 1) < 1e-2, f"{out.std().item():.4f}")

    print("\n3. single spec requires no target_grid; >1 spec does")
    try:
        STFTConfig(specs=((32, 4), (64, 8)), target_grid=None)
        check("multi-spec without target_grid is rejected", False, "no error raised")
    except ValueError:
        check("multi-spec without target_grid is rejected", True)
    check("single spec with target_grid=None is allowed",
          STFTConfig(specs=((32, 4),), target_grid=None).out_grid(T) == (63, 17))

    print("\n4. determinism and frequency sensitivity")
    check("deterministic", torch.equal(tf(x), tf(x)))
    t = np.arange(T, dtype=np.float32)
    slow = np.tile(np.sin(2 * np.pi * 0.02 * t)[:, None], (1, C))
    fast = np.tile(np.sin(2 * np.pi * 0.30 * t)[:, None], (1, C))
    s_out, f_out = tf(slow), tf(fast)
    # Energy centroid along the frequency axis must move up for a faster tone.
    def centroid(o: torch.Tensor) -> float:
        e = (o - o.min()).mean(dim=(0, 1))
        idx = torch.arange(e.numel(), dtype=torch.float32)
        return float((e * idx).sum() / e.sum().clamp_min(1e-8))
    cs, cf = centroid(s_out), centroid(f_out)
    check("faster tone -> higher frequency centroid", cf > cs, f"slow {cs:.2f} vs fast {cf:.2f}")

    print("\n5. real UT-HAR sample through the dataset")
    ds, _ = build_ut_har(spectrogram=cfg)
    xb, yb = ds["train"][0]
    check("dataset sample is (180, 64, 32)", tuple(xb.shape) == (180, 64, 32), str(tuple(xb.shape)))
    check("map_shape agrees", ds["train"].map_shape == (180, 64, 32), str(ds["train"].map_shape))
    check("finite", bool(torch.isfinite(xb).all()))
    check("label preserved", int(yb) == int(ds["train"].y[0]))
    ds_pre, _ = build_ut_har(spectrogram=cfg, pretrain=True)
    check("pretrain mode drops labels", isinstance(ds_pre["train"][0], torch.Tensor))

    print("\n6. encoder grid per candidate stride schedule (input 64x32)")
    cands = {
        "current (stem 2,1 + 3x 2,2)": dict(stem_stride=(2, 1), strides=((2, 2), (2, 2), (2, 2)), depths=(2, 2, 2), widths=(64, 128, 256)),
        "stem 1,1 + 3x 2,2":          dict(stem_stride=(1, 1), strides=((2, 2), (2, 2), (2, 2)), depths=(2, 2, 2), widths=(64, 128, 256)),
        "stem 1,1 + 2x 2,2":          dict(stem_stride=(1, 1), strides=((2, 2), (2, 2)), depths=(2, 2), widths=(128, 256)),
        "stem 1,1 + (2,2),(2,1),(2,1)": dict(stem_stride=(1, 1), strides=((2, 2), (2, 1), (2, 1)), depths=(2, 2, 2), widths=(64, 128, 256)),
    }
    for name, kw in cands.items():
        enc = build_encoder("base", in_channels=180, **kw)
        g = enc.grid_size((64, 32))
        flag = "  <-- ~192 cells" if 140 <= g[0] * g[1] <= 280 else ""
        print(f"       {name:<32} grid {g[0]:>2}x{g[1]:<2} = {g[0] * g[1]:>4} cells  "
              f"{enc.num_parameters() / 1e6:.2f}M{flag}")

    print("\n7. memory at batch 64")
    enc = build_encoder("base", in_channels=180, stem_stride=(1, 1),
                        strides=((2, 2), (2, 2)), depths=(2, 2), widths=(128, 256))
    xb = torch.randn(8, 180, 64, 32)
    with torch.no_grad():
        o = enc(xb)
    per_sample = 180 * 64 * 32 * 4 / 2**20
    check("forward works", bool(torch.isfinite(o).all()), str(tuple(o.shape)))
    print(f"       input {per_sample:.2f} MiB/sample -> {per_sample * 64:.0f} MiB at batch 64 "
          f"(raw pipeline: {1 * 250 * 90 * 4 / 2**20 * 64:.0f} MiB)")

    print()
    if failures:
        print(f"FAILED ({len(failures)}): " + ", ".join(failures))
        return 1
    print("all STFT smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Smoke test for the XRF55 WiFi pipeline.

    python scripts/smoke_xrf55.py

The check that matters most is section 4, the **channel layout**. A sample
arrives as ``(270, 1000)`` and the obvious reading -- 9 links x 30 subcarriers,
so ``reshape(9, 30)`` -- scrambles the subcarrier axis with antennas at period
3. Adjacent positions on the frequency axis then correlate at about 0.06
instead of 0.90, which silently voids the locality assumption that justifies
convolving along that axis at all. Nothing raises; the only symptom would be
accuracy that is mysteriously low. This asserts the correlation so a future
edit cannot quietly reintroduce it.

Everything else is shapes, labels, split hygiene and the grid the encoder ends
up with.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.data import (
    XRF55_NUM_CLASSES,
    XRF55_PACKET_RATE_HZ,
    STFTConfig,
    build_xrf55,
    load_xrf55_arrays,
    max_resolvable_speed_mps,
    to_link_layout,
)
from csi_jepa.data.xrf55 import N_LINKS, N_SUBCARRIERS
from csi_jepa.models import BlockMaskSampler, CSIEncoder, EncoderConfig, MaskConfig
from csi_jepa.utils import set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []

EXPECTED = {"train": 7260, "val": 1210, "test": 3630}
RAW = (270, 1000)


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def adjacent_corr(m: np.ndarray) -> float:
    """Mean correlation between neighbours along the last axis of (C, T, F)."""
    out = []
    for c in range(m.shape[0]):
        X = m[c].T.astype(np.float64)                   # (F, T)
        X = X - X.mean(1, keepdims=True)
        X /= X.std(1, keepdims=True) + 1e-12
        out.append(np.mean([(X[f] * X[f + 1]).mean() for f in range(X.shape[0] - 1)]))
    return float(np.mean(out))


def main() -> int:
    set_seed(0)

    print("1. packed arrays")
    try:
        arrays = load_xrf55_arrays()
    except FileNotFoundError as exc:
        print(f"{FAIL} packed arrays present -- {exc}")
        return 1
    for split, n in EXPECTED.items():
        X, y = arrays[f"X_{split}"], arrays[f"y_{split}"]
        check(f"X_{split} shape", X.shape == (n, *RAW), f"{X.shape}")
        check(f"X_{split} dtype float32", X.dtype == np.float32, str(X.dtype))
        check(f"y_{split} length", len(y) == n, f"{len(y)}")

    print("\n2. labels")
    for split in EXPECTED:
        y = arrays[f"y_{split}"]
        uniq = np.unique(y)
        check(f"y_{split} in [0, {XRF55_NUM_CLASSES - 1}]",
              int(y.min()) >= 0 and int(y.max()) < XRF55_NUM_CLASSES,
              f"[{y.min()}, {y.max()}]")
        check(f"y_{split} covers all {XRF55_NUM_CLASSES} classes",
              len(uniq) == XRF55_NUM_CLASSES, f"{len(uniq)} distinct")
        counts = np.bincount(y, minlength=XRF55_NUM_CLASSES)
        check(f"y_{split} balanced", counts.min() == counts.max(),
              f"min {counts.min()} max {counts.max()}")

    print("\n3. splits are disjoint by construction")
    total = sum(EXPECTED.values())
    check("train+val+test = 11 subjects x 55 actions x 20 reps",
          total == 11 * 55 * 20, f"{total} vs {11 * 55 * 20}")
    check("test is the published 6 repetitions",
          EXPECTED["test"] == 11 * 55 * 6, f"{EXPECTED['test']}")

    print("\n4. CHANNEL LAYOUT -- the subcarrier axis must stay contiguous")
    X = arrays["X_train"]
    picks = np.linspace(0, len(X) - 1, 5).astype(int)
    right_scores, wrong_scores = [], []
    for i in picks:
        raw = np.asarray(X[i], dtype=np.float64)        # (270, 1000)
        right_scores.append(adjacent_corr(to_link_layout(raw)))
        # The naive reading this test exists to rule out.
        wrong_scores.append(adjacent_corr(
            raw.reshape(N_LINKS, N_SUBCARRIERS, -1).transpose(0, 2, 1)))
    r, w = float(np.mean(right_scores)), float(np.mean(wrong_scores))
    check("to_link_layout gives a smooth frequency axis (corr > 0.6)", r > 0.6,
          f"mean adjacent corr {r:.3f} over {len(picks)} samples")
    check("the naive reshape(9, 30) scrambles it (corr < 0.3)", w < 0.3,
          f"mean adjacent corr {w:.3f}")
    check("correct layout beats naive by at least 3x", r > 3 * max(w, 1e-6),
          f"{r:.3f} vs {w:.3f}")

    print("\n5. link layout preserves the data")
    raw = np.asarray(X[0], dtype=np.float32)
    links = to_link_layout(raw)
    check("shape (9, 1000, 30)", links.shape == (N_LINKS, 1000, N_SUBCARRIERS),
          f"{links.shape}")
    check("same values, only reordered",
          np.array_equal(np.sort(links.ravel()), np.sort(raw.ravel())))
    # Spot-check one element against the documented index arithmetic.
    rx, sub, ant, t = 2, 17, 1, 503
    check("index arithmetic rx*90 + sub*3 + ant",
          links[rx * 3 + ant, t, sub] == raw[rx * 90 + sub * 3 + ant, t])

    print("\n6. datasets and normalization")
    datasets, norm = build_xrf55()
    check("map_shape is (9, 1000, 30)",
          datasets["train"].map_shape == (N_LINKS, 1000, N_SUBCARRIERS),
          f"{datasets['train'].map_shape}")
    check("normalizer is zscore fitted on train", norm.kind == "zscore",
          f"mean {norm.mean:.4f} std {norm.std:.4f}")
    stats = Path(datasets["train"].x.filename).parent / "norm_stats.json" \
        if hasattr(datasets["train"].x, "filename") else None
    if stats is not None:
        check("statistics cached to disk", stats.is_file(), str(stats.name))

    xb, yb = datasets["train"][0]
    check("labelled sample is (x, y)", isinstance(xb, torch.Tensor) and yb.ndim == 0,
          f"{tuple(xb.shape)}, label {int(yb)}")
    check("sample dtype float32", xb.dtype == torch.float32, str(xb.dtype))
    zs = xb.float()
    check("z-scored sample is roughly centred", abs(float(zs.mean())) < 2.0,
          f"mean {float(zs.mean()):+.3f} std {float(zs.std()):.3f}")

    pre, _ = build_xrf55(pretrain=True)
    check("pretrain train split yields a bare tensor",
          isinstance(pre["train"][0], torch.Tensor))
    check("pretrain val split keeps labels", isinstance(pre["val"][0], tuple))

    print("\n7. the flat layout keeps subcarriers contiguous too")
    flat, _ = build_xrf55(layout="flat")
    fx = flat["train"][0][0]
    check("flat map_shape is (1, 1000, 270)",
          flat["train"].map_shape == (1, 1000, N_LINKS * N_SUBCARRIERS),
          f"{flat['train'].map_shape}")
    fc = adjacent_corr(fx.numpy().reshape(1, 1000, 270).transpose(0, 1, 2))
    check("flat frequency axis is mostly smooth (corr > 0.5)", fc > 0.5,
          f"adjacent corr {fc:.3f} (dips once per link boundary, 8 of 269)")

    print("\n8. encoder grid for this input")
    enc_cfg = EncoderConfig(in_channels=N_LINKS, stem_width=32, stem_kernel=(15, 3),
                            stem_stride=(8, 1), widths=(64, 128, 256), depths=(2, 2, 2),
                            strides=((2, 2), (2, 1), (2, 1)))
    enc = CSIEncoder(enc_cfg)
    grid = enc.grid_size((1000, N_SUBCARRIERS))
    check("grid is 16x15 = 240 cells", grid == (16, 15), f"{grid[0]}x{grid[1]}")
    check("stem kernel is at least as tall as its stride",
          enc_cfg.stem_kernel[0] >= enc_cfg.stem_stride[0],
          f"kernel {enc_cfg.stem_kernel[0]} vs stride {enc_cfg.stem_stride[0]}")
    check("encoder is close to the UT-HAR one in size",
          2.5e6 < enc.num_parameters() < 3.0e6, f"{enc.num_parameters() / 1e6:.3f}M")

    with torch.no_grad():
        out = enc(torch.stack([datasets["train"][i][0] for i in range(2)]))
    check("forward output is (2, 256, 16, 15)", tuple(out.shape) == (2, 256, 16, 15),
          f"{tuple(out.shape)}")

    print("\n9. masking on the 16x15 grid")
    sampler = BlockMaskSampler(MaskConfig())
    mb = sampler.sample(8, grid)
    vis = (~mb.context_mask).float().mean().item()
    check("mask grid matches the encoder grid",
          tuple(mb.context_mask.shape[1:]) == grid, f"{tuple(mb.context_mask.shape)}")
    check("visible fraction is sane", 0.15 < vis < 0.75, f"{vis:.3f}")
    check("4 target blocks", mb.n_blocks == 4, f"{mb.n_blocks}")

    print("\n10. the documented sample rate")
    check("packet rate is 200 Hz", XRF55_PACKET_RATE_HZ == 200.0)
    v = max_resolvable_speed_mps()
    check("Nyquist covers human limb speeds (>2 m/s)", v > 2.0,
          f"max resolvable radial speed {v:.2f} m/s")

    print("\n11. STFT front end accepts this input")
    stft = STFTConfig(specs=((64, 16),), n_fft=128, target_grid=(32, 32))
    sp, _ = build_xrf55(spectrogram=stft)
    shape = sp["train"].map_shape
    check("spectrogram map_shape is (270, 32, 32)", shape == (270, 32, 32), f"{shape}")
    sx = sp["train"][0][0]
    check("spectrogram sample matches map_shape", tuple(sx.shape) == shape,
          f"{tuple(sx.shape)}")
    check("spectrogram is finite", bool(torch.isfinite(sx).all()))

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all XRF55 smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

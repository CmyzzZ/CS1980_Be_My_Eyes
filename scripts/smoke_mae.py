"""CPU smoke test for the MAE control.

    python scripts/smoke_mae.py

Four of these checks are the ones that matter; the rest is shape plumbing.

**Leak test.** The decoder must reconstruct hidden values from the *visible*
ones alone. Its only inputs are the encoder feature map (hidden cells zeroed)
and a learned mask token, so two inputs differing only inside the mask must
produce a byte-identical reconstruction. If that fails, MAE is partly solvable
by peeking and would beat JEPA for the wrong reason -- which is worse than a
crash, because the numbers would still look plausible.

**The cell partition, two ways.** Target standardization and masking must
divide the input into the same cells. The model derives the partition from
``F.interpolate`` itself; this test derives it again by hand and demands they
agree. The first version of the code used ``adaptive_avg_pool2d``, whose cell
boundaries are floor/ceil of a fractional stride while nearest-upsampling's
are pure floor -- a 5e-2 disagreement that broke nothing and reported nothing.

**Loss wiring.** The loss is recomputed by hand and compared. A masked-mean
denominator can be wrong by a constant factor without anything looking
broken, and a constant factor on the loss is a silent change to the effective
learning rate -- exactly the class of confound that already flipped this
project's headline result twice.

**Budget parity.** Prints the JEPA predictor and MAE decoder parameter counts
side by side. They need not match exactly, but a 5x gap would make the
comparison about capacity rather than about the objective.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.models import (
    BlockMaskSampler,
    CSIEncoder,
    CSIJepa,
    CSIMae,
    EncoderConfig,
    JepaConfig,
    MaeConfig,
    MaskConfig,
    PredictorConfig,
)
from csi_jepa.models.encoder import ENCODER_PRESETS
from csi_jepa.utils import set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []

UT_HAR_HW = (250, 90)


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def main() -> int:
    set_seed(0)
    enc_cfg = EncoderConfig(in_channels=1)

    print("1. shapes and the encoder path")
    probe = CSIEncoder(enc_cfg)
    sizes = probe.stage_sizes(UT_HAR_HW)
    grid = probe.grid_size(UT_HAR_HW)
    up_sizes = list(reversed(sizes[:-1]))
    check("stage_sizes starts at the input", sizes[0] == UT_HAR_HW, f"{sizes[0]}")
    check("stage_sizes ends at grid_size", sizes[-1] == grid, f"{sizes[-1]} vs {grid}")
    check(
        "one upsampling step per downsampling step",
        len(sizes) - 1 == 1 + len(enc_cfg.strides),
        f"{len(sizes) - 1} steps, path {sizes}",
    )

    model = CSIMae(MaeConfig(encoder=enc_cfg))
    sampler = BlockMaskSampler(MaskConfig())
    x = torch.randn(4, 1, *UT_HAR_HW)
    masks = sampler.sample(x.shape[0], grid)

    out = model(x, masks)
    check(
        "forward returns JEPA's keys",
        set(out) == {"loss", "target_std", "pred_std", "target_cos_to_mean", "visible_frac"},
        str(sorted(out)),
    )
    check(
        "loss is finite and scalar",
        out["loss"].ndim == 0 and bool(torch.isfinite(out["loss"])),
        f"{out['loss'].item():.4f}",
    )
    with torch.no_grad():
        recon = model.decoder(
            model.context_encoder(x, mask=masks.context_mask), masks.context_mask, up_sizes
        )
    check(
        "reconstruction has the input shape",
        tuple(recon.shape) == tuple(x.shape),
        f"{tuple(recon.shape)}",
    )

    print("\n2. aliases keep one checkpoint layout")
    check("target_encoder is the encoder", model.target_encoder is model.context_encoder)
    check("predictor is the decoder", model.predictor is model.decoder)
    counts = model.num_parameters()
    direct = sum(p.numel() for p in model.parameters())
    check(
        "aliases do not double-count parameters",
        counts["context_encoder"] + counts["predictor"] == direct,
        f"{counts['context_encoder']} + {counts['predictor']} == {direct}",
    )
    check("update_target is a no-op", model.update_target(0.996) is None)

    print("\n3. LEAK TEST -- hidden input must not reach the reconstruction")
    m_in = F.interpolate(
        masks.context_mask.unsqueeze(1).float(), size=UT_HAR_HW, mode="nearest"
    )
    x_inside = x + 1000.0 * torch.randn_like(x) * m_in
    x_outside = x + 1000.0 * torch.randn_like(x) * (1.0 - m_in)
    with torch.no_grad():
        r_a = model.decoder(
            model.context_encoder(x, mask=masks.context_mask), masks.context_mask, up_sizes
        )
        r_b = model.decoder(
            model.context_encoder(x_inside, mask=masks.context_mask),
            masks.context_mask,
            up_sizes,
        )
        r_c = model.decoder(
            model.context_encoder(x_outside, mask=masks.context_mask),
            masks.context_mask,
            up_sizes,
        )
    d_in = (r_a - r_b).abs().max().item()
    d_out = (r_a - r_c).abs().max().item()
    check(
        "identical reconstruction despite huge perturbation inside mask",
        d_in == 0.0,
        f"max|diff|={d_in:.3e}",
    )
    check(
        "control: perturbation outside the mask does change it",
        d_out > 0.0,
        f"max|diff|={d_out:.3e}",
    )
    # The loss, unlike the reconstruction, MUST react to hidden content --
    # that content is the target. If it did not, nothing would be learned.
    l_a = model(x, masks)["loss"].item()
    l_b = model(x_inside, masks)["loss"].item()
    check(
        "loss does react to hidden content (it is the target)",
        l_a != l_b,
        f"{l_a:.4f} vs {l_b:.4f}",
    )

    print("\n4. the cell partition, two independent ways")
    hg, wg = grid
    h, w = UT_HAR_HW
    # (a) read out of F.interpolate -- exactly how the mask is upsampled.
    ids = torch.arange(hg * wg, dtype=torch.float32).reshape(1, 1, hg, wg)
    cells_interp = F.interpolate(ids, size=UT_HAR_HW, mode="nearest").reshape(-1).long()
    # (b) written out by hand. Disagreement here means the target
    # normalization and the mask are using different patches.
    ri = (torch.arange(h) * hg) // h
    ci = (torch.arange(w) * wg) // w
    cells_manual = (ri[:, None] * wg + ci[None, :]).reshape(-1)
    check(
        "nearest-upsample partition equals the hand-written one",
        bool(torch.equal(cells_interp, cells_manual)),
        f"{int((cells_interp != cells_manual).sum())} of {cells_interp.numel()} differ",
    )

    def segment_stats(t: torch.Tensor, cells: torch.Tensor):
        """Per-cell mean and std of `t`, over the partition `cells`."""
        b, c = t.shape[0], t.shape[1]
        flat = t.reshape(b, c, -1)
        n = torch.zeros(hg * wg).index_add_(0, cells, torch.ones(cells.numel()))
        zeros = torch.zeros(b, c, hg * wg)
        mu = zeros.index_add(2, cells, flat) / n
        sq = zeros.index_add(2, cells, flat * flat) / n
        return mu, (sq - mu * mu).clamp_min(0).sqrt()

    def hand_standardize(t: torch.Tensor) -> torch.Tensor:
        """Per-cell standardization built on partition (b), not the model's."""
        mu, sd = segment_stats(t, cells_manual)
        return (t - mu.index_select(2, cells_manual).reshape_as(t)) / (
            sd.index_select(2, cells_manual).reshape_as(t) + 1e-6
        )

    print("\n5. loss wiring, recomputed by hand")
    for norm_target in (True, False):
        m = CSIMae(MaeConfig(encoder=enc_cfg, norm_target=norm_target))
        with torch.no_grad():
            got = m(x, masks)["loss"].item()
            r = m.decoder(
                m.context_encoder(x, mask=masks.context_mask), masks.context_mask, up_sizes
            ).float()
            t = hand_standardize(x.float()) if norm_target else x.float()
            hidden = m_in.bool().expand_as(t)
            want = ((r - t)[hidden] ** 2).mean().item()
        check(
            f"masked-mean MSE matches hand computation (norm_target={norm_target})",
            abs(got - want) < 1e-5 * max(1.0, abs(want)),
            f"got {got:.6f}, want {want:.6f}",
        )

    print("\n6. per-cell standardization, measured on the mask's own cells")
    cell_mu, cell_sd = segment_stats(CSIMae._per_cell_standardize(x.float(), grid), cells_interp)
    check(
        "each cell has ~zero mean",
        cell_mu.abs().max().item() < 1e-4,
        f"max|mean|={cell_mu.abs().max().item():.2e}",
    )
    check(
        "each cell has ~unit std",
        (cell_sd - 1.0).abs().max().item() < 1e-3,
        f"max|std-1|={(cell_sd - 1.0).abs().max().item():.2e}",
    )

    print("\n7. gradients reach everything trainable")
    tiny = EncoderConfig(**{**ENCODER_PRESETS["tiny"].__dict__, "in_channels": 1})
    mt = CSIMae(MaeConfig(encoder=tiny, decoder_width=32))
    mt(torch.randn(2, 1, *UT_HAR_HW),
       sampler.sample(2, mt.context_encoder.grid_size(UT_HAR_HW)))["loss"].backward()
    no_grad = [n for n, p in mt.named_parameters() if p.requires_grad and p.grad is None]
    zero_grad = [
        n for n, p in mt.named_parameters()
        if p.grad is not None and p.grad.abs().max().item() == 0.0
    ]
    check("every trainable parameter has a gradient", not no_grad, f"missing: {no_grad[:4]}")
    check("no all-zero gradients", not zero_grad, f"zero: {zero_grad[:4]}")

    print("\n8. can it learn? overfit one batch")
    mo = CSIMae(MaeConfig(encoder=tiny, decoder_width=32))
    xo = torch.randn(4, 1, *UT_HAR_HW)
    mo_masks = sampler.sample(4, mo.context_encoder.grid_size(UT_HAR_HW))
    opt = torch.optim.AdamW(mo.trainable_parameters(), lr=3e-3)
    first = last = None
    for step in range(60):
        loss = mo(xo, mo_masks)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0:
            first = loss.item()
        last = loss.item()
    check("loss falls on a fixed batch", last < first * 0.7, f"{first:.4f} -> {last:.4f}")

    print("\n9. checkpoint interoperability with the evaluation loader")
    ckpt = {
        "context_encoder": model.context_encoder.state_dict(),
        "target_encoder": model.target_encoder.state_dict(),
        "predictor": model.predictor.state_dict(),
    }
    for key in ("context_encoder", "target_encoder"):
        fresh = CSIEncoder(enc_cfg)
        try:
            fresh.load_state_dict(ckpt[key], strict=True)
            ok, detail = True, ""
        except RuntimeError as exc:  # pragma: no cover - diagnostic path
            ok, detail = False, str(exc)[:120]
        check(f"CSIEncoder loads ckpt['{key}'] strictly", ok, detail)

    print("\n10. budget parity against the JEPA predictor")
    jepa = CSIJepa(
        JepaConfig(
            encoder=enc_cfg,
            predictor=PredictorConfig(
                embed_dim=enc_cfg.widths[-1], pred_dim=128, depth=3, heads=4
            ),
        )
    )
    jp = jepa.num_parameters()["predictor"]
    print(f"    JEPA predictor      : {jp / 1e6:.3f}M")
    for width in (128, 192, 256, 384):
        for depth in (1, 2):
            dp = CSIMae(
                MaeConfig(encoder=enc_cfg, decoder_width=width, decoder_depth=depth)
            ).num_parameters()["predictor"]
            print(
                f"    MAE decoder w={width:<4} d={depth}: {dp / 1e6:.3f}M  "
                f"({dp / jp:.2f}x the predictor)"
            )
    default = CSIMae(MaeConfig(encoder=enc_cfg)).num_parameters()["predictor"]
    check(
        "default decoder is within 2x of the predictor either way",
        0.5 <= default / jp <= 2.0,
        f"{default / jp:.2f}x",
    )

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

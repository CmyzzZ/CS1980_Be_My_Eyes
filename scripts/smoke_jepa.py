"""CPU/GPU smoke test for the JEPA core.

    python scripts/smoke_jepa.py

The checks that matter most:

* every target cell is actually hidden from the context encoder -- otherwise
  the model is partly copying rather than predicting;
* no gradient reaches the target encoder;
* the EMA update moves the target toward the context encoder and nowhere else;
* the loss can be driven down on a fixed batch *without* the representation
  collapsing to a constant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.data import build_ut_har
from csi_jepa.models import (
    BlockMaskSampler,
    CSIJepa,
    EncoderConfig,
    JepaConfig,
    MaskConfig,
    PredictorConfig,
    momentum_at,
    sincos_2d_pos_embed,
)
from csi_jepa.utils import pick_device, set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def tiny_cfg() -> JepaConfig:
    return JepaConfig(
        encoder=EncoderConfig(stem_width=8, widths=(8, 16, 32), depths=(1, 1, 1)),
        predictor=PredictorConfig(embed_dim=32, pred_dim=32, depth=2, heads=2),
    )


def main() -> int:
    set_seed(0)
    GRID = (16, 12)
    HW = (250, 90)

    print("\n1. mask sampler")
    sampler = BlockMaskSampler(MaskConfig())
    g = torch.Generator().manual_seed(0)
    mb = sampler.sample(batch_size=8, grid=GRID, generator=g)

    check("context_mask shape", tuple(mb.context_mask.shape) == (8, *GRID), str(tuple(mb.context_mask.shape)))
    check("context_mask is bool", mb.context_mask.dtype == torch.bool)
    check("4 target blocks", mb.n_blocks == 4, str(mb.n_blocks))
    for i, blk in enumerate(mb.target_blocks):
        check(f"block {i} is (8, K)", blk.ndim == 2 and blk.shape[0] == 8, str(tuple(blk.shape)))
        check(
            f"block {i} indices in range",
            int(blk.min()) >= 0 and int(blk.max()) < GRID[0] * GRID[1],
            f"[{int(blk.min())}, {int(blk.max())}]",
        )

    # THE consistency check: predicted positions must be hidden from context.
    flat_ctx = mb.context_mask.flatten(1)  # (B, N) True = hidden
    all_hidden = True
    for blk in mb.target_blocks:
        hidden_at_targets = torch.gather(flat_ctx, 1, blk)
        all_hidden &= bool(hidden_at_targets.all())
    check("every target cell is hidden from the context encoder", all_hidden)

    visible = (~mb.context_mask).sum(dim=(1, 2))
    check(
        "min_visible_cells respected",
        int(visible.min()) >= MaskConfig().min_visible_cells,
        f"min visible = {int(visible.min())}",
    )
    print(
        f"       visible {int(visible.min())}-{int(visible.max())} of {GRID[0] * GRID[1]} cells "
        f"({visible.float().mean() / (GRID[0] * GRID[1]):.1%} on average)"
    )

    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    m1 = sampler.sample(4, GRID, g1)
    m2 = sampler.sample(4, GRID, g2)
    check("same generator seed -> same mask", bool((m1.context_mask == m2.context_mask).all()))
    check(
        "positions vary within a batch",
        not bool((m1.context_mask[0] == m1.context_mask[1]).all()),
    )

    print("\n2. positional embedding")
    pe = sincos_2d_pos_embed(32, GRID)
    check("pos embed shape", tuple(pe.shape) == (1, GRID[0] * GRID[1], 32), str(tuple(pe.shape)))
    check("all positions distinct", len({tuple(r.tolist()) for r in pe[0]}) == GRID[0] * GRID[1])
    check("finite", bool(torch.isfinite(pe).all()))

    print("\n3. model wiring")
    model = CSIJepa(tiny_cfg())
    counts = model.num_parameters()
    print(f"       params: {counts}")
    check(
        "target encoder matches context encoder in size",
        counts["context_encoder"] == counts["target_encoder_frozen"],
    )
    check(
        "target encoder params are frozen",
        all(not p.requires_grad for p in model.target_encoder.parameters()),
    )
    check(
        "trainable = context + predictor only",
        sum(p.numel() for p in model.trainable_parameters())
        == counts["context_encoder"] + counts["predictor"],
    )

    model.train()
    check("target encoder stays in eval after .train()", not model.target_encoder.training)
    check("context encoder is in train mode", model.context_encoder.training)

    print("\n4. initial EMA copy and update")
    m_init = CSIJepa(tiny_cfg())
    same_at_init = all(
        torch.equal(a, b)
        for a, b in zip(m_init.target_encoder.parameters(), m_init.context_encoder.parameters())
    )
    check("target starts as an exact copy of context", same_at_init)

    # Perturb context, then EMA with m=0.5 should land exactly halfway.
    with torch.no_grad():
        for p in m_init.context_encoder.parameters():
            p.add_(1.0)
    before = [p.clone() for p in m_init.target_encoder.parameters()]
    m_init.update_target(0.5)
    halfway = all(
        torch.allclose(t, b + 0.5, atol=1e-6)
        for t, b in zip(m_init.target_encoder.parameters(), before)
    )
    check("update_target(0.5) moves target exactly halfway", halfway)

    m_init.update_target(1.0)
    frozen = all(
        torch.allclose(t, b + 0.5, atol=1e-6)
        for t, b in zip(m_init.target_encoder.parameters(), before)
    )
    check("update_target(1.0) leaves target unchanged", frozen)

    print("\n5. momentum schedule")
    check("step 0 -> base", abs(momentum_at(0, 100, 0.996, 1.0) - 0.996) < 1e-9)
    check("last step -> final", abs(momentum_at(99, 100, 0.996, 1.0) - 1.0) < 1e-9)
    check("monotonically increasing", momentum_at(50, 100, 0.996, 1.0) > momentum_at(10, 100, 0.996, 1.0))

    print("\n6. forward pass")
    x = torch.randn(4, 1, *HW)
    masks = sampler.sample(4, GRID, torch.Generator().manual_seed(1))
    out = model(x, masks)
    check("loss is a finite scalar", out["loss"].ndim == 0 and bool(torch.isfinite(out["loss"])),
          f"{out['loss'].item():.4f}")
    check("loss requires grad", out["loss"].requires_grad)
    for k in ("target_std", "pred_std", "target_cos_to_mean", "visible_frac"):
        check(f"diagnostic '{k}' present and finite", k in out and bool(torch.isfinite(out[k])),
              f"{out[k].item():.4f}" if k in out else "missing")

    print("\n7. gradient isolation")
    model.zero_grad(set_to_none=True)
    model(x, masks)["loss"].backward()
    ctx_grads = [p.grad for p in model.context_encoder.parameters()]
    check("context encoder got gradients", all(gr is not None for gr in ctx_grads))
    check(
        "context gradients are non-zero",
        any(bool((gr != 0).any()) for gr in ctx_grads if gr is not None),
    )
    check("predictor got gradients", all(p.grad is not None for p in model.predictor.parameters()))
    check(
        "TARGET ENCODER GOT NO GRADIENT",
        all(p.grad is None for p in model.target_encoder.parameters()),
    )

    print("\n8. predictor is position-conditioned")
    # Same context, two different target positions -> different predictions.
    pm = CSIJepa(tiny_cfg()).eval()
    ctx_map = torch.randn(2, 32, *GRID)
    cmask = torch.zeros(2, *GRID, dtype=torch.bool)
    cmask[:, 5:9, 4:8] = True
    idx_a = torch.tensor([[5 * GRID[1] + 4]]).expand(2, 1)
    idx_b = torch.tensor([[8 * GRID[1] + 7]]).expand(2, 1)
    with torch.no_grad():
        pa = pm.predictor(ctx_map, cmask, [idx_a])[0]
        pb = pm.predictor(ctx_map, cmask, [idx_b])[0]
    check("different positions -> different predictions", not torch.allclose(pa, pb),
          f"mean|diff|={(pa - pb).abs().mean().item():.4f}")

    print("\n9. can it learn? (overfit one fixed batch)")
    set_seed(0)
    ds, _ = build_ut_har()
    xb = torch.stack([ds["train"][i][0] for i in range(8)])
    fixed_masks = sampler.sample(8, GRID, torch.Generator().manual_seed(3))

    learner = CSIJepa(tiny_cfg()).train()
    opt = torch.optim.AdamW(learner.trainable_parameters(), lr=3e-4)
    history = []
    n_steps = 150
    for step in range(n_steps):
        out = learner(xb, fixed_masks)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        learner.update_target(momentum_at(step, n_steps, 0.996, 1.0))
        history.append(
            (out["loss"].item(), out["target_std"].item(), out["target_cos_to_mean"].item())
        )

    first = sum(h[0] for h in history[:10]) / 10
    last = sum(h[0] for h in history[-10:]) / 10
    print(f"       loss        {first:.4f} -> {last:.4f}  ({(1 - last / first):.1%} reduction)")
    print(f"       target_std  {history[0][1]:.4f} -> {history[-1][1]:.4f}")
    print(f"       cos_to_mean {history[0][2]:.4f} -> {history[-1][2]:.4f}")
    check("loss decreased by at least 30%", last < first * 0.7, f"{first:.4f} -> {last:.4f}")
    check("all losses finite", all(torch.isfinite(torch.tensor(h[0])) for h in history))
    check(
        "representation did not collapse (target_std stayed > 0.1)",
        history[-1][1] > 0.1,
        f"target_std={history[-1][1]:.4f}",
    )
    check(
        "representation did not collapse (cos_to_mean stayed < 0.95)",
        history[-1][2] < 0.95,
        f"cos_to_mean={history[-1][2]:.4f}",
    )

    print("\n10. device / autocast / memory")
    device = pick_device()
    print(f"       device: {device}")
    if device.type == "cuda":
        set_seed(0)
        big = CSIJepa(JepaConfig()).to(device).train()
        print(f"       params: {big.num_parameters()}")
        opt = torch.optim.AdamW(big.trainable_parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        bs = 64
        xg = torch.randn(bs, 1, *HW, device=device)
        mg = sampler.sample(bs, GRID, torch.Generator().manual_seed(5)).to(device)
        for step in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = big(xg, mg)
            opt.zero_grad(set_to_none=True)
            o["loss"].backward()
            opt.step()
            big.update_target(momentum_at(step, 3, 0.996, 1.0))
        peak = torch.cuda.max_memory_allocated() / 2**30
        check("cuda bf16 train step", bool(torch.isfinite(o["loss"])), f"loss={o['loss'].item():.4f}")
        check("peak VRAM under 6 GiB at batch 64", peak < 6.0, f"{peak:.2f} GiB")
        print(f"       peak VRAM (batch 64, base+predictor, bf16): {peak:.2f} GiB")
    else:
        print("       cuda unavailable, skipped")

    print()
    if failures:
        print(f"FAILED ({len(failures)}): " + ", ".join(failures))
        return 1
    print("all JEPA smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

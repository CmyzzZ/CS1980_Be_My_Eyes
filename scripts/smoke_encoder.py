"""CPU/GPU smoke test for the CNN encoder.

    python scripts/smoke_encoder.py

The important check here is the **leak test**: two inputs that differ only
inside the masked region must produce byte-identical encoder output. If that
fails, the JEPA objective is partly solvable by peeking and any result from it
is meaningless.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_jepa.data import build_ut_har
from csi_jepa.models import ENCODER_PRESETS, build_encoder
from csi_jepa.utils import pick_device, set_seed

PASS, FAIL = "  [ok]", "  [FAIL]"
failures: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {label}{(' -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def main() -> int:
    set_seed(0)
    UT_HAR_HW = (250, 90)

    print("\n1. presets: grid, params")
    for name in ("tiny", "small", "base"):
        enc = build_encoder(name).eval()
        grid = enc.grid_size(UT_HAR_HW)
        with torch.no_grad():
            out = enc(torch.randn(2, 1, *UT_HAR_HW))
        check(
            f"{name}: analytic grid == actual",
            tuple(out.shape[-2:]) == grid,
            f"analytic {grid} actual {tuple(out.shape[-2:])}",
        )
        check(
            f"{name}: output is (2, {enc.embed_dim}, {grid[0]}, {grid[1]})",
            tuple(out.shape) == (2, enc.embed_dim, *grid),
            str(tuple(out.shape)),
        )
        print(
            f"       {name:<6} grid={grid[0]}x{grid[1]}={grid[0] * grid[1]:>4} cells  "
            f"dim={enc.embed_dim:<4} params={enc.num_parameters() / 1e6:.3f}M"
        )

    enc = build_encoder("base").eval()
    grid = enc.grid_size(UT_HAR_HW)
    check("base grid is 16x12 as designed", grid == (16, 12), str(grid))
    check(
        "grid is much finer than SenseFi CNN-5's 4x4",
        grid[0] * grid[1] >= 150,
        f"{grid[0] * grid[1]} cells vs 16",
    )

    print("\n2. grid bookkeeping holds for other input sizes")
    for hw in [(250, 90), (500, 114), (256, 128), (128, 64)]:
        for ch in (1, 3):
            e = build_encoder("tiny", in_channels=ch).eval()
            with torch.no_grad():
                o = e(torch.randn(1, ch, *hw))
            check(
                f"input {hw} C={ch}",
                tuple(o.shape[-2:]) == e.grid_size(hw),
                f"{tuple(o.shape[-2:])} == {e.grid_size(hw)}",
            )

    print("\n3. masking")
    enc = build_encoder("small").eval()
    gh, gw = enc.grid_size(UT_HAR_HW)
    x = torch.randn(4, 1, *UT_HAR_HW)

    mask = torch.zeros(4, gh, gw, dtype=torch.bool)
    mask[:, 4:10, 3:8] = True  # one rectangular block per sample
    frac = mask.float().mean().item()
    print(f"       mask covers {frac:.1%} of the {gh}x{gw} grid")

    with torch.no_grad():
        out_free = enc(x)
        out_mask = enc(x, mask=mask)

    check("masked and unmasked outputs differ", not torch.allclose(out_free, out_mask))
    masked_cells = out_mask.permute(0, 2, 3, 1)[mask]
    check(
        "hidden cells are exactly zero in the output",
        bool((masked_cells == 0).all()),
        f"max|v|={masked_cells.abs().max().item():.3e}",
    )
    visible_cells = out_mask.permute(0, 2, 3, 1)[~mask]
    check(
        "visible cells are not all zero",
        bool(visible_cells.abs().max() > 0),
        f"max|v|={visible_cells.abs().max().item():.3e}",
    )

    print("\n4. LEAK TEST -- content inside the mask must not reach the output")
    m_in = torch.nn.functional.interpolate(
        mask.unsqueeze(1).float(), size=UT_HAR_HW, mode="nearest"
    )
    x_perturbed = x + 1000.0 * torch.randn_like(x) * m_in
    with torch.no_grad():
        out_a = enc(x, mask=mask)
        out_b = enc(x_perturbed, mask=mask)
    max_diff = (out_a - out_b).abs().max().item()
    check("identical output despite huge perturbation inside mask", max_diff == 0.0,
          f"max|diff|={max_diff:.3e}")

    # Control: the same perturbation OUTSIDE the mask must change the output,
    # otherwise the test above would pass trivially.
    x_outside = x + 1000.0 * torch.randn_like(x) * (1.0 - m_in)
    with torch.no_grad():
        out_c = enc(x_outside, mask=mask)
    check(
        "control: perturbation outside the mask does change output",
        (out_a - out_c).abs().max().item() > 0,
        f"max|diff|={(out_a - out_c).abs().max().item():.3e}",
    )

    print("\n5. gradients")
    enc_t = build_encoder("tiny")
    xb = torch.randn(2, 1, *UT_HAR_HW, requires_grad=True)
    gt = enc_t.grid_size(UT_HAR_HW)
    mt = torch.zeros(2, *gt, dtype=torch.bool)
    mt[:, 2:5, 2:5] = True
    enc_t(xb, mask=mt).square().mean().backward()
    n_params = sum(1 for _ in enc_t.parameters())
    n_grads = sum(1 for p in enc_t.parameters() if p.grad is not None)
    check("every parameter received a gradient", n_params == n_grads, f"{n_grads}/{n_params}")
    check("input gradient is finite", bool(torch.isfinite(xb.grad).all()))
    check(
        "mask_token received a gradient",
        enc_t.mask_token.grad is not None and bool((enc_t.mask_token.grad != 0).any()),
    )

    print("\n6. real UT-HAR batch")
    ds, _ = build_ut_har()
    xb_real = torch.stack([ds["train"][i][0] for i in range(8)])
    enc_b = build_encoder("base").eval()
    with torch.no_grad():
        ob = enc_b(xb_real)
    check("real batch -> (8, 256, 16, 12)", tuple(ob.shape) == (8, 256, 16, 12), str(tuple(ob.shape)))
    check("output finite", bool(torch.isfinite(ob).all()))
    print(f"       feature stats: mean={ob.mean():+.4f} std={ob.std():.4f}")

    print("\n7. device / autocast")
    device = pick_device()
    print(f"       device: {device}")
    if device.type == "cuda":
        enc_c = build_encoder("base").to(device)
        torch.cuda.reset_peak_memory_stats()
        xb_c = torch.randn(64, 1, *UT_HAR_HW, device=device)
        mk = torch.zeros(64, 16, 12, dtype=torch.bool, device=device)
        mk[:, 4:10, 3:8] = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            oc = enc_c(xb_c, mask=mk)
            loss = oc.float().square().mean()
            # Autocast keeps normalization in fp32 on purpose, and the encoder
            # ends on GroupNorm+GELU, so `oc` is fp32 by design. Verify
            # autocast engaged by checking the conv path instead, and that the
            # mask multiply does not promote a bf16 activation back to fp32.
            stem_out = enc_c.stem(xb_c)
            masked_stem = stem_out * (
                1.0
                - enc_c._resize_mask(mk, tuple(stem_out.shape[-2:]), stem_out.dtype)
            )
        loss.backward()
        peak = torch.cuda.max_memory_allocated() / 2**30
        check("cuda bf16 forward+backward", bool(torch.isfinite(loss)), f"loss={loss.item():.4f}")
        check("autocast engaged (conv output is bf16)", stem_out.dtype == torch.bfloat16,
              str(stem_out.dtype))
        check("mask multiply keeps bf16", masked_stem.dtype == torch.bfloat16,
              str(masked_stem.dtype))
        check("final output is fp32 (GroupNorm runs fp32 under autocast)",
              oc.dtype == torch.float32, str(oc.dtype))
        check("peak VRAM under 6 GiB at batch 64", peak < 6.0, f"{peak:.2f} GiB")
        print(f"       peak VRAM (batch 64, base, bf16): {peak:.2f} GiB")
    else:
        print("       cuda unavailable, skipped")

    print()
    if failures:
        print(f"FAILED ({len(failures)}): " + ", ".join(failures))
        return 1
    print("all encoder smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

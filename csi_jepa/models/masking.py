"""Block mask sampling on the encoder's (time x subcarrier) feature grid.

Follows I-JEPA's multi-block strategy: sample one large *context* block and
several smaller *target* blocks, then remove the targets from the context so
the context encoder never sees what the predictor is asked to produce.

Everything is defined on the encoder output grid (16x12 for UT-HAR), so a
"cell" is one feature-map position, not one CSI sample.

One implementation note: block *sizes* are drawn once per ``sample()`` call and
shared across the batch, while block *positions* are drawn per sample. This is
what I-JEPA does too, and it is what keeps the gathered targets stackable into
a single tensor per block.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class MaskConfig:
    """Masking hyperparameters.

    Defaults follow I-JEPA, rescaled for a 192-cell grid (I-JEPA uses 196).

    Parameters
    ----------
    n_target_blocks:
        How many separate regions the predictor must reconstruct.
    target_scale:
        Area of one target block as a fraction of the grid.
    target_aspect:
        Block aspect ratio as height/width = time/subcarrier. Values > 1 are
        tall-and-narrow (long in time, few subcarriers); < 1 is the reverse.
    context_scale:
        Area of the context block. Near 1.0 means "almost the whole grid,
        minus the targets", which is I-JEPA's setting.
    min_visible_cells:
        Resample the targets if the context would be left with fewer visible
        cells than this. Guards against the degenerate case where the targets
        happen to cover nearly everything.
    """

    n_target_blocks: int = 4
    target_scale: tuple[float, float] = (0.10, 0.20)
    target_aspect: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    context_aspect: tuple[float, float] = (1.0, 1.0)
    min_visible_cells: int = 16
    max_resample_tries: int = 20


@dataclass
class MaskBatch:
    """One sampled masking for a batch.

    Attributes
    ----------
    context_mask:
        ``(B, Hg, Wg)`` bool, ``True`` where the content is hidden from the
        context encoder. Pass straight to ``CSIEncoder.forward(x, mask=...)``.
    target_blocks:
        ``n_target_blocks`` tensors of shape ``(B, K_m)`` holding flat grid
        indices (``row * Wg + col``) of each block's cells. ``K_m`` varies
        between blocks but not within one.
    grid:
        ``(Hg, Wg)``.
    """

    context_mask: Tensor
    target_blocks: list[Tensor]
    grid: tuple[int, int]

    @property
    def n_blocks(self) -> int:
        return len(self.target_blocks)

    def to(self, device: torch.device | str) -> "MaskBatch":
        return MaskBatch(
            context_mask=self.context_mask.to(device),
            target_blocks=[t.to(device) for t in self.target_blocks],
            grid=self.grid,
        )


def _sample_block_size(
    grid: tuple[int, int],
    scale: tuple[float, float],
    aspect: tuple[float, float],
    generator: torch.Generator | None,
) -> tuple[int, int]:
    """Draw a (height, width) block size for the given area and aspect range."""
    gh, gw = grid
    n_cells = gh * gw

    def _uniform(lo: float, hi: float) -> float:
        if hi <= lo:
            return lo
        u = torch.rand(1, generator=generator).item()
        return lo + u * (hi - lo)

    area = _uniform(*scale) * n_cells
    ratio = _uniform(*aspect)  # height / width

    h = int(round(math.sqrt(area * ratio)))
    w = int(round(math.sqrt(area / ratio)))
    # Clamp into the grid; at least one cell on each axis.
    h = max(1, min(h, gh))
    w = max(1, min(w, gw))
    return h, w


def _sample_positions(
    batch_size: int,
    grid: tuple[int, int],
    block: tuple[int, int],
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Uniform top-left corners, one per batch element."""
    gh, gw = grid
    bh, bw = block
    top = torch.randint(0, gh - bh + 1, (batch_size,), generator=generator)
    left = torch.randint(0, gw - bw + 1, (batch_size,), generator=generator)
    return top, left


def _block_to_mask(
    batch_size: int,
    grid: tuple[int, int],
    block: tuple[int, int],
    top: Tensor,
    left: Tensor,
) -> Tensor:
    """(B, Hg, Wg) bool, True inside the block."""
    gh, gw = grid
    bh, bw = block
    rows = torch.arange(gh).view(1, gh, 1)
    cols = torch.arange(gw).view(1, 1, gw)
    t = top.view(-1, 1, 1)
    l = left.view(-1, 1, 1)
    inside_rows = (rows >= t) & (rows < t + bh)
    inside_cols = (cols >= l) & (cols < l + bw)
    return (inside_rows & inside_cols).expand(batch_size, gh, gw)


def _block_to_indices(
    grid: tuple[int, int],
    block: tuple[int, int],
    top: Tensor,
    left: Tensor,
) -> Tensor:
    """(B, bh*bw) flat grid indices of the block's cells."""
    _, gw = grid
    bh, bw = block
    dr = torch.arange(bh).view(1, bh, 1)
    dc = torch.arange(bw).view(1, 1, bw)
    rows = top.view(-1, 1, 1) + dr  # (B, bh, 1)
    cols = left.view(-1, 1, 1) + dc  # (B, 1, bw)
    flat = rows * gw + cols  # (B, bh, bw)
    return flat.reshape(top.shape[0], bh * bw)


class BlockMaskSampler:
    """Samples I-JEPA style context/target masks on a feature grid."""

    def __init__(self, cfg: MaskConfig | None = None) -> None:
        self.cfg = cfg or MaskConfig()

    def sample(
        self,
        batch_size: int,
        grid: tuple[int, int],
        generator: torch.Generator | None = None,
    ) -> MaskBatch:
        cfg = self.cfg
        gh, gw = grid

        for _ in range(cfg.max_resample_tries):
            # --- context block -------------------------------------------
            cblock = _sample_block_size(grid, cfg.context_scale, cfg.context_aspect, generator)
            ctop, cleft = _sample_positions(batch_size, grid, cblock, generator)
            in_context = _block_to_mask(batch_size, grid, cblock, ctop, cleft)

            # --- target blocks -------------------------------------------
            target_blocks: list[Tensor] = []
            union_targets = torch.zeros(batch_size, gh, gw, dtype=torch.bool)
            for _ in range(cfg.n_target_blocks):
                tblock = _sample_block_size(grid, cfg.target_scale, cfg.target_aspect, generator)
                ttop, tleft = _sample_positions(batch_size, grid, tblock, generator)
                union_targets |= _block_to_mask(batch_size, grid, tblock, ttop, tleft)
                target_blocks.append(_block_to_indices(grid, tblock, ttop, tleft))

            # Hidden = outside the context block, or inside any target block.
            context_mask = (~in_context) | union_targets
            visible = (~context_mask).sum(dim=(1, 2))
            if int(visible.min()) >= cfg.min_visible_cells:
                return MaskBatch(context_mask, target_blocks, grid)

        raise RuntimeError(
            f"could not leave {cfg.min_visible_cells} visible cells on a {gh}x{gw} grid "
            f"after {cfg.max_resample_tries} tries; loosen target_scale or "
            f"n_target_blocks in MaskConfig"
        )

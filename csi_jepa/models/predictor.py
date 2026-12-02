"""Lightweight predictor: context feature grid -> features at target positions.

I-JEPA's predictor is a narrow Transformer that takes the context tokens plus
one mask token per target position, and must output the target encoder's
feature at each of those positions. Position is the *only* thing that tells it
what to predict, which is what forces the encoder to produce representations
that are predictable across the grid.

A Transformer is used here rather than more convolutions on purpose: the
predictor has to map an arbitrary set of positions to an arbitrary other set,
and attention does that natively while a conv stack would be limited by its
receptive field. It is small -- by default half the encoder width and 3 blocks
-- because the representation should live in the encoder, not here.

Deviation from I-JEPA: all target blocks are predicted in one forward pass
rather than one pass per block. Mask tokens carry position only and no content,
so there is nothing for the blocks to leak to each other; this is just cheaper.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def sincos_2d_pos_embed(dim: int, grid: tuple[int, int]) -> Tensor:
    """Fixed 2D sine-cosine positional embedding, ``(1, Hg*Wg, dim)``.

    Half the channels encode the time index, half the subcarrier index.
    """
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4 for 2D sincos, got {dim}")
    gh, gw = grid
    half = dim // 2

    def _axis_embed(positions: Tensor, d: int) -> Tensor:
        omega = torch.arange(d // 2, dtype=torch.float32) / (d / 2.0)
        omega = 1.0 / (10000.0**omega)
        out = positions.flatten()[:, None].float() * omega[None, :]
        return torch.cat([out.sin(), out.cos()], dim=1)

    rows = torch.arange(gh).view(gh, 1).expand(gh, gw)
    cols = torch.arange(gw).view(1, gw).expand(gh, gw)
    emb = torch.cat([_axis_embed(rows, half), _axis_embed(cols, half)], dim=1)
    return emb.unsqueeze(0)  # (1, Hg*Wg, dim)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


@dataclass
class PredictorConfig:
    embed_dim: int = 256  # must match the encoder
    pred_dim: int = 128
    depth: int = 3
    heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0


class JEPAPredictor(nn.Module):
    """Predict target-encoder features at given grid positions."""

    def __init__(self, cfg: PredictorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PredictorConfig()
        c = self.cfg

        self.input_proj = nn.Linear(c.embed_dim, c.pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(c.pred_dim, c.heads, c.mlp_ratio, c.dropout) for _ in range(c.depth)]
        )
        self.norm = nn.LayerNorm(c.pred_dim)
        self.output_proj = nn.Linear(c.pred_dim, c.embed_dim)

        # Positional embeddings are cached per grid size, since the grid is
        # fixed for a given input resolution but we may see several.
        self._pos_cache: dict[tuple[int, int], Tensor] = {}

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _pos_embed(self, grid: tuple[int, int], device, dtype) -> Tensor:
        key = (grid[0], grid[1])
        if key not in self._pos_cache:
            self._pos_cache[key] = sincos_2d_pos_embed(self.cfg.pred_dim, grid)
        return self._pos_cache[key].to(device=device, dtype=dtype)

    def forward(
        self,
        context_feat: Tensor,
        context_mask: Tensor,
        target_blocks: list[Tensor],
    ) -> list[Tensor]:
        """
        Parameters
        ----------
        context_feat:
            ``(B, D, Hg, Wg)`` output of the context encoder. Hidden cells are
            already zero there; they are replaced by the learned mask token.
        context_mask:
            ``(B, Hg, Wg)`` bool, ``True`` where hidden.
        target_blocks:
            List of ``(B, K_m)`` flat grid indices, from :class:`MaskBatch`.

        Returns
        -------
        One ``(B, K_m, D)`` prediction tensor per target block.
        """
        b, d, gh, gw = context_feat.shape
        if d != self.cfg.embed_dim:
            raise ValueError(f"encoder dim {d} != predictor embed_dim {self.cfg.embed_dim}")
        if tuple(context_mask.shape) != (b, gh, gw):
            raise ValueError(
                f"context_mask {tuple(context_mask.shape)} does not match "
                f"feature grid {(b, gh, gw)}"
            )

        # (B, D, Hg, Wg) -> (B, N, D)
        tokens = context_feat.flatten(2).transpose(1, 2)
        tokens = self.input_proj(tokens)

        # Hidden positions carry no content: swap in the learned mask token so
        # the predictor can tell "hidden" from "genuinely zero activation".
        hidden = context_mask.flatten(1).unsqueeze(-1)  # (B, N, 1)
        tokens = torch.where(hidden, self.mask_token.to(tokens.dtype), tokens)

        tokens = tokens + self._pos_embed((gh, gw), tokens.device, tokens.dtype)

        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.output_proj(self.norm(tokens))  # (B, N, D)

        out: list[Tensor] = []
        for idx in target_blocks:
            # idx: (B, K) -> gather those tokens per batch element
            gather_idx = idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            out.append(torch.gather(tokens, dim=1, index=gather_idx))
        return out

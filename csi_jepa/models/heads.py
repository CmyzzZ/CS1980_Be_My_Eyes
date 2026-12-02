"""Classification heads on top of the CNN encoder's feature grid.

The encoder emits ``(B, D, Hg, Wg)``. Classification needs one vector per
sample, so the grid is pooled. Global average pooling is the default because
it is what linear-probe protocols in the SSL literature use: it has no
parameters of its own, so probe accuracy reflects the encoder's features
rather than the head's capacity.
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from .encoder import CSIEncoder

PoolKind = Literal["gap", "gap_max", "flatten"]


def pooled_dim(embed_dim: int, grid: tuple[int, int], pool: PoolKind) -> int:
    if pool == "gap":
        return embed_dim
    if pool == "gap_max":
        return embed_dim * 2
    if pool == "flatten":
        return embed_dim * grid[0] * grid[1]
    raise ValueError(f"unknown pool {pool!r}")


def pool_features(feat: Tensor, pool: PoolKind) -> Tensor:
    """(B, D, Hg, Wg) -> (B, pooled_dim)."""
    if pool == "gap":
        return feat.mean(dim=(2, 3))
    if pool == "gap_max":
        return torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)
    if pool == "flatten":
        return feat.flatten(1)
    raise ValueError(f"unknown pool {pool!r}")


class ClassifierHead(nn.Module):
    """Pool, optionally normalize, then one linear layer.

    ``use_bn`` inserts a non-affine BatchNorm1d before the linear layer. It
    often lifts linear-probe numbers by a point or two because it removes
    per-dimension scale differences the probe would otherwise have to undo,
    but it also adds a (batch-dependent) learned component, so it is off by
    default to keep the probe a clean read on the frozen features.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        grid: tuple[int, int],
        pool: PoolKind = "gap",
        use_bn: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pool = pool
        in_dim = pooled_dim(embed_dim, grid, pool)
        layers: list[nn.Module] = []
        if use_bn:
            layers.append(nn.BatchNorm1d(in_dim, affine=False))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

        nn.init.trunc_normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: Tensor) -> Tensor:
        return self.net(pool_features(feat, self.pool))


class EncoderClassifier(nn.Module):
    """Encoder + head, with the encoder optionally frozen.

    When ``freeze_encoder`` is set the encoder is put in eval mode, its
    parameters get ``requires_grad=False``, and :meth:`train` keeps it in eval
    so a later ``model.train()`` cannot silently unfreeze its normalization
    behaviour.
    """

    def __init__(
        self,
        encoder: CSIEncoder,
        num_classes: int,
        grid: tuple[int, int],
        pool: PoolKind = "gap",
        use_bn: bool = False,
        dropout: float = 0.0,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.head = ClassifierHead(
            encoder.embed_dim, num_classes, grid, pool=pool, use_bn=use_bn, dropout=dropout
        )
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True) -> "EncoderClassifier":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                feat = self.encoder(x)
        else:
            feat = self.encoder(x)
        return self.head(feat)

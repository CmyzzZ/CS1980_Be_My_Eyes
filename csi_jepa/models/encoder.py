"""CNN encoder producing a spatial feature map over (time x subcarrier).

The encoder maps a CSI map ``(B, C, T, F)`` to a grid of features
``(B, D, Hg, Wg)``. Keeping a grid -- rather than flattening into an MLP head
the way SenseFi's CNN-5 does -- is what makes JEPA possible: the predictor has
to produce a feature *at a specific location*, so the location must survive the
encoder.

Grid size for the UT-HAR input (1, 250, 90) with the default stride schedule:

    stem   (2,1)  250x90  -> 125x90
    stage1 (2,2)          ->  63x45
    stage2 (2,2)          ->  32x23
    stage3 (2,2)          ->  16x12   = 192 cells

192 cells is deliberately close to I-JEPA's 196 tokens. For reference,
SenseFi's CNN-5 trunk collapses the same input to 4x4 = 16 cells, which is far
too coarse to sample meaningful target blocks from.

Two choices here are specifically about making this work as a JEPA backbone:

**GroupNorm, not BatchNorm.** The target encoder is an EMA copy that runs in
eval mode on full inputs while the context encoder runs on masked inputs. With
BatchNorm the two see different activation statistics, the running buffers are
not EMA-updated the way weights are, and the batch coupling gives the loss a
trivial shortcut. GroupNorm is per-sample and sidesteps all three.

**Masking is plumbed through the encoder.** ``forward`` accepts a boolean mask
defined on the *output grid*. It is nearest-upsampled to the input, where
masked positions are replaced by a learned mask token, and re-applied after
every stage so a convolution cannot gradually leak masked content back in
across the block boundary. This is a cheap stand-in for SparK-style sparse
convolution: not as exact, but no extra dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm with a group count that always divides `channels`."""
    groups = max_groups
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualBlock(nn.Module):
    """Pre-activation residual block with GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.act = nn.GELU()

        needs_proj = stride != (1, 1) or in_ch != out_ch
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False) if needs_proj else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.shortcut(x)


@dataclass
class EncoderConfig:
    in_channels: int = 1
    stem_width: int = 32
    stem_kernel: tuple[int, int] = (7, 3)
    stem_stride: tuple[int, int] = (2, 1)
    widths: Sequence[int] = (64, 128, 256)
    depths: Sequence[int] = (2, 2, 2)
    strides: Sequence[tuple[int, int]] = ((2, 2), (2, 2), (2, 2))

    def __post_init__(self) -> None:
        if not (len(self.widths) == len(self.depths) == len(self.strides)):
            raise ValueError(
                f"widths/depths/strides must agree in length: "
                f"{len(self.widths)}/{len(self.depths)}/{len(self.strides)}"
            )


ENCODER_PRESETS: dict[str, EncoderConfig] = {
    # ~2.8M params. Default for real runs on the 4070.
    "base": EncoderConfig(),
    # ~0.7M params. Same grid, quarter width -- for fast iteration.
    "small": EncoderConfig(stem_width=16, widths=(32, 64, 128)),
    # ~45K params. For CPU smoke tests; keeps the architecture, not the capacity.
    "tiny": EncoderConfig(stem_width=8, widths=(8, 16, 32), depths=(1, 1, 1)),
}


class CSIEncoder(nn.Module):
    """CSI map -> spatial feature map.

    Parameters
    ----------
    cfg:
        Architecture. Use :data:`ENCODER_PRESETS` for the usual sizes.

    Notes
    -----
    ``forward(x)`` with no mask is the plain encoder, used for the target
    branch and for supervised baselines. ``forward(x, mask=...)`` is the
    context branch during JEPA pretraining.
    """

    def __init__(self, cfg: EncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EncoderConfig()

        kh, kw = self.cfg.stem_kernel
        self.stem = nn.Conv2d(
            self.cfg.in_channels,
            self.cfg.stem_width,
            kernel_size=self.cfg.stem_kernel,
            stride=self.cfg.stem_stride,
            padding=(kh // 2, kw // 2),
            bias=False,
        )

        stages: list[nn.Module] = []
        in_ch = self.cfg.stem_width
        for width, depth, stride in zip(self.cfg.widths, self.cfg.depths, self.cfg.strides):
            blocks = [ResidualBlock(in_ch, width, stride=stride)]
            blocks += [ResidualBlock(width, width) for _ in range(depth - 1)]
            stages.append(nn.Sequential(*blocks))
            in_ch = width
        self.stages = nn.ModuleList(stages)

        self.final_norm = _group_norm(in_ch)
        self.final_act = nn.GELU()
        self.embed_dim = in_ch

        # Learned fill for masked input positions. Per input channel, so it can
        # differ across antennas when antenna_layout="stacked".
        self.mask_token = nn.Parameter(torch.zeros(1, self.cfg.in_channels, 1, 1))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GroupNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # -- shape bookkeeping ------------------------------------------------

    def grid_size(self, input_hw: tuple[int, int]) -> tuple[int, int]:
        """Output grid (Hg, Wg) for an input of size (T, F), computed analytically."""
        h, w = input_hw
        kh, kw = self.cfg.stem_kernel
        ph, pw = kh // 2, kw // 2
        sh, sw = self.cfg.stem_stride
        h = (h + 2 * ph - kh) // sh + 1
        w = (w + 2 * pw - kw) // sw + 1
        for sh, sw in self.cfg.strides:
            # 3x3 conv, padding 1
            h = (h + 2 - 3) // sh + 1
            w = (w + 2 - 3) // sw + 1
        return h, w

    def stage_sizes(self, input_hw: tuple[int, int]) -> list[tuple[int, int]]:
        """Spatial size after every downsampling step, coarse last.

        ``[input, after stem, after stage 1, ..., after stage N]``. The MAE
        decoder walks this list backwards to upsample along exactly the path
        the encoder came down, so the two can never disagree about shape --
        the same reason :meth:`grid_size` exists rather than a hardcoded grid.
        """
        h, w = input_hw
        sizes = [(h, w)]
        kh, kw = self.cfg.stem_kernel
        ph, pw = kh // 2, kw // 2
        sh, sw = self.cfg.stem_stride
        h = (h + 2 * ph - kh) // sh + 1
        w = (w + 2 * pw - kw) // sw + 1
        sizes.append((h, w))
        for sh, sw in self.cfg.strides:
            h = (h + 2 - 3) // sh + 1
            w = (w + 2 - 3) // sw + 1
            sizes.append((h, w))
        return sizes

    # -- masking helpers --------------------------------------------------

    @staticmethod
    def _resize_mask(mask: Tensor, size: tuple[int, int], dtype: torch.dtype) -> Tensor:
        """Nearest-resample a (B, Hg, Wg) bool mask to `size` -> (B, 1, h, w).

        Returned in `dtype` so that multiplying it into an activation does not
        silently promote a bf16 activation back to fp32 under autocast.
        Interpolation itself runs in fp32: nearest on a half-precision tensor
        is exact anyway, but fp32 keeps the 0/1 values unambiguous.
        """
        m = mask.unsqueeze(1).float()
        if m.shape[-2:] != size:
            m = F.interpolate(m, size=size, mode="nearest")
        return m.to(dtype)

    # -- forward ----------------------------------------------------------

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Parameters
        ----------
        x:
            ``(B, C, T, F)`` CSI map.
        mask:
            Optional ``(B, Hg, Wg)`` boolean mask on the **output grid**,
            ``True`` where content must be hidden from the encoder. Hidden
            cells are zero in the returned map.

        Returns
        -------
        ``(B, D, Hg, Wg)`` feature map.
        """
        if mask is not None:
            expected = self.grid_size(tuple(x.shape[-2:]))
            if tuple(mask.shape[-2:]) != expected:
                raise ValueError(
                    f"mask grid {tuple(mask.shape[-2:])} does not match encoder "
                    f"grid {expected} for input {tuple(x.shape[-2:])}"
                )
            if mask.shape[0] != x.shape[0]:
                raise ValueError(f"mask batch {mask.shape[0]} != input batch {x.shape[0]}")

            # Replace hidden input positions with the learned mask token.
            m_in = self._resize_mask(mask, tuple(x.shape[-2:]), x.dtype)
            x = x * (1.0 - m_in) + self.mask_token.to(x.dtype) * m_in

        h = self.stem(x)
        if mask is not None:
            h = h * (1.0 - self._resize_mask(mask, tuple(h.shape[-2:]), h.dtype))

        for stage in self.stages:
            h = stage(h)
            if mask is not None:
                # Re-zero after every stage so convolutions cannot progressively
                # smear hidden content across the mask boundary.
                h = h * (1.0 - self._resize_mask(mask, tuple(h.shape[-2:]), h.dtype))

        h = self.final_act(self.final_norm(h))
        if mask is not None:
            h = h * (1.0 - self._resize_mask(mask, tuple(h.shape[-2:]), h.dtype))
        return h

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_encoder(preset: str = "base", **overrides) -> CSIEncoder:
    """Build an encoder from a preset name, with optional field overrides."""
    if preset not in ENCODER_PRESETS:
        raise KeyError(f"unknown preset {preset!r}; have {sorted(ENCODER_PRESETS)}")
    base = ENCODER_PRESETS[preset]
    cfg = EncoderConfig(**{**base.__dict__, **overrides})
    return CSIEncoder(cfg)

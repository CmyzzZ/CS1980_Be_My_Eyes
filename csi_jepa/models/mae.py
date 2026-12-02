"""MAE control for the CNN+JEPA comparison.

This is deliberately *not* a faithful port of ViT-MAE. It is the same CNN
encoder, the same mask sampler and the same training loop as
:mod:`csi_jepa.models.jepa`, with only the objective swapped: instead of
predicting the *latent features* an EMA target encoder produced at the hidden
positions, a lightweight convolutional decoder must reconstruct the *input
values* there.

That restriction is the whole point. If the MAE control were allowed its own
backbone, masking ratio and recipe, a difference in the final numbers would
tell us nothing about the objective -- it would tell us which of two whole
pipelines was tuned harder. This project has already watched that happen
twice: an unequal step budget, and then an untuned fine-tuning learning rate,
each flipped the sign of the headline result on identical weights. So
everything except the loss is held fixed, and the deviations that could not be
held fixed are listed here rather than left for a reader to discover.

Known deviations from ViT-MAE, and why
--------------------------------------
**Masked positions are filled, not dropped.** ViT-MAE's efficiency trick is to
drop masked patches from the encoder entirely. A convolution needs a complete
spatial grid, so masked cells are instead filled with a learned token and
re-zeroed after every stage -- exactly what the JEPA context branch already
does. The deviation is therefore *identical for both methods*, which is what
keeps the comparison fair even though neither matches its paper exactly.

**Mask ratio is JEPA's, not 75%.** The sampler is shared, so MAE sees the same
~57% hidden that the JEPA context encoder sees. MAE's published optimum is
75%, so this setting is not MAE's best -- it is the controlled one. Treat a
higher-ratio MAE run as a separate follow-up, not as part of this comparison.

**No positional embedding in the decoder.** ViT-MAE needs one because
attention is permutation invariant. Convolutions are not: position is carried
by the spatial layout itself. A learned mask token *is* inserted at hidden
cells, because without it the decoder cannot tell "hidden" from "the encoder
output happened to be zero here".

Reading the diagnostics
-----------------------
The metrics CSV keeps JEPA's column names so the two runs can be diffed
directly, but two of those columns do not mean the same thing and must not be
compared across objectives:

``target_std``
    Spread of the reconstruction *targets* at hidden positions -- fixed input
    data, so this is near-constant for the whole run (and near 1.0 when
    ``norm_target`` is on). That is correct, not a bug, and it is the clearest
    statement of the structural difference between the two methods: **MAE
    cannot collapse, because its targets do not move.** JEPA's targets come
    from an encoder that is itself being trained, which is why JEPA needs the
    collapse guardrails at all.
``pred_std``
    Spread of the decoder's output at hidden positions, in input units. If
    this falls toward zero while ``target_std`` holds, the decoder has given
    up and is emitting the per-cell mean -- MAE's analogue of failure.
``cos_to_mean``
    Measured on the encoder feature map, LayerNorm'd per cell, over *visible*
    cells only (hidden cells are zeroed by the encoder, so they carry no
    signal). This is the one diagnostic comparable in spirit to JEPA's: it
    asks whether the representation is degenerating.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .encoder import CSIEncoder, EncoderConfig, _group_norm
from .masking import MaskBatch

LossKind = Literal["l2", "l1", "smooth_l1"]

# (input_hw, grid, device) -> (flat cell id per input position, count per cell)
_CELL_INDEX_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def _cell_index(
    input_hw: tuple[int, int], grid: tuple[int, int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Which grid cell each input position belongs to, plus cells' sizes.

    The partition is read out of ``F.interpolate(..., mode="nearest")`` itself
    rather than recomputed from index arithmetic, so the cells used to
    standardize reconstruction targets are *by construction* the cells the
    mask is upsampled with. Writing the arithmetic a second time is how the
    two drift apart: ``adaptive_avg_pool2d`` looks like the natural tool here
    and is subtly wrong, because its cell boundaries are floor/ceil of a
    fractional stride while nearest-upsampling's are pure floor.

    Cached because the shapes are fixed for a whole run.
    """
    key = (input_hw, grid, str(device))
    cached = _CELL_INDEX_CACHE.get(key)
    if cached is None:
        hg, wg = grid
        ids = torch.arange(hg * wg, dtype=torch.float32, device=device).reshape(1, 1, hg, wg)
        flat = F.interpolate(ids, size=input_hw, mode="nearest").reshape(-1).round().long()
        counts = torch.zeros(hg * wg, device=device).index_add_(
            0, flat, torch.ones(flat.numel(), device=device)
        )
        cached = (flat, counts.clamp_min(1.0))
        _CELL_INDEX_CACHE[key] = cached
    return cached


@dataclass
class MaeConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder_width: int = 256
    # Depth 2 at width 256 puts the decoder at 0.666M parameters against the
    # JEPA predictor's 0.661M -- 1.01x, so capacity is not a confound.
    decoder_depth: int = 2  # convolutions per upsampling step
    decoder_min_width: int = 32
    # Per-cell target standardization, MAE's `norm_pix_loss`. Defined over the
    # same grid cells the mask lives on, so "one patch" means the same thing
    # to the target normalization and to the masking.
    norm_target: bool = True
    loss: LossKind = "l2"
    smooth_l1_beta: float = 1.0


class MaeDecoder(nn.Module):
    """Feature map -> input reconstruction, upsampling along the encoder's path.

    Target sizes are supplied at ``forward`` time rather than baked in, so one
    decoder works for the raw ``(250, 90)`` input and for any STFT grid.
    """

    def __init__(self, cfg: MaeConfig, embed_dim: int, n_steps: int) -> None:
        super().__init__()
        self.cfg = cfg

        widths = [
            max(cfg.decoder_min_width, cfg.decoder_width // (2 ** i))
            for i in range(1, n_steps + 1)
        ]

        # Learned fill for hidden cells. The encoder zeroes them, so without
        # this the decoder could not tell whether a zero means "hidden" or
        # "this feature is genuinely off here".
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim, 1, 1))

        self.in_proj = nn.Conv2d(embed_dim, cfg.decoder_width, 1, bias=False)

        blocks: list[nn.Module] = []
        in_ch = cfg.decoder_width
        for width in widths:
            convs: list[nn.Module] = []
            for i in range(max(1, cfg.decoder_depth)):
                src = in_ch if i == 0 else width
                convs += [
                    _group_norm(src),
                    nn.GELU(),
                    nn.Conv2d(src, width, 3, padding=1, bias=False),
                ]
            blocks.append(nn.Sequential(*convs))
            in_ch = width
        self.blocks = nn.ModuleList(blocks)

        self.out_norm = _group_norm(in_ch)
        self.out_act = nn.GELU()
        self.out_proj = nn.Conv2d(in_ch, cfg.encoder.in_channels, 1)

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

    def forward(self, feat: Tensor, mask: Tensor, sizes: list[tuple[int, int]]) -> Tensor:
        """
        Parameters
        ----------
        feat:
            ``(B, D, Hg, Wg)`` encoder output, hidden cells already zeroed.
        mask:
            ``(B, Hg, Wg)`` bool, ``True`` where hidden.
        sizes:
            Target spatial sizes, coarse to fine, one per upsampling step; the
            last is the input size. ``len(sizes)`` must equal the number of
            blocks.
        """
        if len(sizes) != len(self.blocks):
            raise ValueError(
                f"decoder has {len(self.blocks)} upsampling steps but got "
                f"{len(sizes)} target sizes"
            )
        m = mask.unsqueeze(1).to(feat.dtype)
        h = feat * (1.0 - m) + self.mask_token.to(feat.dtype) * m
        h = self.in_proj(h)
        for block, size in zip(self.blocks, sizes):
            if tuple(h.shape[-2:]) != tuple(size):
                h = F.interpolate(h, size=tuple(size), mode="nearest")
            h = block(h)
        return self.out_proj(self.out_act(self.out_norm(h)))


class CSIMae(nn.Module):
    """Masked autoencoder on the CSI encoder. Drop-in for :class:`CSIJepa`.

    Exposes the same surface the pretraining loop uses -- ``forward(x, masks)``
    returning the same dict keys, ``update_target``, ``trainable_parameters``,
    ``num_parameters`` -- so neither the loop nor the evaluation code needs an
    objective-specific branch. ``target_encoder`` is an alias for the single
    encoder, so a checkpoint written by this model loads under either
    ``eval.encoder_source``.
    """

    def __init__(self, cfg: MaeConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MaeConfig()
        self.context_encoder = CSIEncoder(self.cfg.encoder)
        n_steps = 1 + len(self.cfg.encoder.strides)
        self.decoder = MaeDecoder(self.cfg, self.context_encoder.embed_dim, n_steps)

    @property
    def target_encoder(self) -> CSIEncoder:
        """The same encoder. MAE has no EMA copy; this keeps the checkpoint
        layout identical to JEPA's so evaluation needs no special case.

        A plain property, not a registered submodule, so it cannot
        double-count parameters.
        """
        return self.context_encoder

    @property
    def predictor(self) -> MaeDecoder:
        """The decoder, under the name the pretraining loop checkpoints.

        Same reasoning as :attr:`target_encoder`: keeping one checkpoint
        layout means the loop and the loader need no objective-specific
        branch, and a JEPA checkpoint and an MAE checkpoint stay
        interchangeable at the file level.
        """
        return self.decoder

    def update_target(self, momentum: float) -> None:
        """No-op. MAE has no EMA target; the loop calls this unconditionally."""
        return None

    # -- targets and loss -------------------------------------------------

    @staticmethod
    def _per_cell_standardize(x: Tensor, grid: tuple[int, int]) -> Tensor:
        """Standardize within each grid cell, per channel (MAE's norm_pix_loss).

        Cells are the masking granularity, so one "patch" means the same thing
        to the target normalization and to the mask -- see :func:`_cell_index`
        for why that equality has to be constructed rather than assumed.
        """
        b, c = x.shape[0], x.shape[1]
        n_cells = grid[0] * grid[1]
        idx, counts = _cell_index(tuple(x.shape[-2:]), grid, x.device)

        flat = x.reshape(b, c, -1)
        zeros = torch.zeros(b, c, n_cells, device=x.device, dtype=x.dtype)
        total = zeros.index_add(2, idx, flat)
        total_sq = zeros.index_add(2, idx, flat * flat)
        mu = total / counts
        sd = (total_sq / counts - mu * mu).clamp_min(0.0).sqrt()

        mu_up = mu.index_select(2, idx).reshape_as(x)
        sd_up = sd.index_select(2, idx).reshape_as(x)
        return (x - mu_up) / (sd_up + 1e-6)

    def _elementwise(self, diff: Tensor) -> Tensor:
        kind = self.cfg.loss
        if kind == "l2":
            return diff * diff
        if kind == "l1":
            return diff.abs()
        if kind == "smooth_l1":
            beta = self.cfg.smooth_l1_beta
            a = diff.abs()
            return torch.where(a < beta, 0.5 * diff * diff / beta, a - 0.5 * beta)
        raise ValueError(f"unknown loss {kind!r}")

    # -- forward ----------------------------------------------------------

    def forward(self, x: Tensor, masks: MaskBatch) -> dict[str, Tensor]:
        """One MAE step. Returns ``loss`` plus the diagnostics JEPA reports."""
        input_hw = tuple(x.shape[-2:])
        sizes = self.context_encoder.stage_sizes(input_hw)
        grid = sizes[-1]
        # Walk the encoder's path backwards, skipping the grid we start from.
        up_sizes = list(reversed(sizes[:-1]))

        feat = self.context_encoder(x, mask=masks.context_mask)
        recon = self.decoder(feat, masks.context_mask, up_sizes)

        with torch.no_grad():
            target = x.float()
            if self.cfg.norm_target:
                target = self._per_cell_standardize(target, grid)

        # Reduce in fp32: a masked sum over ~3e6 elements loses too much in bf16.
        m = masks.context_mask.unsqueeze(1).float()
        if tuple(m.shape[-2:]) != input_hw:
            m = F.interpolate(m, size=input_hw, mode="nearest")
        per_elem = self._elementwise(recon.float() - target)
        denom = (m.sum() * x.shape[1]).clamp_min(1.0)
        loss = (per_elem * m).sum() / denom

        with torch.no_grad():
            sel = m.expand_as(target).bool()
            tgt_vals = target[sel]
            pred_vals = recon.float()[sel]

            # Collapse check on the representation itself, over visible cells
            # only -- the encoder zeroes the hidden ones.
            tokens = feat.flatten(2).transpose(1, 2).float()
            tokens = F.layer_norm(tokens, (tokens.shape[-1],))
            visible = (~masks.context_mask).flatten(1)
            vis_tokens = tokens[visible]
            cos = F.cosine_similarity(
                vis_tokens, vis_tokens.mean(dim=0, keepdim=True).expand_as(vis_tokens), dim=-1
            ).mean()

            diagnostics = {
                "target_std": tgt_vals.std(),
                "pred_std": pred_vals.std(),
                "target_cos_to_mean": cos,
                "visible_frac": (~masks.context_mask).float().mean(),
            }

        return {"loss": loss, **diagnostics}

    # -- helpers ----------------------------------------------------------

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_parameters(self) -> dict[str, int]:
        return {
            "context_encoder": sum(p.numel() for p in self.context_encoder.parameters()),
            # Reported under the key the loop prints as "predictor" so the two
            # objectives produce the same console layout.
            "predictor": sum(p.numel() for p in self.decoder.parameters()),
            "target_encoder_frozen": 0,
        }

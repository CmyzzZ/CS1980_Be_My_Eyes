"""CNN + JEPA: context encoder, EMA target encoder, predictor, latent loss.

The objective, in one paragraph. A CSI map goes to two encoders. The *context*
encoder sees it with several blocks hidden and is trained. The *target*
encoder sees the whole thing, produces no gradient, and its weights are an
exponential moving average of the context encoder's. A small predictor then
has to guess, from the context representation alone plus a position, what the
target encoder produced at each hidden position. Loss is computed between
those two sets of **features** -- never against raw CSI. That is the
difference from MAE: MAE must reconstruct every sample value, including noise
and sensor artifacts, while JEPA only has to agree in representation space and
is free to discard what is unpredictable.

Why this does not collapse to "output a constant everywhere", which would make
the loss zero:

* the target encoder gets no gradient, so the loss cannot push *it* toward a
  constant -- it only follows the context encoder, and with a lag;
* target features are LayerNorm'd per token before the loss, which removes the
  constant-offset and uniform-scaling escape routes;
* the predictor is deliberately weak, so the only way to make its job easy is
  for the encoder to produce genuinely position-predictable structure.

These are safeguards, not guarantees. :meth:`CSIJepa.forward` returns
collapse diagnostics with every step and the pretraining loop should watch
them.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .encoder import CSIEncoder, EncoderConfig
from .masking import MaskBatch
from .predictor import JEPAPredictor, PredictorConfig

LossKind = Literal["smooth_l1", "l2", "l1"]


@dataclass
class JepaConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    ema_base: float = 0.996
    ema_final: float = 1.0
    loss: LossKind = "smooth_l1"
    smooth_l1_beta: float = 1.0
    normalize_targets: bool = True

    def __post_init__(self) -> None:
        # The predictor reads the encoder's output width; keep them in step so
        # a preset change cannot silently desynchronize them.
        enc_dim = self.encoder.widths[-1]
        if self.predictor.embed_dim != enc_dim:
            self.predictor = PredictorConfig(
                **{**self.predictor.__dict__, "embed_dim": enc_dim}
            )


def momentum_at(step: int, total_steps: int, base: float, final: float) -> float:
    """Linear EMA momentum schedule, as in I-JEPA (0.996 -> 1.0).

    Starting lower lets the target track the fast early changes in the context
    encoder; ending at 1.0 freezes the target so late training has a stable
    objective instead of a moving one.
    """
    if total_steps <= 1:
        return final
    frac = min(max(step / (total_steps - 1), 0.0), 1.0)
    return base + (final - base) * frac


class CSIJepa(nn.Module):
    def __init__(self, cfg: JepaConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or JepaConfig()

        self.context_encoder = CSIEncoder(self.cfg.encoder)
        self.predictor = JEPAPredictor(self.cfg.predictor)

        # Target encoder: a frozen copy that is only ever moved by EMA.
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

    # -- keep the target encoder frozen ----------------------------------

    def train(self, mode: bool = True) -> "CSIJepa":
        """Standard train()/eval(), except the target encoder stays in eval.

        Without this override, ``model.train()`` would flip the target encoder
        back to train mode, which is a classic silent bug in EMA setups.
        """
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """target <- m * target + (1 - m) * context, for parameters and buffers."""
        for tgt, src in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            tgt.mul_(momentum).add_(src.detach(), alpha=1.0 - momentum)
        for tgt, src in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            tgt.copy_(src)

    # -- loss -------------------------------------------------------------

    def _loss(self, pred: Tensor, target: Tensor) -> Tensor:
        kind = self.cfg.loss
        if kind == "smooth_l1":
            return F.smooth_l1_loss(pred, target, beta=self.cfg.smooth_l1_beta)
        if kind == "l2":
            return F.mse_loss(pred, target)
        if kind == "l1":
            return F.l1_loss(pred, target)
        raise ValueError(f"unknown loss {kind!r}")

    # -- forward ----------------------------------------------------------

    def forward(self, x: Tensor, masks: MaskBatch) -> dict[str, Tensor]:
        """One JEPA step.

        Returns a dict with ``loss`` plus detached diagnostics. The caller
        does the backward pass and the EMA update.
        """
        # --- target branch: full input, no gradient ----------------------
        with torch.no_grad():
            target_map = self.target_encoder(x)  # (B, D, Hg, Wg)
            target_tokens = target_map.flatten(2).transpose(1, 2)  # (B, N, D)
            if self.cfg.normalize_targets:
                target_tokens = F.layer_norm(target_tokens, (target_tokens.shape[-1],))
            targets = [
                torch.gather(
                    target_tokens, 1, idx.unsqueeze(-1).expand(-1, -1, target_tokens.shape[-1])
                )
                for idx in masks.target_blocks
            ]

        # --- context branch: masked input, trained -----------------------
        context_map = self.context_encoder(x, mask=masks.context_mask)
        preds = self.predictor(context_map, masks.context_mask, masks.target_blocks)

        total = x.new_zeros(())
        for pred, tgt in zip(preds, targets):
            total = total + self._loss(pred, tgt.to(pred.dtype))
        loss = total / max(len(preds), 1)

        with torch.no_grad():
            all_t = torch.cat([t.flatten(0, 1).float() for t in targets], dim=0)
            all_p = torch.cat([p.flatten(0, 1).float() for p in preds], dim=0)
            diagnostics = {
                # Mean per-dimension std across all target tokens. Falls toward
                # zero if the encoder collapses to a constant representation.
                "target_std": all_t.std(dim=0).mean(),
                "pred_std": all_p.std(dim=0).mean(),
                # Cosine similarity between target tokens and their batch mean.
                # Approaches 1.0 under collapse.
                "target_cos_to_mean": F.cosine_similarity(
                    all_t, all_t.mean(dim=0, keepdim=True).expand_as(all_t), dim=-1
                ).mean(),
                "visible_frac": (~masks.context_mask).float().mean(),
            }

        return {"loss": loss, **diagnostics}

    # -- helpers ----------------------------------------------------------

    def trainable_parameters(self):
        """Context encoder + predictor. The target encoder is excluded."""
        return [p for p in self.parameters() if p.requires_grad]

    def num_parameters(self) -> dict[str, int]:
        return {
            "context_encoder": sum(p.numel() for p in self.context_encoder.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "target_encoder_frozen": sum(p.numel() for p in self.target_encoder.parameters()),
        }

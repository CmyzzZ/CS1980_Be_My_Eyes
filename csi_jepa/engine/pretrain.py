"""JEPA pretraining loop.

Writes everything a run needs to be reproduced and inspected into
``<out_dir>/<run name>/``:

    config.yaml     the fully resolved config, overrides included
    metrics.csv     one row per epoch
    ckpt_last.pt    latest checkpoint (both encoders, predictor, optimizer)
    ckpt_ep*.pt     periodic snapshots

The loop watches for representation collapse on every epoch. Collapse makes
the loss fall faster than real learning does, so a falling loss on its own is
not evidence that pretraining worked -- ``target_std`` and ``cos_to_mean``
in metrics.csv are what to read.
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import Config
from .common import build_datasets, encoder_config
from ..models import (
    BlockMaskSampler,
    CSIJepa,
    CSIMae,
    MaeConfig,
    EncoderConfig,
    JepaConfig,
    MaskConfig,
    PredictorConfig,
    momentum_at,
)
from ..models.encoder import ENCODER_PRESETS
from ..utils import PROJECT_ROOT, pick_device, set_seed

CSV_COLUMNS = [
    "epoch",
    "step",
    "loss",
    "target_std",
    "pred_std",
    "cos_to_mean",
    "visible_frac",
    "lr",
    "ema_momentum",
    "grad_norm",
    "epoch_time_s",
    "samples_per_s",
]


def _lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    """Linear warmup then cosine decay, evaluated per optimizer step."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_model(cfg: Config, in_channels: int) -> CSIJepa | CSIMae:
    """JEPA or MAE on the *same* encoder config.

    Both objectives read ``encoder_config``, so the backbone, the input layout
    and the stride schedule are identical by construction rather than by
    matching two config files by hand.
    """
    enc_cfg = encoder_config(cfg, in_channels)

    if cfg.model.objective == "mae":
        return CSIMae(
            MaeConfig(
                encoder=enc_cfg,
                decoder_width=cfg.model.mae_decoder_width,
                decoder_depth=cfg.model.mae_decoder_depth,
                norm_target=cfg.model.mae_norm_target,
                loss=cfg.model.mae_loss,
            )
        )
    if cfg.model.objective != "jepa":
        raise ValueError(
            f"model.objective must be 'jepa' or 'mae', got {cfg.model.objective!r}"
        )

    pred_cfg = PredictorConfig(
        embed_dim=enc_cfg.widths[-1],
        pred_dim=cfg.model.pred_dim,
        depth=cfg.model.pred_depth,
        heads=cfg.model.pred_heads,
    )
    return CSIJepa(
        JepaConfig(
            encoder=enc_cfg,
            predictor=pred_cfg,
            ema_base=cfg.model.ema_base,
            ema_final=cfg.model.ema_final,
            loss=cfg.model.loss,
            normalize_targets=cfg.model.normalize_targets,
        )
    )




def pretrain(cfg: Config) -> Path:
    """Run JEPA pretraining. Returns the run directory."""
    set_seed(cfg.run.seed)
    device = pick_device(cfg.run.device)

    out_dir = Path(cfg.run.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    run_dir = out_dir / cfg.run.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")

    datasets, _, map_shape, _ = build_datasets(cfg, pretrain=True)
    train_set = datasets["train"]
    loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=cfg.train.num_workers > 0,
    )

    model = _build_model(cfg, map_shape[0]).to(device).train()
    grid = model.context_encoder.grid_size(map_shape[1:])
    sampler = BlockMaskSampler(MaskConfig(**asdict(cfg.mask)))

    opt = torch.optim.AdamW(
        model.trainable_parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.train.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"
    # bf16 has fp32's exponent range, so it needs no loss scaling; fp16 does.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)

    steps_per_epoch = len(loader)
    if cfg.train.limit_batches is not None:
        steps_per_epoch = min(steps_per_epoch, cfg.train.limit_batches)
    total_steps = steps_per_epoch * cfg.train.epochs
    warmup_steps = steps_per_epoch * cfg.train.warmup_epochs

    counts = model.num_parameters()
    print(f"run dir        : {run_dir}")
    print(f"device         : {device}")
    print(f"dataset        : {cfg.data.dataset}  {len(train_set)} unlabeled samples")
    print(f"input / grid   : {map_shape} -> {grid[0]}x{grid[1]} = {grid[0] * grid[1]} cells")
    side = "decoder" if cfg.model.objective == "mae" else "predictor"
    print(f"objective      : {cfg.model.objective}")
    print(f"encoder        : {cfg.model.encoder}  {counts['context_encoder'] / 1e6:.3f}M trainable")
    print(f"{side:<15}: {counts['predictor'] / 1e6:.3f}M")
    print(f"amp            : {cfg.train.amp if use_amp else 'off'}")
    print(f"schedule       : {cfg.train.epochs} epochs x {steps_per_epoch} steps = {total_steps}")
    print()

    csv_path = run_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(CSV_COLUMNS)

    global_step = 0
    for epoch in range(cfg.train.epochs):
        epoch_start = time.time()
        sums = {k: 0.0 for k in ("loss", "target_std", "pred_std", "cos_to_mean",
                                 "visible_frac", "grad_norm")}
        n_batches = 0

        for batch_idx, x in enumerate(loader):
            if cfg.train.limit_batches is not None and batch_idx >= cfg.train.limit_batches:
                break

            x = x.to(device, non_blocking=True)
            masks = sampler.sample(x.shape[0], grid).to(device)

            lr = _lr_at(global_step, total_steps, warmup_steps, cfg.train.lr, cfg.train.min_lr)
            for group in opt.param_groups:
                group["lr"] = lr

            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x, masks)
            loss = out["loss"]

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.trainable_parameters(), cfg.train.grad_clip
                )
            else:
                grad_norm = torch.zeros((), device=device)
            scaler.step(opt)
            scaler.update()

            momentum = momentum_at(global_step, total_steps, cfg.model.ema_base, cfg.model.ema_final)
            model.update_target(momentum)

            sums["loss"] += loss.item()
            sums["target_std"] += out["target_std"].item()
            sums["pred_std"] += out["pred_std"].item()
            sums["cos_to_mean"] += out["target_cos_to_mean"].item()
            sums["visible_frac"] += out["visible_frac"].item()
            sums["grad_norm"] += float(grad_norm)
            n_batches += 1
            global_step += 1

            if cfg.train.log_every and global_step % cfg.train.log_every == 0:
                print(
                    f"  ep {epoch + 1:>3}/{cfg.train.epochs}  step {global_step:>6}/{total_steps}  "
                    f"loss {loss.item():.4f}  tgt_std {out['target_std'].item():.3f}  "
                    f"cos {out['target_cos_to_mean'].item():.3f}  lr {lr:.2e}  m {momentum:.4f}"
                )

        elapsed = time.time() - epoch_start
        avg = {k: v / max(n_batches, 1) for k, v in sums.items()}
        samples_per_s = n_batches * cfg.train.batch_size / max(elapsed, 1e-9)

        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(
                [
                    epoch + 1,
                    global_step,
                    f"{avg['loss']:.6f}",
                    f"{avg['target_std']:.6f}",
                    f"{avg['pred_std']:.6f}",
                    f"{avg['cos_to_mean']:.6f}",
                    f"{avg['visible_frac']:.6f}",
                    f"{lr:.8f}",
                    f"{momentum:.6f}",
                    f"{avg['grad_norm']:.6f}",
                    f"{elapsed:.2f}",
                    f"{samples_per_s:.1f}",
                ]
            )

        print(
            f"epoch {epoch + 1:>3}/{cfg.train.epochs}  loss {avg['loss']:.4f}  "
            f"tgt_std {avg['target_std']:.3f}  cos {avg['cos_to_mean']:.3f}  "
            f"{elapsed:.1f}s  {samples_per_s:.0f} samp/s"
        )

        collapse_risk = (
            avg["target_std"] < 0.01 or avg["cos_to_mean"] > 0.99
            if cfg.model.objective == "jepa"
            # MAE targets are fixed input values and cannot collapse, so only
            # the representation diagnostic applies.
            else avg["cos_to_mean"] > 0.99
        )
        if collapse_risk:
            print(
                f"\n  WARNING: representation looks collapsed at epoch {epoch + 1} "
                f"(target_std={avg['target_std']:.4f}, cos_to_mean={avg['cos_to_mean']:.4f}). "
                f"The loss will keep falling but the features are degenerate. "
                f"Try a lower lr, a lower ema_base, or fewer/smaller target blocks.\n"
            )

        is_last = epoch + 1 == cfg.train.epochs
        if is_last or (cfg.train.ckpt_every and (epoch + 1) % cfg.train.ckpt_every == 0):
            ckpt = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "config": cfg.to_dict(),
                "context_encoder": model.context_encoder.state_dict(),
                "target_encoder": model.target_encoder.state_dict(),
                "predictor": model.predictor.state_dict(),
                "optimizer": opt.state_dict(),
            }
            torch.save(ckpt, run_dir / "ckpt_last.pt")
            if not is_last:
                torch.save(ckpt, run_dir / f"ckpt_ep{epoch + 1:04d}.pt")

    print(f"\ndone. metrics -> {csv_path}")
    print(f"      weights -> {run_dir / 'ckpt_last.pt'}")
    return run_dir

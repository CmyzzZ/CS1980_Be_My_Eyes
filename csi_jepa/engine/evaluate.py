"""Downstream evaluation: linear probe, fine-tuning, and a scratch baseline.

Protocol notes that matter for the numbers being honest:

* **Model selection uses the validation split, never the test split.** The
  reported test accuracy is the one at the best-validation epoch, not the best
  test epoch. SenseFi folds val into test and has no held-out validation at
  all; we keep UT-HAR's 496-sample val split separate for exactly this.
* **``scratch`` shares the fine-tuning recipe exactly** -- same architecture,
  epochs, batch size, schedule, augmentation. Only the initialization differs,
  so the gap is attributable to pretraining and nothing else.
* **Macro-F1 and balanced accuracy are reported alongside accuracy.** UT-HAR's
  training classes range from 243 to 1172 samples; plain accuracy over-rewards
  the majority classes.
"""
from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from ..config import Config
from .common import build_datasets, encoder_config
from ..models import CSIEncoder, EncoderConfig
from ..models.encoder import ENCODER_PRESETS
from ..models.heads import ClassifierHead, EncoderClassifier, pool_features
from ..utils import PROJECT_ROOT, pick_device, set_seed

PROTOCOLS = ("linear_probe", "finetune", "scratch")

RESULT_COLUMNS = [
    "timestamp",
    "run_name",
    "dataset",
    "protocol",
    "encoder",
    "encoder_source",
    "checkpoint",
    "label_fraction",
    "n_train",
    "seed",
    "epochs",
    "total_steps",
    "lr",
    "best_epoch",
    "val_acc",
    "test_acc",
    "test_macro_f1",
    "test_balanced_acc",
    "train_time_s",
    "params_M",
    "device",
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------




def load_pretrained_encoder(cfg: Config, device: torch.device, in_channels: int) -> CSIEncoder:
    """Build an encoder and load weights from a pretraining checkpoint."""
    if not cfg.eval.checkpoint:
        raise ValueError("eval.checkpoint is required for linear_probe and finetune")
    ckpt_path = Path(cfg.eval.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    key = {"target": "target_encoder", "context": "context_encoder"}.get(cfg.eval.encoder_source)
    if key is None:
        raise ValueError(f"eval.encoder_source must be 'target' or 'context'")
    if key not in ckpt:
        raise KeyError(f"{key!r} not in checkpoint; has {sorted(ckpt)}")

    encoder = CSIEncoder(encoder_config(cfg, in_channels))
    missing, unexpected = encoder.load_state_dict(ckpt[key], strict=True)
    return encoder.to(device)


def stratified_subset(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Indices of a class-balanced random subset, at least one sample per class."""
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        n = max(1, int(round(len(idx) * fraction)))
        keep.append(rng.choice(idx, size=n, replace=False))
    out = np.concatenate(keep)
    out.sort()
    return out


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    p = np.concatenate(preds)
    t = np.concatenate(trues)
    return {
        "acc": float((p == t).mean()),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(t, p)),
    }


def _lr_at(step: int, total: int, warmup: int, base: float, min_lr: float) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    prog = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    return min_lr + 0.5 * (base - min_lr) * (1.0 + math.cos(math.pi * prog))


def _schedule(cfg: Config, steps_per_epoch: int) -> tuple[int, int, int]:
    """Resolve (epochs, warmup_epochs, val_every) for this label fraction.

    ``eval.min_steps`` raises the epoch count by an integer factor until the
    run gets at least that many optimizer steps, so every label fraction is
    trained on a comparable budget. ``warmup_epochs`` is scaled by the same
    factor to keep warmup at a constant fraction of training.

    ``val_every`` caps validation at roughly 100 passes per run. Without it,
    scaling epochs up 15x at 1% labels would also run validation 15x more
    often -- and validation, not training, dominates wall time there.
    """
    epochs = cfg.eval.epochs
    warmup_epochs = cfg.eval.warmup_epochs
    if cfg.eval.min_steps > 0:
        planned = steps_per_epoch * epochs
        if planned < cfg.eval.min_steps:
            factor = math.ceil(cfg.eval.min_steps / max(planned, 1))
            epochs *= factor
            warmup_epochs *= factor
    return epochs, warmup_epochs, max(1, epochs // 100)


# --------------------------------------------------------------------------
# linear probe on cached features
# --------------------------------------------------------------------------


@torch.no_grad()
def _extract_features(
    encoder: CSIEncoder, loader: DataLoader, device: torch.device, pool: str
) -> tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for x, y in loader:
        f = encoder(x.to(device, non_blocking=True))
        feats.append(pool_features(f, pool).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def _run_linear_probe(
    cfg: Config, encoder: CSIEncoder, loaders: dict, device: torch.device,
    map_shape: tuple[int, int, int], n_classes: int
) -> dict:
    """Train a linear layer on frozen features.

    Features are extracted once and cached. That is exact rather than an
    approximation *because the pipeline applies no train-time augmentation* --
    a frozen encoder on a fixed input always returns the same vector. If
    augmentation is added later this must go back to re-encoding every epoch.
    """
    pool = cfg.eval.pool
    cached = {
        split: _extract_features(encoder, loaders[split], device, pool)
        for split in ("train", "val", "test")
    }
    feat_dim = cached["train"][0].shape[1]
    print(f"    cached features: {feat_dim}-d  "
          f"train {len(cached['train'][0])} / val {len(cached['val'][0])} / test {len(cached['test'][0])}")

    grid = encoder.grid_size(map_shape[1:])
    head = ClassifierHead(
        encoder.embed_dim, n_classes, grid, pool=pool,
        use_bn=cfg.eval.head_bn, dropout=cfg.eval.dropout,
    ).to(device)
    # Features are already pooled, so bypass the head's pooling step.
    linear = head.net.to(device)

    opt = torch.optim.AdamW(
        linear.parameters(), lr=cfg.eval.lr_linear_probe, weight_decay=cfg.eval.weight_decay
    )
    xtr, ytr = cached["train"][0].to(device), cached["train"][1].to(device)
    n = len(xtr)
    bs = min(cfg.eval.batch_size, n)
    steps_per_epoch = max(1, n // bs)
    epochs, warmup_epochs, val_every = _schedule(cfg, steps_per_epoch)
    total_steps = steps_per_epoch * epochs
    warmup = steps_per_epoch * warmup_epochs
    print(f"    schedule: {epochs} epochs x {steps_per_epoch} steps = {total_steps} steps")

    best = {"val_acc": -1.0, "epoch": 0, "state": None}
    step = 0
    t0 = time.time()
    generator = torch.Generator(device="cpu").manual_seed(cfg.run.seed)

    for epoch in range(epochs):
        linear.train()
        perm = torch.randperm(n, generator=generator).to(device)
        for i in range(steps_per_epoch):
            idx = perm[i * bs : (i + 1) * bs]
            lr = _lr_at(step, total_steps, warmup, cfg.eval.lr_linear_probe, cfg.eval.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = F.cross_entropy(
                linear(xtr[idx]), ytr[idx], label_smoothing=cfg.eval.label_smoothing
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

        if (epoch + 1) % val_every and epoch + 1 != epochs:
            continue
        linear.eval()
        with torch.no_grad():
            xv, yv = cached["val"][0].to(device), cached["val"][1].to(device)
            val_acc = float((linear(xv).argmax(1) == yv).float().mean())
        if val_acc > best["val_acc"]:
            best = {
                "val_acc": val_acc,
                "epoch": epoch + 1,
                "state": {k: v.detach().clone() for k, v in linear.state_dict().items()},
            }
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch + 1 == epochs:
            print(f"    ep {epoch + 1:>4}/{epochs}  loss {loss.item():.4f}  "
                  f"val_acc {val_acc:.4f}  (best {best['val_acc']:.4f} @ {best['epoch']})")

    linear.load_state_dict(best["state"])
    linear.eval()
    with torch.no_grad():
        xte, yte = cached["test"][0].to(device), cached["test"][1].to(device)
        p = linear(xte).argmax(1).cpu().numpy()
    t = yte.cpu().numpy()
    metrics = {
        "acc": float((p == t).mean()),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(t, p)),
    }
    return {
        "test": metrics,
        "val_acc": best["val_acc"],
        "best_epoch": best["epoch"],
        "train_time_s": time.time() - t0,
        "params_M": sum(p_.numel() for p_ in linear.parameters()) / 1e6,
        "lr": cfg.eval.lr_linear_probe,
        "epochs": epochs,
        "total_steps": total_steps,
    }


# --------------------------------------------------------------------------
# end-to-end training (finetune / scratch)
# --------------------------------------------------------------------------


def _run_end_to_end(
    cfg: Config, encoder: CSIEncoder, loaders: dict, device: torch.device, lr: float,
    map_shape: tuple[int, int, int], n_classes: int
) -> dict:
    grid = encoder.grid_size(map_shape[1:])
    model = EncoderClassifier(
        encoder, n_classes, grid,
        pool=cfg.eval.pool, use_bn=cfg.eval.head_bn, dropout=cfg.eval.dropout,
        freeze_encoder=False,
    ).to(device)

    enc_params = list(model.encoder.parameters())
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr * cfg.eval.encoder_lr_scale},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=cfg.eval.weight_decay,
    )
    base_lrs = [lr * cfg.eval.encoder_lr_scale, lr]

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.eval.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)

    steps_per_epoch = max(1, len(loaders["train"]))
    epochs, warmup_epochs, val_every = _schedule(cfg, steps_per_epoch)
    total_steps = steps_per_epoch * epochs
    warmup = steps_per_epoch * warmup_epochs
    print(f"    schedule: {epochs} epochs x {steps_per_epoch} steps = {total_steps} steps  "
          f"(lr {lr:g}, val every {val_every} ep)")

    best = {"val_acc": -1.0, "epoch": 0, "state": None}
    step = 0
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            frac = _lr_at(step, total_steps, warmup, 1.0, 0.0)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * frac
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=cfg.eval.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.eval.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.eval.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1

        if (epoch + 1) % val_every and epoch + 1 != epochs:
            continue
        val = _evaluate(model, loaders["val"], device)
        if val["acc"] > best["val_acc"]:
            best = {
                "val_acc": val["acc"],
                "epoch": epoch + 1,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch + 1 == epochs:
            print(f"    ep {epoch + 1:>4}/{epochs}  loss {loss.item():.4f}  "
                  f"val_acc {val['acc']:.4f}  (best {best['val_acc']:.4f} @ {best['epoch']})")

    model.load_state_dict(best["state"])
    metrics = _evaluate(model, loaders["test"], device)
    return {
        "test": metrics,
        "val_acc": best["val_acc"],
        "best_epoch": best["epoch"],
        "train_time_s": time.time() - t0,
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "lr": lr,
        "epochs": epochs,
        "total_steps": total_steps,
    }


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def evaluate(cfg: Config) -> list[dict]:
    """Run the configured protocols and append one CSV row per protocol."""
    device = pick_device(cfg.run.device)

    results_path = Path(cfg.eval.results_csv)
    if not results_path.is_absolute():
        results_path = PROJECT_ROOT / results_path
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if not results_path.exists():
        with results_path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(RESULT_COLUMNS)

    rows: list[dict] = []
    for protocol in cfg.eval.protocols:
        if protocol not in PROTOCOLS:
            raise ValueError(f"unknown protocol {protocol!r}; valid: {PROTOCOLS}")

        # Reseed per protocol so each starts from the same random state and
        # the comparison is not confounded by run order.
        set_seed(cfg.run.seed)

        datasets, _, map_shape, n_classes = build_datasets(cfg, pretrain=False)
        in_channels = map_shape[0]
        train_set = datasets["train"]
        if cfg.eval.label_fraction < 1.0:
            idx = stratified_subset(train_set.y, cfg.eval.label_fraction, cfg.run.seed)
            train_set = Subset(train_set, idx.tolist())
        n_train = len(train_set)

        # Worker processes must outlive the epoch. Windows spawns rather than
        # forks, so every worker re-imports torch and unpickles the dataset;
        # without persistent_workers that happens on each `for x, y in loader`.
        # `min_steps` turns the 1% fraction into 1500 epochs of a single step,
        # which multiplies that cost by 1500: one such run took 266 minutes
        # against a predicted 10, and `tasklist` showed fresh workers being
        # born an hour into it. Validation runs ~100 times per run and pays the
        # same toll, so all three loaders keep their workers.
        #
        # A subset smaller than a few batches gets no workers at all: the
        # inter-process transfer then costs more than reading the samples
        # directly, and the pages are in the OS cache after the first epoch.
        train_workers = cfg.eval.num_workers
        if n_train < 4 * cfg.eval.batch_size:
            train_workers = 0

        def _loader(dataset, batch_size: int, shuffle: bool, workers: int,
                    drop_last: bool = False) -> DataLoader:
            kwargs = {}
            if workers > 0:
                kwargs["persistent_workers"] = True
                kwargs["prefetch_factor"] = 2
            return DataLoader(
                dataset, batch_size=batch_size, shuffle=shuffle,
                num_workers=workers, drop_last=drop_last,
                pin_memory=(device.type == "cuda"), **kwargs,
            )

        loaders = {
            "train": _loader(train_set, cfg.eval.batch_size, True, train_workers),
            "val": _loader(datasets["val"], 256, False, cfg.eval.num_workers),
            "test": _loader(datasets["test"], 256, False, cfg.eval.num_workers),
        }

        if protocol == "scratch":
            encoder = CSIEncoder(encoder_config(cfg, in_channels)).to(device)
            source = "random_init"
            ckpt_label = ""
        else:
            encoder = load_pretrained_encoder(cfg, device, in_channels)
            source = cfg.eval.encoder_source
            ckpt_label = str(cfg.eval.checkpoint)

        print(f"\n=== {protocol} | encoder={cfg.model.encoder} source={source} | "
              f"n_train={n_train} ({cfg.eval.label_fraction:.0%} of labels) ===")

        if protocol == "linear_probe":
            # Frozen features: the loader must not shuffle, so caching lines
            # features up with labels deterministically.
            cache_loaders = {
                # Same worker policy as the others: a 55-sample subset is not
                # worth spawning four Windows processes for.
                "train": _loader(train_set, 256, False, train_workers),
                "val": loaders["val"],
                "test": loaders["test"],
            }
            out = _run_linear_probe(cfg, encoder, cache_loaders, device,
                                    map_shape, n_classes)
        else:
            out = _run_end_to_end(cfg, encoder, loaders, device, lr=(
                cfg.eval.lr_finetune if protocol == "finetune" else cfg.eval.lr_scratch
            ), map_shape=map_shape, n_classes=n_classes)

        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_name": cfg.run.name,
            "dataset": cfg.data.dataset,
            "protocol": protocol,
            "encoder": cfg.model.encoder,
            "encoder_source": source,
            "checkpoint": ckpt_label,
            "label_fraction": cfg.eval.label_fraction,
            "n_train": n_train,
            "seed": cfg.run.seed,
            "epochs": out["epochs"],
            "total_steps": out["total_steps"],
            "lr": out["lr"],
            "best_epoch": out["best_epoch"],
            "val_acc": round(out["val_acc"] * 100, 2),
            "test_acc": round(out["test"]["acc"] * 100, 2),
            "test_macro_f1": round(out["test"]["macro_f1"] * 100, 2),
            "test_balanced_acc": round(out["test"]["balanced_acc"] * 100, 2),
            "train_time_s": round(out["train_time_s"], 1),
            "params_M": round(out["params_M"], 3),
            "device": device.type,
        }
        rows.append(row)
        with results_path.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([row[c] for c in RESULT_COLUMNS])

        print(f"    -> test acc {row['test_acc']:.2f}%  macro-F1 {row['test_macro_f1']:.2f}  "
              f"balanced {row['test_balanced_acc']:.2f}%  ({row['train_time_s']:.0f}s)")

    print(f"\nresults appended to {results_path}")
    return rows

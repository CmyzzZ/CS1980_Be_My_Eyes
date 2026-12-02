"""Shared construction of datasets and encoder shape.

Pretraining and evaluation must agree on the input layout, the channel count
and the stride schedule, or a checkpoint trained one way will silently fail to
load -- or worse, load and be evaluated on a different representation. Both
engines go through here so there is one definition.
"""
from __future__ import annotations

from dataclasses import asdict

from ..config import Config
from ..data import (
    STFTConfig,
    UT_HAR_NUM_CLASSES,
    XRF55_NUM_CLASSES,
    build_ut_har,
    build_xrf55,
)
from ..models import EncoderConfig
from ..models.encoder import ENCODER_PRESETS


def stft_config(cfg: Config) -> STFTConfig | None:
    """STFTConfig when the spectrogram input is enabled, else None."""
    if not cfg.data.spectrogram:
        return None
    return STFTConfig(
        specs=tuple(tuple(s) for s in cfg.data.stft_specs),
        n_fft=cfg.data.stft_n_fft,
        target_grid=(
            tuple(cfg.data.stft_target_grid)
            if cfg.data.stft_target_grid is not None
            else None
        ),
        log=cfg.data.stft_log,
        standardize=cfg.data.stft_standardize,
    )


def build_datasets(cfg: Config, pretrain: bool):
    """Datasets, normalizer, per-sample map shape (C, H, W), and class count.

    ``pretrain=True`` drops labels from the train split only.

    The class count comes through here rather than from a module constant so
    that switching datasets cannot leave a 55-class problem training a 7-class
    head -- the same single-source-of-truth reason this module exists at all.
    """
    if cfg.data.dataset == "ut_har":
        datasets, normalizer = build_ut_har(
            root=cfg.data.root,
            normalize=cfg.data.normalize,
            antenna_layout=cfg.data.antenna_layout,
            pretrain=pretrain,
            spectrogram=stft_config(cfg),
        )
        n_classes = UT_HAR_NUM_CLASSES
    elif cfg.data.dataset == "xrf55":
        datasets, normalizer = build_xrf55(
            root=cfg.data.root,
            normalize=cfg.data.normalize,
            layout=cfg.data.xrf_layout,
            time_stride=cfg.data.xrf_time_stride,
            pretrain=pretrain,
            spectrogram=stft_config(cfg),
        )
        n_classes = XRF55_NUM_CLASSES
    else:
        raise NotImplementedError(
            f"dataset {cfg.data.dataset!r} not wired up; have 'ut_har', 'xrf55'"
        )
    return datasets, normalizer, datasets["val"].map_shape, n_classes


def encoder_config(cfg: Config, in_channels: int) -> EncoderConfig:
    """Preset, with in_channels from the data and any stride overrides applied."""
    if cfg.model.encoder not in ENCODER_PRESETS:
        raise KeyError(
            f"unknown encoder preset {cfg.model.encoder!r}; have {sorted(ENCODER_PRESETS)}"
        )
    fields = {**ENCODER_PRESETS[cfg.model.encoder].__dict__, "in_channels": in_channels}
    for name in ("stem_kernel", "stem_stride", "strides", "widths", "depths"):
        value = getattr(cfg.model, name)
        if value is not None:
            fields[name] = tuple(tuple(v) if isinstance(v, (list, tuple)) else v for v in value) \
                if name == "strides" else tuple(value)
    return EncoderConfig(**fields)

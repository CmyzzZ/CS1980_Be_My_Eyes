"""YAML-backed configuration.

One nested dataclass tree per run. ``load_config`` reads a YAML file and
applies ``key.path=value`` overrides from the command line, so a sweep never
needs a new YAML file:

    python scripts/run_pretrain.py --config configs/uthar_base.yaml \
        --set train.lr=5e-4 mask.n_target_blocks=2
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class RunCfg:
    name: str = "uthar_jepa"
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    out_dir: str = "runs"


@dataclass
class DataCfg:
    dataset: str = "ut_har"  # ut_har | xrf55
    root: str | None = None
    normalize: str = "zscore"  # zscore | minmax | per_sample | none
    antenna_layout: str = "flat"  # flat | stacked -- ut_har only

    # XRF55 only. "links" is (9, T, 30): 9 spatial links as channels with
    # subcarriers contiguous, which is the layout the measured correlation
    # structure supports (see data/xrf55.py). "flat" is (1, T, 270).
    xrf_layout: str = "links"  # links | flat
    # Decimate the time axis. 1 keeps the documented 200 Hz; >1 is a
    # deliberate low-rate comparison and is not anti-aliased.
    xrf_time_stride: int = 1

    # STFT time-frequency input. When `spectrogram` is on, the transform
    # produces (C, time, freq) directly and antenna_layout is ignored.
    spectrogram: bool = False
    # One (win_length, hop_length) per resolution; several are stacked as
    # extra channels after resampling to stft_target_grid.
    stft_specs: tuple[tuple[int, int], ...] = ((32, 4), (64, 8))
    # Fixed FFT size so several window lengths share one output grid.
    stft_n_fft: int | None = None
    stft_target_grid: tuple[int, int] | None = (64, 32)
    stft_log: bool = True
    stft_standardize: bool = True


@dataclass
class MaskCfg:
    n_target_blocks: int = 4
    target_scale: tuple[float, float] = (0.10, 0.20)
    target_aspect: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    context_aspect: tuple[float, float] = (1.0, 1.0)
    min_visible_cells: int = 16


@dataclass
class ModelCfg:
    # Pretraining objective. 'jepa' predicts latent features of an EMA target
    # encoder; 'mae' reconstructs input values through a conv decoder. Both
    # share the encoder, the mask sampler and the whole training recipe, so a
    # difference between them isolates the objective -- see models/mae.py for
    # the deviations that could not be held fixed.
    objective: str = "jepa"  # jepa | mae
    encoder: str = "base"  # preset name from ENCODER_PRESETS
    # in_channels is derived from the data layout, not set here.
    # Stride-schedule overrides: the preset defaults are tuned for the raw
    # (250, 90) input and collapse a smaller STFT input to too few cells, so
    # a spectrogram run needs its own schedule.
    # stem_kernel matters once the stem takes a large time stride: a stride
    # wider than the kernel leaves input rows no filter ever covers. XRF55's
    # (8, 1) stem stride therefore needs a kernel at least 8 tall.
    stem_kernel: tuple[int, int] | None = None
    stem_stride: tuple[int, int] | None = None
    strides: tuple[tuple[int, int], ...] | None = None
    widths: tuple[int, ...] | None = None
    depths: tuple[int, ...] | None = None
    pred_dim: int = 128
    pred_depth: int = 3
    pred_heads: int = 4
    ema_base: float = 0.996
    ema_final: float = 1.0
    loss: str = "smooth_l1"  # smooth_l1 | l2 | l1
    normalize_targets: bool = True
    # MAE-only. Ignored when objective == 'jepa'.
    mae_decoder_width: int = 256
    mae_decoder_depth: int = 2  # 2x256 matches the predictor to within 1%
    mae_norm_target: bool = True
    mae_loss: str = "l2"  # l2 | l1 | smooth_l1


@dataclass
class TrainCfg:
    epochs: int = 100
    batch_size: int = 128
    num_workers: int = 0  # keep 0 on Windows unless measured otherwise
    lr: float = 1.5e-3
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    weight_decay: float = 0.05
    amp: str = "bf16"  # bf16 | fp16 | off
    grad_clip: float = 1.0
    log_every: int = 20  # steps between console lines
    ckpt_every: int = 25  # epochs between checkpoints (0 = only at the end)
    limit_batches: int | None = None  # cap steps per epoch, for smoke tests


@dataclass
class EvalCfg:
    """Downstream evaluation.

    Three protocols, all on the same encoder architecture so the comparison
    isolates what pretraining contributed:

    * ``linear_probe`` -- freeze the pretrained encoder, train only a linear
      layer. Measures how linearly separable the learned features already are.
    * ``finetune``     -- initialize from the pretrained encoder, train
      everything.
    * ``scratch``      -- identical architecture and identical recipe to
      ``finetune``, random initialization. The control: ``finetune`` minus
      ``scratch`` is the value pretraining added.
    """

    protocols: tuple[str, ...] = ("linear_probe", "finetune", "scratch")
    checkpoint: str | None = None
    encoder_source: str = "target"  # target | context (I-JEPA evaluates the EMA target)
    pool: str = "gap"  # gap | gap_max | flatten
    head_bn: bool = False
    dropout: float = 0.0

    epochs: int = 100
    # Floor on total optimizer steps. At a low label_fraction an epoch is only
    # a step or two, so a fixed epoch count hands the small-label runs a far
    # smaller optimization budget than the full-label ones, and the comparison
    # stops being about labels. When epochs * steps_per_epoch falls below this,
    # epochs -- and warmup_epochs with it, so warmup stays the same fraction --
    # are scaled up by an integer factor. 0 disables.
    min_steps: int = 1500
    batch_size: int = 128
    num_workers: int = 0
    # Per-protocol learning rates. A frozen-feature probe wants a much larger
    # lr than fine-tuning a pretrained backbone, so one shared value would
    # quietly handicap one of them.
    lr_linear_probe: float = 1e-2
    lr_finetune: float = 1e-4
    lr_scratch: float = 1e-3
    encoder_lr_scale: float = 1.0  # multiplies lr for encoder params when fine-tuning
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    weight_decay: float = 0.05
    amp: str = "bf16"
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    # Fraction of the training labels to use, for label-efficiency curves.
    # Subsampling is stratified and seeded by run.seed.
    label_fraction: float = 1.0

    results_csv: str = "results/results.csv"


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    mask: MaskCfg = field(default_factory=MaskCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


@lru_cache(maxsize=None)
def _resolved_types(cls: type) -> dict[str, Any]:
    """Field name -> real type object.

    ``from __future__ import annotations`` turns every annotation into a
    string, so ``dataclasses.fields(cls)[i].type`` is ``"RunCfg"`` rather than
    the class. ``get_type_hints`` evaluates them back into types.
    """
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls)}


def _coerce(value: Any, target_type: Any) -> Any:
    """Best-effort coercion of a YAML/CLI value into the dataclass field type."""
    origin = getattr(target_type, "__origin__", None)
    if origin is tuple and isinstance(value, (list, tuple)):
        return tuple(value)
    if target_type is int and isinstance(value, str):
        return int(value)
    if target_type is float and isinstance(value, (str, int)):
        return float(value)
    if target_type is bool and isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(value, list):
        return tuple(value)
    return value


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    kwargs: dict[str, Any] = {}
    valid = _resolved_types(cls)
    for key, value in data.items():
        if key not in valid:
            raise KeyError(f"unknown config key {key!r} for {cls.__name__}; "
                           f"valid keys: {sorted(valid)}")
        field_type = valid[key]
        if is_dataclass(field_type) and isinstance(value, dict):
            kwargs[key] = _from_dict(field_type, value)
        else:
            kwargs[key] = _coerce(value, field_type)
    return cls(**kwargs)


def _apply_override(cfg: Config, dotted: str) -> None:
    if "=" not in dotted:
        raise ValueError(f"override must be key.path=value, got {dotted!r}")
    path, raw = dotted.split("=", 1)
    # YAML spells None as null/~/empty, but ast.literal_eval only knows None.
    # Without this a "--set x=null" silently becomes the *string* "null".
    if raw.strip().lower() in ("null", "~", "none", ""):
        value: Any = None
    else:
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw  # plain string

    parts = path.split(".")
    node: Any = cfg
    for part in parts[:-1]:
        if not hasattr(node, part):
            raise KeyError(f"no config section {part!r} in {path!r}")
        node = getattr(node, part)
    leaf = parts[-1]
    if not hasattr(node, leaf):
        raise KeyError(f"no config key {leaf!r} in {path!r}")
    setattr(node, leaf, _coerce(value, _resolved_types(type(node))[leaf]))


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        sections = _resolved_types(Config)
        for section, value in raw.items():
            if section not in sections:
                raise KeyError(f"unknown config section {section!r}; "
                               f"valid: {sorted(sections)}")
            setattr(cfg, section, _from_dict(sections[section], value or {}))
    for override in overrides or []:
        _apply_override(cfg, override)
    return cfg

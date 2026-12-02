# CS1980 · Be My Eyes — CNN + JEPA branch

Self-supervised pretraining for WiFi CSI human activity recognition, using a
convolutional encoder with a Joint-Embedding Predictive Architecture (JEPA).
This is one branch of the group project; it covers the CNN + JEPA line of work.

The question this code answers: **how much does self-supervised pretraining
actually contribute, measured against a same-architecture random-initialization
control?**

## Headline result

XRF55 (Scene 1, 55 action classes), test accuracy %, mean ± s.d. over 3 seeds:

| Labels | Samples/class | Linear probe | Fine-tune | Random init | Fine-tune − random init |
|---|---|---|---|---|---|
| 1% | 1 | 9.27 ± 0.95 | 8.87 ± 0.55 | 8.92 ± 0.40 | −0.05 ± 0.60 |
| 5% | 7 | 29.06 ± 1.24 | 31.30 ± 0.33 | 30.61 ± 1.29 | +0.70 ± 1.13 |
| 10% | 13 | 37.08 ± 0.35 | 45.27 ± 1.92 | 44.81 ± 1.90 | +0.46 ± 0.26 |
| 25% | 33 | 47.24 ± 0.87 | 67.80 ± 1.38 | 63.86 ± 1.08 | +3.94 ± 2.39 |
| 100% | 132 | 58.19 ± 0.18 | 88.03 ± 0.75 | 86.10 ± 0.54 | +1.94 ± 0.44 |

The last column is the seed-matched paired difference, and it is the point of
the study: every arm runs the identical protocol, so the only thing separating
fine-tune from random init is whether the starting weights came from
pretraining.

Two caveats belong with the table. The absolute level is **not comparable to
published XRF55 numbers** — the split holds out action repetitions rather than
subjects, so the same people in the same room appear on both sides. And the null
at 1% labels is not an untuned result: a separate 19-run learning-rate sweep at
1% labels found per-arm optima of 1e-2 and 3e-3, and the difference there is
−0.25, so the recipe does not explain it.

## Method

```
Pretraining (no labels)
  full CSI    -> target encoder (EMA copy, no gradient) -> target features
  masked CSI  -> context encoder (trained) -> predictor -> predicted features
  loss: smooth-L1 between features, never against raw CSI

Downstream (labels)
  keep the context encoder, discard the target encoder and predictor
  linear_probe / finetune / scratch x 5 label fractions x 3 seeds
```

The encoder treats CSI as a time × subcarrier image with the nine Tx–Rx links as
input channels: `(9, 1000, 30) -> (256, 16, 15)`, 2.77 M parameters. The stride
schedule is asymmetric on purpose — three symmetric stride-2 stages would crush
30 subcarriers to 4 cells, too few to sample a mask block from.

Masking is sampled on the 16×15 feature grid (one context block, four target
blocks) and re-applied after every stage so convolutions cannot smear hidden
content across the mask boundary.

Collapse is the standing risk for any latent-space objective, so `target_std`
and `cos_to_mean` are logged every step. On the run in
`runs/xrf55_jepa_base/metrics.csv` they hold at 0.815 and 0.506 from epoch 25
to 150 — neither drifts toward its collapse value.

## Layout

```
csi_jepa/          library
  data/            UT-HAR and XRF55 datasets, STFT front end
  models/          encoder, predictor, masking, JEPA, MAE
  engine/          pretrain and evaluate loops
scripts/           entry points, sweeps, study drivers, smoke tests
configs/           YAML for pretraining and evaluation
results/           every run ever recorded, as CSV
runs/              per-run metrics.csv and logs (checkpoints are gitignored)
used/              SenseFi time-sequence baselines from the earlier survey
```

## Data

XRF55 is not included (106 GB on disk). Fetch and pack it with:

```bash
python scripts/download_xrf55.py bulk      # ~86 GB archive from Kaggle
python scripts/download_xrf55.py extract   # Scene1/Scene1/WiFi
python scripts/download_xrf55.py pack      # -> X_train.npy / X_val.npy / X_test.npy
python scripts/download_xrf55.py status
```

This needs a Kaggle API token at `~/.kaggle/kaggle.json`. Downloaded archives are
untrusted input: the extract stage writes into its own directory and the scripts
take paths as arguments rather than running from inside it.

## Reproducing the study

```bash
python scripts/run_pretrain.py --config configs/xrf55_base.yaml
python scripts/sweep_xrf55_lr.py   --checkpoint runs/xrf55_jepa_base/ckpt_last.pt
python scripts/study_xrf55_labels.py --checkpoint runs/xrf55_jepa_base/ckpt_last.pt --lrs-from-sweep
```

Measured on one RTX 4070 Laptop (8 GB): pretraining 22.9 min, the 17-run
learning-rate sweep about 2.4 h, the 45-run study 3.53 h. The study driver
writes one CSV row per run and skips completed runs on restart, so it can be
stopped and resumed. `scripts/run_night.py --status` reports progress across all
three stages.

Learning rates are swept per protocol rather than shared. This is not a
formality: on UT-HAR, leaving `lr_finetune` at its 1e-4 default put fine-tuning
11.95 macro-F1 *behind* random initialization, and the gap reversed to +1.96
once both arms sat at their own optimum.

## Results files

| File | What it holds |
|---|---|
| `results/xrf55_label_efficiency.csv` | the 45-run table above |
| `results/xrf55_lr_sweep.csv` | 17-run learning-rate sweep at 100% labels |
| `results/xrf55_lr_sweep_f001.csv` | 19-run sweep at 1% labels |
| `results/label_efficiency.csv` | the earlier UT-HAR study |
| `runs/xrf55_jepa_base/metrics.csv` | per-epoch pretraining metrics and collapse diagnostics |

## Known limitations

- The XRF55 split holds out repetitions, not subjects or scenes, so train and
  test share people and the room. Absolute accuracy is optimistic.
- Pretraining ran 150 epochs against UT-HAR's 300. The optimizer-step budgets
  match within 9% (8,400 vs 9,300), but the 150-epoch plateau was established on
  UT-HAR and never re-verified here.
- The standard SenseFi UT-HAR split leaks: 42% of test windows have a
  near-duplicate in train, and an untrained 1-NN lookup alone reaches 88.0%
  test accuracy. Absolute UT-HAR numbers in this repo, and in the literature
  that uses this split, are not measures of generalization.
- Cross-environment transfer (Scenes 2–4) is not tested yet. That is the regime
  where the literature finds self-supervised gains.

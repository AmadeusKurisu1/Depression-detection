# Speech Depression Detection

This project implements the first training path from `语音抑郁检测模型技术路线.md`:

```text
DAIC-WOZ participant speech -> 5s segments -> Log-Mel Spectrogram -> CNN-BiLSTM-Attention -> binary risk
```

## Setup

```bash
conda env create -f environment.yml
conda activate mymodel
```

The environment installs PyTorch with CUDA 12.1 packages. If `nvidia-smi` fails or `torch.cuda.is_available()` is `False`, check the Ubuntu NVIDIA driver before running full training on GPU.

## Build DAIC-WOZ Manifest

```bash
PYTHONPATH=src python -m depression_audio.manifest --config configs/default.yaml
```

This writes `data/manifests/daic_woz_participant_segments.csv` by using the DAIC-WOZ transcript timestamps to keep only `Participant` speech. Labels and train/dev/test splits stay at subject level.

## Train

```bash
PYTHONPATH=src python -m depression_audio.train --config configs/default.yaml
```

The default training setup uses balanced segment sampling, focal loss, and validation-set threshold search. The checkpoint is selected by subject-level F1 under the configured recall constraint, which is more suitable for a screening task than fixed-threshold accuracy.

Subject-level predictions use `top_k_mean` aggregation by default: the model averages the highest-risk 25% of segment probabilities for each subject. This performed better than simple mean aggregation in the current baseline comparison.

The current default manifest uses grouped participant speech: participant utterances are joined only across short gaps, avoiding long cross-turn concatenation. Training uses subject-balanced sampling so each class and each subject has a more even chance of being sampled.

Outputs:

```text
outputs/checkpoints/best_daic_cnn_bilstm_attention.pt
outputs/reports/daic_test_metrics.json
```

With the current grouped-participant configuration, outputs are written to `outputs_grouped/`.

## Smaller Regularized Experiment

```bash
PYTHONPATH=src python -m depression_audio.train --config configs/small_regularized.yaml
```

This uses fewer CNN/LSTM channels, stronger dropout, stronger augmentation, and writes outputs to `outputs_grouped_small_regularized/`.

## Compare Aggregation

```bash
PYTHONPATH=src python -m depression_audio.compare_aggregation \
  --config configs/default.yaml \
  --checkpoint outputs/checkpoints/best_daic_cnn_bilstm_attention.pt
```

## Evaluate

```bash
PYTHONPATH=src python -m depression_audio.evaluate \
  --config configs/default.yaml \
  --checkpoint outputs/checkpoints/best_daic_cnn_bilstm_attention.pt \
  --split test
```

## Predict One Audio File

```bash
PYTHONPATH=src python -m depression_audio.predict \
  --config configs/default.yaml \
  --checkpoint outputs/checkpoints/best_daic_cnn_bilstm_attention.pt \
  --audio path/to/audio.wav
```

## Export ONNX

```bash
PYTHONPATH=src python -m depression_audio.export_onnx \
  --config configs/default.yaml \
  --checkpoint outputs/checkpoints/best_daic_cnn_bilstm_attention.pt \
  --output outputs/checkpoints/daic_cnn_bilstm_attention.onnx
```

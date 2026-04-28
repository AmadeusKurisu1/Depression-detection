from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .audio import LogMelExtractor, crop_or_pad, load_waveform, peak_normalize, trim_silence
from .config import get_device, load_config
from .model import CnnBiLstmAttention


def risk_level(probability: float) -> str:
    if probability < 0.40:
        return "low"
    if probability < 0.70:
        return "medium"
    return "high"


@torch.no_grad()
def predict_audio(config_path: str, checkpoint_path: str, audio_path: str) -> tuple[float, float]:
    config = load_config(config_path)
    device = get_device(config)
    sample_rate = int(config["audio"]["sample_rate"])
    segment_seconds = float(config["audio"]["segment_seconds"])
    hop_seconds = float(config["audio"]["hop_seconds"])

    extractor = LogMelExtractor(
        sample_rate=sample_rate,
        n_fft=int(config["features"]["n_fft"]),
        win_length=int(config["features"]["win_length"]),
        hop_length=int(config["features"]["hop_length"]),
        n_mels=int(config["features"]["n_mels"]),
    )
    model = CnnBiLstmAttention(
        cnn_channels=list(config["model"]["cnn_channels"]),
        n_mels=int(config["features"]["n_mels"]),
        lstm_hidden_size=int(config["model"]["lstm_hidden_size"]),
        lstm_layers=int(config["model"]["lstm_layers"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    threshold = float(checkpoint.get("threshold", 0.5))

    waveform = peak_normalize(load_waveform(audio_path, sample_rate))
    if bool(config["audio"].get("trim_silence", True)):
        waveform = trim_silence(waveform, float(config["audio"]["silence_threshold"]))

    total_seconds = waveform.shape[1] / sample_rate
    if total_seconds <= segment_seconds:
        starts = [0.0]
    else:
        count = int((total_seconds - segment_seconds) // hop_seconds) + 1
        starts = [i * hop_seconds for i in range(count)]

    probs: list[float] = []
    for start in starts:
        segment = crop_or_pad(waveform, start, segment_seconds, sample_rate)
        features = extractor(segment).unsqueeze(0).to(device)
        logits = model(features)
        probs.append(float(torch.softmax(logits, dim=1)[0, 1].cpu()))
    probability = float(sum(probs) / len(probs))
    return probability, threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict depression risk for one audio file.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audio", required=True)
    args = parser.parse_args()
    probability, threshold = predict_audio(args.config, args.checkpoint, args.audio)
    predicted = int(probability >= threshold)
    print(
        f"audio={Path(args.audio)} probability={probability:.4f} "
        f"threshold={threshold:.2f} prediction={predicted} risk={risk_level(probability)}"
    )


if __name__ == "__main__":
    main()

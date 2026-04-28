from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audio import LogMelExtractor
from .config import get_device, load_config
from .train import build_dataloader, evaluate
from .model import CnnBiLstmAttention


def run_evaluation(config_path: str, checkpoint_path: str, split: str) -> None:
    config = load_config(config_path)
    device = get_device(config)
    extractor = LogMelExtractor(
        sample_rate=int(config["audio"]["sample_rate"]),
        n_fft=int(config["features"]["n_fft"]),
        win_length=int(config["features"]["win_length"]),
        hop_length=int(config["features"]["hop_length"]),
        n_mels=int(config["features"]["n_mels"]),
    )
    manifest_name = config["paths"].get("manifest_name", "daic_woz_segments.csv")
    loader = build_dataloader(config, Path(config["paths"]["manifest_dir"]) / manifest_name, split, extractor)
    model = CnnBiLstmAttention(
        cnn_channels=list(config["model"]["cnn_channels"]),
        n_mels=int(config["features"]["n_mels"]),
        lstm_hidden_size=int(config["model"]["lstm_hidden_size"]),
        lstm_layers=int(config["model"]["lstm_layers"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(
        model,
        loader,
        device,
        split=split,
        threshold=float(checkpoint.get("threshold", 0.5)),
        aggregation_config=checkpoint.get("aggregation", config.get("aggregation", {})),
    )
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    run_evaluation(args.config, args.checkpoint, args.split)


if __name__ == "__main__":
    main()

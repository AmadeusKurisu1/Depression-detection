from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audio import LogMelExtractor
from .config import ensure_dir, get_device, load_config
from .metrics import binary_metrics, find_best_threshold, subject_level_predictions
from .model import CnnBiLstmAttention
from .train import build_dataloader, collect_predictions


def model_from_config(config: dict, device: torch.device) -> CnnBiLstmAttention:
    return CnnBiLstmAttention(
        cnn_channels=list(config["model"]["cnn_channels"]),
        n_mels=int(config["features"]["n_mels"]),
        lstm_hidden_size=int(config["model"]["lstm_hidden_size"]),
        lstm_layers=int(config["model"]["lstm_layers"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)


def extractor_from_config(config: dict) -> LogMelExtractor:
    return LogMelExtractor(
        sample_rate=int(config["audio"]["sample_rate"]),
        n_fft=int(config["features"]["n_fft"]),
        win_length=int(config["features"]["win_length"]),
        hop_length=int(config["features"]["hop_length"]),
        n_mels=int(config["features"]["n_mels"]),
    )


def score_predictions(
    predictions: dict,
    method: str,
    top_k_fraction: float,
    threshold: float,
) -> dict:
    labels, probs = subject_level_predictions(
        predictions["subjects"],
        predictions["labels"],
        predictions["probs"],
        method=method,
        top_k_fraction=top_k_fraction,
    )
    metrics = binary_metrics(labels, probs, threshold=threshold)
    metrics["threshold"] = threshold
    metrics["aggregation"] = method
    return metrics


def compare_aggregation(config_path: str, checkpoint_path: str) -> dict:
    config = load_config(config_path)
    device = get_device(config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", config)

    extractor = extractor_from_config(config)
    manifest_name = config["paths"].get("manifest_name", "daic_woz_segments.csv")
    manifest_path = Path(config["paths"]["manifest_dir"]) / manifest_name
    val_loader = build_dataloader(config, manifest_path, "val", extractor)
    test_loader = build_dataloader(config, manifest_path, "test", extractor)

    model = model_from_config(model_config, device)
    model.load_state_dict(checkpoint["model"])

    val_predictions = collect_predictions(model, val_loader, device, split="val")
    test_predictions = collect_predictions(model, test_loader, device, split="test")

    aggregation_config = config.get("aggregation", {})
    methods = aggregation_config.get("methods", ["mean", "median", "top_k_mean"])
    top_k_fraction = float(aggregation_config.get("top_k_fraction", 0.25))

    results: dict[str, dict] = {}
    for method in methods:
        val_labels, val_probs = subject_level_predictions(
            val_predictions["subjects"],
            val_predictions["labels"],
            val_predictions["probs"],
            method=method,
            top_k_fraction=top_k_fraction,
        )
        threshold, _ = find_best_threshold(
            val_labels,
            val_probs,
            min_threshold=float(config["training"].get("threshold_min", 0.2)),
            max_threshold=float(config["training"].get("threshold_max", 0.8)),
            steps=int(config["training"].get("threshold_steps", 61)),
            min_recall=float(config["training"].get("min_recall_for_checkpoint", 0.0)),
        )
        results[method] = {
            "val": score_predictions(val_predictions, method, top_k_fraction, threshold),
            "test": score_predictions(test_predictions, method, top_k_fraction, threshold),
        }

    report_dir = ensure_dir(Path(config["paths"]["output_dir"]) / "reports")
    report_path = report_dir / "aggregation_comparison.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"Saved aggregation comparison to {report_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare subject-level aggregation methods.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_daic_cnn_bilstm_attention.pt")
    args = parser.parse_args()
    compare_aggregation(args.config, args.checkpoint)


if __name__ == "__main__":
    main()

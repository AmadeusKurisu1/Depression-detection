from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .compare_aggregation import extractor_from_config, model_from_config
from .config import ensure_dir, get_device, load_config
from .metrics import aggregate_probabilities, binary_metrics, find_best_threshold
from .train import build_dataloader, collect_predictions


def subject_table(
    predictions: dict,
    manifest_path: Path,
    aggregation: str,
    top_k_fraction: float,
    threshold: float,
) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    subject_meta = (
        manifest[["split", "subject_id", "label", "phq_score"]]
        .drop_duplicates(["split", "subject_id"])
        .assign(subject_id=lambda frame: frame["subject_id"].astype(str))
    )
    segment_counts = (
        manifest.groupby(["split", "subject_id"])
        .size()
        .rename("segment_count")
        .reset_index()
        .assign(subject_id=lambda frame: frame["subject_id"].astype(str))
    )

    probs_by_subject: dict[str, list[float]] = defaultdict(list)
    for subject_id, prob in zip(predictions["subjects"], predictions["probs"]):
        probs_by_subject[str(subject_id)].append(float(prob))

    rows = []
    for subject_id, probs in probs_by_subject.items():
        prob_array = np.asarray(probs, dtype=np.float32)
        rows.append(
            {
                "subject_id": subject_id,
                "probability": aggregate_probabilities(
                    probs,
                    method=aggregation,
                    top_k_fraction=top_k_fraction,
                ),
                "prob_mean": float(np.mean(prob_array)),
                "prob_median": float(np.median(prob_array)),
                "prob_top_k_mean": aggregate_probabilities(
                    probs,
                    method="top_k_mean",
                    top_k_fraction=top_k_fraction,
                ),
                "prob_max": float(np.max(prob_array)),
                "prob_std": float(np.std(prob_array)),
            }
        )

    table = pd.DataFrame(rows)
    table = table.merge(subject_meta, on="subject_id", how="left")
    table = table.merge(segment_counts, on=["split", "subject_id"], how="left")
    table["prediction"] = (table["probability"] >= threshold).astype(int)
    table["error_type"] = np.select(
        [
            (table["label"] == 0) & (table["prediction"] == 0),
            (table["label"] == 0) & (table["prediction"] == 1),
            (table["label"] == 1) & (table["prediction"] == 0),
            (table["label"] == 1) & (table["prediction"] == 1),
        ],
        ["TN", "FP", "FN", "TP"],
        default="unknown",
    )
    return table.sort_values(["error_type", "subject_id"]).reset_index(drop=True)


def threshold_sweep(table: pd.DataFrame, min_threshold: float, max_threshold: float, steps: int) -> list[dict]:
    rows: list[dict] = []
    y_true = table["label"].astype(int).tolist()
    y_prob = table["probability"].astype(float).tolist()
    for threshold in np.linspace(min_threshold, max_threshold, steps):
        metrics = binary_metrics(y_true, y_prob, threshold=float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "specificity": metrics["specificity"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1": metrics["f1"],
                "auc": metrics["auc"],
                "pr_auc": metrics["pr_auc"],
            }
        )
    return rows


def summarize_table(table: pd.DataFrame, split: str, threshold_config: dict) -> dict:
    y_true = table["label"].astype(int).tolist()
    y_prob = table["probability"].astype(float).tolist()
    metrics = binary_metrics(y_true, y_prob, threshold=float(table.attrs["threshold"]))
    best_f1_threshold, best_f1_metrics = find_best_threshold(
        y_true,
        y_prob,
        min_threshold=float(threshold_config.get("threshold_min", 0.2)),
        max_threshold=float(threshold_config.get("threshold_max", 0.8)),
        steps=int(threshold_config.get("threshold_steps", 61)),
        min_recall=0.0,
    )
    recall_threshold, recall_metrics = find_best_threshold(
        y_true,
        y_prob,
        min_threshold=float(threshold_config.get("threshold_min", 0.2)),
        max_threshold=float(threshold_config.get("threshold_max", 0.8)),
        steps=int(threshold_config.get("threshold_steps", 61)),
        min_recall=float(threshold_config.get("min_recall_for_checkpoint", 0.75)),
    )

    by_error = {}
    for error_type, group in table.groupby("error_type"):
        by_error[error_type] = {
            "count": int(len(group)),
            "phq_mean": float(group["phq_score"].mean()),
            "phq_median": float(group["phq_score"].median()),
            "prob_mean": float(group["probability"].mean()),
            "segment_count_mean": float(group["segment_count"].mean()),
            "subjects": group["subject_id"].astype(str).tolist(),
        }

    near_cutoff = table[(table["phq_score"] >= 7) & (table["phq_score"] <= 12)]
    return {
        "split": split,
        "threshold": float(table.attrs["threshold"]),
        "metrics": metrics,
        "best_f1_threshold": best_f1_threshold,
        "best_f1_metrics": best_f1_metrics,
        "recall_constrained_threshold": recall_threshold,
        "recall_constrained_metrics": recall_metrics,
        "error_summary": by_error,
        "near_phq_cutoff_subjects": near_cutoff[
            ["subject_id", "label", "phq_score", "probability", "prediction", "error_type"]
        ].to_dict("records"),
    }


def run_error_analysis(config_path: str, checkpoint_path: str) -> dict:
    config = load_config(config_path)
    device = get_device(config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", config)
    threshold = float(checkpoint.get("threshold", 0.5))
    aggregation_config = checkpoint.get("aggregation", config.get("aggregation", {}))
    aggregation = str(aggregation_config.get("method", "mean"))
    top_k_fraction = float(aggregation_config.get("top_k_fraction", 0.25))

    extractor = extractor_from_config(config)
    manifest_name = config["paths"].get("manifest_name", "daic_woz_segments.csv")
    manifest_path = Path(config["paths"]["manifest_dir"]) / manifest_name

    model = model_from_config(model_config, device)
    model.load_state_dict(checkpoint["model"])

    report_dir = ensure_dir(Path(config["paths"]["output_dir"]) / "reports")
    results: dict[str, dict] = {}

    for split in ["val", "test"]:
        loader = build_dataloader(config, manifest_path, split, extractor)
        predictions = collect_predictions(model, loader, device, split=split)
        table = subject_table(predictions, manifest_path, aggregation, top_k_fraction, threshold)
        table.attrs["threshold"] = threshold
        table_path = report_dir / f"{split}_subject_error_analysis.csv"
        table.to_csv(table_path, index=False)

        sweep = threshold_sweep(
            table,
            min_threshold=float(config["training"].get("threshold_min", 0.2)),
            max_threshold=float(config["training"].get("threshold_max", 0.8)),
            steps=int(config["training"].get("threshold_steps", 61)),
        )
        sweep_path = report_dir / f"{split}_threshold_sweep.csv"
        pd.DataFrame(sweep).to_csv(sweep_path, index=False)

        results[split] = summarize_table(table, split, config["training"])
        results[split]["subject_table"] = str(table_path)
        results[split]["threshold_sweep"] = str(sweep_path)

    summary_path = report_dir / "error_analysis_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"Saved error analysis summary to {summary_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze subject-level errors for a checkpoint.")
    parser.add_argument("--config", default="configs/small_regularized.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs_grouped_small_regularized/checkpoints/best_daic_cnn_bilstm_attention.pt",
    )
    args = parser.parse_args()
    run_error_analysis(args.config, args.checkpoint)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .audio import LogMelExtractor
from .config import ensure_dir, get_device, load_config
from .dataset import DaicWozSegmentDataset
from .losses import FocalLoss
from .manifest import write_manifest
from .metrics import binary_metrics, find_best_threshold, subject_level_predictions
from .model import CnnBiLstmAttention


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_batch(batch):
    features, labels, metas = zip(*batch)
    return torch.stack(features), torch.stack(labels), list(metas)


def build_sampler(dataset: DaicWozSegmentDataset, config: dict, enabled: bool) -> WeightedRandomSampler | None:
    sampler_name = str(config["training"].get("sampler", "")).lower()
    if sampler_name in {"", "none"}:
        sampler_name = "class_balanced" if enabled else "none"
    if sampler_name == "none":
        return None

    labels = dataset.frame["label"].astype(int)
    if sampler_name == "subject_balanced":
        subjects = dataset.frame["subject_id"].astype(str)
        subject_frame = dataset.frame[["subject_id", "label"]].drop_duplicates()
        class_subject_counts = subject_frame.groupby("label")["subject_id"].nunique().to_dict()
        subject_segment_counts = subjects.value_counts().to_dict()
        weights = [
            1.0 / (class_subject_counts[int(label)] * subject_segment_counts[str(subject_id)])
            for label, subject_id in zip(labels, subjects)
        ]
    elif sampler_name == "class_balanced":
        counts = labels.value_counts().to_dict()
        weights = labels.map(lambda label: 1.0 / counts[int(label)]).to_numpy()
    else:
        raise ValueError(f"Unsupported sampler: {sampler_name}")

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(config["training"].get("samples_per_epoch", len(weights))),
        replacement=True,
    )


def build_dataloader(config: dict, manifest_path: Path, split: str, extractor: LogMelExtractor) -> DataLoader:
    dataset = DaicWozSegmentDataset(
        manifest_path=manifest_path,
        split=split,
        audio_config=config["audio"],
        feature_extractor=extractor,
        augmentation_config=config["augmentation"],
    )
    is_train = split == "train"
    sampler = build_sampler(dataset, config, bool(config["training"].get("balanced_sampler", False)) and is_train) if is_train else None
    shuffle = is_train and sampler is None
    num_workers = int(
        config["training"].get(
            "train_num_workers" if is_train else "eval_num_workers",
            config["training"].get("num_workers", 0),
        )
    )
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0 and is_train,
    )


def class_weights(manifest_path: Path) -> torch.Tensor:
    frame = pd.read_csv(manifest_path)
    labels = frame[frame["split"] == "train"]["label"].astype(int)
    counts = labels.value_counts().sort_index()
    total = counts.sum()
    weights = [total / (len(counts) * counts.get(i, 1)) for i in range(2)]
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: torch.device, split: str = "eval") -> dict:
    model.eval()
    all_labels: list[int] = []
    all_probs: list[float] = []
    all_subjects: list[str] = []

    progress = tqdm(loader, desc=f"{split} eval", leave=False)
    for features, labels, metas in progress:
        features = features.to(device)
        logits = model(features)
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        all_probs.extend(float(prob) for prob in probs)
        all_labels.extend(int(label) for label in labels.tolist())
        all_subjects.extend(meta["subject_id"] for meta in metas)

    return {
        "labels": all_labels,
        "probs": all_probs,
        "subjects": all_subjects,
    }


def evaluate_predictions(
    predictions: dict,
    threshold: float,
    aggregation_config: dict | None = None,
) -> dict:
    aggregation_config = aggregation_config or {}
    aggregation_method = str(aggregation_config.get("method", "mean"))
    top_k_fraction = float(aggregation_config.get("top_k_fraction", 0.25))
    all_labels = predictions["labels"]
    all_probs = predictions["probs"]
    all_subjects = predictions["subjects"]
    subject_labels, subject_probs = subject_level_predictions(
        all_subjects,
        all_labels,
        all_probs,
        method=aggregation_method,
        top_k_fraction=top_k_fraction,
    )
    segment_metrics = binary_metrics(all_labels, all_probs, threshold=threshold)
    subject_metrics = binary_metrics(subject_labels, subject_probs, threshold=threshold)
    subject_metrics["threshold"] = threshold
    subject_metrics["aggregation"] = aggregation_method
    return {
        "segment": segment_metrics,
        "subject": subject_metrics,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    split: str = "eval",
    threshold: float | None = 0.5,
    threshold_config: dict | None = None,
    aggregation_config: dict | None = None,
) -> dict:
    predictions = collect_predictions(model, loader, device, split=split)
    aggregation_config = aggregation_config or {}
    aggregation_method = str(aggregation_config.get("method", "mean"))
    top_k_fraction = float(aggregation_config.get("top_k_fraction", 0.25))
    subject_labels, subject_probs = subject_level_predictions(
        predictions["subjects"],
        predictions["labels"],
        predictions["probs"],
        method=aggregation_method,
        top_k_fraction=top_k_fraction,
    )
    selected_threshold = 0.5 if threshold is None else threshold
    search_metrics = None
    if threshold is None:
        threshold_config = threshold_config or {}
        selected_threshold, search_metrics = find_best_threshold(
            subject_labels,
            subject_probs,
            min_threshold=float(threshold_config.get("threshold_min", 0.2)),
            max_threshold=float(threshold_config.get("threshold_max", 0.8)),
            steps=int(threshold_config.get("threshold_steps", 61)),
            min_recall=float(threshold_config.get("min_recall_for_checkpoint", 0.0)),
        )
    metrics = evaluate_predictions(
        predictions,
        threshold=selected_threshold,
        aggregation_config=aggregation_config,
    )
    if search_metrics is not None:
        metrics["subject"]["selection_f1"] = search_metrics["f1"]
        metrics["subject"]["selection_recall"] = search_metrics["recall"]
    return metrics


def build_criterion(config: dict, weight: torch.Tensor | None) -> torch.nn.Module:
    loss_name = str(config["training"].get("loss", "cross_entropy")).lower()
    if loss_name == "focal":
        return FocalLoss(gamma=float(config["training"].get("focal_gamma", 2.0)), weight=weight)
    if loss_name in {"cross_entropy", "ce"}:
        return torch.nn.CrossEntropyLoss(weight=weight)
    raise ValueError(f"Unsupported loss: {loss_name}")


def train(config_path: str) -> None:
    config = load_config(config_path)
    seed_everything(int(config.get("seed", 42)))
    output_dir = ensure_dir(config["paths"]["output_dir"])
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    report_dir = ensure_dir(output_dir / "reports")
    manifest_name = config["paths"].get("manifest_name", "daic_woz_segments.csv")
    manifest_path = Path(config["paths"]["manifest_dir"]) / manifest_name
    if not manifest_path.exists():
        manifest_path = write_manifest(config_path)

    device = get_device(config)
    extractor = LogMelExtractor(
        sample_rate=int(config["audio"]["sample_rate"]),
        n_fft=int(config["features"]["n_fft"]),
        win_length=int(config["features"]["win_length"]),
        hop_length=int(config["features"]["hop_length"]),
        n_mels=int(config["features"]["n_mels"]),
    )

    train_loader = build_dataloader(config, manifest_path, "train", extractor)
    val_loader = build_dataloader(config, manifest_path, "val", extractor)
    test_loader = build_dataloader(config, manifest_path, "test", extractor)

    model = CnnBiLstmAttention(
        cnn_channels=list(config["model"]["cnn_channels"]),
        n_mels=int(config["features"]["n_mels"]),
        lstm_hidden_size=int(config["model"]["lstm_hidden_size"]),
        lstm_layers=int(config["model"]["lstm_layers"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)
    weight = class_weights(manifest_path).to(device) if config["training"]["class_weighted_loss"] else None
    criterion = build_criterion(config, weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    best_score = -1.0
    stale_epochs = 0
    best_path = checkpoint_dir / "best_daic_cnn_bilstm_attention.pt"

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        losses: list[float] = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for features, labels, _ in progress:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=np.mean(losses))

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            split="val",
            threshold=None,
            threshold_config=config["training"],
            aggregation_config=config.get("aggregation", {}),
        )
        val_subject = val_metrics["subject"]
        val_f1 = float(val_subject["f1"])
        val_recall = float(val_subject["recall"])
        val_score = val_f1
        print(
            f"epoch={epoch} train_loss={np.mean(losses):.4f} "
            f"val_subject_f1={val_f1:.4f} val_subject_recall={val_recall:.4f} "
            f"val_subject_precision={val_subject['precision']:.4f} "
            f"threshold={val_subject['threshold']:.2f}"
        )

        if val_score > best_score:
            best_score = val_score
            stale_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "threshold": float(val_subject["threshold"]),
                    "aggregation": config.get("aggregation", {}),
                    "val_metrics": val_metrics,
                },
                best_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["training"]["early_stopping_patience"]):
                print(f"Early stopping after {epoch} epochs.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        split="test",
        threshold=float(checkpoint.get("threshold", 0.5)),
        aggregation_config=checkpoint.get("aggregation", config.get("aggregation", {})),
    )
    report_path = report_dir / "daic_test_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Saved best checkpoint to {best_path}")
    print(f"Saved test report to {report_path}")
    print(json.dumps(test_metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM-Attention on DAIC-WOZ.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()

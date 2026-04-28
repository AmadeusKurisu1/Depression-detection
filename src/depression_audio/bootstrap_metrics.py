from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ensure_dir
from .metrics import binary_metrics


def summarize_metric(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "median": float("nan"),
            "ci_high": float("nan"),
        }
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "ci_low": float(np.percentile(array, 2.5)),
        "median": float(np.percentile(array, 50.0)),
        "ci_high": float(np.percentile(array, 97.5)),
    }


def bootstrap_subject_metrics(
    subject_table_path: str | Path,
    threshold: float,
    output_path: str | Path | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    table = pd.read_csv(subject_table_path)
    y_true = table["label"].astype(int).to_numpy()
    y_prob = table["probability"].astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    n_subjects = len(table)

    point = binary_metrics(y_true.tolist(), y_prob.tolist(), threshold=threshold)
    sampled: dict[str, list[float]] = {
        key: []
        for key in [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "f1",
            "auc",
            "pr_auc",
        ]
    }

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_subjects, size=n_subjects)
        metrics = binary_metrics(y_true[indices].tolist(), y_prob[indices].tolist(), threshold=threshold)
        for key in sampled:
            sampled[key].append(float(metrics[key]))

    result = {
        "subject_table": str(subject_table_path),
        "threshold": threshold,
        "n_subjects": int(n_subjects),
        "n_bootstrap": int(n_bootstrap),
        "point": point,
        "bootstrap": {key: summarize_metric(values) for key, values in sampled.items()},
    }

    if output_path is not None:
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap subject-level metrics from an error-analysis CSV.")
    parser.add_argument("--subject-table", required=True)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--output")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = bootstrap_subject_metrics(
        subject_table_path=args.subject_table,
        threshold=args.threshold,
        output_path=args.output,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

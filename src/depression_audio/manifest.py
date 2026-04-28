from __future__ import annotations

import argparse
import csv
import math
import wave
from dataclasses import dataclass
from pathlib import Path

from .config import ensure_dir, load_config


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    split: str
    label: int
    score: int
    audio_path: Path


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def _read_split(path: Path, split: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return rows
        fieldnames = [name.strip() for name in reader.fieldnames]
        label_col = "PHQ8_Binary" if "PHQ8_Binary" in fieldnames else "PHQ_Binary"
        score_col = "PHQ8_Score" if "PHQ8_Score" in fieldnames else "PHQ_Score"
        for raw_row in reader:
            row = {key.strip(): value for key, value in raw_row.items() if key is not None}
            subject_id = str(int(row["Participant_ID"]))
            rows.append(
                {
                    "subject_id": subject_id,
                    "split": split,
                    "label": int(row[label_col]),
                    "score": int(row[score_col]),
                }
            )
    return rows


def load_daic_subjects(daic_root: Path) -> list[SubjectRecord]:
    split_files = {
        "train": daic_root / "train_split_Depression_AVEC2017.csv",
        "val": daic_root / "dev_split_Depression_AVEC2017.csv",
        "test": daic_root / "full_test_split.csv",
    }
    records: list[SubjectRecord] = []
    for split, split_path in split_files.items():
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        for row in _read_split(split_path, split):
            audio_path = daic_root / f"{row['subject_id']}_AUDIO.wav"
            if not audio_path.exists():
                continue
            records.append(
                SubjectRecord(
                    subject_id=str(row["subject_id"]),
                    split=str(row["split"]),
                    label=int(row["label"]),
                    score=int(row["score"]),
                    audio_path=audio_path,
                )
            )
    if not records:
        raise RuntimeError(f"No DAIC-WOZ audio records found under {daic_root}")
    return records


def iter_segments(
    subjects: list[SubjectRecord],
    segment_seconds: float,
    hop_seconds: float,
):
    for subject in subjects:
        duration = wav_duration_seconds(subject.audio_path)
        if duration <= segment_seconds:
            starts = [0.0]
        else:
            count = int(math.floor((duration - segment_seconds) / hop_seconds)) + 1
            starts = [round(i * hop_seconds, 3) for i in range(count)]
        for index, start_sec in enumerate(starts):
            yield {
                "subject_id": subject.subject_id,
                "split": subject.split,
                "label": subject.label,
                "phq_score": subject.score,
                "audio_path": str(subject.audio_path),
                "segment_index": index,
                "start_sec": start_sec,
                "duration_sec": segment_seconds,
            }


def load_participant_segments(transcript_path: Path, min_seconds: float) -> list[tuple[float, float]]:
    segments: list[tuple[float, float]] = []
    with transcript_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if (row.get("speaker") or "").strip().lower() != "participant":
                continue
            start = float(row["start_time"])
            stop = float(row["stop_time"])
            if stop - start >= min_seconds:
                segments.append((start, stop))
    return segments


def group_participant_segments(
    segments: list[tuple[float, float]],
    max_gap_seconds: float,
    min_group_seconds: float,
) -> list[list[tuple[float, float]]]:
    groups: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for start, stop in segments:
        if current and start - current[-1][1] > max_gap_seconds:
            if sum(group_stop - group_start for group_start, group_stop in current) >= min_group_seconds:
                groups.append(current)
            current = []
        current.append((start, stop))
    if current and sum(group_stop - group_start for group_start, group_stop in current) >= min_group_seconds:
        groups.append(current)
    return groups


def iter_participant_segments(
    subjects: list[SubjectRecord],
    segment_seconds: float,
    hop_seconds: float,
    min_utterance_seconds: float,
    strategy: str = "concat",
    max_gap_seconds: float = 2.0,
    min_group_seconds: float = 1.0,
):
    strategy = strategy.lower()
    for subject in subjects:
        transcript_path = subject.audio_path.with_name(f"{subject.subject_id}_TRANSCRIPT.csv")
        if not transcript_path.exists():
            continue
        utterances = load_participant_segments(transcript_path, min_utterance_seconds)
        if strategy in {"grouped", "grouped_preserve_gaps"}:
            groups = group_participant_segments(utterances, max_gap_seconds, min_group_seconds)
        else:
            groups = [utterances]

        segment_index = 0
        for group_index, group in enumerate(groups):
            speech_duration = sum(stop - start for start, stop in group)
            if speech_duration <= 0:
                continue
            group_start = group[0][0]
            group_stop = group[-1][1]
            group_span = group_stop - group_start
            windowable_duration = group_span if strategy == "grouped_preserve_gaps" else speech_duration
            if windowable_duration <= 0:
                continue
            if windowable_duration <= segment_seconds:
                starts = [0.0]
            else:
                count = int(math.floor((windowable_duration - segment_seconds) / hop_seconds)) + 1
                starts = [round(i * hop_seconds, 3) for i in range(count)]

            for start_sec in starts:
                yield {
                    "subject_id": subject.subject_id,
                    "split": subject.split,
                    "label": subject.label,
                    "phq_score": subject.score,
                    "audio_path": str(subject.audio_path),
                    "segment_index": segment_index,
                    "start_sec": start_sec,
                    "duration_sec": segment_seconds,
                    "source": (
                        "participant_group_preserve_gaps"
                        if strategy == "grouped_preserve_gaps"
                        else "participant_group"
                        if strategy == "grouped"
                        else "participant"
                    ),
                    "group_index": group_index,
                    "group_duration_sec": round(windowable_duration, 3),
                    "speech_duration_sec": round(speech_duration, 3),
                    "group_start_sec": round(group_start, 3),
                    "group_stop_sec": round(group_stop, 3),
                    "speech_ratio": round(speech_duration / group_span, 6) if group_span > 0 else 0.0,
                }
                segment_index += 1


def write_manifest(config_path: str | Path) -> Path:
    config = load_config(config_path)
    daic_root = Path(config["paths"]["daic_root"])
    manifest_dir = ensure_dir(config["paths"]["manifest_dir"])
    audio_cfg = config["audio"]
    participant_only = bool(audio_cfg.get("participant_only", False))

    subjects = load_daic_subjects(daic_root)
    manifest_name = config["paths"].get(
        "manifest_name",
        "daic_woz_participant_segments.csv" if participant_only else "daic_woz_segments.csv",
    )
    manifest_path = manifest_dir / manifest_name
    if participant_only:
        rows = list(
            iter_participant_segments(
                subjects,
                segment_seconds=float(audio_cfg["segment_seconds"]),
                hop_seconds=float(audio_cfg["hop_seconds"]),
                min_utterance_seconds=float(audio_cfg.get("min_utterance_seconds", 0.2)),
                strategy=str(audio_cfg.get("participant_strategy", "concat")),
                max_gap_seconds=float(audio_cfg.get("max_participant_gap_seconds", 2.0)),
                min_group_seconds=float(audio_cfg.get("min_group_seconds", 1.0)),
            )
        )
    else:
        rows = list(
            iter_segments(
                subjects,
                segment_seconds=float(audio_cfg["segment_seconds"]),
                hop_seconds=float(audio_cfg["hop_seconds"]),
            )
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} segments from {len(subjects)} subjects to {manifest_path}")
    counts: dict[tuple[str, int], int] = {}
    for row in rows:
        key = (str(row["split"]), int(row["label"]))
        counts[key] = counts.get(key, 0) + 1
    for (split, label), count in sorted(counts.items()):
        print(f"{split} label={label}: {count}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DAIC-WOZ segment manifest.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    write_manifest(args.config)


if __name__ == "__main__":
    main()

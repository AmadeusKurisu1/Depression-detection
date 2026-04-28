from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .audio import audio_augment, crop_or_pad, load_waveform, peak_normalize, trim_silence


def spec_augment(
    features: torch.Tensor,
    time_mask_param: int,
    freq_mask_param: int,
    time_masks: int,
    freq_masks: int,
) -> torch.Tensor:
    features = features.clone()
    _, n_mels, n_frames = features.shape

    for _ in range(freq_masks):
        width = torch.randint(0, freq_mask_param + 1, ()).item()
        if width > 0 and width < n_mels:
            start = torch.randint(0, n_mels - width + 1, ()).item()
            features[:, start : start + width, :] = 0.0

    for _ in range(time_masks):
        width = torch.randint(0, time_mask_param + 1, ()).item()
        if width > 0 and width < n_frames:
            start = torch.randint(0, n_frames - width + 1, ()).item()
            features[:, :, start : start + width] = 0.0

    return features


class DaicWozSegmentDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        audio_config: dict,
        feature_extractor: torch.nn.Module,
        augmentation_config: dict | None = None,
    ) -> None:
        self.frame = pd.read_csv(manifest_path)
        self.frame = self.frame[self.frame["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No rows for split={split} in {manifest_path}")
        self.split = split
        self.audio_config = audio_config
        self.feature_extractor = feature_extractor
        self.augmentation_config = augmentation_config or {}
        self.cache_size = int(audio_config.get("waveform_cache_size", 3))
        self._waveform_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._participant_cache: dict[str, list[tuple[float, float]]] = {}
        self._participant_group_cache: dict[str, list[list[tuple[float, float]]]] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def _load_cached_waveform(self, path: str, sample_rate: int) -> torch.Tensor:
        if self.cache_size <= 0:
            return peak_normalize(load_waveform(path, sample_rate))

        cached = self._waveform_cache.get(path)
        if cached is not None:
            self._waveform_cache.move_to_end(path)
            return cached

        waveform = peak_normalize(load_waveform(path, sample_rate))
        self._waveform_cache[path] = waveform
        self._waveform_cache.move_to_end(path)
        while len(self._waveform_cache) > self.cache_size:
            self._waveform_cache.popitem(last=False)
        return waveform

    def _participant_segments(self, audio_path: str) -> list[tuple[float, float]]:
        cached = self._participant_cache.get(audio_path)
        if cached is not None:
            return cached

        path = Path(audio_path)
        subject_id = path.name.split("_", 1)[0]
        transcript_path = path.with_name(f"{subject_id}_TRANSCRIPT.csv")
        min_seconds = float(self.audio_config.get("min_utterance_seconds", 0.2))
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
        self._participant_cache[audio_path] = segments
        return segments

    def _participant_groups(self, audio_path: str) -> list[list[tuple[float, float]]]:
        cached = self._participant_group_cache.get(audio_path)
        if cached is not None:
            return cached

        groups: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []
        max_gap = float(self.audio_config.get("max_participant_gap_seconds", 2.0))
        min_group_seconds = float(self.audio_config.get("min_group_seconds", 1.0))
        for start, stop in self._participant_segments(audio_path):
            if current and start - current[-1][1] > max_gap:
                if sum(group_stop - group_start for group_start, group_stop in current) >= min_group_seconds:
                    groups.append(current)
                current = []
            current.append((start, stop))
        if current and sum(group_stop - group_start for group_start, group_stop in current) >= min_group_seconds:
            groups.append(current)

        self._participant_group_cache[audio_path] = groups
        return groups

    def _crop_participant_window(
        self,
        waveform: torch.Tensor,
        audio_path: str,
        start_sec: float,
        duration_sec: float,
        sample_rate: int,
        group_index: int | None = None,
    ) -> torch.Tensor:
        target_samples = int(round(duration_sec * sample_rate))
        virtual_start = start_sec
        virtual_stop = start_sec + duration_sec
        cursor = 0.0
        pieces: list[torch.Tensor] = []
        if group_index is None:
            source_segments = self._participant_segments(audio_path)
        else:
            groups = self._participant_groups(audio_path)
            source_segments = groups[group_index] if group_index < len(groups) else []

        for source_start, source_stop in source_segments:
            length = source_stop - source_start
            cursor_next = cursor + length
            overlap_start = max(virtual_start, cursor)
            overlap_stop = min(virtual_stop, cursor_next)
            if overlap_stop > overlap_start:
                source_offset_start = source_start + (overlap_start - cursor)
                source_offset_stop = source_start + (overlap_stop - cursor)
                left = int(round(source_offset_start * sample_rate))
                right = int(round(source_offset_stop * sample_rate))
                pieces.append(waveform[:, left:right])
            if cursor_next >= virtual_stop:
                break
            cursor = cursor_next

        if pieces:
            segment = torch.cat(pieces, dim=1)
        else:
            segment = waveform.new_zeros((1, 0))
        if segment.shape[1] < target_samples:
            segment = torch.nn.functional.pad(segment, (0, target_samples - segment.shape[1]))
        return segment[:, :target_samples]

    def _crop_participant_window_preserve_gaps(
        self,
        waveform: torch.Tensor,
        audio_path: str,
        start_sec: float,
        duration_sec: float,
        sample_rate: int,
        group_index: int,
    ) -> torch.Tensor:
        groups = self._participant_groups(audio_path)
        source_segments = groups[group_index] if group_index < len(groups) else []
        target_samples = int(round(duration_sec * sample_rate))
        segment = waveform.new_zeros((1, target_samples))
        if not source_segments:
            return segment

        window_start = source_segments[0][0] + start_sec
        window_stop = window_start + duration_sec
        for source_start, source_stop in source_segments:
            overlap_start = max(window_start, source_start)
            overlap_stop = min(window_stop, source_stop)
            if overlap_stop <= overlap_start:
                continue

            source_left = int(round(overlap_start * sample_rate))
            source_right = int(round(overlap_stop * sample_rate))
            target_left = int(round((overlap_start - window_start) * sample_rate))
            target_right = target_left + (source_right - source_left)
            if target_left >= target_samples:
                continue
            target_right = min(target_right, target_samples)
            source_right = source_left + (target_right - target_left)
            if source_right > source_left:
                segment[:, target_left:target_right] = waveform[:, source_left:source_right]
        return segment

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        sample_rate = int(self.audio_config["sample_rate"])
        audio_path = str(row["audio_path"])
        waveform = self._load_cached_waveform(audio_path, sample_rate)
        source = str(row.get("source", ""))
        if source in {"participant", "participant_group", "participant_group_preserve_gaps"}:
            group_index = int(row["group_index"]) if source != "participant" else None
            if source == "participant_group_preserve_gaps":
                waveform = self._crop_participant_window_preserve_gaps(
                    waveform,
                    audio_path=audio_path,
                    start_sec=float(row["start_sec"]),
                    duration_sec=float(row["duration_sec"]),
                    sample_rate=sample_rate,
                    group_index=int(row["group_index"]),
                )
            else:
                waveform = self._crop_participant_window(
                    waveform,
                    audio_path=audio_path,
                    start_sec=float(row["start_sec"]),
                    duration_sec=float(row["duration_sec"]),
                    sample_rate=sample_rate,
                    group_index=group_index,
                )
        else:
            waveform = crop_or_pad(
                waveform,
                start_sec=float(row["start_sec"]),
                duration_sec=float(row["duration_sec"]),
                sample_rate=sample_rate,
            )
        if bool(self.audio_config.get("trim_silence", True)):
            waveform = trim_silence(waveform, float(self.audio_config["silence_threshold"]))
            waveform = crop_or_pad(
                waveform,
                start_sec=0.0,
                duration_sec=float(row["duration_sec"]),
                sample_rate=sample_rate,
            )

        if self.split == "train" and self.augmentation_config.get("train_audio_augment", False):
            waveform = audio_augment(
                waveform,
                sample_rate=sample_rate,
                noise_std=float(self.augmentation_config.get("noise_std", 0.0)),
                gain_min=float(self.augmentation_config.get("gain_min", 1.0)),
                gain_max=float(self.augmentation_config.get("gain_max", 1.0)),
                shift_max_seconds=float(self.augmentation_config.get("shift_max_seconds", 0.0)),
            )

        with torch.no_grad():
            features = self.feature_extractor(waveform)
        if self.split == "train" and self.augmentation_config.get("specaugment", False):
            features = spec_augment(
                features,
                time_mask_param=int(self.augmentation_config.get("time_mask_param", 32)),
                freq_mask_param=int(self.augmentation_config.get("freq_mask_param", 8)),
                time_masks=int(self.augmentation_config.get("time_masks", 2)),
                freq_masks=int(self.augmentation_config.get("freq_masks", 2)),
            )
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        meta = {
            "subject_id": str(row["subject_id"]),
            "segment_index": int(row["segment_index"]),
        }
        return features, label, meta

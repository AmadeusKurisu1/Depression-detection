from __future__ import annotations

import random

import torch
import torchaudio


def load_waveform(path: str, sample_rate: int) -> torch.Tensor:
    waveform, source_rate = torchaudio.load(path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform


def peak_normalize(waveform: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    peak = waveform.abs().max()
    if peak < eps:
        return waveform
    return waveform / peak


def trim_silence(waveform: torch.Tensor, threshold: float) -> torch.Tensor:
    energy = waveform.abs().squeeze(0)
    keep = torch.nonzero(energy > threshold, as_tuple=False).squeeze(1)
    if keep.numel() == 0:
        return waveform
    return waveform[:, keep[0] : keep[-1] + 1]


def crop_or_pad(
    waveform: torch.Tensor,
    start_sec: float,
    duration_sec: float,
    sample_rate: int,
) -> torch.Tensor:
    target = int(round(duration_sec * sample_rate))
    start = int(round(start_sec * sample_rate))
    end = start + target
    if start >= waveform.shape[1]:
        segment = waveform.new_zeros((1, 0))
    else:
        segment = waveform[:, start:min(end, waveform.shape[1])]
    if segment.shape[1] < target:
        segment = torch.nn.functional.pad(segment, (0, target - segment.shape[1]))
    return segment[:, :target]


def audio_augment(
    waveform: torch.Tensor,
    sample_rate: int,
    noise_std: float,
    gain_min: float,
    gain_max: float,
    shift_max_seconds: float,
) -> torch.Tensor:
    gain = random.uniform(gain_min, gain_max)
    waveform = waveform * gain

    max_shift = int(shift_max_seconds * sample_rate)
    if max_shift > 0:
        shift = random.randint(-max_shift, max_shift)
        shifted = torch.zeros_like(waveform)
        if shift > 0:
            shifted[:, shift:] = waveform[:, :-shift]
        elif shift < 0:
            shifted[:, :shift] = waveform[:, -shift:]
        else:
            shifted = waveform
        waveform = shifted

    if noise_std > 0:
        waveform = waveform + torch.randn_like(waveform) * noise_std
    return waveform.clamp(-1.0, 1.0)


class LogMelExtractor(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        n_mels: int,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.to_db(self.mel(waveform))
        mean = features.mean(dim=(-2, -1), keepdim=True)
        std = features.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        return (features - mean) / std

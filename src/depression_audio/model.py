from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(input_size, input_size // 2),
            nn.Tanh(),
            nn.Linear(input_size // 2, 1),
        )

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(sequence).squeeze(-1), dim=1)
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return context, weights


class CnnBiLstmAttention(nn.Module):
    def __init__(
        self,
        cnn_channels: list[int] | tuple[int, ...] = (32, 64, 128),
        n_mels: int = 64,
        lstm_hidden_size: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in cnn_channels:
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        self.cnn = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        pooled_mels = n_mels // (2 ** len(cnn_channels))
        lstm_input_size = cnn_channels[-1] * pooled_mels
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(lstm_hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = self.dropout(x)
        # Preserve the time axis and flatten channel-frequency bins into LSTM features.
        x = x.permute(0, 3, 1, 2).flatten(start_dim=2)
        sequence, _ = self.lstm(x)
        context, _ = self.attention(sequence)
        return self.classifier(context)

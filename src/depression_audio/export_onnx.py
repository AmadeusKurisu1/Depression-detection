from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import get_device, load_config
from .model import CnnBiLstmAttention


def export_onnx(config_path: str, checkpoint_path: str, output_path: str) -> None:
    config = load_config(config_path)
    device = get_device(config)
    model = CnnBiLstmAttention(
        cnn_channels=list(config["model"]["cnn_channels"]),
        n_mels=int(config["features"]["n_mels"]),
        lstm_hidden_size=int(config["model"]["lstm_hidden_size"]),
        lstm_layers=int(config["model"]["lstm_layers"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)

    n_mels = int(config["features"]["n_mels"])
    frames = int(float(config["audio"]["segment_seconds"]) * int(config["audio"]["sample_rate"]) / int(config["features"]["hop_length"])) + 1
    dummy = torch.randn(1, 1, n_mels, frames, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        output,
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported ONNX model to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/checkpoints/daic_cnn_bilstm_attention.onnx")
    args = parser.parse_args()
    export_onnx(args.config, args.checkpoint, args.output)


if __name__ == "__main__":
    main()

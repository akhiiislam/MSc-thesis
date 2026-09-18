"""Non-training structural check for the paper-defined PulmoX-Net baseline.

This command creates no dataset files and performs no optimisation.  It is a
quick guard against accidentally changing the baseline architecture before a
Kaggle experiment is launched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Permit direct execution as ``python scripts/verify_pulmoxnet.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pulmoxnet import PULMOXNET_INPUT_SIZE, PULMOXNET_NUM_CLASSES, PulmoXNet


def main() -> None:
    model = PulmoXNet(num_classes=PULMOXNET_NUM_CLASSES, dropout=0.5).eval()
    inputs = torch.zeros(1, 3, PULMOXNET_INPUT_SIZE, PULMOXNET_INPUT_SIZE)
    with torch.inference_mode():
        feature_maps = model.forward_features(inputs)
        logits = model(inputs)

    assert feature_maps.shape[0] == 1 and feature_maps.shape[1] == 2048, feature_maps.shape
    assert logits.shape == (1, PULMOXNET_NUM_CLASSES), logits.shape
    assert torch.isfinite(logits).all(), "Model produced non-finite logits."
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("PulmoX-Net structural verification passed")
    print(f"input_shape={tuple(inputs.shape)}")
    print(f"feature_shape={tuple(feature_maps.shape)}")
    print(f"logit_shape={tuple(logits.shape)}")
    print(f"trainable_parameters={parameter_count:,}")


if __name__ == "__main__":
    main()

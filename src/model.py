from __future__ import annotations

"""DnCNN residual denoiser model definition.

The network predicts additive noise given a noisy input image batch.
The denoised output should be computed as::

    denoised = noisy - predicted_noise

Train scripts are expected to minimise MSE between the predicted noise and
(noisy - clean).
"""

from pathlib import Path
from typing import Any

import torch
from torch import nn


class DnCNN(nn.Module):
    """DnCNN residual denoiser as described in the original paper.

    Architecture:
    - First layer: Conv2d(in_channels, num_features, 3x3, padding=1) + ReLU.
    - Middle layers: (depth-2) blocks of Conv2d(num_features, num_features, 3x3,
      padding=1) + BatchNorm2d + ReLU.
    - Final layer: Conv2d(num_features, in_channels, 3x3, padding=1) with no
      activation.

    The network outputs an estimate of the additive noise.
    """

    def __init__(
        self,
        in_channels: int = 3,
        depth: int = 17,
        num_features: int = 64,
    ) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError("DnCNN depth must be >= 3")

        layers: list[nn.Module] = []
        # First layer: conv + ReLU.
        layers.append(nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        # Middle layers: conv + BN + ReLU.
        for _ in range(depth - 2):
            layers.append(
                nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
            )
            layers.append(nn.BatchNorm2d(num_features))
            layers.append(nn.ReLU(inplace=True))

        # Final layer: conv back to in_channels, no activation.
        layers.append(nn.Conv2d(num_features, in_channels, kernel_size=3, padding=1))

        self.net = nn.Sequential(*layers)
        self.in_channels = in_channels
        self.depth = depth
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Predict additive noise from a noisy input batch."""
        return self.net(x)


def build_dncnn(
    in_channels: int = 3,
    depth: int = 17,
    num_features: int = 64,
) -> DnCNN:
    """Build and return a DnCNN residual denoiser model."""
    return DnCNN(in_channels=in_channels, depth=depth, num_features=num_features)


def save_dncnn_state(model: nn.Module, path: str | Path) -> None:
    """Save only the model ``state_dict`` to ``path``.

    This helper is intended for lightweight checkpointing when you do not need
    to store optimizer or scheduler state.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), p)


def load_dncnn_state(
    model: nn.Module,
    path: str | Path,
    map_location: Any | None = None,
) -> nn.Module:
    """Load a ``state_dict`` from ``path`` into ``model`` and return it."""
    state = torch.load(Path(path), map_location=map_location)
    model.load_state_dict(state)
    return model

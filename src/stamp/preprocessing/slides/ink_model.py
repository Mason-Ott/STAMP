"""A small network that finds what is not tissue (ink, folds, debris) on a tile.

Trained by `scripts/train_ink_model.py` on the marks drawn in QuPath's Tile review tab. It
looks at the raw tile at the size of `rules_size.RULES_PX`, like the rules it is compared
with. The pipeline doesn't use it (yet).
"""

from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

ENCODER = "resnet18.a1_in1k"
FORMAT = 1
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _block(inputs: int, outputs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for channels in (inputs, outputs):
        layers += [
            nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class InkModel(nn.Module):
    """A U-Net. In: (n, 3, h, w) RGB from 0 to 1, sides a multiple of 32. Out: (n, h, w)
    logits, above 0 where a pixel is more likely than not to be no tissue."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            ENCODER, features_only=True, pretrained=pretrained
        )
        channels = self.encoder.feature_info.channels()
        # Thin lines are lost at half the size, where the encoder starts
        self.full = _block(3, 16)
        self.up = nn.ModuleList()
        inputs = channels[-1]
        for skip, outputs in zip([*channels[-2::-1], 16], (128, 96, 64, 32, 16)):
            self.up.append(_block(inputs + skip, outputs))
            inputs = outputs
        self.head = nn.Conv2d(inputs, 1, 1)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        *skips, out = [self.full(x), *self.encoder(x)]
        for block, skip in zip(self.up, reversed(skips)):
            out = F.interpolate(out, size=skip.shape[-2:], mode="nearest")
            out = block(torch.cat([out, skip], dim=1))
        return self.head(out)[:, 0]


def to_input(tiles: np.ndarray, device: str | torch.device) -> torch.Tensor:
    """(n, h, w, 3) uint8 tiles as the model takes them."""
    return torch.from_numpy(tiles).to(device).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def ink_probability(
    model: InkModel, tiles: np.ndarray, batch_size: int = 64
) -> np.ndarray:
    """(n, h, w) from 0 to 1: how likely each pixel of the raw tiles is no tissue."""
    model.eval()
    device = next(model.parameters()).device
    parts = [
        model(to_input(tiles[i : i + batch_size], device)).sigmoid().cpu().numpy()
        for i in range(0, len(tiles), batch_size)
    ]
    return np.concatenate(parts)


def save_ink_model(model: InkModel, path: Path, info: dict[str, Any]) -> None:
    """`info`: plain values about the training, kept with the weights."""
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"format": FORMAT, "info": info, "state": state}, path)


def load_ink_model(path: Path, device: str = "cpu") -> tuple[InkModel, dict[str, Any]]:
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"{path} is from another version ({saved['format']})")
    model = InkModel()
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved["info"]

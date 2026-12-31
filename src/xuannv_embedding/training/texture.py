"""Training-only supervision of annual S1/S2 embeddings with relative HR texture."""

from __future__ import annotations

from collections.abc import Collection

import torch
import torch.nn.functional as F
from torch import distributed, nn

from xuannv_embedding.models.annual import masked_resample


def eligible_texture(metadata: dict, pan_sources: Collection[str]) -> bool:
    """Use only measured zero-cell offsets and exclude low-clear-area PAN targets."""
    registration = metadata.get("relative_registration", {})
    return (
        registration.get("status") == "measured"
        and registration.get("offset_m") == 0
        and (
            metadata["source"] not in pan_sources
            or 0.5 <= metadata.get("valid_fraction", 0.0) <= 1.0
        )
    )


def _texture_view(item: dict, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute four interior 5 m edge contrasts per complete 10 m cell."""
    values, support = masked_resample(
        item["values"][None], item["mask"][None, None].float(), (2 * size[0], 2 * size[1])
    )
    valid = support > 0.999
    x = torch.where(valid, values, 0.0)[0]
    a, b, c, d = (x[:, i::2, j::2] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    contrast = ((a - b).abs() + (a - c).abs() + (d - b).abs() + (d - c).abs()).mean(0) / 4
    complete = F.avg_pool2d(valid.float(), 2)[0, 0] == 1
    count = complete.sum()
    contrast = torch.where(complete, contrast, 0.0)
    scale = contrast.sum() / count.clamp_min(1)
    keep = complete & (count >= 64) & (scale > 1e-5)
    return torch.log1p(contrast / scale.clamp_min(1e-5)), keep


@torch.no_grad()
def texture_targets(samples: list[list[dict]], model, size: tuple[int, int]) -> dict:
    """Reduce all eligible views on CPU before transfer. Each cell gets one target."""
    total = torch.zeros(len(samples), *size, dtype=torch.float32)
    counts = torch.zeros_like(total)
    for i, views in enumerate(samples):
        for item in views:
            meta = item["metadata"]
            if meta["source"] not in model.input_sources or not eligible_texture(
                meta, model.annual_pan_sources
            ):
                continue
            texture, keep = _texture_view(item, size)
            total[i] += torch.where(keep, texture, 0.0)
            counts[i] += keep
    return {"values": total / counts.clamp_min(1), "mask": counts > 0}


class TextureLoss(nn.Module):
    """Give each supervised patch equal weight across ranks, including empty ranks."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1), nn.Softplus()
        )

    def forward(self, z, valid, targets) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=z.device.type, enabled=False):
            pred = self.head(F.avg_pool2d(z.float(), 2))[:, 0]
            if targets is None:
                numerator = pred.sum() * 0
                count = pred.new_zeros(())
            else:
                if targets["values"].shape != pred.shape or targets["mask"].shape != pred.shape:
                    raise ValueError("Texture targets and masks must match the 10 m prediction")
                keep = targets["mask"] & (F.avg_pool2d(valid.float(), 2)[:, 0] == 1)
                error = F.smooth_l1_loss(pred, targets["values"], reduction="none")
                cells = keep.sum(dim=(-2, -1))
                errors = torch.where(keep, error, 0.0).sum(dim=(-2, -1))
                numerator = (errors / cells.clamp_min(1)).sum()
                count = (cells > 0).sum().float()
            if distributed.is_available() and distributed.is_initialized():
                totals = torch.stack((numerator.detach(), count))
                distributed.all_reduce(totals)
                count = totals[1]
                # DDP averages gradients. Use the true global mean for reporting,
                # while retaining the local graph even when no target is present.
                local = numerator * distributed.get_world_size()
                numerator = totals[0] + (local - local.detach())
            return numerator / count.clamp_min(1), count

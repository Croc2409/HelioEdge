"""Loss functions for binary solar filament segmentation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """Class-weighted binary cross-entropy on logits plus soft Dice loss."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits).flatten(start_dim=1)
        targets_flat = targets.flatten(start_dim=1)

        intersection = (probs * targets_flat).sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice_score.mean()

        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return total_loss, bce_loss.detach(), dice_loss.detach()

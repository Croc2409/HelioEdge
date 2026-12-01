"""HelioEdge — Edge-guided solar filament segmentation in H-alpha observations."""

from .models import DoubleConv, EdgePriorModule, EGMHSA, EdgeAttNet
from .losses import BCEDiceLoss
from .dataset import MAGFiLODataset, build_image_lookup, grouped_photo_split
from .metrics import evaluate_edgeattnet, find_best_mask_threshold
from .train import train_edgeattnet

__all__ = [
    "DoubleConv",
    "EdgePriorModule",
    "EGMHSA",
    "EdgeAttNet",
    "BCEDiceLoss",
    "MAGFiLODataset",
    "build_image_lookup",
    "grouped_photo_split",
    "evaluate_edgeattnet",
    "find_best_mask_threshold",
    "train_edgeattnet",
]

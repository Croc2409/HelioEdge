"""MAGFiLO dataset loader and photo-grouped train/val/test splitting."""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from pycocotools import mask as maskUtils
import torch
from torch.utils.data import Dataset, Subset


def build_image_lookup(preprocessed_root: str) -> Dict[str, str]:
    """Walk preprocessed H-alpha directory and map image_id -> file path."""
    image_id_to_path: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(preprocessed_root):
        for fname in filenames:
            if "Zone.Identifier" in fname:
                continue
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                image_id = os.path.splitext(fname)[0]
                image_id_to_path[image_id] = os.path.join(dirpath, fname)
    return image_id_to_path


class MAGFiLODataset(Dataset):
    """PyTorch Dataset rasterizing MAGFiLO polygon annotations into binary masks."""

    def __init__(
        self,
        json_path: str,
        image_id_to_path: Dict[str, str],
        transform=None,
        img_size: int = 512,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.image_id_to_path = image_id_to_path
        self.transform = transform
        self.img_size = img_size
        self.images = {img["id"]: img for img in data["images"]}

        self.anns_by_image: Dict[str, list] = {}
        for ann in data["annotations"]:
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

        self.image_ids = [
            img_id
            for img_id in self.images
            if img_id in self.anns_by_image and img_id in self.image_id_to_path
        ]

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        anns = self.anns_by_image[img_id]

        image = cv2.imread(self.image_id_to_path[img_id], cv2.IMREAD_GRAYSCALE)
        h, w = img_info["height"], img_info["width"]

        mask = np.zeros((h, w), dtype=np.uint8)
        for ann in anns:
            rle = maskUtils.frPyObjects(ann["segmentation"], h, w)
            decoded = maskUtils.decode(rle)
            if decoded.ndim == 3:
                decoded = np.any(decoded, axis=2)
            mask = np.maximum(mask, decoded.astype(np.uint8))

        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = (image.astype(np.float32) / 255.0 - 0.5) / 0.5
        return (
            torch.from_numpy(image).unsqueeze(0).float(),
            torch.from_numpy(mask).unsqueeze(0).float(),
        )


def grouped_photo_split(
    dataset: MAGFiLODataset,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """Split dataset grouped by underlying photo filename to avoid leakage
    across repeated independent annotations of the same solar observation."""
    rng = random.Random(seed)
    filename_to_ids: Dict[str, List[str]] = {}
    for img_id in dataset.image_ids:
        fname = dataset.images[img_id]["file_name"]
        filename_to_ids.setdefault(fname, []).append(img_id)

    unique_files = list(filename_to_ids.keys())
    rng.shuffle(unique_files)

    n_test = int(test_frac * len(unique_files))
    n_val = int(val_frac * len(unique_files))

    test_files = unique_files[:n_test]
    val_files = unique_files[n_test : n_test + n_val]
    train_files = unique_files[n_test + n_val :]

    id_to_idx = {img_id: i for i, img_id in enumerate(dataset.image_ids)}
    train_idx = [id_to_idx[i] for f in train_files for i in filename_to_ids[f]]
    val_idx = [id_to_idx[i] for f in val_files for i in filename_to_ids[f]]
    test_idx = [id_to_idx[i] for f in test_files for i in filename_to_ids[f]]

    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)

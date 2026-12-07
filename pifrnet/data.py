"""Binary saliency pairs, source-group checks and isolated augmentation views."""
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_mask(path):
    with Image.open(path) as image:
        array = np.array(image)
    if array.ndim == 3:
        rgb = array[:, :, :3]
        if not np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) or not np.array_equal(rgb[:, :, 0], rgb[:, :, 2]):
            raise ValueError(f"Expected a binary grayscale mask: {path}")
        array = rgb[:, :, 0]
    if array.ndim != 2 or not np.isin(array, [0, 1, 255]).all():
        raise ValueError(f"Mask values must be 0/1 or 0/255: {path}")
    return (array > 0).astype(np.uint8)


def augment_view(image, mask, view):
    """One operation per view; rotation, color and noise are never stacked."""
    if view == 1:
        angle = random.uniform(-30, 30)
        image = image.rotate(angle, Image.Resampling.BILINEAR, fillcolor=0)
        mask = mask.rotate(angle, Image.Resampling.NEAREST, fillcolor=0)
    elif view == 2:
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(random.uniform(.75, 1.25))
    elif view == 3:
        pixels = np.asarray(image, dtype=np.float32)/255
        pixels = (pixels + np.random.normal(0, .03, pixels.shape)).clip(0, 1)
        image = Image.fromarray(np.rint(pixels*255).astype(np.uint8))
    elif view != 0:
        raise ValueError("Expected augmentation view 0, 1, 2 or 3")
    return image, mask


class SaliencyDataset(Dataset):
    def __init__(self, manifest, size=256, augment=False):
        self.manifest = Path(manifest).resolve()
        self.rows = read_json(self.manifest)
        if not isinstance(self.rows, list) or not self.rows:
            raise ValueError("Manifest must be a nonempty JSON list of image/mask pairs")
        if size < 32:
            raise ValueError("Input size must be at least 32")
        self.size, self.augment = size, augment
        self.images, self.masks, self.groups = [], [], set()
        for row in self.rows:
            image = (self.manifest.parent/row["image"]).resolve()
            mask = (self.manifest.parent/row["mask"]).resolve()
            if not image.is_file() or not mask.is_file():
                raise ValueError(f"Missing image or mask for {row['image']}")
            self.images.append(image)
            self.masks.append(mask)
            if "group" in row:
                self.groups.add(str(row["group"]))
        if len(set(self.images)) != len(self.images) or len(set(self.masks)) != len(self.masks):
            raise ValueError("Duplicate image or mask files within one split")

    def __len__(self):
        return len(self.rows)*(4 if self.augment else 1)

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        index %= len(self)
        view, index = divmod(index, len(self.rows))
        with Image.open(self.images[index]) as stream:
            image = stream.convert("RGB")
        mask_array = read_mask(self.masks[index])
        if mask_array.shape != (image.height, image.width):
            raise ValueError(f"Image/mask dimensions differ: {self.images[index]}")
        original_size = (image.height, image.width)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = Image.fromarray(mask_array).resize((self.size, self.size), Image.Resampling.NEAREST)
        image, mask = augment_view(image, mask, view)
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()/255
        target = torch.from_numpy(np.array(mask).copy()).float()[None]
        return tensor, target, {"index": index, "image": str(self.images[index]), "mask": str(self.masks[index]),
                                "original_size": original_size, "view": view}


def collate(batch):
    images, masks, metadata = zip(*batch)
    return torch.stack(images), torch.stack(masks), list(metadata)


def validate_disjoint(training, validation):
    if set(training.images) & set(validation.images) or set(training.masks) & set(validation.masks):
        raise ValueError("Training and validation contain shared image/mask files")
    if training.groups & validation.groups:
        raise ValueError("Training and validation contain shared source groups")

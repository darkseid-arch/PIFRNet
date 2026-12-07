"""Saliency map prediction, restoration and portable output files."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


@torch.no_grad()
def predict_image(model, image, size=256, device="cpu"):
    if size < 32:
        raise ValueError("Inference size must be at least 32")
    image = image.convert("RGB")
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float()[None]/255
    probability = model(x.to(device))["logits"].sigmoid()
    probability = F.interpolate(probability, size=(image.height, image.width), mode="bilinear", align_corners=False)
    return probability[0, 0].cpu().numpy()


def color_map(probability):
    x = np.asarray(probability)
    return np.stack((np.clip(2*x, 0, 1), np.clip(2-2*np.abs(x-.5)*2, 0, 1), np.clip(2-2*x, 0, 1)), axis=-1)


def overlay(image, probability, opacity=.55):
    array = np.asarray(image.convert("RGB"), dtype=np.float32)/255
    weight = opacity*np.asarray(probability)[:, :, None]
    colored = color_map(probability)
    return Image.fromarray(np.rint((array*(1-weight)+colored*weight).clip(0, 1)*255).astype(np.uint8))


def save_prediction(image, probability, output, threshold=.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output/"input.png")
    Image.fromarray(np.rint(probability*255).astype(np.uint8)).save(output/"saliency.png")
    Image.fromarray((probability >= threshold).astype(np.uint8)*255).save(output/"mask.png")
    Image.fromarray(np.rint(color_map(probability)*255).astype(np.uint8)).save(output/"heatmap.png")
    overlay(image, probability).save(output/"overlay.png")
    np.save(output/"probability.npy", probability.astype(np.float32))

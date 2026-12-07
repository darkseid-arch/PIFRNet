"""Procedural aerial-like scenes for demonstrations and interface tests only."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch


def make_scene(seed, size=96):
    rng = np.random.default_rng(seed)
    pixels = np.full((size, size, 3), (62, 84, 57), dtype=np.float32)
    pixels += rng.normal(0, 5, pixels.shape)
    image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for i in range(12):
        x, y = rng.integers(0, size, 2)
        w, h = rng.integers(max(2, size//20), max(4, size//7), 2)
        color = tuple(int(x) for x in rng.integers([40, 50, 35], [90, 110, 80]))
        draw.rectangle((int(x), int(y), int(x+w), int(y+h)), fill=color)
    draw.line((0, int(.65*size), size, int(.15*size)), fill=(98, 100, 95), width=max(1, size//28))
    target = Image.new("L", (size, size))
    mask_draw = ImageDraw.Draw(target)
    plane = np.array([[-.04, -.20], [.04, -.20], [.055, -.04], [.22, .07], [.22, .12],
                      [.05, .07], [.04, .17], [.11, .20], [.11, .23], [-.11, .23],
                      [-.11, .20], [-.04, .17], [-.05, .07], [-.22, .12], [-.22, .07], [-.055, -.04]])
    ship = np.array([[-.095, -.14], [.095, -.14], [.11, .10], [0., .19], [-.11, .10]])
    for shape, center, scale in ((plane, (.30, .34), .85), (ship, (.72, .69), .90)):
        angle = rng.uniform(-.13, .13)
        matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = shape@matrix.T*scale*size+(np.array(center)+rng.uniform(-.025, .025, 2))*size
        polygon = [tuple(x) for x in points]
        draw.polygon(polygon, fill=(225, 221, 196), outline=(247, 244, 221))
        mask_draw.polygon(polygon, fill=255)
    array = np.array(image).astype(float)+rng.normal(0, 2, (size, size, 3))
    array = array.clip(0, 255).astype(np.uint8)
    tensor = torch.from_numpy(array).permute(2, 0, 1).float()/255
    mask = torch.from_numpy((np.array(target)>0).astype(np.float32))[None]
    return tensor, mask


def write_demo_data(output, count=8, size=96):
    if count < 4 or size < 64:
        raise ValueError("Synthetic data require count >= 4 and size >= 64")
    root = Path(output)
    (root/"images").mkdir(parents=True, exist_ok=True)
    (root/"masks").mkdir(exist_ok=True)
    rows = []
    for i in range(count):
        image, mask = make_scene(100+i, size)
        name = f"scene_{i:03d}.png"
        Image.fromarray(np.rint(image.permute(1, 2, 0).numpy()*255).astype(np.uint8)).save(root/"images"/name)
        Image.fromarray((mask[0].numpy()*255).astype(np.uint8)).save(root/"masks"/name)
        rows.append({"image": "images/"+name, "mask": "masks/"+name, "group": f"procedural_scene_{i:03d}"})
    ntrain = max(1, count//2)
    nval = max(1, (count-ntrain)//2)
    for split, data in {"train": rows[:ntrain], "val": rows[ntrain:ntrain+nval], "test": rows[ntrain+nval:]}.items():
        (root/f"{split}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return root

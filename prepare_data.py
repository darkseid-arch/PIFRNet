"""Create saliency manifests, hold out validation groups, or make procedural examples."""
import argparse
import json
import os
from pathlib import Path
import random

from pifrnet.data import read_json


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def manifest(args):
    images, masks, output = Path(args.images).resolve(), Path(args.masks).resolve(), Path(args.output).resolve()
    groups = read_json(args.groups) if args.groups else {}
    rows = []
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            continue
        relative = image.relative_to(images)
        mask = masks/relative.with_suffix(args.mask_extension)
        if not mask.is_file():
            raise ValueError(f"No matching mask for {relative}")
        key = relative.as_posix()
        rows.append({"image": Path(os.path.relpath(image, output.parent)).as_posix(),
                     "mask": Path(os.path.relpath(mask, output.parent)).as_posix(), "group": groups.get(key, key)})
    if not rows:
        raise ValueError("No image/mask pairs found")
    write(output, rows)
    print(f"Saved {len(rows)} original image/mask pairs to {output}")


def split(args):
    source = Path(args.manifest).resolve()
    rows = read_json(source)
    if not isinstance(rows, list) or not rows or not 0 < args.val_fraction < 1:
        raise ValueError("Need nonempty input pairs and a validation fraction in (0,1)")
    buckets = {}
    for row in rows:
        group = str(row.get("group", row["image"]))
        buckets.setdefault(group, []).append(row)
    if len(buckets) < 2:
        raise ValueError("Need at least two source groups")
    keys = sorted(buckets)
    random.Random(args.seed).shuffle(keys)
    val_count = min(len(keys)-1, max(1, round(len(keys)*args.val_fraction)))
    selected = {"val": keys[:val_count], "train": keys[val_count:]}
    for name, group_keys in selected.items():
        output = Path(args.output).resolve()/f"{name}.json"
        result = []
        for key in group_keys:
            for row in buckets[key]:
                item = {**row, "group": key}
                for field in ("image", "mask"):
                    item[field] = Path(os.path.relpath((source.parent/row[field]).resolve(), output.parent)).as_posix()
                result.append(item)
        write(output, result)
        print(f"{name}: {len(result)} images, {len(group_keys)} disjoint groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pairs = sub.add_parser("manifest")
    pairs.add_argument("--images", required=True)
    pairs.add_argument("--masks", required=True)
    pairs.add_argument("--output", required=True)
    pairs.add_argument("--mask-extension", default=".png")
    pairs.add_argument("--groups")
    splitting = sub.add_parser("split")
    splitting.add_argument("--manifest", required=True)
    splitting.add_argument("--output", required=True)
    splitting.add_argument("--val-fraction", type=float, default=.1)
    splitting.add_argument("--seed", type=int, default=42)
    demo = sub.add_parser("demo")
    demo.add_argument("--output", default="data/demo")
    demo.add_argument("--count", type=int, default=8)
    demo.add_argument("--size", type=int, default=96)
    args = parser.parse_args()
    if args.command == "demo":
        from pifrnet.synthetic import write_demo_data
        root = write_demo_data(args.output, args.count, args.size)
        print(f"Created synthetic train/val/test manifests under {root}")
    else:
        {"manifest": manifest, "split": split}[args.command](args)


if __name__ == "__main__":
    main()

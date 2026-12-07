"""PIFRNet training, evaluation and saliency inference entry points."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader

from pifrnet import ModelConfig, PIFRNet
from pifrnet.checkpoint import atomic_save, capture_rng, load_model, restore_rng, seed_everything
from pifrnet.data import SaliencyDataset, collate, read_json, read_mask, validate_disjoint
from pifrnet.inference import predict_image, save_prediction
from pifrnet.losses import SaliencyLoss


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def device_for(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(name)


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def train(args):
    config = read_json(args.config)
    cfg = ModelConfig(**config.get("model", {}))
    options = config.get("training", {})
    seed_everything(options.get("seed", 42))
    device = require_device(args.device)
    precision = Precision(device, getattr(args, "precision", "fp32"))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"last.pt").exists() and not args.resume:
        raise FileExistsError("Run folder contains last.pt; resume or choose a new output folder")
    epochs = args.epochs if args.epochs is not None else options.get("epochs", 95)
    batch_size = args.batch_size if args.batch_size is not None else options.get("batch_size", 16)
    if min(epochs, batch_size) < 1 or args.workers < 0:
        raise ValueError("Epochs and batch size must be positive; workers must be nonnegative")
    size = options.get("size", 256)
    training = SaliencyDataset(args.train, size=size, augment=options.get("augment", True))
    validation = SaliencyDataset(args.val, size=size)
    validate_disjoint(training, validation)
    generator = torch.Generator().manual_seed(options.get("seed", 42))
    loader = DataLoader(training, batch_size=batch_size, shuffle=True, num_workers=args.workers,
                        worker_init_fn=worker_seed, generator=generator, collate_fn=collate, pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation, batch_size=batch_size, num_workers=args.workers,
                            worker_init_fn=worker_seed, collate_fn=collate, pin_memory=device.type == "cuda")
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    model = PIFRNet(replace(cfg, pretrained_cnn=False, pretrained_pvt=False) if resume else cfg).to(device)
    learning_rate, decay = options.get("lr", 1e-5), options.get("weight_decay", .05)
    power = options.get("poly_power", .9)
    if learning_rate <= 0 or decay < 0 or power <= 0:
        raise ValueError("Invalid optimizer or polynomial schedule settings")
    optimizer_name = options.get("optimizer", "adam").lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=decay, momentum=options.get("momentum", .9))
    else:
        raise ValueError("optimizer must be adam or sgd")
    signature = {"config": config, "epochs": epochs, "batch_size": batch_size, "workers": args.workers,
                 "train": str(Path(args.train).resolve()), "val": str(Path(args.val).resolve()),
                 "train_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
                 "val_sha256": hashlib.sha256(Path(args.val).read_bytes()).hexdigest()}
    start, best = 0, float("inf")
    if resume:
        if signature != resume["training_signature"]:
            raise ValueError("Resume requires matching model, data manifests and training schedule")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start, best = resume["epoch"]+1, resume["best_validation_loss"]
        restore_rng(resume["rng"], generator)
        precision.restore(resume)
    write_json(output/"config.json", signature)
    criterion = SaliencyLoss()
    total_steps = epochs*len(loader)
    for epoch in range(start, epochs):
        record = {"epoch": epoch+1}
        for phase, batches in (("train", loader), ("val", val_loader)):
            model.train(phase == "train")
            total, stage_totals, mae, count = 0., np.zeros(5), 0., 0
            for step, (images, masks, metadata) in enumerate(batches):
                if phase == "train":
                    global_step = epoch*len(loader)+step
                    rate = learning_rate*(1-global_step/total_steps)**power
                    for group in optimizer.param_groups:
                        group["lr"] = rate
                images, masks = images.to(device), masks.to(device)
                with torch.set_grad_enabled(phase == "train"):
                    with precision.autocast():
                        prediction = model(images)
                    prediction = floats(prediction)
                    loss = criterion(prediction, masks)
                    if not torch.isfinite(loss["total"]):
                        raise FloatingPointError(f"Nonfinite {phase} loss at epoch {epoch+1}")
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        precision.backward_step(loss["total"], optimizer, model.parameters(), options.get("grad_clip", 5.))
                total += loss["total"].detach().item()*len(images)
                stage_totals += np.array([v.detach().item() for v in loss["stages"]])*len(images)
                mae += (prediction["logits"].detach().sigmoid()-masks).abs().mean().item()*len(images)
                count += len(images)
            record[phase] = {"loss": total/count, "stage_losses": (stage_totals/count).tolist(), "MAE_resized_raw": mae/count}
        record["lr"] = optimizer.param_groups[0]["lr"]
        improved = record["val"]["loss"] < best
        best = min(best, record["val"]["loss"])
        state = {"model": model.state_dict(), "model_config": cfg.to_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "best_validation_loss": best, "training_signature": signature, "rng": capture_rng(generator), **precision.state()}
        atomic_save(state, output/"last.pt")
        if improved:
            atomic_save(state, output/"best.pt")
        with (output/"history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record), flush=True)


def evaluate(args):
    from pifrnet.metrics import SaliencyMetrics
    device = device_for(args.device)
    model, state = load_model(args.checkpoint, device)
    dataset = SaliencyDataset(args.manifest, size=args.size)
    metrics = SaliencyMetrics(normalize=not args.raw_metrics)
    output = Path(args.output)
    for index, path in enumerate(dataset.images):
        with Image.open(path) as stream:
            image = stream.convert("RGB")
        target = read_mask(dataset.masks[index]).astype(bool)
        if target.shape != (image.height, image.width):
            raise ValueError(f"Image/mask dimensions differ: {path}")
        probability = predict_image(model, image, args.size, device)
        metrics.update(probability, target)
        prediction_path = output/"predictions"/f"{index:06d}_{path.stem}.png"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.rint(probability*255).astype(np.uint8)).save(prediction_path)
    summary, curves = metrics.results()
    write_json(output/"metrics.json", {"metrics": summary, "images": len(dataset), "size": args.size,
                                       "normalization": "raw_probabilities" if args.raw_metrics else "PySODMetrics_uint8_minmax",
                                       "checkpoint": str(Path(args.checkpoint).resolve())})
    write_json(output/"curves.json", curves)
    write_json(output/"prediction_index.json", [str(x) for x in dataset.images])
    print(json.dumps(summary))


def predict(args):
    device = device_for(args.device)
    model, state = load_model(args.checkpoint, device)
    with Image.open(args.image) as stream:
        image = stream.convert("RGB")
    probability = predict_image(model, image, args.size, device)
    save_prediction(image, probability, args.output, args.threshold)
    write_json(Path(args.output)/"summary.json", {"image": str(Path(args.image).resolve()), "original_size": [image.height, image.width],
                                                 "network_size": args.size, "threshold": args.threshold,
                                                 "foreground_pixels": int((probability >= args.threshold).sum())})
    print(f"Saved saliency outputs to {Path(args.output).resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--config", default=str(Path(__file__).parent/"configs/paper.json"))
    training.add_argument("--train", required=True)
    training.add_argument("--val", required=True)
    training.add_argument("--output", default="runs/pifrnet")
    training.add_argument("--resume")
    training.add_argument("--epochs", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--raw-metrics", action="store_true")
    prediction = sub.add_parser("predict")
    prediction.add_argument("--image", required=True)
    prediction.add_argument("--threshold", type=float, default=.5)
    for command in (evaluation, prediction):
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--size", type=int, default=256)
        command.add_argument("--output", default="outputs/"+("evaluation" if command is evaluation else "prediction"))
    for command in sub.choices.values():
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or getattr(args, "size", 32) < 32:
        parser.error("threads >= 1 and size >= 32 are required")
    torch.set_num_threads(args.threads)
    {"train": train, "evaluate": evaluate, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()

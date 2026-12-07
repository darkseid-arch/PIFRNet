from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from pifrnet import ModelConfig
from pifrnet.checkpoint import load_model
from pifrnet.synthetic import write_demo_data
import run


def invoke(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=Path(__file__).resolve().parents[1],
                          env=dict(os.environ, OMP_NUM_THREADS="2"), capture_output=True, text=True, check=True)


def test_resume_matches_continuous_training_and_cli_outputs(tmp_path, monkeypatch):
    root = write_demo_data(tmp_path/"data", count=4, size=64)
    config = {"model": ModelConfig(cnn="tiny", pvt="tiny", channels=16, attention_heads=2, query_chunk=128,
                                    checkpoint_attention=False, msam_window=4, reconstruction_kernel=3).to_dict(),
              "training": {"epochs": 2, "batch_size": 2, "size": 64, "lr": .001, "weight_decay": 0.,
                           "optimizer": "adam", "augment": True, "seed": 42}}
    config_path = tmp_path/"config.json"
    config_path.write_text(json.dumps(config))
    args = Namespace(config=config_path, train=root/"train.json", val=root/"val.json", output=tmp_path/"baseline",
                     resume=None, epochs=None, batch_size=None, workers=0, device="cpu")
    run.train(args)
    baseline = torch.load(tmp_path/"baseline/last.pt", map_location="cpu", weights_only=True)
    save = run.atomic_save

    def interrupt(state, path):
        save(state, path)
        if state["epoch"] == 0:
            raise RuntimeError("simulated interruption")

    args.output = tmp_path/"resumed"
    monkeypatch.setattr(run, "atomic_save", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run.train(args)
    monkeypatch.setattr(run, "atomic_save", save)
    args.resume = tmp_path/"resumed/last.pt"
    run.train(args)
    resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
    assert resumed["epoch"] == 1
    for key in baseline["model"]:
        torch.testing.assert_close(baseline["model"][key], resumed["model"][key], rtol=0, atol=0, msg=key)
    model, state = load_model(args.resume)
    assert not model.config.pretrained_cnn and not model.config.pretrained_pvt
    invoke("run.py", "predict", "--checkpoint", args.resume, "--image", root/"images/scene_000.png",
           "--size", 64, "--output", tmp_path/"prediction")
    probability = np.load(tmp_path/"prediction/probability.npy")
    assert probability.shape == (64, 64) and np.isfinite(probability).all()
    invoke("run.py", "evaluate", "--checkpoint", args.resume, "--manifest", root/"test.json", "--size", 64,
           "--output", tmp_path/"evaluation")
    result = json.loads((tmp_path/"evaluation/metrics.json").read_text())
    assert result["images"] == 1 and np.isfinite(result["metrics"]["MAE"])
    assert (tmp_path/"evaluation/curves.json").is_file()


def test_demo_cli_exports_stage_maps_and_embedded_report(tmp_path):
    invoke("demo.py", "--steps", 2, "--size", 64, "--output", tmp_path)
    summary = json.loads((tmp_path/"summary.json").read_text())
    assert summary["training_steps"] == 2 and summary["mode"] == "synthetic"
    assert all(np.isfinite(x["total"]) for x in summary["losses"])
    for name in ["input.png", "ground_truth.png", "saliency.png", "overlay.png", "preview.png", "stage_5.png"]:
        with Image.open(tmp_path/name) as image:
            image.verify()
    html = (tmp_path/"index.html").read_text()
    assert "data:image/png;base64," in html
    assert all(f'id="{name}"' in html for name in ("threshold", "opacity", "toggle", "overlay"))
    assert "not measured ORSSD, EORSSD or ORSI-4199 accuracy" in html


def test_predict_restores_non_square_original_size(tmp_path):
    from pifrnet import PIFRNet
    from pifrnet.inference import predict_image
    model = PIFRNet(ModelConfig(cnn="tiny", pvt="tiny", channels=16, attention_heads=2,
                                msam_window=4, reconstruction_kernel=3)).eval()
    result = predict_image(model, Image.new("RGB", (89, 53)), size=64)
    assert result.shape == (53, 89) and result.min() >= 0 and result.max() <= 1

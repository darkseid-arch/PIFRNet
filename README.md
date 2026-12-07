# PIFRNet: Position Information Guided Feature Reconstruction Network

PyTorch code accompanying **PIFRNet: Position Information Guided Feature Reconstruction Network for Salient Object Detection in Remote Sensing Images**.

> Zhen Wang, Ruixiang Li, Xiaotian Wang, Nan Xu and Zhuhong You. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, vol. 18, pp. 17787-17804, 2025. 

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Citation](#citation) | [License](#license)

## Overview

PIFRNet uses a hybrid CNN/Transformer encoder and positional feature reconstruction for binary salient object detection in optical remote sensing images. The repository includes ResNet-101/PVTv2 encoding, SCAM, PSSAM, MSAM, content-aware FRM upsampling, five-stage supervision, dataset preparation, training resumption, standard saliency evaluation and an offline interactive demonstration.

## Interactive demo

Run a complete example without datasets or pretrained weights:

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `outputs/demo/index.html` to explore the predicted map. Adjust the threshold and overlay opacity, toggle prediction visibility, and inspect the five supervised outputs. All images and scripts are embedded, so the report works offline.

![PIFRNet synthetic saliency demo](demo_preview.png)

A prepared [offline demo](demo.html) is included. Download the HTML file and open it locally; GitHub's file viewer displays its source. The default command trains all parameters of a small complete hybrid model for 80 updates on four procedural aerial-like scenes, then predicts a separately generated scene. The preview demonstrates software behavior and does not measure ORSSD, EORSSD or ORSI-4199 accuracy. See [DEMO.md](DEMO.md) for options and checkpoint mode.

## Method

| Component | Purpose | Code |
| --- | --- | --- |
| Hybrid encoder | ResNet local details and PVTv2 global context | `LocalEncoder`, `GlobalEncoder` |
| SCAM | Coordinate aggregation and additive spatial/channel weighting | `SCAM` |
| PSSAM | Global attention with learnable Q/K/V Manhattan-distance embeddings | `PSSAM` |
| MSAM | Fine queries attend to 4x4 and 2x2 multiscale key/value patches | `MSAM` |
| FRM | Predict normalized kernels and reorganize local features | `FRM` |
| Deep supervision | Mean BCE + soft IoU across P1-P5 | `SaliencyLoss` |

PSSAM uses the complete global pixel relationship at its input scale. Query chunking changes memory use, not the attention neighborhood. FRM uses learned, channel-shared reconstruction kernels rather than interpolation in its enabled path. The tiny demonstration encoders still include an actual hierarchical PVTv2 Transformer.

The paper contains ambiguous routing descriptions and some conflicting training details. [IMPLEMENTATION.md](IMPLEMENTATION.md) maps equations to code and distinguishes stated settings from the explicit choices in this release.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use Python 3.10+ and a matching PyTorch/TorchVision pair. Completed checks used Python 3.12.16, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu and timm 1.0.31.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`requirements.txt` covers training, prediction and the demo. `requirements-eval.txt` adds [PySODMetrics](https://github.com/lartpang/PySODMetrics) for S/F/E/MAE evaluation; the development requirements include both. CUDA users should install the appropriate PyTorch build before the remaining dependencies. CUDA operation has not been verified in this release. Dependencies and source acknowledgements are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Data Preparation

Create a JSON list of paired images and binary masks. Paths resolve relative to the manifest file:

```json
[
  {"image": "images/001.png", "mask": "masks/001.png", "group": "source_scene_001"}
]
```

Images are converted to RGB floats in [0,1]. Masks must contain 0/1 or 0/255. Unknown mask values and mismatched image/mask dimensions are rejected. Empty foreground masks are supported. For correlated crops, `group` should identify the source scene or acquisition area.

Prepare manifests from image/mask directories with corresponding names:

```bash
python prepare_data.py manifest --images data/ORSSD/train/images --masks data/ORSSD/train/masks --output data/ORSSD/train_all.json
python prepare_data.py manifest --images data/ORSSD/test/images --masks data/ORSSD/test/masks --output data/ORSSD/test.json
python prepare_data.py split --manifest data/ORSSD/train_all.json --val-fraction 0.1 --output data/ORSSD/splits
```

The utility matches relative image paths with `.png` masks by default. Set `--mask-extension` for another mask extension. `--groups groups.json` accepts a mapping from relative image filenames to source groups. Validation groups are held out before augmentation. Training rejects shared image paths, mask paths and source groups between training and validation.

The article states these official train/test image counts:

| Dataset | Training | Testing |
| --- | --- | --- |
| ORSSD | 600 | 200 |
| EORSSD | 1400 | 600 |
| ORSI-4199 | 2000 | 2199 |

Keep the official test split for final evaluation. The supplied training command uses a separate validation subset for checkpoint selection. This differs from the test-set checkpoint selection wording in Algorithm 2 and avoids using the final test split to choose weights. Datasets and original split identifiers are not bundled.

## Training

```bash
python run.py train --config configs/paper.json --train data/ORSSD/splits/train.json --val data/ORSSD/splits/val.json --output runs/orssd --device cuda
```

The paper-oriented configuration uses ResNet-101 + PVTv2-B2, 256x256 inputs, 95 epochs, batch size 16, initial learning rate 1e-5, polynomial decay and five-stage mean BCE + IoU supervision. The PVTv2 variant, 64-channel fusion width and other settings not fully specified by the article are exposed configuration choices. Optional ImageNet initialization is enabled in the training JSON; it can download encoder weights. Set both pretrained flags to `false` for offline random initialization.

The implementation paragraph specifies **Adam**, while Algorithm 2 specifies **SGD with momentum 0.9 and weight decay 0.05**. `configs/paper.json` follows the paragraph's Adam setting and makes weight decay explicit. `configs/paper_sgd.json` provides the Algorithm 2 optimizer setting. Neither alternative is silently presented as a uniquely recoverable original experiment.

Augmentation produces four independent views per training image: original, random rotation, color transformation, and Gaussian noise. Rotation, color and noise are applied separately. This matches the article's original-plus-three-augmentations counts; the three operations are not stacked on one view. Validation and test images are not augmented.

Resume an interrupted run with the same configuration, manifests and schedule:

```bash
python run.py train --config configs/paper.json --train data/ORSSD/splits/train.json --val data/ORSSD/splits/val.json --output runs/orssd --resume runs/orssd/last.pt --device cuda
```

Checkpoints contain model/optimizer state, random states and manifest hashes. `best.pt` is selected by validation hybrid loss; `last.pt` records the latest complete epoch. Measured training/validation component losses are stored in `history.jsonl`. Epoch-boundary CPU resume was verified to match continuous training exactly. Loading a saved checkpoint never requests encoder downloads.

For a small complete workflow:

```bash
python prepare_data.py demo --output data/demo --size 64
python run.py train --config configs/cpu.json --train data/demo/train.json --val data/demo/val.json --output runs/demo
python run.py evaluate --checkpoint runs/demo/best.pt --manifest data/demo/test.json --size 64 --output runs/demo/evaluation
```

The CPU configuration uses compact CNN and PVTv2 encoders and reduced attention/reconstruction widths. It is intended for software checks. The full configuration has substantially higher training memory use; choose batch size for available hardware. Global PSSAM remains enabled in both configurations.

## Evaluation

```bash
python run.py evaluate --checkpoint runs/orssd/best.pt --manifest data/ORSSD/test.json --size 256 --output runs/orssd/test --device cuda
```

The command restores the prediction to each original image's dimensions and computes PySODMetrics S-measure, Fmax/Fmean/Fadaptive with beta-squared=0.3, Emax/Emean/Eadaptive, MAE and 256-point precision/recall/F/E curves. Scores are image averages; maximum curve metrics are calculated after averaging the dataset curve.

By default, evaluation emulates saved uint8 saliency maps and uses the library's min-max preprocessing. `MAE_raw` separately measures unnormalized sigmoid probabilities. `--raw-metrics` disables the preprocessing for all metrics. The reference E-measure can slightly exceed one because it uses an N-1 denominator; results are not silently clipped. These details matter when comparing evaluation protocols.

Outputs are `metrics.json`, `curves.json`, a prediction filename index and restored saliency PNG files. The paper does not unambiguously identify every threshold aggregation variant, so the code reports all listed variants explicitly.

## Inference

```bash
python run.py predict --checkpoint runs/orssd/best.pt --image data/ORSSD/test/images/example.png --size 256 --output predictions/example --threshold 0.5
```

The output folder contains the input, a grayscale saliency map, a binary mask, a colored heatmap, an overlay, float32 `probability.npy` and a JSON summary. The model input is square-resized as in the paper; output maps are restored to the original image dimensions. Probabilities are not min-max normalized during prediction. This is binary salient-region detection, not category classification or instance segmentation.

## Repository Structure

```text
pifrnet/            Hybrid encoder, attention, reconstruction, data and metrics
configs/            Adam, SGD and compact CPU configurations
tests/              Formula, gradient, data, metrics and workflow tests
run.py              Train, evaluate and predict
prepare_data.py     Pair manifests, validation splitting and procedural data
demo.py             Complete synthetic/checkpoint saliency explorer
demo.html           Prepared offline demonstration
DEMO.md             Demo commands and interpretation
IMPLEMENTATION.md   Paper mappings and explicit implementation choices
VALIDATION.md       Completed checks and experimental scope
CITATION.cff        Paper citation metadata
```

## Validation

The completed CPU checks cover exact relative-position attention, content-aware reconstruction, five-stage gradients, original-size prediction, standard saliency metrics, dataset separation, checkpoint resumption and the default demo. See [VALIDATION.md](VALIDATION.md) for recorded results. No original dataset, real-data PIFRNet checkpoint or measured ORSSD/EORSSD/ORSI-4199 benchmark result is included. The prepared demo is a procedural software example.

## Citation

```bibtex
@article{wang2025pifrnet,
  title={PIFRNet: Position Information Guided Feature Reconstruction Network for Salient Object Detection in Remote Sensing Images},
  author={Wang, Zhen and Li, Ruixiang and Wang, Xiaotian and Xu, Nan and You, Zhuhong},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume={18},
  pages={17787--17804},
  year={2025},
  doi={10.1109/JSTARS.2025.3582927}
}
```

## License

A software license has not been assigned in this package. The rights holder can add the intended code license before distribution. Dependency licenses remain applicable to their respective projects.

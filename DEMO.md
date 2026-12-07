# PIFRNet saliency explorer

## Quick start

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `outputs/demo/index.html` locally. Adjust the threshold and opacity sliders, toggle the prediction overlay and inspect P1-P5. A ready-made [demo.html](demo.html) and [preview](demo_preview.png) are included. GitHub shows HTML source, so download the HTML file before opening it in a browser.

## Execution settings

The default command trains all parameters of a compact hybrid CNN/PVTv2 model for 80 updates on four procedural aerial-like scenes, then predicts a separately generated scene. CPU, two threads, a 96x96 input and seed 7 are the defaults. No dataset or pretrained weights are downloaded.

```bash
python demo.py --steps 120 --size 96 --seed 7 --output outputs/longer_demo
```

The tiny PVTv2 has four Transformer stages and still runs global feature extraction. The decoder uses 16 channels, two PSSAM heads, global relative-position attention, 4x4 MSAM windows and 3x3 FRM kernels. These settings are smaller than the paper-oriented configuration. Inputs must be at least 64 pixels; steps and thread count must be positive. CUDA can be requested with `--device cuda`, but validation used CPU only.

## Outputs and controls

Outputs include `input.png`, `ground_truth.png`, `saliency.png`, `mask.png`, `heatmap.png`, `overlay.png`, `probability.npy`, five `stage_*.png` maps, `preview.png`, `summary.json`, `demo.pt` and `index.html`.

The threshold slider changes the displayed binary region and foreground pixel count. It does not rerun the model or alter its probabilities. Opacity controls the mask overlay. The visibility button hides or shows that overlay. P1 is the final reconstructed output; P2-P5 show the auxiliary predictions. All assets and scripts are embedded in the HTML page; no internet connection is required to view it.

`summary.json` records actual component losses, runtime, seed, model configuration and thresholded foreground area. The synthetic checkpoint can be reused, but it is not trained on real remote sensing data. Reusing an output directory overwrites matching filenames; choose a new folder to retain several runs.

## Use a trained checkpoint

```bash
python demo.py --checkpoint runs/orssd/best.pt --image data/ORSSD/test/images/example.png --size 256 --output outputs/my_image
```

This mode skips training, loads the stored model configuration without encoder downloads, and restores prediction maps to the original image dimensions. The reference panel shows the input because no ground truth was supplied. Both `--checkpoint` and `--image` are required in this mode.

## Interpretation

The included demo uses procedurally generated scenes. Its loss decrease and saliency maps demonstrate the complete software path, not measured ORSSD, EORSSD or ORSI-4199 accuracy, calibrated confidence or the paper's benchmark results. Ground truth is used only for training and the reference panel; predicted maps are produced by the trained model.

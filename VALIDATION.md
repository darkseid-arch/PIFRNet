# Software validation

Completed on 2026-12-07 using Windows, Python 3.12.16, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu, timm 1.0.31, NumPy 2.2.6 and Pillow 13.0.0. Metric checks used PySODMetrics 1.7.1, SciPy 1.15.3, scikit-image 0.25.2, scikit-learn 1.6.1 and OpenCV headless 4.11.0.86. Runs used two PyTorch CPU threads.

## Automated tests

```text
python -m pytest -q
19 passed in 36.62s
```

The completed suite covers:

- Chunked global PSSAM output and input/parameter gradients against an independent explicit pairwise calculation in float64.
- Relative-position table capacity checks.
- Predicted FRM kernel normalization and reassembly against direct pixel/neighborhood calculations for both 3x3 and 5x5 kernels.
- SCAM axis weighting, MSAM padding and finite gradients.
- Five predictions at square and odd input sizes, including finite gradients for every parameter of the complete compact hybrid model.
- Stable loss on all-background and all-foreground targets.
- Independent augmentation modes, binary mask integrity, source-group separation and path rebasing after splitting.
- Standard saliency metrics on controlled perfect/empty/full maps, including threshold order and the reference E-measure normalization.
- Exact CPU model-state equality between interrupted/resumed and uninterrupted two-epoch training.
- Checkpoint loading, CLI prediction/evaluation, original-size map restoration and valid output images.
- Demo CLI export of finite losses, stage maps and a self-contained report.

## Paper-oriented forward check

The full ResNet-101 + PVTv2-B2 model, 64-channel fusion, global PSSAM and 5x5 FRM kernels was instantiated with encoder downloads disabled. It contains 68,620,373 parameters. A random 1x3x256x256 CPU input produced five finite 1x1x256x256 prediction tensors. The recorded forward call took 2.564 seconds in this environment; this is a software check, not a benchmark of the paper's hardware or training setup.

Full-width training, batch size 16, encoder-weight downloads and CUDA/multi-GPU behavior were not tested. Compact-model training and resumption were exercised by the test suite.

## Default demo

```text
python demo.py
80 updates; 23.936 seconds on CPU
```

All parameters of the 387,365-parameter compact hybrid model were optimized on four procedural scenes. Inference used a separately generated scene. The recorded five-stage training loss decreased from 1.632237 to 0.578615. These numbers describe the synthetic training run, not performance on a real remote sensing dataset.

The final saliency, binary map, heatmap, overlay, float probabilities, five auxiliary/final stage images, synthetic checkpoint, JSON summary and offline HTML report were generated successfully. The prepared preview was visually inspected. A separate Node.js check exercised threshold changes, foreground pixel counting, opacity, visibility, accessibility state and embedded-image sources in the actual report script.

## Scope and reproducibility

No ORSSD, EORSSD or ORSI-4199 images or original PIFRNet weights were available for this task. No benchmark scores, accuracy rankings or published training results are claimed from these checks. Details left open by the article are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md), including optimizer discrepancies, encoder stage alignment, attention grouping and reconstruction settings.

The supplied GitHub Actions matrix targets Python 3.10 and 3.12; it has not been executed remotely during this local code-writing task. Machine-readable details are in [docs/validation.json](docs/validation.json). The demo checkpoint and generated run folders are excluded from the GitHub release package.

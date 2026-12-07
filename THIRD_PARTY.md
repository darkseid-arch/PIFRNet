# Dependencies and acknowledgements

This release uses installed dependencies rather than bundling their source trees or pretrained weights.

- [PyTorch](https://github.com/pytorch/pytorch) provides tensor operations, autograd and checkpointing.
- [TorchVision](https://github.com/pytorch/vision) provides the ResNet-101/ResNet-50 encoders and optional ImageNet initialization.
- [timm](https://github.com/huggingface/pytorch-image-models) provides PVTv2 feature extraction and its pretrained-weight interface. Its PVTv2 implementation is used as a dependency, including the reduced demonstration variant.
- [PVT authors' repository](https://github.com/whai362/PVT) documents the original PVT/PVTv2 models and their variants.
- [PySODMetrics](https://github.com/lartpang/PySODMetrics) provides standard saliency metric implementations. Its evaluation preprocessing and threshold aggregation are reported explicitly.
- NumPy and Pillow provide numerical/image utilities. PySODMetrics also installs its scientific-image dependencies.

Dependency licenses apply to their respective packages. Consult each linked project for its license and citation requirements. No dependency license is presented as the selected license for this project's newly written code.

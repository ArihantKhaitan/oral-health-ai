# Model

- `convnext_tiny.onnx`: ConvNeXt-Tiny. Outputs `probs` (12 classes) and `cam` (a 7x7 map per class, used for the heatmap).
- `dinov2_small.onnx`: DINOv2 ViT-S/14. Outputs `probs`.
- `model_info.json`: class names, preprocessing, calibration, alert level and test metrics. The app reads everything from here.

`training/export_onnx.py` writes the networks and `training/evaluate.py` adds the settings and metrics. See
[training](../training/README.md). Models from earlier versions are in the git history.

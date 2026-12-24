# Model

- `oral_health_b0.onnx`: EfficientNet-B0, 224x224 RGB input, outputs `probs` (12 classes) and `cam` (a 7x7 map per class).
- `model_info.json`: class names, preprocessing, calibration, alert level and test metrics. The app reads everything from here.

`training/export_onnx.py` writes the network and `training/evaluate.py` updates the settings and metrics. See [training](../training/README.md).

The Keras model used up to version 3 (`oral_disease_model.h5`) is in the git history.

"""Model loading, preprocessing, prediction and heatmaps.

The network ships as an ONNX file with two outputs per image:
  probs  class probabilities
  cam    one 7x7 evidence map per class (exact class activation map)
Nothing here depends on Streamlit, so it can be used from scripts and tests.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).resolve().parent.parent / 'model'
NOT_A_MOUTH, HEALTHY = 'Not_A_Mouth', 'Normal_Mouth'
SUSPICIOUS = ('Oral_Cancer', 'Leukoplakia', 'Lichen_Planus', 'Submucous_Fibrosis')


@dataclass
class Result:
    status: str                 # 'ok', 'unsure' or 'not_mouth'
    top: str                    # most likely class, Not_A_Mouth excluded unless status is 'not_mouth'
    confidence: float           # 0-100
    scores: dict                # class -> 0-100, highest first
    suspicious: float           # 0-100, cancer + pre-cancerous conditions added together
    flagged: bool               # suspicious score is at or above the alert level
    heatmap: np.ndarray = field(repr=False, default=None)


def load_photo(file):
    """Open an uploaded file as an upright RGB image. Phone photos store their rotation in EXIF."""
    return ImageOps.exif_transpose(Image.open(file)).convert('RGB')


def photo_issues(image):
    """Problems that make a result less reliable, as text keys: small, dark, bright, blur."""
    issues = []
    if min(image.size) < 160:
        issues.append('small')
    small = image.convert('L')
    small.thumbnail((384, 384))
    g = np.asarray(small, np.float32)
    if g.mean() < 45:
        issues.append('dark')
    elif (g > 250).mean() > 0.35:
        issues.append('bright')
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    contrast = max(float(g.std()), 1.0)
    if lap.std() / contrast < BLUR_LIMIT:
        issues.append('blur')
    return issues


BLUR_LIMIT = 0.06     # sharp photos score above 0.08, visibly blurred ones around 0.04


class OralModel:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        self.info = json.loads((model_dir / 'model_info.json').read_text(encoding='utf-8'))
        self.classes = self.info['classes']
        self.size = self.info['img_size']
        self.mean = np.array(self.info['mean'], np.float32)
        self.std = np.array(self.info['std'], np.float32)
        self.session = ort.InferenceSession(str(model_dir / self.info['file']), providers=['CPUExecutionProvider'])
        self.suspicious_ix = [self.classes.index(c) for c in SUSPICIOUS]

    def preprocess(self, image):
        """RGB image -> 1x3xHxW float array, scaled the same way as in training."""
        small = image.convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = (np.asarray(small, np.float32) / 255.0 - self.mean) / self.std
        return x.transpose(2, 0, 1)[None]

    def run(self, image):
        """Raw probabilities and evidence maps, averaged over the photo and its mirror image."""
        x = self.preprocess(image)
        probs, cam = self.session.run(['probs', 'cam'], {'image': np.concatenate([x, x[..., ::-1]])})
        return probs.mean(0), (cam[0] + cam[1][..., ::-1]) / 2

    def predict(self, image):
        probs, cam = self.run(image)
        probs = calibrate(probs, self.info['temperature'])
        not_mouth = self.classes.index(NOT_A_MOUTH)
        order = [i for i in np.argsort(-probs) if i != not_mouth]
        top, suspicious = order[0], float(probs[self.suspicious_ix].sum())
        if probs[not_mouth] >= 0.5:
            status, top = 'not_mouth', not_mouth
        elif probs[top] < self.info['unsure_below']:
            status = 'unsure'
        elif self.classes[top] == HEALTHY and suspicious >= self.info['alert_level'] / 2:
            status = 'unsure'       # never show a green "healthy" next to a raised suspicious score
        else:
            status = 'ok'
        return Result(
            status=status, top=self.classes[top], confidence=float(probs[top]) * 100,
            scores={self.classes[i]: float(probs[i]) * 100 for i in order},
            suspicious=suspicious * 100,
            flagged=status != 'not_mouth' and suspicious >= self.info['alert_level'],
            heatmap=None if status == 'not_mouth' else overlay_heatmap(image, cam[top]),
        )


def calibrate(probs, temperature):
    """Temperature scaling: makes a stated 80% mean right about 80% of the time. Fitted in training/evaluate.py."""
    logits = np.log(np.clip(probs, 1e-9, 1)) / temperature
    scaled = np.exp(logits - logits.max(-1, keepdims=True))
    return scaled / scaled.sum(-1, keepdims=True)


def overlay_heatmap(image, cam, strength=0.5, width=640):
    """Blend a blue-to-red evidence map over the photo, keeping the photo's proportions."""
    base = image.convert('RGB')
    base = base.resize((width, max(1, round(width * base.height / base.width))), Image.Resampling.BILINEAR)
    m = np.maximum(cam, 0).astype(np.float32)
    m = m / m.max() if m.max() > 0 else m
    m = np.asarray(Image.fromarray(m).resize(base.size, Image.Resampling.BICUBIC)).clip(0, 1)[..., None]
    jet = np.clip(1.5 - np.abs(4 * m - np.array([3, 2, 1], np.float32)), 0, 1) * 255
    return (np.asarray(base, np.float32) * (1 - strength) + jet * strength).astype(np.uint8)

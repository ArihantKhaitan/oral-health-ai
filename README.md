# 🦷 Oral Health AI

Take a photo of your mouth and get a first check for 10 conditions, in English or Hindi. Built for early detection of
oral cancer and the pre-cancerous conditions linked to tobacco, gutkha and supari.

[Live demo](https://huggingface.co/spaces/Arihant2409/oral-health-ai) · [Report a bug](https://github.com/ArihantKhaitan/oral-health-ai/issues) · [How it was trained](training/README.md)

> **This is a screening aid, not a diagnosis.** It misses some cancers and raises some false alarms. If you have a sore
> that has not healed in two weeks, a lump, or a white or red patch, see a dentist or doctor whatever this app says.

<img src="docs/screenshot.png" alt="Result page showing a heatmap, the closest match and the suspicious-lesion score" width="560">

## What it does

- **Names the closest match** among oral cancer, leukoplakia, oral lichen planus, submucous fibrosis, ulcers, gingivitis,
  caries, calculus, tooth discoloration and hypodontia, or a healthy mouth.
- **Gives a suspicious-lesion score**: cancer and the three pre-cancerous conditions added together, with an alert level.
  It can raise an alert even when another condition is listed first.
- **Shows where it looked**, with a heatmap over your photo.
- **Says when it does not know.** It answers "not sure" when confidence is low, and turns away photos that are not a mouth.
- **Checks the photo** for blur, darkness and size, and applies phone rotation.
- **Asks about risk factors and warning signs.** A warning sign always leads to "see a dentist", whatever the photo shows.
- **Makes a report** to save, print or show a dentist, in English or Hindi.

## Results

Scored on 590 mouth photos kept out of training. No copy of any test photo appears in training.

| Measure | Result | 95% range |
|---|---|---|
| Suspicious lesions flagged (sensitivity) | **94%** | 90–96% |
| Other photos not flagged (specificity) | **95%** | 92–97% |
| Oral cancers flagged as suspicious | **95%** (58 of 61) | 87–98% |
| Exact condition correct | **79%** | 76–82% |
| Exact condition, averaged over conditions | 74% | |
| Photos that are not a mouth, turned away | 220 of 220 | |

It is better at "this needs a doctor" than at naming which lesion it is. Caries, discoloration, ulcers, leukoplakia and
lichen planus are right only about 60% of the time.

**On a separate clinical set** of 302 benign and malignant lesions, never used in training, it flagged 90% of the malignant
ones but also 44% of the benign ones (AUC 0.85). Expect false alarms on harmless lesions.

![Confusion matrix](results/confusion_matrix.png)

Every number is in [results/metrics.json](results/metrics.json).

### Why this is lower than the 87% claimed by version 3

The 10,860 images behind version 3 were mostly rotated and recoloured copies of far fewer photos, so copies of the same photo
almost certainly sat in both training and test. It scored 90% on copied caries photos but 51% on the originals. On the same clean test photos and the original 8 conditions:

| Version | Correct |
|---|---|
| Version 3 as deployed (a loading bug made it answer "Gingivitis" for every photo) | 11% |
| Version 3 with the bug fixed | 55% |
| **Version 4** | **84%** |

## Run it

```bash
git clone https://github.com/ArihantKhaitan/oral-health-ai.git
cd oral-health-ai
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker:

```bash
docker build -t oral-health-ai .
docker run -p 8501:8501 oral-health-ai
```

Tests: `pip install pytest && pytest`. Update the live demo: `bash deploy_space.sh`

## How it works

EfficientNet-B0, pretrained on ImageNet and fine-tuned on public oral photos, then exported to ONNX (8 MB). It needs no
TensorFlow or PyTorch to run and takes well under a second per photo on a CPU.

The network ends in average pooling and one linear layer, so the heatmap is computed exactly from the model's own weights.
Confidence is calibrated, and the alert level is chosen on validation photos to catch at least 92% of lesions.

```
app.py              Streamlit interface
oral_ai/model.py    loading, prediction, heatmap, photo checks (no Streamlit, usable from scripts)
oral_ai/content.py  all text, English and Hindi
oral_ai/report.py   downloadable report
model/              ONNX model and its settings
training/           full pipeline, from download to evaluation
results/            metrics and plots
tests/              automated tests
deploy_space.sh     publishes the app to the Hugging Face Space
```

Use the model from Python:

```python
from oral_ai.model import OralModel, load_photo

result = OralModel().predict(load_photo('mouth.jpg'))
print(result.top, result.confidence, result.suspicious, result.flagged)
```

## Limits

- Tested only on public photo collections, never in a clinic or on the general public.
- The expert-labelled lesions come from one group in China. Accuracy on Indian patients, other skin tones and other phones is
  not established.
- Photos of the same patient may exist in both training and test, because the sources do not publish patient identity.
- A photo shows only the surface. Early cancer can be invisible.

## Licence

Code: [MIT](LICENSE). The model was trained on some non-commercial sources, so use it for non-commercial purposes only.
[Data sources and licences](training/README.md#data).

Made by [Arihant Khaitan](https://github.com/ArihantKhaitan).

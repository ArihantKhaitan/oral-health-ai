# Oral Health AI

Take a photo of your mouth and get a first check for ten conditions, in English or Hindi. Built for early detection of
mouth cancer and the pre-cancerous conditions linked to tobacco, gutkha and supari.

[Live demo](https://huggingface.co/spaces/Arihant2409/oral-health-ai) | [Report a problem](https://github.com/ArihantKhaitan/oral-health-ai/issues) | [How it was trained](training/README.md)

> **This is a first check, not a diagnosis.** It misses some cancers and raises some false alarms. If you have a sore
> that has not healed in two weeks, a lump, or a white or red patch, see a dentist or doctor whatever this app says.

![Result page: the closest match, what to do, similarity to cancer or pre-cancer, and where the AI looked](docs/screenshot.png)

## What it does

- **Names the closest match** among mouth cancer, leukoplakia, oral lichen planus, submucous fibrosis, mouth ulcers,
  gingivitis, tooth decay, tartar, tooth discoloration and missing teeth, or a healthy mouth.
- **Shows how similar the photo is to cancer or pre-cancer**, with an alert level. It can raise an alert even when another
  condition is named first.
- **Shows where it looked**, over your photo.
- **Says when it has no clear answer**, and turns away photos that are not a mouth.
- **Checks the photo** for blur, darkness and size.
- **Asks about warning signs and habits.** A warning sign always leads to "see a dentist", whatever the photo shows.
- **Makes a report** to show a dentist.

## Results

Scored on 590 mouth photos kept out of training. No copy of any test photo appears in training.

| Measure | Result | 95% range | Version 4 |
|---|---|---|---|
| Cancer and pre-cancer photos that raise an alert | **98%** | 96-99% | 94% |
| Mouth cancer photos that raise an alert | **98%** (60 of 61) | 91-100% | 95% |
| Other mouth photos that raise a false alert | **9%** | 7-13% | 5% |
| Exact condition correct | **84%** | 80-86% | 79% |
| Exact condition, averaged over conditions | **80%** | | 74% |
| Photos that are not a mouth, turned away | 220 of 220 | | 220 of 220 |

Photos from sources the first test did not cover:

| Test | Version 5 | Version 4 |
|---|---|---|
| Healthy clinic close-ups called healthy (150) | **100%** | 31% |
| Tooth decay from another collection called decay (120) | **85%** | 36% |
| Everyday dental photos with dentists' labels: answer is among the labels (66) | 32% | 29% |

The healthy close-ups come from the same clinic as some training photos, so expect less than 100% elsewhere. The last row is
the honest weak point: teeth with fillings, crowns or braces, or several problems at once, are still hard.

On a separate clinical set of 302 benign and malignant lesions, never used in training, it raised an alert for 99% of the
malignant ones and also for 79% of the benign ones. Treat an alert as "have this looked at", not as "this is cancer".

![Confusion matrix](results/confusion_matrix.png)

Every number is in [results/metrics.json](results/metrics.json). Settings such as the alert level were chosen on separate validation
photos. The rule for the alert level was made more cautious once, after a first test run showed it missing 10% of lesions.

### Why not 100%, and why version 3 claimed 87%

The 10,860 images behind version 3 were mostly rotated and recoloured copies of far fewer photos, so copies of the same photo
almost certainly sat in both training and test. It scored 90% on copied decay photos but 51% on the originals. A loading bug also
made the deployed version answer "Gingivitis" for every photo. Some conditions do look alike in a photo, and some public labels are
wrong, so an honest test does not reach 100%.

## Run it

```bash
git clone https://github.com/ArihantKhaitan/oral-health-ai.git
cd oral-health-ai
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8501. Or with Docker:

```bash
docker build -t oral-health-ai .
docker run -p 8501:8501 oral-health-ai
```

Tests: `pip install pytest httpx && pytest`. Update the live demo: `bash deploy_space.sh`

## How it works

Two networks look at every photo and their answers are averaged: ConvNeXt-Tiny and DINOv2 ViT-S, both pretrained and then
fine-tuned on public mouth photos. They run with ONNX Runtime, 50 MB in total, and need no PyTorch or TensorFlow. A check takes about
a second on a CPU. The heatmap comes from the ConvNeXt network's own last layer.

The website is plain HTML, CSS and JavaScript on a small Starlette server. Photos are shrunk in the browser, checked in memory and
never saved.

```
app.py              starts the server
oral_ai/server.py   the page and its two endpoints
oral_ai/model.py    loading, prediction, heatmap, photo checks (usable from scripts)
oral_ai/content.py  all text, English and Hindi
oral_ai/chart.py    draws the dental chart on the front page
oral_ai/report.py   downloadable report
web/                page, styles, script, fonts
model/              the two networks and their settings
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

- Tested only on public photo collections, never in a clinic.
- Not tested separately on Indian patients. The expert-labelled lesions come from one group in China.
- Photos of the same patient may exist in both training and test, because the sources do not publish patient identity.
- A photo shows only the surface. Early cancer can be invisible.

## Licence

Code: [MIT](LICENSE). Typeface: Anek by Ek Type, [SIL Open Font License](web/static/fonts/OFL.txt). The model was trained on some
non-commercial sources, so use it for non-commercial purposes only. [Data sources and licences](training/README.md#data).

Made by [Arihant Khaitan](https://github.com/ArihantKhaitan).

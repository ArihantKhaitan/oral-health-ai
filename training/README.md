# Training

Five steps, each a plain script. `WORK` is any empty folder with about 8 GB free.

```bash
pip install -r training/requirements.txt
python training/prepare_data.py WORK        # download and resize the photos
python training/group_duplicates.py WORK    # find copies of the same photo
python training/build_dataset.py WORK       # clean labels, split, pack
cd WORK && python ../training/train.py 12 4800 best.pt    # about 70 minutes on 2 CPU cores
cd - && python training/export_onnx.py WORK/best.pt 12 model/oral_health_b0.onnx
python training/evaluate.py WORK            # calibrate on validation, score on test
```

Training saves after every epoch, so an interrupted run continues when you start it again. On a machine with 8 GB or
less, set `ONE_EPOCH=1` and repeat the command until it finishes.

## Data

| Source | Used for | Licence |
|---|---|---|
| [HRruiH/Dataset-of-oral-mucosal-diseases](https://huggingface.co/datasets/HRruiH/Dataset-of-oral-mucosal-diseases) ([paper](https://doi.org/10.1186/s12903-025-07582-y)) | Cancer, leukoplakia, lichen planus, submucous fibrosis, healthy mouths. Labelled by experts. | Apache 2.0 |
| [salmansajid05/oral-diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) | Caries, calculus, gingivitis, ulcers, discoloration, hypodontia | see Kaggle page |
| [shivam17299/oral-cancer-lips-and-tongue-images](https://www.kaggle.com/datasets/shivam17299/oral-cancer-lips-and-tongue-images) | Cancer and healthy lips and tongues | see Kaggle page |
| [zaidpy/oral-cancer-dataset](https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset) | Healthy mouths (picked by eye). Lesions of unknown type. | see Kaggle page |
| [GPrabhanjana/oral-images](https://huggingface.co/datasets/GPrabhanjana/oral-images) | External test only, never trained on | not stated |
| [FFHQ](https://github.com/NVlabs/ffhq-dataset) portraits, cropped to the teeth | Healthy smiles | CC BY-NC-SA 4.0 (non-commercial) |
| [COCO](https://cocodataset.org) | "Not a mouth" examples | CC BY 4.0 (annotations) |

No photos are stored in this repository. Because some sources are non-commercial, treat the trained model as
non-commercial too.

## What was wrong with the data

Finding these mattered more than any change to the network.

* **Copies of the same photo.** The dental set has about 5,500 files but only about 1,100 different photos.
  The rest are rotated, flipped or recoloured copies. A random split puts copies of one photo in both training and
  test, which inflates accuracy. `group_duplicates.py` finds the copies and keeps each group on one side.
* **One photo, two labels.** About 50 photos are filed under both calculus and gingivitis. They keep both labels, and
  either answer counts as right.
* **Wrong cancer labels.** The scraped "CANCER" folder contains over 120 photos that the original clinical set labels
  as benign. Those were dropped. The remaining photos only teach "suspicious, type unknown".
* **Sick "healthy" photos.** 64 photos in the "NON CANCER" folder show stained, missing or decayed teeth. They were
  removed by eye (`curation.json`).
* **No healthy teeth.** Healthy photos were almost all tongues and open mouths, so any close-up of good teeth was called
  a disease. Cropped smiles fix that.

`split.json` records exactly which photo went where, so the published numbers can be reproduced.

## Known limits

* Patient identity is not published for any source, so two different photos of one patient could still land on both sides
  of the split. Neighbouring files from the same clinic session are kept together to reduce this.
* The expert-labelled lesions come from one group in China. Performance on other phones, skin tones and lighting is
  not established.
* Healthy smiles are presumed healthy, not examined by a dentist.

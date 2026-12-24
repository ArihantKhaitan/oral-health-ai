# Training

`WORK` is any empty folder with about 25 GB free. The steps download several large photo collections, so run them on a
machine meant for that.

```bash
pip install -r training/requirements.txt
python training/prepare_data.py WORK        # download, and keep the photos listed in dataset.json
python training/build_dataset.py WORK       # pack them into one array
cd WORK
python ../training/train.py 8 4608 cx.pt convnext_tiny.in12k_ft_in1k 3e-4 0.8
python ../training/train.py 6 4608 dn.pt vit_small_patch14_reg4_dinov2.lvd142m 2e-4 0.75
cd -
python training/export_onnx.py WORK         # write the two ONNX files
python training/evaluate.py WORK            # calibrate on validation photos, score on test photos
python training/plots.py WORK cx.pt dn.pt
```

Each network took one to one and a half hours on 2 CPU cores. Training saves after every pass, so an interrupted run continues when
you start it again. With 8 GB of memory or less, set `ONE_EPOCH=1` and repeat the command until it finishes.

`dataset.json` lists every photo used, with its labels, its split and its duplicate group, so the published numbers can be
reproduced exactly.

## Data

| Source | Used for | Licence |
|---|---|---|
| [HRruiH/Dataset-of-oral-mucosal-diseases](https://huggingface.co/datasets/HRruiH/Dataset-of-oral-mucosal-diseases) ([paper](https://doi.org/10.1186/s12903-025-07582-y)) | Cancer, leukoplakia, lichen planus, submucous fibrosis, healthy mouths. Labelled by experts. | Apache 2.0 |
| [salmansajid05/oral-diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) | Decay, tartar, gingivitis, ulcers, discoloration, missing teeth | not stated |
| [DentalAI](https://www.kaggle.com/datasets/pawanvalluri/dental-segmentation) | Decay, outlined on each photo | CC BY 4.0 |
| [AlphaDent](https://huggingface.co/datasets/ZFTurbo/AlphaDent) | Decay, outlined by dentists | Apache 2.0 |
| [MetaDent](https://huggingface.co/datasets/dengwenhui/MetaDent) | Healthy teeth: clinic photos of teeth without decay, plus web photos checked by eye. Also 66 photos with dentists' labels, test only. | CC BY-NC 4.0 |
| [Gingivitis captioning set](https://data.mendeley.com/datasets/3253gj88rr/1) ([copy used](https://huggingface.co/datasets/ekacare/IntraOral_Gingivitis_Image_Captioning)) | Gingivitis, graded by three dentists | CC BY 4.0 |
| [shivam17299/oral-cancer-lips-and-tongue-images](https://www.kaggle.com/datasets/shivam17299/oral-cancer-lips-and-tongue-images) | Cancer and healthy lips and tongues | see Kaggle page |
| [zaidpy/oral-cancer-dataset](https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset), [muhammadatef](https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification) | Healthy mouths (picked by eye). Lesions of unknown type. | see Kaggle pages |
| [GPrabhanjana/oral-images](https://huggingface.co/datasets/GPrabhanjana/oral-images) | External test only, never trained on | not stated |
| [FFHQ](https://github.com/NVlabs/ffhq-dataset) portraits, cropped to the teeth | Healthy smiles | CC BY-NC-SA 4.0 |
| [COCO](https://cocodataset.org) | "Not a mouth" examples | see COCO terms |

No photos are stored in this repository. Several sources are non-commercial, so treat the trained model as
non-commercial too.

## What was wrong with the data

* **Copies of the same photo.** The main dental set has about 5,500 files but only about 1,100 different photos. The rest are
  rotated, flipped or recoloured copies. A random split puts copies of one photo in both training and test, which inflates
  accuracy. `group_duplicates.py` finds the copies, and each group stays on one side. The sources also copy from each other: 360 of the
  photos added in version 5 were copies of photos already held out for testing. They were removed.
* **One photo, two labels.** About 50 photos are filed under both tartar and gingivitis. They keep both labels, and either
  answer counts as right.
* **Wrong cancer labels.** One scraped "CANCER" folder contains over 120 photos that the original clinical set labels as benign.
  Those were dropped. The remaining photos only teach "suspicious, type unknown".
* **Sick "healthy" photos.** 64 photos in the "NON CANCER" folder show stained, missing or decayed teeth. They were removed by eye.
* **No healthy close-ups.** Version 4 had almost no photos of healthy teeth taken in a clinic, so it called 60% of them
  gingivitis. Version 5 adds about 1,000 of them.

312 web photos in the training set were labelled by eye during development, not by a dentist. None of them is used for testing.

## Known limits

* Patient identity is not published for any source, so two different photos of one patient could land on both sides of a
  split. This matters most for the healthy clinic close-ups, which show each child from several angles.
* The expert-labelled lesions come from one group in China. Performance on Indian patients is not established.
* Healthy smiles and clinic close-ups are free of decay or look healthy. They were not certified as fully healthy.

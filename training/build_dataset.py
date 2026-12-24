"""Step 2. Pack the photos listed in dataset.json into one array.

    python training/build_dataset.py WORK_DIR

dataset.json records, for every photo used, its labels, its split and its duplicate group. It was made with
group_duplicates.py and checks by eye. The rules behind it are in training/README.md.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['Calculus', 'Caries', 'Gingivitis', 'Hypodontia', 'Normal_Mouth', 'Oral_Cancer', 'Tooth Discoloration', 'Ulcers',
           'Leukoplakia', 'Lichen_Planus', 'Submucous_Fibrosis', 'Not_A_Mouth']


def main(work):
    work = Path(work)
    photos = json.loads((Path(__file__).parent / 'dataset.json').read_text())
    labels = np.zeros((len(photos), len(CLASSES)), np.float32)
    pixels = np.lib.format.open_memmap(work / 'ds_x.npy', 'w+', np.uint8, (len(photos), 256, 256, 3))
    for i, photo in enumerate(photos):
        for name in photo['labels']:
            if name in CLASSES:
                labels[i, CLASSES.index(name)] = 1
        pixels[i] = cv2.cvtColor(cv2.resize(cv2.imread(str(work / photo['file'])), (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    pixels.flush()
    has = lambda name: np.array([name in photo['labels'] for photo in photos])
    np.savez(work / 'ds.npz', Y=labels, sus=has('suspicious'), ext=np.where(has('malignant'), 1, np.where(has('benign'), 0, -1)),
             split=np.array([p['split'] for p in photos]), g=np.array([p['group'] for p in photos]), p=np.array([p['file'] for p in photos]))
    (work / 'meta.json').write_text(json.dumps({'classes': CLASSES}))


if __name__ == '__main__':
    main(sys.argv[1])

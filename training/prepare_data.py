"""Step 1. Download the public datasets and save every photo at a common size under <work>/img.

    python training/prepare_data.py WORK_DIR

Needs about 25 GB free. Nothing here is committed to the repository. See training/README.md for sources and licences.
"""
import glob
import io
import json
import random
import subprocess
import sys
import urllib.request
import warnings
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings('ignore', category=UserWarning)
SHORT_SIDE = 320
WANTED = {photo['file'] for photo in json.loads((Path(__file__).parent / 'dataset.json').read_text())}
KAGGLE = {'dentalai': 'pawanvalluri/dental-segmentation', 'atef': 'muhammadatef/oral-cancer-images-for-classification', 'main': 'salmansajid05/oral-diseases', 'liptongue': 'shivam17299/oral-cancer-lips-and-tongue-images', 'zaid': 'zaidpy/oral-cancer-dataset'}
HF = 'https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/default/{}/{:04d}.parquet'
PARQUET = {**{f'hr{i}': HF.format('HRruiH/Dataset-of-oral-mucosal-diseases', 'train', i) for i in range(3)},
           'gp0': HF.format('GPrabhanjana/oral-images', 'train', 0), 'coco': HF.format('detection-datasets/coco', 'val', 0),
           **{f'metadent{i}': f'https://huggingface.co/datasets/dengwenhui/MetaDent/resolve/main/data/train-{i:05d}-of-00010.parquet' for i in range(10)},
           **{f'ffhq{i}': HF.format('pravsels/FFHQ_1024', 'partial-train', i) for i in range(6)}}
ALPHADENT = 'https://huggingface.co/datasets/ZFTurbo/AlphaDent/resolve/main/AlphaDent.zip'
GINGIVITIS = 'https://huggingface.co/datasets/ekacare/IntraOral_Gingivitis_Image_Captioning/resolve/main/{}'
FOLDERS = {
    'main/Calculus/Calculus': 'main/Calculus', 'main/Gingivitis/Gingivitis': 'main/Gingivitis', 'main/hypodontia/hypodontia': 'main/Hypodontia',
    'main/Data caries/Data caries/caries orignal data set/done': 'main/Caries',
    'main/Mouth Ulcer/Mouth Ulcer/ulcer original dataset/ulcer original dataset': 'main/Ulcers',
    'main/Tooth Discoloration/Tooth Discoloration /tooth discoloration original dataset/tooth discoloration original dataset': 'main/Tooth Discoloration',
    'liptongue/OralCancer/cancer': 'lip/cancer', 'liptongue/OralCancer/non-cancer': 'lip/non',
    'zaid/Oral Cancer/Oral Cancer Dataset/CANCER': 'zaid1/cancer', 'zaid/Oral Cancer/Oral Cancer Dataset/NON CANCER': 'zaid1/non',
    'zaid/Oral cancer Dataset 2.0/OC Dataset kaggle new/CANCER': 'zaid2/cancer', 'zaid/Oral cancer Dataset 2.0/OC Dataset kaggle new/NON CANCER': 'zaid2/non'}


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix('.part')
        subprocess.run(['curl', '-fsSL', '-o', str(part), url], check=True)
        part.rename(path)


def save(im, path):
    im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((SHORT_SIDE * 2, SHORT_SIDE * 2), Image.BILINEAR)
    k = SHORT_SIDE / min(im.size)
    if k < 1:
        im = im.resize((max(SHORT_SIDE, round(im.width * k)), max(SHORT_SIDE, round(im.height * k))), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=92)


def from_file(job):
    source, target = job
    try:
        save(Image.open(source), Path(target))
    except Exception as e:
        print('skipped', source, e)


def rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(16, columns=columns):
        yield from batch.to_pylist()


def from_parquet(job):
    path, source, out = job
    names = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b'huggingface'])['info']['features']['label']['names']
    for n, r in enumerate(rows(path)):
        stem = Path(r['image'].get('path') or 'x').stem.replace(' ', '')
        save(Image.open(io.BytesIO(r['image']['bytes'])), out / source / names[r['label']] / f'{path.stem[-1]}_{n}_{stem}.jpg')


def from_metadent(job):
    path, out = job
    for r in rows(path, ['id', 'image', 'source']):
        target = f"img/meta/{r['source']}/{r['id']}.jpg"
        if target in WANTED:
            save(Image.open(io.BytesIO(r['image']['bytes'])), out / target[4:])


def gingivitis(out):
    names = [f'{split}-{i:05d}.parquet' for split, count in (('train', 100), ('test', 100), ('validation', 100)) for i in range(count)]
    for name in names:
        wanted = [p for p in WANTED if p.startswith(f'img/eka/x/{name[:-8]}_')]
        if wanted:
            data = urllib.request.urlopen(GINGIVITIS.format(name)).read()
            photos = pq.read_table(io.BytesIO(data), columns=['Image'])['Image'].to_pylist()
            for p in wanted:
                save(Image.open(io.BytesIO(photos[int(Path(p).stem.split('_')[-1])])), out / p[4:])


def extra_sources(raw, out):
    """Sources added in version 5. Only the photos listed in dataset.json are kept."""
    jobs = [(p, str(out / 'dai' / 'x' / (Path(p).name.split('_jpg')[0] + '_' + Path(p).name.split('.rf.')[1][:6] + '.jpg'))) for p in glob.glob(f'{raw}/dentalai/dentalai-2/*/*.jpg')]
    for folder, target in (('normal', 'non'), ('Oral Cancer photos', 'cancer')):
        jobs += [(p, str(out / 'atef' / target / f'{i}.jpg')) for i, p in enumerate(sorted(glob.glob(f'{raw}/atef/dataset/{folder}/*')))]
    with Pool() as pool:
        pool.map(from_file, [(a, b) for a, b in jobs if 'img/' + str(Path(b).relative_to(out)) in WANTED], 16)
        pool.map(from_metadent, [(raw / f'metadent{i}.parquet', out) for i in range(10)])
    fetch(ALPHADENT, raw / 'alphadent.zip')
    with zipfile.ZipFile(raw / 'alphadent.zip') as archive:
        for name in archive.namelist():
            if f'img/alpha/x/{Path(name).stem}.jpg' in WANTED and not name.endswith('.txt'):
                save(Image.open(io.BytesIO(archive.read(name))), out / 'alpha' / 'x' / f'{Path(name).stem}.jpg')
    gingivitis(out)


def smiles(files, out, seed, tag, faces=False):
    """Crop the teeth from aligned portraits: presumed healthy teeth, which the medical sets lack."""
    rnd, n = random.Random(seed), 0
    out.mkdir(parents=True, exist_ok=True)
    for path in files:
        for r in rows(path):
            im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB').resize((1024, 1024))
            n += 1
            if faces and n % 4 == 0:     # whole faces teach the model what is not a mouth close-up
                save(im, out.parent.parent / 'neg' / 'face' / f'{n}.jpg')
            hsv = lambda box: np.asarray(im.crop(box).convert('HSV')).astype(float)
            cheek, other, mouth = hsv((330, 560, 400, 640)), hsv((624, 560, 694, 640)), hsv((400, 690, 624, 800))
            saturation = min(np.median(cheek[..., 1]), np.median(other[..., 1]))
            teeth = (mouth[..., 1] < .62 * saturation) & (mouth[..., 2] > .62 * np.median(cheek[..., 2]))
            if teeth.mean() < .12:
                continue
            ys, xs = np.where(teeth)
            cx, cy, w = 400 + np.median(xs), 690 + np.median(ys), rnd.randint(115, 185)
            h = int(w * rnd.uniform(.62, .9))
            im.crop((int(cx - w), int(cy - h), int(cx + w), int(cy + h))).save(out / f'{teeth.mean():.2f}_{tag}{n}.jpg', quality=93)


def main(work):
    raw, out = Path(work) / 'raw', Path(work) / 'img'
    for name, slug in KAGGLE.items():
        fetch(f'https://www.kaggle.com/api/v1/datasets/download/{slug}', raw / f'{name}.zip')
        if not (raw / name).exists():
            zipfile.ZipFile(raw / f'{name}.zip').extractall(raw / name)
    for name, url in PARQUET.items():
        fetch(url, raw / f'{name}.parquet')
    jobs = [(p, str(out / target / (Path(p).stem.replace(' ', '') + '.jpg')))
            for folder, target in FOLDERS.items() for p in sorted(glob.glob(glob.escape(str(raw / folder)) + '/*'))]
    with Pool() as pool:
        pool.map(from_file, jobs, 16)
        pool.map(from_parquet, [(raw / f'{n}.parquet', n[:-1], out) for n in ('hr0', 'hr1', 'hr2', 'gp0')])
    smiles([raw / f'ffhq{i}.parquet' for i in (0, 1)], out / 'smile' / 'x', 4, '', faces=True)
    smiles([raw / f'ffhq{i}.parquet' for i in (2, 3, 4, 5)], out / 'smile' / 'x', 5, 'b')
    for n, r in enumerate(rows(raw / 'coco.parquet', ['image']), 1):
        if n % 2 == 0:
            save(Image.open(io.BytesIO(r['image']['bytes'])), out / 'neg' / 'coco' / f'{n}.jpg')
    extra_sources(raw, out)


if __name__ == '__main__':
    main(sys.argv[1])

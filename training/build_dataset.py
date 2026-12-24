"""Step 3. Resolve labels, split by photo group, and pack the images into one array.

    python training/build_dataset.py WORK_DIR

Rules:
  * All copies of a photo, and neighbouring files from the same clinic session, stay in one split.
  * Validation and test hold one copy per photo, the least edited one.
  * The benign/malignant clinical set is kept aside completely, as an external test.
  * Scraped "cancer" photos are only trusted as "suspicious, type unknown", because that folder also
    contains photos the clinical set labels benign. Those are dropped.
"""

import collections
import glob
import json
import os
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

CURATION = json.loads((Path(__file__).parent / 'curation.json').read_text())
SPLIT_FILE = Path(__file__).resolve().parent / 'split.json'     # the split behind the published numbers; delete it to draw a new one
RELEASED = {p: s for s, names in json.loads(SPLIT_FILE.read_text()).items() for p in names} if SPLIT_FILE.exists() else {}
os.chdir(sys.argv[1])
random.seed(7)
rng = np.random.RandomState(7)
CL = [
    'Calculus',
    'Caries',
    'Gingivitis',
    'Hypodontia',
    'Normal_Mouth',
    'Oral_Cancer',
    'Tooth Discoloration',
    'Ulcers',
    'Leukoplakia',
    'Lichen_Planus',
    'Submucous_Fibrosis',
    'Not_A_Mouth',
]
HR = {'Normal': 'Normal_Mouth', 'OCA': 'Oral_Cancer', 'OLK': 'Leukoplakia', 'OLP': 'Lichen_Planus', 'OSF': 'Submucous_Fibrosis'}
z = np.load('groups.npz')
g = z['g']
f = z['f']
bad = set(CURATION['non_cancer'])
D = collections.defaultdict(list)
for a, p in zip(g, f):
    s, c = p.split('/')[1:3]
    if s == 'gp':
        l = 'EXT1' if c[0] == 'm' else 'EXT0'
    elif s == 'main':
        l = c
    elif s == 'hr':
        l = HR[c]
    elif s == 'lip':
        l = 'Oral_Cancer' if c == 'cancer' else 'Normal_Mouth'
    elif c == 'cancer':
        l = 'SUS'
    elif p in bad:
        l = 'BAD'
    else:
        l = 'Normal_Mouth' if s == 'zaid2' else 'NZ1'
    D[a].append((l, p))
DENT = {'Calculus', 'Caries', 'Gingivitis', 'Hypodontia', 'Tooth Discoloration'}
rec = []
drop = collections.Counter()


def clean(p):  # prefer the un-manipulated copy of a photo
    im = cv2.resize(cv2.imread(p), (96, 96))
    c = np.array([im[1, 1].max(), im[1, -2].max(), im[-2, 1].max(), im[-2, -2].max()])
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    clip = ((im >= 250).any(2) | (im <= 4).any(2)).mean()
    return (c < 6).sum() * 0.3 + clip + h[..., 1].mean() / 800


num = lambda p: int(re.findall(r'\d+', p.split('/')[-1].split('.')[0])[-1])
for a, v in D.items():
    L = {l for l, _ in v}
    if L & {'EXT0', 'EXT1'}:
        e = [(l, p) for l, p in v if l[:3] == 'EXT']
        if len({l for l, _ in e}) > 1:
            drop['ext conflict'] += 1
            continue
        rec.append((e[0][1], a, e[0][0], {'EXT'}, 'ext'))
        continue
    L -= {'NZ1'}
    if 'BAD' in L or not L:
        drop['uncurated/bad non-cancer'] += 1
        continue
    if len(L) > 1:
        if L <= DENT:
            pass
        elif 'SUS' in L and len(L) == 2 and (L - {'SUS'}) <= {'Oral_Cancer', 'Leukoplakia', 'Lichen_Planus', 'Submucous_Fibrosis'}:
            L -= {'SUS'}
        else:
            drop['conflict ' + '+'.join(sorted(L))] += 1
            continue
    ps = sorted(sorted({p for l, p in v if l != 'NZ1'}), key=clean)
    s = ps[0].split('/')[1]
    b = f'{s}-{ps[0].split("/")[2]}-{num(ps[0])//10}' if s in ('hr', 'zaid1', 'zaid2') else str(a)  # same-session blocks stay together
    for k, p in enumerate(ps if RELEASED else ps[:8]):
        rec.append((p, a, b, L, 'prim' if k == 0 else 'dup'))
n0 = 10**6
for p in sorted(set(glob.glob('img/smile/x/*.jpg')) - set(CURATION['smiles'])):
    n0 += 1
    rec.append((p, n0, str(n0), {'Normal_Mouth'}, 'prim'))
for d, k in (('coco', 900), ('face', 200)):
    q = sorted(glob.glob(f'img/neg/{d}/*.jpg'))
    random.shuffle(q)
    for p in q[:k]:
        n0 += 1
        rec.append((p, n0, str(n0), {'Not_A_Mouth'}, 'prim'))
print('dropped groups', dict(drop))
# split by block, stratified by label
bl = collections.defaultdict(set)
for p, a, b, L, k in rec:
    if k != 'ext':
        bl[b].add('+'.join(sorted(L)))
st = collections.defaultdict(list)
for b, l in sorted(bl.items()):
    st[sorted(l)[0] + ('|' + b.split('-')[0] if '-' in b else '')].append(b)
sp = {}
for l, bs in st.items():
    rng.shuffle(bs)
    n = len(bs)
    t, v = round(0.2 * n), round(0.13 * n)
    for i, b in enumerate(bs):
        sp[b] = 'test' if i < t else 'val' if i < t + v else 'train'
out = []
for p, a, b, L, k in rec:
    s = 'ext' if k == 'ext' else sp[b]
    if s in ('val', 'test') and k == 'dup':
        s = 'testdup'
    out.append((p, a, L if k != 'ext' else {b}, s))
if RELEASED:
    out = [(p, a, L, RELEASED[p]) for p, a, L, _ in out if p in RELEASED]
Y = np.zeros((len(out), len(CL)), np.float32)
sus = np.zeros(len(out), bool)
ext = np.full(len(out), -1)
for i, (p, a, L, s) in enumerate(out):
    if s == 'ext':
        ext[i] = int(next(iter(L))[-1])
    elif 'SUS' in L:
        sus[i] = True
    else:
        for l in L:
            Y[i, CL.index(l)] = 1
S = np.array([o[3] for o in out])
G = np.array([o[1] for o in out])
P = np.array([o[0] for o in out])
X = np.lib.format.open_memmap('ds_x.npy', 'w+', np.uint8, (len(out), 256, 256, 3))
for i, p in enumerate(P):
    X[i] = cv2.cvtColor(cv2.resize(cv2.imread(p), (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
X.flush()
np.savez('ds.npz', Y=Y, sus=sus, ext=ext, split=S, g=G, p=P)
json.dump({'classes': CL}, open('meta.json', 'w'))
print('%-22s' % 'class', *['%8s' % s for s in ('train', '(uniq)', 'val', 'test')])
for c in range(len(CL) + 1):
    m = sus if c == len(CL) else Y[:, c] > 0
    print(
        '%-22s' % ((CL + ['suspicious-unspecified'])[c]),
        '%8d' % (m & (S == 'train')).sum(),
        '%8d' % len(set(G[m & (S == 'train')])),
        '%8d' % (m & (S == 'val')).sum(),
        '%8d' % (m & (S == 'test')).sum(),
    )
print('ext', collections.Counter(ext[ext >= 0]), 'leak check', len(set(G[S == 'train']) & set(G[(S == 'test') | (S == 'val') | (S == 'ext')])))

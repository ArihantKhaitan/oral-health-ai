"""Step 2. Find every copy of the same photo, including rotated, flipped, cropped and recoloured copies.

    python training/group_duplicates.py WORK_DIR

Candidate pairs come from ImageNet features, then SIFT keypoints must agree on one geometric transform.
Pairs that pass are joined into groups, and a group is never split between training and testing.
"""
import collections
import glob
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

MIN_INLIERS = 12
cv2.setNumThreads(1)
sift, matcher = cv2.SIFT_create(250), cv2.BFMatcher(cv2.NORM_L2)
KEYPOINTS = None


def embed(paths, size=224):
    import timm
    import torch
    net = timm.create_model('efficientnet_b0.ra_in1k', pretrained=True, num_classes=0).eval()
    mean, std = (np.array(net.pretrained_cfg[k], np.float32) * 255 for k in ('mean', 'std'))
    out = []
    with torch.inference_mode():
        for i in range(0, len(paths), 32):
            x = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA) for p in paths[i:i + 32]])
            out.append(net(torch.from_numpy(((x - mean) / std).transpose(0, 3, 1, 2).astype(np.float32))).numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def keypoints(path):
    g = cv2.imread(path, 0)
    k = 224 / min(g.shape)
    g = cv2.equalizeHist(cv2.resize(g, (int(g.shape[1] * k), int(g.shape[0] * k)), interpolation=cv2.INTER_AREA))
    out = []
    for im in (g, g[:, ::-1].copy()):
        kp, d = sift.detectAndCompute(im, None)
        if d is not None:
            d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
        out.append((np.float32([q.pt for q in kp]).reshape(-1, 2), d))
    return out


def inliers(pair):
    (pa, da), best = KEYPOINTS[pair[0]][0], 0
    for pb, db in KEYPOINTS[pair[1]]:
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            continue
        good = [m[0] for m in matcher.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < .78 * m[1].distance]
        if len(good) < 8:
            continue
        M, ok = cv2.estimateAffine2D(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]], ransacReprojThreshold=5, maxIters=500)
        if M is not None and .15 < abs(np.linalg.det(M[:, :2])) < 7:
            best = max(best, len({tuple(np.round(pb[good[i].trainIdx])) for i in np.where(ok.ravel())[0]}))
    return best


def main(work):
    global KEYPOINTS
    work = Path(work)
    files = sorted(str(Path(p).relative_to(work)) for s in ('gp', 'hr', 'lip', 'main', 'zaid1', 'zaid2') for p in glob.glob(f'{work}/img/{s}/*/*.jpg'))
    full = [str(work / f) for f in files]
    e = embed(full)
    similarity = e @ e.T
    np.fill_diagonal(similarity, -1)
    near = np.argsort(-similarity, 1)[:, :14]
    pairs = sorted({(min(i, j), max(i, j)) for i in range(len(files)) for j in near[i] if similarity[i, j] > .35})
    with Pool() as pool:
        KEYPOINTS = pool.map(keypoints, full, 64)
    with Pool() as pool:      # a second pool, so the workers inherit KEYPOINTS
        score = pool.map(inliers, pairs, 256)
    parent = list(range(len(files)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for (i, j), s in zip(pairs, score):
        if s >= MIN_INLIERS:
            parent[root(i)] = root(j)
    groups = np.array([root(i) for i in range(len(files))])
    np.savez(work / 'groups.npz', g=groups, f=np.array(files))
    for label in sorted({f.split('/')[2] for f in files if f.startswith('img/main')}):
        ix = [i for i, f in enumerate(files) if f.startswith(f'img/main/{label}/')]
        print(f'{label:22s}{len(ix):6d} files {len(set(groups[ix])):6d} different photos')
    print('largest group', collections.Counter(groups).most_common(1)[0][1])


if __name__ == '__main__':
    main(sys.argv[1])

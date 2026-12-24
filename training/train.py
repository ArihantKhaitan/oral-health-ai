"""Step 3. Fine-tune one network.

cd WORK_DIR && python path/to/training/train.py EPOCHS PHOTOS_PER_EPOCH OUT.pt TIMM_MODEL LEARNING_RATE LAYER_DECAY
"""

import copy
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import timm
import torch
from torch import nn

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
cv2.setNumThreads(1)
CL = json.load(open('meta.json'))['classes']
K = len(CL)
SUS = [CL.index(c) for c in ('Oral_Cancer', 'Leukoplakia', 'Lichen_Planus', 'Submucous_Fibrosis')]
z = np.load('ds.npz', allow_pickle=True)
X = np.load('ds_x.npy', mmap_mode='r')
Y = z['Y']
sus = z['sus']
sp = z['split']
g = z['g']
YN = Y / np.maximum(1, Y.sum(1, keepdims=True))
isS = (Y[:, SUS].sum(1) > 0) | sus
S = 224
M = np.array([0.485, 0.456, 0.406], np.float32) * 255
D = np.array([0.229, 0.224, 0.225], np.float32) * 255
norm = lambda a: torch.from_numpy(((a.astype(np.float32) - M) / D).transpose(0, 3, 1, 2))


def aug(im):
    h = im.shape[0]
    if random.random() < 0.5:
        im = im[:, ::-1]
    ang = random.uniform(-25, 25) if random.random() < 0.6 else 0
    s = random.uniform(0.6, 1.0) ** 0.5 * h
    ar = random.uniform(0.85, 1.18)
    w_, h_ = min(h, s * ar), min(h, s / ar)
    cx = random.uniform(w_ / 2, h - w_ / 2)
    cy = random.uniform(h_ / 2, h - h_ / 2)
    A = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    A[0] *= S / w_
    A[1] *= S / h_
    A[0, 2] += S / 2 - cx * S / w_
    A[1, 2] += S / 2 - cy * S / h_
    o = cv2.warpAffine(
        np.ascontiguousarray(im), A, (S, S), flags=cv2.INTER_LINEAR, borderMode=random.choice([cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT_101])
    )
    r = random.random()
    if r < 0.75:
        f = o.astype(np.float32)
        f *= random.uniform(0.7, 1.3)
        f = (f - f.mean()) * random.uniform(0.7, 1.35) + f.mean()
        gr = f.mean(2, keepdims=True)
        f = gr + (f - gr) * random.uniform(0.5, 1.4)
        f *= np.random.uniform(0.88, 1.12, 3).astype(np.float32)
        o = np.clip(f, 0, 255).astype(np.uint8)
    elif r < 0.83:  # blown-out look found in some source sets; applied to every class so it carries no label
        f = o.astype(np.float32)
        o = np.clip((f - f.mean()) * random.uniform(1.6, 2.4) + f.mean() * random.uniform(1, 1.3), 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        o = cv2.GaussianBlur(o, (0, 0), random.uniform(0.6, 1.8))
    if random.random() < 0.15:
        q = random.randint(25, 70)
        o = cv2.imdecode(cv2.imencode('.jpg', o, [1, q])[1], 1)
    if random.random() < 0.2:
        a, b = random.randint(20, 70), random.randint(20, 70)
        u, v = random.randint(0, S - a), random.randint(0, S - b)
        o[u : u + a, v : v + b] = random.randint(0, 255)
    return o


class DS(torch.utils.data.Dataset):
    def __init__(s, ix):
        s.ix = ix

    def __len__(s):
        return len(s.ix)

    def __getitem__(s, i):
        return norm(aug(X[s.ix[i]])[None])[0], torch.from_numpy(YN[s.ix[i]])


def loss_fn(o, t):
    ls = o.log_softmax(1)
    a = t.sum(1) > 0
    eps = 0.05
    l = -((t * (1 - eps) + eps / K) * ls).sum(1)
    return torch.where(a, l, -ls[:, SUS].logsumexp(1)).mean()  # no label row = "suspicious lesion, exact type unknown"


def fw(m, b):
    with torch.autocast('cpu', dtype=torch.bfloat16):
        o = m(b)
    return o.float().softmax(1)


@torch.inference_mode()
def predict(m, ix, flip=False):
    m.eval()
    P = []
    for i in range(0, len(ix), 64):
        a = np.stack([cv2.resize(X[j], (S, S), interpolation=cv2.INTER_AREA) for j in ix[i : i + 64]])
        b = norm(a)
        o = fw(m, b)
        if flip:
            o = (o + fw(m, b.flip(3))) / 2
        P.append(o.numpy())
    return np.concatenate(P)


def report(P, ix):
    T = Y[ix]
    a = T.sum(1) > 0
    P = P[a]
    T = T[a]
    pr = P.argmax(1)
    ok = T[np.arange(len(T)), pr] > 0
    t = np.where(ok, pr, T.argmax(1))
    f1 = [2 * ((pr == c) & (t == c)).sum() / max(1, (pr == c).sum() + (t == c).sum()) for c in range(K)]
    return ok.mean(), np.mean(f1)


if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score

    EP = int(sys.argv[1])
    N = int(sys.argv[2])
    BS = 24
    out = sys.argv[3]
    NAME = sys.argv[4]
    LR = float(sys.argv[5])
    LD = float(sys.argv[6])
    torch.set_num_threads(2)
    m = timm.create_model(NAME, pretrained=True, num_classes=K, drop_rate=0.2, drop_path_rate=0.1, **({'img_size': 224} if 'vit' in NAME else {}))
    if 'vit' not in NAME:
        m = m.to(memory_format=torch.channels_last)
    c = m.pretrained_cfg
    M[:] = np.array(c['mean']) * 255
    D[:] = np.array(c['std']) * 255
    json.dump({'mean': list(c['mean']), 'std': list(c['std'])}, open(out + '.norm.json', 'w'))
    tr = np.where(sp == 'train')[0]
    va = np.where(sp == 'val')[0]
    # sampling: classes balanced (sqrt), and each duplicate-group counts once inside a class
    gc = {}
    [gc.__setitem__(k, gc.get(k, 0) + 1) for k in g[tr]]
    w = np.array([1 / gc[k] for k in g[tr]])
    yy = np.where(sus[tr], K, Y[tr].argmax(1))
    for c_ in np.unique(yy):
        w[yy == c_] *= (w[yy == c_].sum() ** 0.4) / w[yy == c_].sum()
    from timm.optim import param_groups_layer_decay

    pg = param_groups_layer_decay(m, weight_decay=0.05, layer_decay=LD)
    opt = torch.optim.AdamW(pg, lr=LR)
    steps = EP * (N // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [LR * g['lr_scale'] for g in pg], total_steps=steps, pct_start=0.12)
    ema = copy.deepcopy(m)
    H = []
    best = -1
    start = 0
    if os.path.exists(out + '.resume'):
        r = torch.load(out + '.resume', weights_only=False)
        m.load_state_dict(r['m'])
        ema.load_state_dict(r['ema'])
        opt.load_state_dict(r['opt'])
        sch.load_state_dict(r['sch'])
        H, best, start = r['H'], r['best'], r['ep'] + 1
        np.random.seed(start)
        random.seed(start)
        print('resuming at epoch', start + 1)
    for ep in range(start, EP):
        t0 = time.time()
        m.train()
        L = 0
        ix = np.random.choice(tr, N, p=w / w.sum())
        dl = torch.utils.data.DataLoader(DS(ix), batch_size=BS, shuffle=True, drop_last=True, num_workers=1)
        for i, (a, t) in enumerate(dl):

            with torch.autocast('cpu', dtype=torch.bfloat16):
                o = m(a.contiguous(memory_format=torch.channels_last) if 'vit' not in NAME else a)
            l = loss_fn(o.float(), t)
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
            sch.step()
            L += l.item()
            with torch.no_grad():
                d = min(0.995, (1 + ep * (N // BS) + i) / (10 + ep * (N // BS) + i))
                for p, q in zip(ema.parameters(), m.parameters()):
                    p.lerp_(q, 1 - d)
                for p, q in zip(ema.buffers(), m.buffers()):
                    p.lerp_(q, 1 - d) if p.dtype.is_floating_point else p.copy_(q)
            if ep == 0 and i % 25 == 0:
                print('it', i, 'loss', round(l.item(), 3), round(time.time() - t0), 's', flush=True)
        P = predict(ema, va)
        acc, f1 = report(P, va)
        s = P[:, SUS].sum(1)
        ts = isS[va]
        auc = roc_auc_score(ts, s)
        H.append(dict(epoch=ep + 1, loss=L / (N // BS), val_acc=float(acc), val_f1=float(f1), val_auc=float(auc)))
        print({k: round(v, 4) for k, v in H[-1].items()}, round(time.time() - t0), 's', flush=True)
        if f1 + auc > best:
            best = f1 + auc
            torch.save(ema.state_dict(), out)
        json.dump(H, open(out + '.hist.json', 'w'))
        torch.save(dict(m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), H=H, best=best, ep=ep), out + '.resume')
        if os.environ.get('ONE_EPOCH') and ep + 1 < EP:
            sys.exit(3)  # low-memory mode: run again for the next epoch

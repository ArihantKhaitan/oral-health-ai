"""Step 6. Calibrate the exported model on the validation photos, then score it once on the test photos.

Uses the app's own code path (oral_ai.model), so the numbers describe what users get.
Writes model/model_info.json, results/metrics.json and the plots in results/.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oral_ai.model import NOT_A_MOUTH, OralModel, calibrate  # noqa: E402

FALSE_ALARMS = 0.05      # share of other validation photos allowed to raise an alert


def predict_all(model, paths, cache):
    if cache.exists():
        return np.load(cache)
    out = np.stack([model.run(Image.open(p))[0] for p in paths])
    np.save(cache, out)
    return out


def fit_bias(p, target, strength=0.01):
    """One offset per class, so that common training classes stop crowding out rare ones. Kept small by `strength`."""
    logits, weight, bias = np.log(np.clip(p, 1e-9, 1)), (target / np.maximum(1, target.sum(0))).sum(1), np.zeros(p.shape[1])
    weight /= weight.sum()
    for _ in range(3000):
        q = np.exp(logits + bias - (logits + bias).max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        bias -= 2 * (((q - target) * weight[:, None]).sum(0) + strength * bias)
    return bias.round(3)


def interval(k, n):
    """95% Wilson interval."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((mid - half) / (1 + z * z / n)), 3), round(float((mid + half) / (1 + z * z / n)), 3)]


def main(work, tag=''):
    from sklearn.metrics import roc_auc_score
    work = Path(work)
    d = np.load(work / 'ds.npz', allow_pickle=True)
    info_path = ROOT / 'model' / 'model_info.json'
    model = OralModel()
    classes = model.classes
    s_ix, nm = model.suspicious_ix, classes.index(NOT_A_MOUTH)
    probs, Y, sus = {}, {}, {}
    for split in ('val', 'test', 'ext', 'newtest', 'bench'):
        m = d['split'] == split
        probs[split] = predict_all(model, [work / p for p in d['p'][m]], work / f'pred_{split}{tag}.npy')
        Y[split] = d['Y'][m]
        sus[split] = (d['Y'][m][:, s_ix].sum(1) > 0) | d['sus'][m]
    ext_label = d['ext'][d['split'] == 'ext']

    # Everything below this line that is chosen, is chosen on validation photos only.
    known = Y['val'].sum(1) > 0
    target = Y['val'][known] / Y['val'][known].sum(1, keepdims=True)
    bias = fit_bias(probs['val'][known], target)
    nll = {T: -(target * np.log(calibrate(probs['val'][known], T, bias) + 1e-9)).sum(1).mean() for T in np.arange(0.5, 2.55, 0.05)}
    T = float(min(nll, key=nll.get))
    P = {k: calibrate(v, T, bias) for k, v in probs.items()}
    score = {k: v[:, s_ix].sum(1) for k, v in P.items()}
    mouth = {k: v[:, nm] < 0.5 for k, v in P.items()}
    is_mouth_photo = {k: Y[k][:, nm] == 0 for k in P}
    others = ~sus['val'] & is_mouth_photo['val']
    alert = round(float(np.ceil(np.quantile(score['val'][others], 1 - FALSE_ALARMS) * 100)) / 100, 2)

    def top(p):
        p = p.copy()
        gate = p[:, nm] >= 0.5
        p[:, nm] = 0
        return np.where(gate, nm, p.argmax(1))

    def right(split):
        k = Y[split].sum(1) > 0
        return k, Y[split][np.arange(len(k)), top(P[split])] > 0

    k, ok = right('val')
    conf = np.where(top(P['val']) == nm, 1, np.delete(P['val'], nm, 1).max(1))
    unsure = 0.30
    for c in np.arange(0.30, 0.61, 0.05):       # below this confidence the app says "not sure"
        low = k & (conf < c + 0.05) & (conf >= c)
        if low.sum() >= 8 and ok[low].mean() < 0.5:
            unsure = float(round(c + 0.05, 2))

    k, ok = right('test')
    pred, truth = top(P['test']), np.where(ok, top(P['test']), Y['test'].argmax(1))
    cm = np.zeros((len(classes),) * 2, int)
    np.add.at(cm, (truth[k], pred[k]), 1)
    medical = k & is_mouth_photo['test']
    recall = cm.diagonal() / np.maximum(1, cm.sum(1))
    precision = cm.diagonal() / np.maximum(1, cm.sum(0))
    conf_t = np.where(pred == nm, 1, np.delete(P['test'], nm, 1).max(1))
    answered = medical & (conf_t >= unsure) & (pred != nm) & ~((pred == classes.index('Normal_Mouth')) & (score['test'] >= alert / 2))
    flag = (score['test'] >= alert) & mouth['test']
    pos, neg = sus['test'], ~sus['test'] & is_mouth_photo['test']
    cancer = Y['test'][:, classes.index('Oral_Cancer')] > 0
    normal = Y['test'][:, classes.index('Normal_Mouth')] > 0
    healthy_ix, decay_ix = classes.index('Normal_Mouth'), classes.index('Caries')
    fresh = {k: Y['newtest'][:, i] > 0 for k, i in (('healthy', healthy_ix), ('decay', decay_ix))}
    fresh_top, fresh_flag = top(P['newtest']), (score['newtest'] >= alert) & mouth['newtest']
    dentist_ok = right('bench')[1]
    ext_flag = (score['ext'] >= alert) & mouth['ext']
    # Same clinic, same cameras: shows the score reacts to lesions, not to which dataset a photo came from.
    clinic = np.array(['/hr/' in p for p in d['p'][d['split'] == 'test']])
    metrics = {
        'test_photos': int(medical.sum()),
        'accuracy': float(ok[medical].mean()), 'accuracy_ci95': interval(ok[medical].sum(), medical.sum()),
        'balanced_accuracy': float(np.delete(recall, nm).mean()),
        'answered_share': float(answered.sum() / medical.sum()), 'accuracy_when_answered': float(ok[answered].mean()),
        'suspicious_auc': float(roc_auc_score(pos[pos | neg], score['test'][pos | neg])),
        'suspicious_sensitivity': float(flag[pos].mean()), 'suspicious_sensitivity_ci95': interval(flag[pos].sum(), pos.sum()),
        'suspicious_specificity': float(1 - flag[neg].mean()), 'suspicious_specificity_ci95': interval((~flag[neg]).sum(), neg.sum()),
        'same_clinic_only': {'lesions': int((pos & clinic).sum()), 'healthy': int((normal & clinic).sum()),
                             'auc': float(roc_auc_score(pos[clinic], score['test'][clinic])), 'sensitivity': float(flag[pos & clinic].mean()),
                             'healthy_not_flagged': float(1 - flag[normal & clinic].mean())},
        'cancer_flagged': float(flag[cancer].mean()), 'cancer_flagged_ci95': interval(flag[cancer].sum(), cancer.sum()),
        'healthy_not_flagged': float(1 - flag[normal].mean()),
        'lesions_told_healthy': float((answered & (pred == classes.index('Normal_Mouth')))[pos].mean()),
        'not_a_mouth_rejected': float(recall[nm]), 'mouth_photos_wrongly_rejected': float((~mouth['test'][is_mouth_photo['test']]).mean()),
        'per_class': {c: {'recall': round(float(recall[i]), 3), 'precision': round(float(precision[i]), 3), 'photos': int(cm[i].sum())} for i, c in enumerate(classes)},
        'healthy_clinic_closeups': {'photos': int(fresh['healthy'].sum()), 'called_healthy': float((fresh_top == healthy_ix)[fresh['healthy']].mean()),
                                    'called_gingivitis': float((fresh_top == classes.index('Gingivitis'))[fresh['healthy']].mean()),
                                    'not_flagged': float(1 - fresh_flag[fresh['healthy']].mean())},
        'decay_from_another_source': {'photos': int(fresh['decay'].sum()), 'called_decay': float((fresh_top == decay_ix)[fresh['decay']].mean())},
        'dentist_labelled_mixed': {'photos': len(dentist_ok), 'answer_among_dentist_labels': float(dentist_ok.mean())},
        'external_benign_vs_malignant': {'photos': len(ext_label), 'auc': float(roc_auc_score(ext_label, score['ext'])),
                                         'malignant_flagged': float(ext_flag[ext_label == 1].mean()), 'benign_flagged': float(ext_flag[ext_label == 0].mean())},
    }
    metrics = json.loads(json.dumps(metrics), parse_float=lambda x: round(float(x), 4))
    print(json.dumps({**metrics, 'temperature': T, 'alert': alert, 'unsure': unsure}, indent=1))
    if tag:
        return metrics, P, d
    info = json.loads(info_path.read_text(encoding='utf-8'))
    info.update(temperature=round(T, 2), bias=bias.tolist(), alert_level=alert, unsure_below=unsure, metrics=metrics)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    np.savez(work / 'final_eval.npz', cm=cm, score=score['test'], pos=pos, neg=neg, alert=alert, classes=classes)


if __name__ == '__main__':
    main(*sys.argv[1:])

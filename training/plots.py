"""Draw results/confusion_matrix.png and results/training_history.png.

    python training/plots.py WORK_DIR CHECKPOINT_NAME
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results'
INK, MUTED, GRID = '#1e293b', '#64748b', '#e2e8f0'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': GRID})


def confusion(work):
    d = np.load(Path(work) / 'final_eval.npz', allow_pickle=True)
    cm, names = d['cm'], [str(c).replace('_', ' ') for c in d['classes']]
    share = cm / np.maximum(1, cm.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if share[i, j] > .5 else INK)
    ax.set_xticks(range(len(names)), names, rotation=45, ha='right')
    ax.set_yticks(range(len(names)), [f'{n} ({t})' for n, t in zip(names, cm.sum(1))])
    ax.set(xlabel='Model answer', ylabel='True label (test photos)')
    ax.set_title('Test photos the model never saw. Darker means a larger share of the row.', loc='left', fontsize=12)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'confusion_matrix.png', dpi=110)


def history(work, checkpoint):
    h = json.loads((Path(work) / f'{checkpoint}.hist.json').read_text())
    x = [e['epoch'] for e in h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(x, [e['loss'] for e in h], color='#2563eb', lw=2)
    axes[0].set_title('Training loss', loc='left', fontsize=12)
    axes[0].set_ylim(0)
    for key, label, colour in (('val_auc', 'Suspicious-lesion AUC', '#b45309'), ('val_acc', 'Accuracy', '#2563eb'), ('val_f1', 'Average F1', '#0f766e')):
        y = [e[key] for e in h]
        axes[1].plot(x, y, color=colour, lw=2)
        axes[1].text(x[-1] + .2, y[-1], f'{label} {y[-1]:.2f}', color=colour, va='bottom' if key == 'val_acc' else 'top' if key == 'val_f1' else 'center')
    axes[1].set_title('Validation photos', loc='left', fontsize=12)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlim(right=x[-1] * 1.45)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.set_xticks(x[::2])
        ax.grid(axis='y', color=GRID)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / 'training_history.png', dpi=110)


if __name__ == '__main__':
    confusion(sys.argv[1])
    history(sys.argv[1], sys.argv[2])

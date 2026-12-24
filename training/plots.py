"""Draw results/confusion_matrix.png and results/training_history.png.

    python training/plots.py WORK_DIR CHECKPOINT CHECKPOINT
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


def history(work, checkpoints):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for key, title, ax in (('val_acc', 'Exact condition correct', axes[0]), ('val_auc', 'Lesions told apart from other photos (AUC)', axes[1])):
        for checkpoint, label, colour in zip(checkpoints, ('ConvNeXt-Tiny', 'DINOv2 ViT-S'), ('#2238c9', '#b45309')):
            h = json.loads((Path(work) / f'{checkpoint}.hist.json').read_text())
            ax.plot([e['epoch'] for e in h], [e[key] for e in h], color=colour, lw=2, label=label)
        ax.set_title(title, loc='left', fontsize=12)
        ax.set_xlabel('Pass over the training photos')
        ax.set_ylim(0, 1.03)
        ax.grid(axis='y', color=GRID)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(length=0)
    axes[0].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'training_history.png', dpi=110)


if __name__ == '__main__':
    confusion(sys.argv[1])
    history(sys.argv[1], sys.argv[2:])

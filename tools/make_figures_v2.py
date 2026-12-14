"""Re-drawn README figures, written as new files (the originals are never edited).

    python tools/make_figures_v2.py            # figures/05_ep_v2.png and figures/studies_k_at_serving_v3.png

* figures/05_ep_v2.png: the two heatmaps of figures/05_ep.png (tokens per GPU divided by the mean, by layer and GPU, model
  up-partition, from results/full/ana_ep_up-partition.json) with short two-line titles that no longer print over each other,
  and text sized to stay legible at the README's width.
* figures/studies_k_at_serving_v3.png: the five panels of figures/studies_k_at_serving_v2.png (results/studies/k_*_v2.json) in two
  columns with a shared axis, so the text is about three times larger at README width.  The numbers are the same:
  change in validation loss against the unpatched k=8 evaluation, for k' = 8, 6, 4, 2 and each weight denominator.
tests/unit/test_figures_v2.py checks the plotted values against the committed result files.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

# matplotlib is imported inside the two drawing functions, so the data functions (and the tests of them) need only numpy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG = ROOT / 'figures'
EP_MODEL = 'up-partition'
KS = (8, 6, 4, 2)
DENOM_COLOR = {'renorm': '#2a78d6', 'orig_mass': '#eb6834', 'none': '#1baf7a'}
DENOM_NOTE = {'renorm': 'renorm: ÷ sum of the kept scores',
              'orig_mass': 'orig_mass: ÷ sum of the original\nk=8 scores',
              'none': 'none: the raw scores'}


def ep_data(model=EP_MODEL):
    d = json.load(open(ROOT / 'results' / 'full' / f'ana_ep_{model}.json'))
    out = []
    for key, title in (('contiguous', 'Experts placed in order'), ('balanced', 'Experts placed by load')):
        g = np.array(d[key]['gpu_load'], dtype=float)
        out.append((title, g / g.mean(1, keepdims=True), float(np.mean(d[key]['maxvio']))))
    return out


def serving_data():
    """{checkpoint: {denominator: [delta val loss at k' = 8, 6, 4, 2]}}, in the file-name order the original figure used."""
    out = {}
    for f in sorted(glob.glob(str(ROOT / 'results' / 'studies' / 'k_*_v2.json'))):
        r = json.load(open(f))
        out[r['name']] = {dn: [v[str(k)] - r['baseline_unpatched'] for k in KS] for dn, v in r['grid'].items()}
    return out


def _mpl():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from moelab import viz

    return plt, viz


def ep_figure():
    plt, viz = _mpl()
    viz.style()
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                         'axes.titlelocation': 'center'})
    data = ep_data()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True, constrained_layout=True)
    for ax, (title, g, mv) in zip(axes, data):
        im = ax.imshow(g, cmap='RdBu_r', vmin=0.5, vmax=1.5, aspect='auto')
        ax.set_title(f'{title}\nMaxVio {mv:.2f}', linespacing=1.4)
        ax.set_xlabel('GPU'); ax.grid(False)
        ax.set_xticks(range(g.shape[1])); ax.set_yticks(range(0, g.shape[0], 2))
    axes[0].set_ylabel('layer')
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label('tokens per GPU ÷ mean (1 = even)')
    return fig


def serving_figure():
    plt, viz = _mpl()
    viz.style()
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                         'legend.fontsize': 12, 'axes.titlelocation': 'left'})
    data = serving_data()
    fig, axs = plt.subplots(3, 2, figsize=(8.6, 9.6), sharey=True, constrained_layout=True)
    flat = axs.ravel()
    for ax, (name, grid) in zip(flat, data.items()):
        for dn, ys in grid.items():
            ax.plot(KS, ys, marker='o', ms=6, color=DENOM_COLOR[dn], label=dn)
        ax.set_yscale('symlog', linthresh=0.01)
        ax.invert_xaxis(); ax.set_xticks(KS)
        ax.set_title(name)
        ax.axhline(0.09, color='gray', ls=':', lw=1)
        ax.set_xlabel("serving k'")
    for ax in axs[:, 0]:
        ax.set_ylabel('Δ val loss vs k=8')
    note = flat[len(data)]
    note.axis('off')
    handles = [plt.Line2D([], [], color=c, marker='o', lw=1.8) for c in DENOM_COLOR.values()]
    note.legend(handles, [DENOM_NOTE[d] for d in DENOM_COLOR], loc='upper left', frameon=False, title='weight denominator', alignment='left')
    note.text(0.0, 0.26, "Dotted line: 0.09, the pass rule.\nThe y axis is symmetric-log\n(linear below 0.01).\n'none' is above 0 already at k'=8:\nit applies the raw scores to a model\ntrained with renormalised gates.", transform=note.transAxes,
              fontsize=12, color=viz.INK2, va='top')
    return fig


def main():
    FIG.mkdir(exist_ok=True)
    for fn, name, dpi in ((ep_figure, '05_ep_v2', 160), (serving_figure, 'studies_k_at_serving_v3', 130)):
        fig = fn()
        fig.savefig(FIG / f'{name}.png', dpi=dpi)
        _mpl()[0].close(fig)
        print('wrote', FIG / f'{name}.png')


if __name__ == '__main__':
    main()

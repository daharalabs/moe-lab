"""The re-drawn figures (tools/make_figures_v2.py) plot exactly the numbers in the committed result files."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mk = _load("make_figures_v2")
rep = _load("studies_report")


def test_serving_series_equal_the_result_files_and_the_old_report():
    data = mk.serving_data()
    old = rep.load("k", "_v2")  # what the first version of the figure plotted
    assert list(data) == list(old) or sorted(data) == sorted(old)
    assert len(data) == 5
    for name, r in old.items():
        for dn, v in r["grid"].items():
            want = [v[str(k)] - r["baseline_unpatched"] for k in (8, 6, 4, 2)]
            assert data[name][dn] == want
    assert data["bal-aux-1e-3"]["renorm"][0] == 0.0


def test_serving_figure_lines_are_the_series():
    fig = mk.serving_figure()
    data = mk.serving_data()
    panels = [ax for ax in fig.axes if ax.lines]
    assert len(panels) == len(data)
    for ax, (name, grid) in zip(panels, data.items()):
        assert ax.get_title(loc="left") == name
        lines = [ln for ln in ax.lines if len(ln.get_xdata()) == 4]
        assert [ln.get_label() for ln in lines] == list(grid)
        for ln, ys in zip(lines, grid.values()):
            assert list(ln.get_xdata()) == [8, 6, 4, 2]
            assert np.allclose(ln.get_ydata(), ys, rtol=0, atol=0)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_ep_heatmaps_are_the_stored_loads():
    d = json.load(open(ROOT / "results" / "full" / "ana_ep_up-partition.json"))
    fig = mk.ep_figure()
    ims = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(ims) == 2
    for im, key in zip(ims, ("contiguous", "balanced")):
        g = np.array(d[key]["gpu_load"], dtype=float)
        assert np.array_equal(np.asarray(im.get_array()), g / g.mean(1, keepdims=True))
    titles = [ax.get_title() for ax in fig.axes if ax.images]
    assert titles[0].startswith("Experts placed in order") and f"{np.mean(d['contiguous']['maxvio']):.2f}" in titles[0]
    assert titles[1].startswith("Experts placed by load") and f"{np.mean(d['balanced']['maxvio']):.2f}" in titles[1]
    assert all(len(t) < 40 for t in (x.replace("\n", " ") for x in titles))
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_new_figures_exist_and_readme_uses_them():
    for name in ("05_ep_v2", "studies_k_at_serving_v3"):
        assert (ROOT / "figures" / f"{name}.png").stat().st_size > 20000
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert 'src="figures/05_ep_v2.png"' in text and 'src="figures/studies_k_at_serving_v3.png"' in text
    # the first versions stay in the README (nothing may disappear) and in figures/
    assert 'src="figures/05_ep.png"' in text and 'src="figures/studies_k_at_serving_v2.png"' in text

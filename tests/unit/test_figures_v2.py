"""The re-drawn figures (tools/make_figures_v2.py) plot exactly the numbers in the committed result files.

The data tests need only numpy, so they run in CI; the tests that draw the figures skip when matplotlib is not installed."""

import glob
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mk = _load("make_figures_v2")
PANELS = ["bal-aux-1e-3-s1", "bal-aux-1e-3", "bal-bias-s1", "bal-bias-seq-s1", "bal-bias"]  # the order of the v2 figure


def test_serving_series_equal_the_result_files():
    data = mk.serving_data()
    assert list(data) == PANELS
    for name in PANELS:
        r = json.load(open(ROOT / "results" / "studies" / f"k_{name}_v2.json"))
        assert list(data[name]) == list(r["grid"])
        for dn, v in r["grid"].items():
            # what the first version of the figure plotted: the change against the unpatched k=8 evaluation
            assert data[name][dn] == [v[str(k)] - r["baseline_unpatched"] for k in (8, 6, 4, 2)]
    assert sorted(Path(f).name for f in glob.glob(str(ROOT / "results" / "studies" / "k_*_v2.json"))) == sorted(f"k_{n}_v2.json" for n in PANELS)
    assert data["bal-aux-1e-3"]["renorm"][0] == 0.0


def test_ep_data_is_the_stored_load():
    d = json.load(open(ROOT / "results" / "full" / "ana_ep_up-partition.json"))
    got = mk.ep_data()
    assert [t for t, _, _ in got] == ["Experts placed in order", "Experts placed by load"]
    for (_, g, mv), key in zip(got, ("contiguous", "balanced")):
        raw = np.array(d[key]["gpu_load"], dtype=float)
        assert np.array_equal(g, raw / raw.mean(1, keepdims=True))
        assert mv == float(np.mean(d[key]["maxvio"]))


def test_new_figures_are_in_the_manifest_and_used_in_the_readme():
    manifest = (ROOT / "results" / "MANIFEST.sha256").read_text(encoding="utf-8")
    for name in ("05_ep_v2", "studies_k_at_serving_v3"):
        png = ROOT / "figures" / f"{name}.png"
        assert png.stat().st_size > 20000
        assert f"{hashlib.sha256(png.read_bytes()).hexdigest()}  figures/{name}.png" in manifest
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert 'src="figures/05_ep_v2.png"' in text and 'src="figures/studies_k_at_serving_v3.png"' in text
    # the first versions stay in the README (nothing may disappear) and in figures/
    assert 'src="figures/05_ep.png"' in text and 'src="figures/studies_k_at_serving_v2.png"' in text
    assert re.search(r'alt="[^"]{40,}"', text[text.index("05_ep_v2.png"):][:600])


def test_serving_figure_lines_are_the_series():
    plt = pytest.importorskip("matplotlib.pyplot")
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
            assert np.array_equal(ln.get_ydata(), ys)
    plt.close(fig)


def test_ep_figure_draws_the_data_with_short_titles():
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = mk.ep_figure()
    ims = [ax for ax in fig.axes if ax.images]
    assert len(ims) == 2
    for ax, (title, g, mv) in zip(ims, mk.ep_data()):
        assert np.array_equal(np.asarray(ax.images[0].get_array()), g)
        assert ax.get_title().startswith(title) and f"{mv:.2f}" in ax.get_title()
        assert len(ax.get_title().replace("\n", " ")) < 40
    plt.close(fig)

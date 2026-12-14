"""The SVG art the README and the page use must be well-formed XML (an invalid file shows as a broken image on GitHub),
and every README image must say what it shows (decorative ones carry an explicit empty alt)."""

import re
import xml.dom.minidom
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_art_and_explainer_svgs_are_well_formed():
    files = sorted((ROOT / "docs" / "art").glob("*.svg")) + sorted((ROOT / "docs" / "media").glob("*.svg"))
    assert len(files) >= 8
    bad = []
    for f in files:
        try:
            xml.dom.minidom.parse(str(f))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{f.relative_to(ROOT)}: {e}")
    assert not bad, bad


def test_readme_images_have_alt():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = [t[:90] for t in re.findall(r"<img [^>]*>", text) if "alt=" not in t]
    assert not missing, missing


def test_readme_art_references_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    refs = set(re.findall(r'(?:src|srcset)="((?:docs|figures)/[^"]+)"', text))
    assert refs
    assert not [r for r in refs if not (ROOT / r).exists()]


def test_touch_tooltip_and_explainer_scroll_wiring():
    """Static guards for two behaviours checked in a browser (emulated touchscreen tap, caption not faded):
    a lifted finger must not hide the chart tooltip, and the explainer scrolls inside its own wrapper."""
    app = (ROOT / "docs" / "app.js").read_text(encoding="utf-8")
    assert "ev.pointerType === 'touch'" in app and "pointerleave" in app
    js = (ROOT / "docs" / "editorial.js").read_text(encoding="utf-8")
    css = (ROOT / "docs" / "editorial.css").read_text(encoding="utf-8")
    assert "'.tbl, .xpf-scroll," in js and ".xpf-scroll{" in css.replace(",.xpf-scroll{", ".xpf-scroll{")

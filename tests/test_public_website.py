"""Static and structural checks for the independent local project website."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "website"
REQUIRED_SECTIONS = [
    "hero", "glance", "question", "journey", "architecture", "results",
    "inside-model", "evaluation", "findings", "limitations", "quickstart",
    "explore", "citation", "footer",
]


def test_site_files_and_original_assets_exist():
    for rel in (
        "index.html", "assets/css/style.css", "assets/js/app.js", "assets/data/site_data.js",
        "assets/reports/research_report_en.pdf", "assets/reports/research_report_zh.pdf",
    ):
        p = SITE / rel
        assert p.is_file() and p.stat().st_size > 200, f"missing site file: {rel}"
    for name in ("banner.png", "logo.png", "social_preview.png", "architecture.png", "graphical_abstract.png",
                 "benchmark_main.png", "representation_geometry.png", "frozen_vs_refit.png",
                 "limitations_evidence.png", "research_timeline.png", "demo_comparison.png"):
        p = SITE / "assets" / "img" / name
        assert p.is_file() and p.stat().st_size > 1000, name
        with Image.open(p) as im:
            assert im.format == "PNG" and im.width > 100 and im.height > 80


def test_site_has_fourteen_required_sections_and_local_resources_only():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert '<meta name="viewport"' in html
    assert "<title>" in html and "</title>" in html
    for sec in REQUIRED_SECTIONS:
        assert f'id="{sec}"' in html, f"missing site section id={sec}"
    # No external CDN, fonts, images, trackers or scripts.
    for pat in (r'src="https?://', r'href="https?://', r"url\(['\"]?https?://", r"@import\s+url"):
        assert not re.search(pat, html, flags=re.I), f"external resource in index.html: {pat}"
    css = (SITE / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    js = (SITE / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    data = (SITE / "assets" / "data" / "site_data.js").read_text(encoding="utf-8")
    for name, text in (("style.css", css), ("app.js", js), ("site_data.js", data)):
        assert "http://" not in text and "https://" not in text, f"external URL literal in {name}"
    assert 'src="assets/data/site_data.js"' in html and 'src="assets/js/app.js"' in html
    assert 'href="assets/css/style.css"' in html


def test_all_local_hrefs_and_srcs_resolve():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="([^"]+)"', html)
    missing = []
    for ref in refs:
        if ref.startswith(("#", "data:", "mailto:", "http://", "https://")):
            continue
        clean = ref.split("#")[0].split("?")[0]
        if clean and not (SITE / clean).resolve().exists():
            missing.append(ref)
    assert missing == [], f"broken website local link(s): {missing}"


def test_site_is_bilingual_and_contains_required_facts():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert 'data-lang="en"' in html and 'data-lang="zh"' in html
    assert html.count('class="lang-en-text"') >= 30
    assert html.count('class="lang-zh-text"') >= 30
    data = (SITE / "assets" / "data" / "site_data.js").read_text(encoding="utf-8")
    for needle in ("0.830948", "0.810851", "0.003745", "0.769573", "0.731715", "-0.020097",
                   "-0.045313", "-0.015727", "0.001998", "1.878", "219.14", "4.86", "5.23", "0.707"):
        if needle == "1.878":
            assert "1878542" in data
        else:
            assert needle in data, f"missing data value {needle} in site_data.js"
    for needle in ("430,966", "4", "250", "5", "GSE115978", "GSE253352", "0.8309", "0.8109",
                   "−0.0201", "−0.0453", "−0.0157", "L0", "Level 4", "previously inspected",
                   "Pre-peer-review", "DOI unassigned", "Local preview", "同行评审前版本", "引用标识为版本号",
                   "本地预览", "先前查看", "lhn0821", "MIT", "1.39", "3.59", "479",
                   "0.707", "0.783", "219.14", "1,878,542", "6,884,010", "4,939,676", "2.34", "599.8"):
        assert needle in html, f"required fact {needle!r} missing from index.html"


def test_site_has_interactive_controls_and_charts():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    for tab in ("primary", "representations", "external", "seeds", "probes"):
        assert f'data-tab="{tab}"' in html
    for attr in ("data-metric", "data-repmetric", "data-cohort", "data-probe-readout", "data-geo"):
        assert attr in html
    for elem_id in ("method-filter", "probe-condition", "primary-chart", "primary-table",
                    "primary-detail", "rep-chart", "external-chart", "seed-chart",
                    "probe-chart", "geo-chart", "capacity-controls", "copy-commands", "goto-probes"):
        assert f'id="{elem_id}"' in html, elem_id
    js = (SITE / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    for fn in ("renderPrimary", "renderRepresentations", "renderExternal", "renderSeeds", "renderProbes", "renderGeometry", "setLang"):
        assert fn in js, fn
    assert "addEventListener" in js and "aria-pressed" in js
    assert "<svg" in js  # generated seed chart


def test_site_avoids_placeholders_and_fake_claims():
    for p in [SITE / "index.html", SITE / "assets" / "js" / "app.js", SITE / "assets" / "data" / "site_data.js"]:
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"\b(?:TODO|TBD|FIXME|placeholder|example\.com)\b", text, flags=re.I), p.name
        assert "doi.org" not in text.lower()
        assert "github.com/" not in text.lower()

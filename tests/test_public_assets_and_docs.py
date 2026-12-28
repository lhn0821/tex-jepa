"""Documentation link integrity, bilingual consistency and original asset checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_REF_RE = re.compile(r"(?:src|href)=\"([^\"]+)\"")


def _local_links(markdown: str) -> list[str]:
    links = []
    for m in LINK_RE.finditer(markdown):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.split("#")[0].split("?")[0]
        if target:
            links.append(target)
    return links


def _check_links(base: Path, text: str, source: str) -> list[str]:
    missing = []
    for target in _local_links(text):
        p = (base / target).resolve()
        if not p.exists():
            missing.append(f"{source}: {target}")
    for m in HTML_REF_RE.finditer(text):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#", "data:")):
            continue
        target = target.split("#")[0].split("?")[0]
        if target and not (base / target).resolve().exists():
            missing.append(f"{source}: {target}")
    return missing


@pytest.mark.parametrize("name", ["README.md", "README_CN.md"])
def test_readme_sections_and_local_links_exist(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    for i in range(1, 22):
        assert re.search(rf"^## {i:02d} ", text, flags=re.M), f"missing section {i:02d} in {name}"
    missing = _check_links(ROOT, text, name)
    assert missing == [], "broken local link(s):\n" + "\n".join(missing)
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if img.startswith("http"):
            continue
        p = ROOT / img
        assert p.is_file() and p.stat().st_size > 0, f"missing image {img} in {name}"


def test_readmes_are_consistent_on_key_facts_and_disclaimers():
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    zh = (ROOT / "README_CN.md").read_text(encoding="utf-8")
    for needle in ("0.8309", "0.8109", "0.0201", "1.0.0rc1", "lhn0821", "MIT", "previously inspected"):
        assert needle in en, f"missing {needle!r} in README.md"
    for needle in ("0.8309", "0.8109", "0.0201", "1.0.0rc1", "lhn0821", "MIT", "先前查看"):
        assert needle in zh, f"missing {needle!r} in README_CN.md"
    for text in (en, zh):
        assert "README_CN.md" in text or "README.md" in text
        assert "research_report" in text
    assert "observational research only" in en and "expression-proxy scores" in en
    assert "仅供观察性研究" in zh and "表达代理评分" in zh


def test_docs_pages_exist_and_have_local_clean_links():
    docs = ROOT / "docs"
    required = [
        "introduction.md", "installation.md", "quickstart.md", "architecture.md", "methodology.md",
        "evaluation_protocol.md", "representation_geometry.md", "datasets.md", "reproducibility.md",
        "results.md", "limitations.md", "research_story.md", "troubleshooting.md", "references.md",
        "roadmap.md", "research_report.md", "research_report_cn.md",
    ]
    for rel in required:
        p = docs / rel
        assert p.is_file() and p.stat().st_size > 500, f"missing/too-small doc {rel}"
    missing = []
    for p in sorted(docs.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        missing.extend(_check_links(p.parent, text, str(p.relative_to(ROOT))))
        # Links written relative to repo root inside docs pages (e.g. docs/foo.md) also allowed
        for target in _local_links(text):
            if target.startswith("docs/") or target.startswith("../"):
                pass
    assert missing == [], "broken doc link(s):\n" + "\n".join(missing)


def test_original_visual_assets_are_valid_files():
    pngs = [
        "assets/logo/logo.png", "assets/banner/banner.png", "assets/banner/social_preview.png",
        "assets/architecture/architecture.png", "assets/figures/benchmark_main.png",
        "assets/figures/representation_geometry.png", "assets/figures/frozen_vs_refit.png",
        "assets/figures/limitations_evidence.png", "assets/figures/research_timeline.png",
        "assets/figures/graphical_abstract.png", "assets/figures/demo_comparison.png",
    ]
    for rel in pngs:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 1000, rel
        with Image.open(p) as im:
            assert im.width >= 200 and im.height >= 100, f"{rel} too small: {im.size}"
            assert im.format == "PNG"
    for rel in ("assets/logo/logo.svg", "assets/banner/banner.svg", "assets/architecture/architecture.svg",
                "assets/figures/graphical_abstract.svg", "assets/figures/benchmark_main.svg"):
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 500, rel
        svg = p.read_text(encoding="utf-8")
        assert "<svg" in svg and "</svg>" in svg
    for rel in ("badge_python.svg", "badge_license.svg", "badge_status.svg", "badge_demo.svg"):
        p = ROOT / "assets/icons" / rel
        assert p.is_file() and "<svg" in p.read_text(encoding="utf-8")


def test_github_workflow_and_community_templates_are_local_and_consistent():
    wf = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    for needle in ("pytest -q", "ruff check .", "pip install -e", "pip wheel", "texjepa.cli version",
                   "public_benchmark_summary.py", "test_public_assets_and_docs.py"):
        assert needle in wf, f"workflow missing step/command: {needle}"
    assert "Not executed on GitHub during local release preparation" in wf
    for name in ("bug_report.yml", "research_question.yml", "feature_request.yml"):
        p = ROOT / ".github" / "ISSUE_TEMPLATE" / name
        assert p.is_file() and len(p.read_text(encoding="utf-8")) > 300, name
        txt = p.read_text(encoding="utf-8")
        assert "name:" in txt and "description:" in txt and "body:" in txt
        assert "labels:" in txt
    # Note: macOS default filesystem is case-insensitive, so check the tracked path
    # (not Path.exists on an uppercase variant) when verifying the lowercase template.
    pr_path = ROOT / ".github" / "pull_request_template.md"
    assert pr_path.is_file()
    pr = pr_path.read_text(encoding="utf-8")
    assert "raw human data" in pr.lower() and "pytest" in pr.lower()
    assert "no remote" in " ".join(wf.lower().split()) or "local" in wf.lower()


def test_no_placeholders_in_public_prose():
    targets = [ROOT / "README.md", ROOT / "README_CN.md"] + sorted((ROOT / "docs").glob("*.md"))
    placeholder = re.compile(r"\b(?:TODO|TBD|FIXME|YOUR_[A-Z_]+|example\.com|placeholder)\b", re.I)
    hits = []
    for p in targets:
        text = p.read_text(encoding="utf-8")
        m = placeholder.search(text)
        if m:
            hits.append(f"{p.relative_to(ROOT)}: {m.group(0)!r}")
    assert hits == [], "placeholder text found:\n" + "\n".join(hits)

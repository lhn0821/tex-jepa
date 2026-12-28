"""Privacy, licensing and public-release hygiene checks for the candidate repository."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

TEXT_SUFFIXES = {
    ".md", ".txt", ".rst", ".py", ".toml", ".cfg", ".yml", ".yaml", ".json", ".csv",
    ".ipynb", ".cff", ".svg", ".html", ".css", ".js", ".tsv",
}
ALLOWLIST = {
    "tests/test_public_privacy.py",
    "tests/test_engineering.py",
    "tests/test_public_benchmark_data.py",
    "tests/test_public_notebooks.py",
    "scripts/verify_release.py",
}
FORBIDDEN_FILE_SUFFIXES = {
    ".h5ad", ".h5", ".loom", ".mtx", ".pt", ".pth", ".ckpt", ".npz", ".npy",
    ".parquet", ".feather", ".pem", ".key", ".p12", ".zip", ".gz", ".tar",
}
FORBIDDEN_PATTERNS = {
    "absolute_macos_home": re.compile(r"/Users/[A-Za-z0-9_.-]+"),
    "absolute_linux_home": re.compile(r"/home/[A-Za-z0-9_.-]+"),
    "private_tmp_or_data": re.compile(r"/private/(?:tmp|var)/|/data/users/"),
    "server_hostname": re.compile(r"\bsrv0\d\b"),
    "private_key_block": re.compile(r"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY"),
    "ssh_url": re.compile(r"ssh://|git@[A-Za-z0-9.-]+:"),
    "github_url": re.compile(r"github\.com/[A-Za-z0-9_.-]+"),
    "credential_assignment": re.compile(r"(?:password|passwd|api_key|apikey|access_token|secret_key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{4,}"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}


def _iter_public_text_files() -> list[Path]:
    out: list[Path] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix.lower() in TEXT_SUFFIXES:
            out.append(p)
    return out


def test_no_sensitive_literals_in_public_repository():
    hits: list[str] = []
    for p in _iter_public_text_files():
        rel = p.relative_to(ROOT).as_posix()
        if rel in ALLOWLIST:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for name, pattern in FORBIDDEN_PATTERNS.items():
            m = pattern.search(text)
            if m:
                hits.append(f"{rel}: {name}: {m.group(0)!r}")
    assert hits == [], "sensitive literal(s) found in public repository:\n" + "\n".join(hits)


def test_no_raw_data_weights_or_archives_in_public_repository():
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix.lower() in FORBIDDEN_FILE_SUFFIXES:
            bad.append(rel)
    assert bad == [], f"disallowed data/weight/archive file(s) in public repository: {bad}"


def test_metadata_author_license_and_no_fake_doi_or_remote():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in lic and "lhn0821" in lic
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: \"1.0.0rc1\"" in cff
    assert "lhn0821" in cff
    assert "doi:" not in cff.lower() and "repository-code:" not in cff.lower()
    py = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.0rc1"' in py
    assert 'name = "lhn0821"' in py
    # A local git repository, when present, must be on main and have no remote.
    if (ROOT / ".git").exists():
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT),
                                capture_output=True, text=True).stdout.strip()
        assert branch in {"main", "HEAD"}, f"expected main branch, got {branch}"
        remotes = subprocess.run(["git", "remote"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
        assert remotes == "", f"public candidate must not configure git remotes: {remotes!r}"


def test_public_docs_state_data_and_claim_boundaries():
    data_usage = (ROOT / "DATA_USAGE.md").read_text(encoding="utf-8").lower()
    for phrase in ("not include", "raw", "license", "patient"):
        assert phrase in data_usage, phrase
    model_card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8").lower()
    for phrase in ("not", "clinical", "research preview", "limitations"):
        assert phrase in model_card, phrase
    for rel in ("README.md", "README_CN.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "previously inspected" in text.lower() or "先前查看" in text
        assert "not" in text.lower() or "不" in text


@pytest.mark.parametrize("rel", [
    "docs/reports/research_report_en.pdf",
    "docs/reports/research_report_zh.pdf",
])
def test_public_report_pdfs_exist_and_are_nonempty(rel):
    p = ROOT / rel
    assert p.is_file(), f"missing report PDF: {rel}"
    assert p.stat().st_size > 50_000, f"report PDF unexpectedly small: {rel}"
    assert p.read_bytes()[:5] == b"%PDF-"

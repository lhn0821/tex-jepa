#!/usr/bin/env python3
"""Pre-release safety / hygiene scanner (local only; never pushes or rewrites git).

Checks tracked files and git history for likely secrets, absolute personal paths,
large files, raw single-cell data extensions, missing .gitignore protections,
external website dependencies and broken local README links. Sensitive values are
reported redacted (type + location), never in full.

Usage:
    python scripts/verify_release.py --out docs/release_scan.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = {
    "openai_style_key": re.compile(r"sk-[A-Za-z0-9]{16,}"),
    "github_pat": re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "password_assignment": re.compile(r"(?i)(password|passwd|secret)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]"),
    "api_token_assignment": re.compile(r"(?i)(api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
}
ABS_PATH_PATTERN = re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\[^\\\s]+)")
RAW_DATA_EXTS = {".h5ad", ".h5", ".hdf5", ".npz", ".loom", ".mtx", ".rds", ".pt", ".pth", ".ckpt"}
PROTECTIVE_GITIGNORE = ["data/", "checkpoints/", "*.h5ad", "*.h5", "*.pt", "*.ckpt", ".venv/", "outputs/"]


def git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL)


def scan_tracked() -> dict:
    tracked = git(["ls-files"]).splitlines()
    secret_hits, path_hits, large_files, raw_hits = [], [], [], []
    for rel in tracked:
        if rel == "docs/release_scan.json":
            continue
        p = ROOT / rel
        if not p.exists():
            continue
        size = p.stat().st_size
        if size > 1_000_000:
            large_files.append({"file": rel, "size_mb": round(size / 1e6, 2)})
        if p.suffix.lower() in RAW_DATA_EXTS:
            raw_hits.append(rel)
        try:
            if size > 5_000_000:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for name, pat in SECRET_PATTERNS.items():
            for m in pat.finditer(text):
                line_no = text[: m.start()].count("\n") + 1
                secret_hits.append({"file": rel, "line": line_no, "type": name, "value_redacted": True})
        for m in ABS_PATH_PATTERN.finditer(text):
            line_no = text[: m.start()].count("\n") + 1
            path_hits.append({"file": rel, "line": line_no, "match_type": "absolute_user_path", "redacted": True})
    return {
        "tracked_files": len(tracked),
        "secret_hits": secret_hits,
        "absolute_path_hits": path_hits,
        "large_files_over_1mb": sorted(large_files, key=lambda x: -x["size_mb"]),
        "raw_or_checkpoint_extensions_tracked": raw_hits,
    }


def scan_history() -> dict:
    try:
        log = git(["log", "--all", "-p"])
    except Exception as exc:
        return {"error": str(exc), "secret_hits": []}
    hits = []
    for name, pat in SECRET_PATTERNS.items():
        for m in pat.finditer(log):
            # only record commit-ish context minimally, redacted
            hits.append({"type": name, "count": 1, "value_redacted": True})
    # aggregate
    agg: dict[str, int] = {}
    for h in hits:
        agg[h["type"]] = agg.get(h["type"], 0) + 1
    return {"history_secret_pattern_counts": agg, "history_length_chars": len(log)}


def check_gitignore() -> dict:
    text = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    missing = [p for p in PROTECTIVE_GITIGNORE if p not in text]
    return {"present": bool(text), "missing_protective_patterns": missing}


def check_website() -> dict:
    site = ROOT / "website"
    index = (site / "index.html").read_text(encoding="utf-8")
    external_scripts = re.findall(r'<script[^>]+src="(https?://[^"]+)"', index)
    external_styles = re.findall(r'<link[^>]+href="(https?://[^"]+)"', index)
    external_links = re.findall(r'href="(https?://[^"]+)"', index)
    missing_assets = []
    for m in re.finditer(r'(?:src|href)="(assets/[^"]+)"', index):
        if not (site / m.group(1)).exists():
            missing_assets.append(m.group(1))
    return {
        "external_scripts": external_scripts,
        "external_stylesheets": external_styles,
        "external_hyperlinks": sorted(set(external_links)),
        "missing_local_assets": missing_assets,
    }


def check_readme_links() -> dict:
    broken = []
    checked = 0
    for readme in ("README.md", "README_CN.md"):
        p = ROOT / readme
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"\]\(([^)#]+?)(?:#[^)]*)?\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            checked += 1
            if target.startswith("/") or not (ROOT / target).exists():
                broken.append({"readme": readme, "target": target})
    return {"local_links_checked": checked, "broken_local_links": broken}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/release_scan.json")
    args = parser.parse_args()
    report = {
        "note": "Scanner output contains only redacted findings; never commit real secrets.",
        "git_branch": git(["rev-parse", "--abbrev-ref", "HEAD"]).strip(),
        "git_head": git(["rev-parse", "--short", "HEAD"]).strip(),
        "git_remotes": [line.strip() for line in git(["remote", "-v"]).splitlines()],
        "tracked_scan": scan_tracked(),
        "history_scan": scan_history(),
        "gitignore_check": check_gitignore(),
        "website_check": check_website(),
        "readme_links_check": check_readme_links(),
        "git_status_porcelain": [line for line in git(["status", "--porcelain"]).splitlines()],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    t = report["tracked_scan"]
    print(json.dumps({
        "tracked_files": t["tracked_files"],
        "secret_hits": len(t["secret_hits"]),
        "absolute_path_hits": len(t["absolute_path_hits"]),
        "large_files_over_1mb": t["large_files_over_1mb"],
        "raw_or_checkpoint_extensions_tracked": t["raw_or_checkpoint_extensions_tracked"],
        "history_secret_pattern_counts": report["history_scan"].get("history_secret_pattern_counts"),
        "gitignore_missing": report["gitignore_check"]["missing_protective_patterns"],
        "website_missing_assets": report["website_check"]["missing_local_assets"],
        "website_external_scripts": report["website_check"]["external_scripts"],
        "broken_readme_links": report["readme_links_check"]["broken_local_links"],
        "absolute_path_locations": sorted({h["file"] for h in t["absolute_path_hits"]}),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

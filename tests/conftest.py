"""Shared pytest configuration for the public Tex-JEPA test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Ensure child processes import the working copy under test rather than an
# unrelated site-packages installation.
_existing = os.environ.get("PYTHONPATH", "")
_parts = _existing.split(os.pathsep) if _existing else []
if str(SRC) not in _parts:
    os.environ["PYTHONPATH"] = str(SRC) + (os.pathsep + _existing if _existing else "")

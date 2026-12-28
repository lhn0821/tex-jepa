"""Checks that the four public notebooks are valid, executed, clean and self-contained."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = [
    "01_quickstart.ipynb",
    "02_representation_geometry.ipynb",
    "03_fair_benchmark.ipynb",
    "04_explore_results.ipynb",
]
PRIVATE_PATH = re.compile(r"/Users/[A-Za-z0-9_.-]+|/private/(?:tmp|var)/|/data/users/|\bsrv0\d\b")


def _outputs(nb: dict) -> list[dict]:
    outs = []
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            outs.extend(cell.get("outputs", []))
    return outs


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_structure_execution_and_clean_outputs(name):
    path = ROOT / "notebooks" / name
    assert path.is_file()
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 6
    assert cells[0]["cell_type"] == "markdown"
    assert "".join(cells[0]["source"]).strip().startswith("#")
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 3
    for cell in code_cells:
        assert cell.get("execution_count") is not None, f"unexecuted cell in {name}"
        src = "".join(cell.get("source", []))
        assert "PRIVATE" not in src
        assert not PRIVATE_PATH.search(src), f"private path in {name} source"
    outs = _outputs(nb)
    assert len(outs) >= 3
    assert not any(o.get("output_type") == "error" for o in outs), f"error output stored in {name}"
    text_outputs = []
    image_count = 0
    for o in outs:
        if o.get("output_type") == "stream":
            text_outputs.extend(o.get("text", []))
        elif o.get("output_type") in {"execute_result", "display_data"}:
            data = o.get("data", {})
            if "image/png" in data:
                image_count += 1
            if "text/plain" in data:
                text_outputs.extend(data["text/plain"])
    joined = "\n".join(text_outputs)
    assert not PRIVATE_PATH.search(joined), f"private path leaked in {name} outputs"
    assert "Traceback" not in joined
    assert image_count >= 1, f"{name} should include at least one generated figure"
    # The notebook must not rely on bundled raw data or checkpoints.
    assert "benchmarks/results" in path.read_text(encoding="utf-8") or name == "01_quickstart.ipynb"


def test_notebooks_cover_the_public_story_and_avoid_fake_results():
    nb01 = json.loads((ROOT / "notebooks" / NOTEBOOKS[0]).read_text(encoding="utf-8"))
    nb01_text = "\n".join("".join(c["source"]) for c in nb01["cells"]).lower()
    assert "synthetic" in nb01_text and "demo" in nb01_text
    nb03 = json.loads((ROOT / "notebooks" / NOTEBOOKS[2]).read_text(encoding="utf-8"))
    nb03_text = "\n".join("".join(c["source"]) for c in nb03["cells"]).lower()
    assert "frozen" in nb03_text and "refit" in nb03_text
    assert "previously inspected" in nb03_text or "previously inspected" in json.dumps(nb03).lower()
    nb04 = json.loads((ROOT / "notebooks" / NOTEBOOKS[3]).read_text(encoding="utf-8"))
    nb04_text = "\n".join("".join(c["source"]) for c in nb04["cells"]).lower()
    assert "model_comparison.csv" in nb04_text
    assert "selected_jepa" in nb04_text and "pca_fair" in nb04_text
    assert "previously inspected" in nb04_text
    nb04_outputs = json.dumps(nb04).lower()
    assert "0.8309" in nb04_outputs and "0.8109" in nb04_outputs

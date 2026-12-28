"""Reproducible synthetic demo data for smoke-testing the full pipeline.

The generator deliberately embeds a patient-level microenvironment effect on
CD8+ T cell exhaustion, so a microenvironment-conditioned model should learn a
non-trivial signal. Synthetic data is for debugging only and must never be used
to claim biological conclusions.
"""

from __future__ import annotations

import numpy as np

from .constants import EXHAUSTION_MARKER_GENES


def generate_demo_data(
    n_patients: int = 30,
    n_cells_per_patient: int = 600,
    n_genes: int = 2000,
    seed: int = 42,
) -> dict:
    """Generate a synthetic single-cell dataset matching Tex-JEPA's inputs.

    Returns a dictionary with:
      - ``X``: (n_cells, n_genes) log1p-normalized expression, float32
      - ``obs``: structured array with patient_id, sample_id, cell_type,
        exhaustion_score, exhaustion_label
      - ``gene_names``: list of gene symbols
    """
    rng = np.random.default_rng(seed)
    n_cells = n_patients * n_cells_per_patient
    n_genes = max(n_genes, len(EXHAUSTION_MARKER_GENES) + 50)
    gene_names = [f"GENE{i:05d}" for i in range(n_genes)]
    for i, gene in enumerate(EXHAUSTION_MARKER_GENES):
        gene_names[i] = gene

    # Patient-level TME "suppression" strength drives CD8 exhaustion tendency.
    tme_suppression = rng.uniform(-1.0, 1.0, size=n_patients)

    patient_id = np.repeat(np.arange(n_patients), n_cells_per_patient)
    cell_type = np.empty(n_cells, dtype=object)
    exhaustion_score = np.zeros(n_cells, dtype=np.float32)
    X = rng.normal(0.0, 0.35, size=(n_cells, n_genes)).astype(np.float32)

    # Background expression program shared by TME cells so the TME encoder has
    # a real signal to aggregate from non-CD8 cells.
    tme_program = rng.normal(0.0, 0.5, size=n_genes).astype(np.float32)
    exhaustion_program = np.zeros(n_genes, dtype=np.float32)
    exhaustion_program[: len(EXHAUSTION_MARKER_GENES)] = 2.2
    exhaustion_program[len(EXHAUSTION_MARKER_GENES) : len(EXHAUSTION_MARKER_GENES) + 40] = 0.6

    other_types = ["CD4_T", "Treg", "NK", "Macrophage", "Monocyte", "DC", "B", "CAF", "Endothelial", "Tumor"]
    for p in range(n_patients):
        sl = slice(p * n_cells_per_patient, (p + 1) * n_cells_per_patient)
        s = tme_suppression[p]
        # ~40% CD8_T, remainder covers the TME.
        is_cd8 = rng.random(n_cells_per_patient) < 0.4
        ct = np.array([other_types[i % len(other_types)] for i in range(n_cells_per_patient)], dtype=object)
        ct[is_cd8] = "CD8_T"
        cell_type[sl] = ct

        # TME cells carry patient-specific suppression signal.
        X[sl][~is_cd8] += (0.5 * s) * tme_program
        X[sl][~is_cd8] += rng.normal(0.0, 0.2, size=(int((~is_cd8).sum()), n_genes)).astype(np.float32)

        # CD8 exhaustion depends on TME suppression + cell-intrinsic noise.
        score = np.clip(0.5 + 0.45 * s + rng.normal(0.0, 0.35, size=n_cells_per_patient), 0.0, 1.0)
        score[~is_cd8] = 0.0
        exhaustion_score[sl] = score.astype(np.float32)
        X[sl][is_cd8] += score[is_cd8, None] * exhaustion_program
        X[sl][is_cd8] += rng.normal(0.0, 0.25, size=(int(is_cd8.sum()), n_genes)).astype(np.float32)

    X = np.log1p(np.maximum(X, 0.0)).astype(np.float32)
    is_cd8_all = cell_type == "CD8_T"
    # Non-target (TME) cells keep label = -1 so downstream evaluation excludes them.
    label = np.where(is_cd8_all, (exhaustion_score >= 0.5).astype(np.int64), -1).astype(np.int64)
    obs = np.zeros(
        n_cells,
        dtype=[
            ("patient_id", "U16"),
            ("sample_id", "U16"),
            ("cell_type", "U32"),
            ("exhaustion_score", "f4"),
            ("exhaustion_label", "i8"),
        ],
    )
    obs["patient_id"] = [f"P{p:03d}" for p in patient_id]
    obs["sample_id"] = [f"S{p:03d}" for p in patient_id]
    obs["cell_type"] = cell_type
    obs["exhaustion_score"] = exhaustion_score
    obs["exhaustion_label"] = label

    return {"X": X, "obs": obs, "gene_names": gene_names}


def save_demo_npz(data: dict, path: str) -> None:
    """Save the generated demo dict to a compressed NPZ file."""
    np.savez_compressed(
        path,
        X=data["X"],
        obs=data["obs"],
        gene_names=np.asarray(data["gene_names"]),
    )


def load_demo_npz(path: str) -> dict:
    """Load a demo NPZ written by :func:`save_demo_npz`."""
    with np.load(path, allow_pickle=True) as npz:
        return {
            "X": npz["X"].astype(np.float32),
            "obs": npz["obs"],
            "gene_names": [str(g) for g in npz["gene_names"]],
        }

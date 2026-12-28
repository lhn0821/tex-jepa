"""Lightweight smoke tests; runnable with or without pytest."""

import numpy as np

from texjepa.data.dataset import build_tme_profiles, exclude_label_genes, patient_split
from texjepa.data.masking import GeneModuleMasker
from texjepa.data.synthetic import generate_demo_data


def test_gene_masking_disjoint():
    for strategy in ("random", "pathway"):
        masker = GeneModuleMasker(n_genes=200, strategy=strategy, mask_ratio=0.4, seed=7)
        for _ in range(20):
            ctx, tgt = masker.sample()
            assert ctx.shape == (200,) and tgt.shape == (200,)
            assert not np.any(ctx & tgt), "context and target views must be disjoint"
            assert 0 < tgt.sum() < 200


def test_patient_split_no_overlap():
    patients = [f"P{i:03d}" for i in range(30) for _ in range(10)]
    splits = patient_split(patients, seed=1)
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    assert set(splits["train"]) | set(splits["val"]) | set(splits["test"]) == set(patients)


def test_demo_pipeline_and_leakage_control():
    data = generate_demo_data(n_patients=6, n_cells_per_patient=50, n_genes=120, seed=3)
    X, genes, dropped = exclude_label_genes(data["X"], data["gene_names"])
    assert len(dropped) > 0
    assert "PDCD1" not in genes
    assert X.shape == (300, 120 - len(dropped))
    profiles, composition = build_tme_profiles(
        X, data["obs"], ["CD4_T", "Macrophage", "Tumor"]
    )
    assert len(profiles) == 6
    assert next(iter(profiles.values())).shape == (X.shape[1],)
    assert next(iter(composition.values())).shape == (3,)


if __name__ == "__main__":
    test_gene_masking_disjoint()
    test_patient_split_no_overlap()
    test_demo_pipeline_and_leakage_control()
    print("All smoke tests passed.")

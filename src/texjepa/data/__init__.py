"""Data utilities for single-cell JEPA pretraining (lazy imports)."""

__all__ = [
    "EXHAUSTION_MARKER_GENES",
    "GeneModuleMasker",
    "TexJEPADataset",
    "build_tme_profiles",
    "exclude_label_genes",
    "load_h5ad",
    "patient_split",
]

_LAZY = {
    "EXHAUSTION_MARKER_GENES": ".constants",
    "GeneModuleMasker": ".masking",
    "TexJEPADataset": ".dataset",
    "build_tme_profiles": ".dataset",
    "exclude_label_genes": ".dataset",
    "load_h5ad": ".dataset",
    "patient_split": ".dataset",
}


def __getattr__(name: str):
    import importlib

    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

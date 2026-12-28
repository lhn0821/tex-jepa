"""Tex-JEPA: microenvironment-conditioned virtual T cell representation learning.

Heavy dependencies (torch) are imported lazily so that data utilities and
synthetic demo generation work in minimal environments.
"""

__version__ = "1.0.0rc1"
__all__ = ["GeneModuleMasker", "TexJEPADataset", "TexJEPA", "TexJEPALoss", "patient_split"]

_LAZY = {
    "GeneModuleMasker": ".data.masking",
    "TexJEPADataset": ".data.dataset",
    "patient_split": ".data.dataset",
    "TexJEPA": ".models.texjepa",
    "TexJEPALoss": ".losses",
}


def __getattr__(name: str):
    import importlib

    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

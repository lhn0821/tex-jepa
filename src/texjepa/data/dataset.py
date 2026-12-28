"""Dataset construction, patient-level splitting and TME profile aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # allow numpy-only data utilities in minimal environments
    torch = None
    Dataset = object

from .constants import EXHAUSTION_MARKER_GENES
from .features import build_feature_exclusion_provenance
from .masking import GeneModuleMasker


def patient_split(
    patient_ids: Sequence[str],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Split unique patients into train/val/test without splitting cells of one patient."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("patient split fractions must sum to 1")
    patients = np.unique(np.asarray(patient_ids, dtype=str))
    if patients.size < 3:
        raise ValueError("Need at least 3 independent patients for a patient-level split")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(patients)
    n_train = max(1, int(round(len(perm) * train_frac)))
    n_val = max(1, int(round(len(perm) * val_frac)))
    return {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }


def exclude_label_genes(X: np.ndarray, gene_names: Sequence[str], genes: Sequence[str] = EXHAUSTION_MARKER_GENES):
    """Remove label-defining genes from the model input to prevent label leakage."""
    drop = set(genes) & set(gene_names)
    keep_idx = np.array([i for i, g in enumerate(gene_names) if g not in drop], dtype=int)
    return X[:, keep_idx], [gene_names[i] for i in keep_idx], sorted(drop)


def build_tme_profiles(
    X: np.ndarray,
    obs: np.ndarray,
    tme_cell_types: Sequence[str],
    sample_key: str = "sample_id",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Aggregate microenvironment expression and composition per sample.

    Mean log-expression over all non-target cells in the same sample is used as
    a *sample-level* microenvironment profile. Without spatial transcriptomics
    this must NOT be described as a spatial neighbourhood.
    """
    tme_set = set(tme_cell_types)
    profiles: dict[str, np.ndarray] = {}
    composition: dict[str, np.ndarray] = {}
    ctypes = sorted(tme_set)
    for sample in np.unique(obs[sample_key]):
        idx = np.where((obs[sample_key] == sample) & np.isin(obs["cell_type"], list(tme_set)))[0]
        if idx.size == 0:
            continue
        profiles[str(sample)] = X[idx].mean(axis=0).astype(np.float32)
        comp = np.array([(obs["cell_type"][idx] == ct).mean() for ct in ctypes], dtype=np.float32)
        composition[str(sample)] = comp
    if not profiles:
        raise ValueError("No TME cells found; check tme_cell_types and cell_type annotations")
    return profiles, composition


class TexJEPADataset(Dataset):
    """Returns disjoint context/target views plus a sample-level TME profile."""

    def __init__(
        self,
        X: np.ndarray,
        obs: np.ndarray,
        tme_profiles: dict[str, np.ndarray],
        masker: GeneModuleMasker,
        sample_key: str = "sample_id",
        gene_mean: np.ndarray | None = None,
        gene_std: np.ndarray | None = None,
        deterministic_masks: bool = False,
    ) -> None:
        if torch is None:
            raise ImportError("TexJEPADataset requires PyTorch: pip install torch")
        X = np.ascontiguousarray(X, dtype=np.float32)
        if gene_mean is not None and gene_std is not None:
            X = np.clip((X - gene_mean) / gene_std, -10.0, 10.0).astype(np.float32)
        self.X = torch.from_numpy(X)
        self.obs = obs
        self.tme_profiles = {
            k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in tme_profiles.items()
        }
        self.masker = masker
        self.sample_key = sample_key
        self.deterministic_masks = bool(deterministic_masks)
        self.tme_dim = next(iter(self.tme_profiles.values())).shape[0]
        self.missing_samples = [
            s for s in np.unique(obs[sample_key]) if str(s) not in self.tme_profiles
        ]
        self._tme_cache = torch.zeros((len(obs), self.tme_dim), dtype=torch.float32)
        for i, s in enumerate(obs[sample_key]):
            vec = self.tme_profiles.get(str(s))
            if vec is not None:
                self._tme_cache[i] = vec

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        x = self.X[index]
        if self.deterministic_masks:
            # Deterministic per-cell mask (always identical for the same index).
            # Mask sampling seeds use the masker's own seed so behaviour is stable.
            context_mask, target_mask = self.masker.sample(seed=self.masker.seed + index)
        else:
            context_mask, target_mask = self.masker.sample()
        cm = torch.from_numpy(context_mask)
        tm = torch.from_numpy(target_mask)
        return {
            "x": x,
            "context": x * cm,
            "target": x * tm,
            "tme": self._tme_cache[index],
            "label": torch.tensor(int(self.obs["exhaustion_label"][index]), dtype=torch.long),
            "score": torch.tensor(float(self.obs["exhaustion_score"][index]), dtype=torch.float32),
            "patient_id": str(self.obs["patient_id"][index]),
        }


def load_h5ad(
    path: str,
    target_cell_type: str = "CD8_T",
    tme_cell_types: Sequence[str] | None = None,
    exclude_labels: bool = True,
    min_genes: int = 200,
    max_pct_mt: float = 20.0,
    hvg_top: int = 3000,
    already_lognormalized: bool = False,
    hvg_fit_on_train: bool = False,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Load an AnnData/H5AD file, run light QC, and return a normalized dict.

    Requires ``anndata`` (``pip install tex-jepa[data]``).

    Parameters
    ----------
    already_lognormalized:
        Set to ``True`` when ``adata.X`` already contains log1p(CP10K) values
        (the format written by ``scripts/prep_tmeatlas.py`` and
        ``scripts/prep_external.py``). In that case no second normalization is
        applied and mitochondrial QC is skipped. The default ``False`` keeps
        v0.3 legacy behaviour for raw-count H5AD inputs (a warning is emitted
        if the matrix looks log-transformed).

    Notes
    -----
    v0.3 archived experiments passed already-log-normalized H5AD files with
    ``already_lognormalized=False``, so the data underwent a second
    ``log1p(x / row_sum * 1e4)`` transform. That historical behaviour is kept
    as the default for reproducibility; use ``already_lognormalized=True`` for
    new datasets. Label genes are removed *before* HVG selection.
    """
    import warnings

    import anndata as ad
    from scipy import sparse

    h5_path = Path(path)
    if not h5_path.exists():
        raise FileNotFoundError(
            f"H5AD input not found: {h5_path}. Provide an existing data.h5ad_path or run with --h5ad / --train-h5ad."
        )
    adata = ad.read_h5ad(h5_path)
    obs = adata.obs.copy()
    X = adata.X
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)

    n_genes = (X > 0).sum(axis=1)
    keep = n_genes >= min_genes if already_lognormalized else np.ones(len(X), dtype=bool)
    if not already_lognormalized:
        if "texjepa_prep" in getattr(adata, "uns", {}) and not already_lognormalized:
            warnings.warn(
                "Input H5AD carries uns['texjepa_prep'] (already log1p CP10K). "
                "already_lognormalized=False will apply a second log1p(CP10K) transform "
                "(v0.3 legacy behaviour). Set data.already_lognormalized=true for new data.",
                UserWarning,
                stacklevel=2,
            )
        n_umi = X.sum(axis=1)
        mt_cols = [i for i, g in enumerate(adata.var_names) if str(g).upper().startswith("MT-")]
        pct_mt = (X[:, mt_cols].sum(axis=1) / np.maximum(n_umi, 1.0) * 100.0) if mt_cols else np.zeros(len(X))
        keep &= pct_mt < max_pct_mt
    if tme_cell_types is not None:
        keep &= np.isin(obs["cell_type"].astype(str), [target_cell_type] + list(tme_cell_types))
    X, obs = X[keep], obs.iloc[keep]
    if not already_lognormalized:
        n_umi = n_umi[keep]
        X = np.log1p(X / np.maximum(n_umi[:, None], 1.0) * 1e4).astype(np.float32)

    gene_names = [str(g) for g in adata.var_names]
    genes_before_exclusion = list(gene_names)
    if exclude_labels:
        X, gene_names, dropped = exclude_label_genes(X, gene_names)
        print(f"[texjepa] Excluded {len(dropped)} label-defining genes from inputs: {dropped}")
    exclusion_prov = build_feature_exclusion_provenance(
        genes_before_exclusion, gene_names, exclusion_enabled=bool(exclude_labels)
    )

    # Simple variance-based HVG selection (no scanpy dependency required).
    hvg_fit_info = "not_run"
    if hvg_top and X.shape[1] > hvg_top:
        if hvg_fit_on_train:
            patients = obs["patient_id"].astype(str).to_numpy()
            split = patient_split(patients, train_frac, val_frac, test_frac, seed=seed)
            train_mask = np.isin(patients, np.asarray(split["train"], dtype=str))
            if train_mask.sum() < 2:
                raise ValueError("hvg_fit_on_train=True requires at least 2 training-split cells")
            var = X[train_mask].var(axis=0)
            hvg_fit_info = "train_split"
        else:
            var = X.var(axis=0)
            hvg_fit_info = "all_loaded"
        top = np.argsort(var, kind="stable")[-hvg_top:]
        X = X[:, top]
        gene_names = [gene_names[i] for i in top]

    record = obs.reset_index()
    fields = {
        "patient_id": record["patient_id"].astype(str).to_numpy(),
        "sample_id": record["sample_id"].astype(str).to_numpy(),
        "cell_type": record["cell_type"].astype(str).to_numpy(),
    }
    if "exhaustion_label" in record.columns:
        raw_label = pd_to_numpy(record["exhaustion_label"], np.int64)
        invalid = sorted(set(np.unique(raw_label).tolist()) - {-1, 0, 1})
        if invalid:
            raise ValueError(
                f"Invalid exhaustion_label values {invalid}; expected only -1 (non-target), 0 (low), 1 (high)."
            )
        fields["exhaustion_label"] = raw_label
    else:
        import warnings

        warnings.warn(
            "No 'exhaustion_label' column in H5AD obs; all labels set to -1 so cells "
            "are excluded from downstream evaluation. Use scripts/prep_tmeatlas.py or "
            "add exhaustion_label/exhaustion_score columns to enable probing.",
            UserWarning,
            stacklevel=2,
        )
        fields["exhaustion_label"] = np.full(len(X), -1, dtype=np.int64)
    if "exhaustion_score" in record.columns:
        fields["exhaustion_score"] = pd_to_numpy(record["exhaustion_score"], np.float32)
    else:
        fields["exhaustion_score"] = fields["exhaustion_label"].astype(np.float32)
    if "cancer" in record.columns:
        fields["cancer"] = record["cancer"].astype(str).to_numpy()
    for extra_col in ("cell_subtype", "cohort", "CAR_status", "response"):
        if extra_col in record.columns:
            fields[extra_col] = record[extra_col].astype(str).to_numpy()

    dtype = []
    for k, v in fields.items():
        if v.dtype.kind in "US":
            dtype.append((k, f"U{max(16, int(v.dtype.itemsize // 4))}"))
        else:
            dtype.append((k, v.dtype.str))
    obs_out = np.zeros(len(X), dtype=dtype)
    for k, v in fields.items():
        obs_out[k] = v
    meta = {
        "hvg_fit": hvg_fit_info,
        "hvg_top": int(hvg_top),
        "already_lognormalized": bool(already_lognormalized),
        "exclude_label_genes": bool(exclude_labels),
        "dropped_label_genes": exclusion_prov["removed_genes"],
        "feature_exclusion_provenance": exclusion_prov,
        "n_cells_after_qc": int(len(X)),
    }
    return {"X": X, "obs": obs_out, "gene_names": gene_names, "preprocessing": meta}


def pd_to_numpy(series, dtype):
    return np.asarray(series.to_numpy(), dtype=dtype)

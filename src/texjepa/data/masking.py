"""Gene-set masking strategies for tabular scRNA-seq JEPA.

The context view (observed genes) and the target view (held-out genes) are
strictly disjoint. This prevents pixel-level reconstruction and keeps the
learning objective in latent space.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np


class GeneModuleMasker:
    """Sample disjoint context/target gene masks.

    Parameters
    ----------
    n_genes:
        Number of input genes (HVGs).
    strategy:
        ``"random"`` masks individual genes uniformly at random.
        ``"pathway"`` partitions genes into pseudo-pathway modules and masks
        whole modules.
        ``"functional_module"`` uses user-supplied gene index modules loaded
        from ``module_genes_path`` (JSON list of lists of gene indices).
    mask_ratio:
        Fraction of genes (or modules) assigned to the target view.
    n_modules:
        Number of pseudo-pathway modules when ``strategy="pathway"``.
    module_genes_path:
        Path to a JSON file with functional gene modules (indices into HVGs).
    seed:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_genes: int,
        strategy: str = "pathway",
        mask_ratio: float = 0.4,
        n_modules: int = 40,
        module_genes_path: str | None = None,
        seed: int = 42,
    ) -> None:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        if strategy not in {"random", "pathway", "functional_module"}:
            raise ValueError(f"Unknown masking strategy: {strategy}")

        self.n_genes = n_genes
        self.strategy = strategy
        self.mask_ratio = mask_ratio
        self.n_modules = n_modules
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.modules: list[np.ndarray] = self._build_modules(module_genes_path)

    def _build_modules(self, module_genes_path: str | None) -> list[np.ndarray]:
        if self.strategy == "random":
            return [np.arange(self.n_genes)]

        if self.strategy == "functional_module":
            if module_genes_path is None:
                raise ValueError("functional_module requires module_genes_path")
            with open(module_genes_path, encoding="utf-8") as fh:
                raw = json.load(fh)
            modules = []
            seen: set[int] = set()
            for genes in raw:
                idx = np.asarray([g for g in genes if 0 <= g < self.n_genes], dtype=int)
                idx = idx[~np.isin(idx, list(seen))]
                if idx.size:
                    modules.append(idx)
                    seen.update(idx.tolist())
            remainder = np.setdiff1d(np.arange(self.n_genes), list(seen))
            if remainder.size:
                modules.append(remainder)
            return modules

        # Pathway-level: assign genes to n_modules balanced pseudo-modules.
        perm = self.rng.permutation(self.n_genes)
        n_modules = min(self.n_modules, self.n_genes)
        return [chunk for chunk in np.array_split(perm, n_modules) if chunk.size]

    def sample(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(context_mask, target_mask)`` boolean arrays of length n_genes.

        If ``seed`` is given, a local RNG is used instead of the stateful
        ``self.rng`` (needed for deterministic per-cell evaluation masks).
        """
        rng = np.random.default_rng(int(seed)) if seed is not None else self.rng
        if self.strategy == "random":
            target_mask = rng.random(self.n_genes) < self.mask_ratio
            if not target_mask.any() or target_mask.all():
                target_mask = np.zeros(self.n_genes, dtype=bool)
                target_mask[rng.choice(self.n_genes, max(1, int(self.mask_ratio * self.n_genes)), replace=False)] = True
            return ~target_mask, target_mask

        if len(self.modules) < 2:
            raise ValueError(
                f"strategy={self.strategy!r} requires at least 2 gene modules, got {len(self.modules)}"
            )
        n_pick = max(1, min(len(self.modules) - 1, int(round(len(self.modules) * self.mask_ratio))))
        picked = rng.choice(len(self.modules), size=n_pick, replace=False)
        target_mask = np.zeros(self.n_genes, dtype=bool)
        for m in picked:
            target_mask[self.modules[m]] = True
        return ~target_mask, target_mask


def build_gene_module_json(
    gene_groups: dict[str, Sequence[str]],
    gene_names: Sequence[str],
    out_path: str,
) -> dict[str, list[int]]:
    """Map named biological modules to HVG indices and save as JSON.

    Used to construct ``functional_module`` masking without hard-coding marker
    genes into the model configuration.
    """
    name_to_idx = {name: i for i, name in enumerate(gene_names)}
    mapped: dict[str, list[int]] = {}
    for group, genes in gene_groups.items():
        mapped[group] = [name_to_idx[g] for g in genes if g in name_to_idx]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(list(mapped.values()), fh, indent=2)
    return mapped

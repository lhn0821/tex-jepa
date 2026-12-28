"""Training loop for Tex-JEPA (CPU demo and CUDA GPU experiments)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dataset import TexJEPADataset, build_tme_profiles, patient_split
from .data.masking import GeneModuleMasker
from .losses import TexJEPALoss
from .models import TexJEPA
from .utils.logging import get_logger
from .utils.seeding import set_seed  # re-exported for backward compatibility

__all__ = ["build_loaders", "compute_gene_stats_on_train", "evaluate_loss", "fit", "get_device", "set_seed"]

logger = get_logger("train")


def get_device(preference: str = "auto") -> torch.device:
    """Resolve the compute device: ``cpu``, ``cuda`` or ``mps`` when requested."""
    pref = str(preference).lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        return torch.device("cuda")
    if pref == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("device='mps' requested but MPS is not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_gene_stats_on_train(X: np.ndarray, obs: np.ndarray, train_patients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-gene mean/std using **training patients only**.

    v0.3 computed statistics on all loaded cells before splitting, which leaks
    validation/test distribution information for ``split_mode='patient'``.
    """
    train_set = np.asarray([str(p) for p in train_patients])
    mask = np.isin(obs["patient_id"].astype(str), train_set)
    if not mask.any():
        raise ValueError("No training cells found while computing gene statistics")
    mean = X[mask].mean(axis=0).astype(np.float32)
    std = np.maximum(X[mask].std(axis=0), 1e-3).astype(np.float32)
    return mean, std


def build_loaders(data: dict, cfg: dict[str, Any]) -> dict[str, Any]:
    """Prepare splits, TME profiles, maskers and DataLoaders.

    Fixes vs v0.3:
      * gene standardization statistics are fitted on the training split only
        (except ``split_mode='none'`` where the loaded file is the train split);
      * ``data.deterministic_eval`` / ``eval.deterministic_eval`` uses a fixed
        per-cell mask for non-training loaders, making embeddings reproducible.
    """
    X, obs = data["X"], data["obs"]
    dcfg, mcfg, tcfg = cfg["data"], cfg["masking"], cfg["train"]
    if dcfg.get("split_mode", "patient") == "none":
        # External-split mode: the loaded H5AD is already one designated split.
        patients = np.unique(obs["patient_id"].astype(str))
        splits = {"train": patients, "val": patients, "test": patients}
    else:
        splits = patient_split(
            obs["patient_id"],
            dcfg["train_frac"],
            dcfg["val_frac"],
            dcfg["test_frac"],
            seed=cfg.get("seed", 42),
        )

    # Fit gene statistics on training cells only (stored in cfg for checkpoints).
    if dcfg.get("standardize_genes", False) and not dcfg.get("gene_mean"):
        mean, std = compute_gene_stats_on_train(X, obs, splits["train"])
        dcfg["gene_mean"] = mean.tolist()
        dcfg["gene_std"] = std.tolist()
        logger.info("Computed gene standardization statistics on training split (%d genes)", len(mean))

    tme_profiles, composition = build_tme_profiles(X, obs, dcfg["tme_cell_types"])
    tme_dim = next(iter(tme_profiles.values())).shape[0]

    deterministic_eval = bool(
        dcfg.get("deterministic_eval", cfg.get("eval", {}).get("deterministic_eval", False))
    )
    loaders: dict[str, DataLoader] = {}
    eval_masking_strategy = cfg.get("eval", {}).get("eval_masking_strategy")
    eval_mask_seed = cfg.get("eval", {}).get("eval_mask_seed", cfg.get("seed", 42))
    for split, patients in splits.items():
        idx = np.where(np.isin(obs["patient_id"], patients))[0]
        if split != "train" and eval_masking_strategy:
            strategy = str(eval_masking_strategy)
            module_path = mcfg.get("module_genes_path") if strategy == "functional_module" else None
            masker_seed = int(eval_mask_seed) + len(split)
        else:
            strategy = mcfg["strategy"]
            module_path = mcfg.get("module_genes_path")
            masker_seed = int(cfg.get("seed", 42)) + len(split)
        masker = GeneModuleMasker(
            X.shape[1],
            strategy=strategy,
            mask_ratio=mcfg["mask_ratio"],
            n_modules=mcfg["n_modules"],
            module_genes_path=module_path,
            seed=masker_seed,
        )
        gm = dcfg.get("gene_mean")
        gs = dcfg.get("gene_std")
        ds = TexJEPADataset(
            X[idx], obs[idx], tme_profiles, masker,
            gene_mean=np.asarray(gm, dtype=np.float32) if gm else None,
            gene_std=np.asarray(gs, dtype=np.float32) if gs else None,
            deterministic_masks=bool(deterministic_eval and split != "train"),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=tcfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=tcfg["num_workers"],
            pin_memory=torch.cuda.is_available(),
        )
    return {
        "loaders": loaders,
        "splits": splits,
        "tme_dim": tme_dim,
        "composition": composition,
        "gene_stats_source": "train_split",
    }


@torch.no_grad()
def evaluate_loss(model: TexJEPA, loader: DataLoader, criterion: TexJEPALoss, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        context = batch["context"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        tme = batch["tme"].to(device, non_blocking=True)
        pred, tgt = model(context, target, tme)
        loss = criterion(pred, tgt)["loss"]
        total += loss.item() * context.size(0)
        n += context.size(0)
    return total / max(n, 1)


def fit(model: TexJEPA, bundle: dict[str, Any], cfg: dict[str, Any]) -> dict[str, list[float]]:
    """Train Tex-JEPA and return per-epoch loss history."""
    tcfg, lcfg = cfg["train"], cfg["loss"]
    device = get_device(tcfg["device"])
    model = model.to(device)
    criterion = TexJEPALoss(lcfg["lambda_var"], lcfg["lambda_cov"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    use_amp = tcfg["precision"] in {"bf16", "fp16"} and device.type == "cuda"
    amp_dtype = torch.bfloat16 if tcfg["precision"] == "bf16" else torch.float16

    history: dict[str, list[float]] = {"train": [], "val": []}
    loader = bundle["loaders"]["train"]
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        running, n = 0.0, 0
        for step, batch in enumerate(loader, 1):
            context = batch["context"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            tme = batch["tme"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred, tgt = model(context, target, tme)
                loss = criterion(pred, tgt)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            model.update_target_encoder()
            running += loss.item() * context.size(0)
            n += context.size(0)
            if step % tcfg["log_every"] == 0:
                logger.info("[epoch %03d | step %04d] train_loss=%.4f", epoch, step, running / n)
        scheduler.step()
        val_loss = evaluate_loss(model, bundle["loaders"]["val"], criterion, device)
        history["train"].append(running / max(n, 1))
        history["val"].append(val_loss)
        logger.info("[epoch %03d] train=%.4f  val=%.4f", epoch, history["train"][-1], val_loss)
    return history

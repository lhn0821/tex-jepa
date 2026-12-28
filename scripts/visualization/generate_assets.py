#!/usr/bin/env python3
"""Generate Tex-JEPA Research Preview visual assets from public aggregate results.

All scientific figures are derived from the public aggregate tables in
``benchmarks/results/`` (which originate from the controlled RC4 study).
Banner/logo/social/graphical-abstract/architecture/timeline graphics are
original vector-style diagrams generated locally with matplotlib; no external
images, logos or fonts are downloaded.

Example
-------
    python scripts/visualization/generate_assets.py --repo-root .
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

NAVY = "#08344f"
TEAL = "#0072b2"
TEAL2 = "#009e73"
ORANGE = "#e69f00"
VERMILLION = "#d55e00"
PURPLE = "#cc79a7"
SKY = "#56b4e9"
GREY = "#6b7d8a"
INK = "#1c2b36"
LIGHT = "#d7e3ea"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#415b6c",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e3ecf1",
        "grid.linewidth": 0.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save(fig: plt.Figure, out_dir: Path, stem: str, *, svg: bool = True, png_dpi: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = png_dpi if png_dpi is not None else fig.dpi
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    if svg:
        fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_brand_mark(ax: plt.Axes, x0: float, y0: float, scale: float = 1.0) -> None:
    """Original abstract mark: cell boundary + representation point cloud + latent axis."""
    ax.add_patch(Circle((x0, y0), 0.42 * scale, fill=False, lw=2.2, ec=NAVY, zorder=2))
    ax.add_patch(
        Circle(
            (x0 + 0.05 * scale, y0 - 0.03 * scale),
            0.29 * scale,
            fill=False,
            lw=1.1,
            ec=TEAL,
            ls="--",
            zorder=2,
        )
    )
    rng = np.random.default_rng(7)
    for _ in range(18):
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.05, 0.30) * scale
        px, py = x0 + r * np.cos(ang), y0 + r * np.sin(ang)
        ax.add_patch(
            Circle(
                (px, py),
                0.035 * scale,
                color=TEAL if rng.random() > 0.35 else PURPLE,
                zorder=3,
                ec="white",
                lw=0.4,
            )
        )
    ax.plot(
        [x0 - 0.44 * scale, x0 + 0.50 * scale],
        [y0 - 0.30 * scale, y0 + 0.28 * scale],
        color=ORANGE,
        lw=1.6,
        zorder=1,
    )
    ax.add_patch(Circle((x0 + 0.50 * scale, y0 + 0.28 * scale), 0.055 * scale, color=VERMILLION, zorder=4))
    ax.add_patch(Circle((x0 - 0.44 * scale, y0 - 0.30 * scale), 0.045 * scale, color=NAVY, zorder=4))


def make_logo(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.10, 0.10),
            0.80,
            0.80,
            boxstyle="round,pad=0.02,rounding_size=0.13",
            facecolor="#f4f8fb",
            edgecolor=LIGHT,
            lw=1.2,
        )
    )
    draw_brand_mark(ax, 0.5, 0.53, 0.72)
    ax.text(0.5, 0.19, "Tex-JEPA", ha="center", va="center", fontsize=17, fontweight="bold", color=NAVY)
    save(fig, out_dir, "logo", png_dpi=180)


def make_banner(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 5), dpi=100)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch((0.0, 0.0), 16.0, 5.0, boxstyle="square,pad=0", facecolor="#f7fbfd", edgecolor="none")
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.25, 0.25),
            15.5,
            4.5,
            boxstyle="round,pad=0.02,rounding_size=0.18",
            facecolor="white",
            edgecolor=LIGHT,
            lw=1.0,
        )
    )
    ax.text(0.8, 3.55, "Tex-JEPA", fontsize=60, fontweight="bold", color=NAVY, va="center")
    ax.text(
        0.84,
        2.58,
        "Single-cell Representation Learning",
        fontsize=22,
        color=TEAL,
        va="center",
        fontweight="bold",
    )
    ax.text(0.84, 1.78, "Controlled Evaluation of JEPA and PCA", fontsize=16.5, color=INK, va="center")
    ax.text(
        0.84,
        1.10,
        "Research Preview 1.0.0rc1  ·  Research iteration RC4  ·  Local pre-release",
        fontsize=10.5,
        color=GREY,
        va="center",
    )
    ax.plot([0.84, 7.5], [0.78, 0.78], color=LIGHT, lw=1.4)
    ax.text(
        0.84,
        0.48,
        "Can JEPA outperform PCA on single-cell transcriptomic data?",
        fontsize=11.5,
        color=NAVY,
        style="italic",
    )
    # Right-side original scientific motif: cell -> latent cloud -> probe
    draw_brand_mark(ax, 12.0, 2.55, 2.55)
    ax.add_patch(Circle((13.85, 3.75), 0.12, color=TEAL2, ec="white", lw=1))
    ax.add_patch(Circle((10.15, 1.15), 0.10, color=PURPLE, ec="white", lw=1))
    ax.annotate(
        "", xy=(13.45, 3.45), xytext=(12.55, 2.9), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2)
    )
    ax.annotate(
        "", xy=(10.55, 1.45), xytext=(11.45, 2.05), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2)
    )
    save(fig, out_dir, "banner", png_dpi=100)


def make_social(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=100)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch((0, 0), 12.8, 6.4, boxstyle="square,pad=0", facecolor="#f4f9fb", edgecolor="none")
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.3, 0.3),
            12.2,
            5.8,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor="white",
            edgecolor=LIGHT,
            lw=1,
        )
    )
    ax.text(0.8, 4.75, "Tex-JEPA", fontsize=44, fontweight="bold", color=NAVY)
    ax.text(0.83, 3.9, "Can JEPA Outperform PCA?", fontsize=23, color=TEAL, fontweight="bold")
    ax.text(
        0.83,
        3.25,
        "Single-cell representation learning, geometry and evaluation bias",
        fontsize=13.5,
        color=INK,
    )
    ax.text(
        0.83,
        2.35,
        "A controlled study of CD8+ T-cell exhaustion-related expression states",
        fontsize=10.5,
        color=GREY,
    )
    ax.text(
        0.83,
        1.75,
        "Fairly selected PCA 0.831  ·  Selected JEPA 0.811 ± 0.004 (5 seeds)",
        fontsize=11.5,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        0.83,
        1.10,
        "Research Preview 1.0.0rc1  ·  local pre-release  ·  not peer-reviewed",
        fontsize=9.2,
        color=GREY,
    )
    draw_brand_mark(ax, 10.15, 3.35, 2.25)
    save(fig, out_dir, "social_preview", png_dpi=100)


def make_graphical_abstract(out_dir: Path, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(
        0.5,
        8.25,
        "Tex-JEPA — Controlled evaluation of self-supervised JEPA vs PCA",
        fontsize=22,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        7.72,
        "Single-cell transcriptomics · Representation geometry · Evaluation methodology",
        fontsize=12,
        color=GREY,
    )
    stages = [
        (
            "Single-cell\nTranscriptomics",
            "Real public TMEAtlas study\n430,966 cells · 3,015 genes\n250 study__sample groups",
            TEAL,
        ),
        (
            "Self-supervised\nLearning",
            "Tex-JEPA: cell encoder +\nTME encoder + predictor\nlatent prediction objective",
            SKY,
        ),
        (
            "Controlled\nBenchmarking",
            "Validation-only fair PCA\n5 pre-registered seeds\nFrozen vs refit probes",
            TEAL2,
        ),
        (
            "Representation\nAnalysis",
            "Effective rank, spectrum,\nredundancy, CKA, anisotropy,\ncapacity-matched controls",
            PURPLE,
        ),
        (
            "Scientific\nFindings",
            "Fair PCA 0.831 vs\nselected JEPA 0.811 ± 0.004\nNo uniform JEPA advantage",
            ORANGE,
        ),
    ]
    xs = [0.5, 3.65, 6.8, 9.95, 13.1]
    for x, (head, body, col) in zip(xs, stages):
        ax.add_patch(
            FancyBboxPatch(
                (x, 3.55),
                2.5,
                2.55,
                boxstyle="round,pad=0.03,rounding_size=0.12",
                facecolor="#f8fbfd",
                edgecolor=col,
                lw=1.8,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.12, 5.62),
                2.26,
                0.36,
                boxstyle="round,pad=0.01,rounding_size=0.06",
                facecolor=col,
                edgecolor="none",
            )
        )
        ax.text(
            x + 1.25,
            5.80,
            head.replace("\n", " "),
            ha="center",
            va="center",
            fontsize=7.0,
            color="white",
            fontweight="bold",
        )
        ax.text(x + 1.25, 4.55, body, ha="center", va="center", fontsize=8.1, color=INK, linespacing=1.5)
    for x in xs[:-1]:
        ax.add_patch(
            FancyArrowPatch(
                (x + 2.56, 4.8), (x + 3.10, 4.8), arrowstyle="-|>", mutation_scale=16, color=NAVY, lw=1.6
            )
        )
    # bottom key result strip
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 1.15),
            15.0,
            1.85,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor="#fffdf5",
            edgecolor=ORANGE,
            lw=1.2,
        )
    )
    ax.text(0.85, 2.55, "What the evidence shows", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(
        0.85,
        2.05,
        "• Fairly selected PCA remains the strongest frozen-probe baseline: AUROC 0.831; selected JEPA 0.811 ± 0.004 (5 seeds), Δ −0.020 [−0.045, −0.016].",
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        0.85,
        1.66,
        "• JEPA outputs are low-rank / anisotropic (effective rank ~4.9–5.2 / 128) vs PCA(512) 219 / 512; TME gains are partly confounded by capacity.",
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        0.85,
        1.27,
        "• Revised test / external cohorts were previously inspected; maximum achievable evidence is Level 3, and no Level 4 independent confirmation is claimed.",
        fontsize=10.5,
        color=INK,
    )
    save(fig, out_dir, "graphical_abstract", png_dpi=110)


def make_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(
        0.4,
        8.35,
        "Tex-JEPA model architecture and evaluation path",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.4,
        7.9,
        "Accurate schematic of the public implementation; z_cell is the cell-encoder output, z is the predictor output.",
        fontsize=10.2,
        color=GREY,
    )

    def box(x, y, w, h, title, body="", color=TEAL, fill="#f7fbfd", fs=8.5, tfs=9.4, align="center"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.025,rounding_size=0.10",
                facecolor=fill,
                edgecolor=color,
                lw=1.6,
            )
        )
        if align == "center":
            ax.text(
                x + w / 2,
                y + h - 0.20,
                title,
                ha="center",
                va="top",
                fontsize=tfs,
                fontweight="bold",
                color=NAVY,
            )
            if body:
                ax.text(
                    x + w / 2,
                    y + h - 0.58,
                    body,
                    ha="center",
                    va="top",
                    fontsize=fs,
                    color=INK,
                    linespacing=1.45,
                )
        else:
            ax.text(
                x + 0.12,
                y + h - 0.18,
                title,
                ha="left",
                va="top",
                fontsize=tfs,
                fontweight="bold",
                color=NAVY,
            )
            if body:
                ax.text(
                    x + 0.12, y + h - 0.55, body, ha="left", va="top", fontsize=fs, color=INK, linespacing=1.4
                )

    def arrow(x1, y1, x2, y2, color=NAVY, style="-|>", ls="-", lw=1.5):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=color, lw=lw, ls=ls
            )
        )

    box(0.4, 5.55, 2.1, 1.65, "Expression input", "3,015 genes\nstandardized\nclip [-10, 10]", TEAL)
    box(2.95, 5.55, 2.1, 1.65, "Gene masking", "context view\n50% masked\n(functional or random)", INK)
    box(5.5, 5.55, 2.6, 1.65, "Cell Encoder", "MLP 3015→512→512\n→128 (latent)\nL2-normalized z_cell", TEAL2)
    box(0.4, 2.85, 2.1, 1.65, "TME profile", "sample-level mean\nexpression over\nTME cell types", SKY)
    box(2.95, 2.85, 2.1, 1.65, "TME Encoder", "MLP 3015→512→512\n→128\nz_tme", SKY)
    box(
        5.5,
        2.55,
        2.6,
        1.65,
        "Target Encoder",
        "EMA copy of cell encoder\n(no gradient)\ntarget latent",
        GREY,
        fill="#f6f8fa",
    )
    box(
        9.05,
        5.35,
        2.7,
        1.85,
        "Predictor",
        "concat(z_cell, z_tme)\ninput 256 (128 no-TME)\nMLP → z ∈ R^128",
        PURPLE,
    )
    box(
        12.35,
        5.35,
        3.15,
        1.75,
        "JEPA objective",
        "latent prediction\n+ variance / covariance\nregularization",
        ORANGE,
    )
    box(
        12.35,
        2.55,
        3.15,
        1.75,
        "Linear probe",
        "frozen train-fit (primary)\nor GroupKFold refit\nLogReg (balanced)",
        TEAL,
    )
    box(
        8.3,
        0.5,
        7.2,
        1.15,
        "Evaluation & reporting",
        "AUROC · AUPRC · BA · MacroF1 · per-seed runs · group bootstrap CI · evidence levels (0–4)",
        NAVY,
        fill="#f2f7fa",
        fs=7.5,
        tfs=8.9,
    )

    arrow(2.5, 6.38, 2.95, 6.38)
    arrow(5.05, 6.38, 5.5, 6.38)
    arrow(2.5, 3.68, 2.95, 3.68)
    arrow(5.05, 3.68, 5.5, 3.68)
    # Cell encoder -> Predictor (z_cell)
    arrow(8.1, 6.35, 9.05, 6.55)
    ax.text(8.32, 6.82, "z_cell", fontsize=7.8, color=TEAL2, fontweight="bold")
    # Cell encoder -> Target encoder (EMA)
    arrow(6.8, 5.55, 6.8, 4.2, color=GREY, ls="--", lw=1.4)
    ax.text(6.9, 4.85, "EMA", fontsize=7.6, color=GREY)
    # TME encoder -> Predictor (z_tme), routed above target encoder
    arrow(4.0, 4.5, 9.05, 5.86)
    ax.text(5.85, 5.18, "z_tme", fontsize=7.8, color=SKY, fontweight="bold")
    # Target latent -> JEPA objective (routed below predictor)
    arrow(8.1, 3.35, 13.0, 5.35)
    ax.text(9.55, 4.17, "target latent", fontsize=7.4, color=GREY)
    # Predictor -> JEPA objective
    arrow(11.75, 6.35, 12.35, 6.35)
    ax.text(11.79, 6.55, "z", fontsize=8.2, color=PURPLE, fontweight="bold")
    # Predictor -> Linear probe
    arrow(11.75, 5.55, 12.75, 4.3)
    # Linear probe -> Evaluation
    arrow(13.9, 2.55, 13.9, 1.65)
    # explanatory callout lower-left
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.45),
            7.3,
            1.65,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="#f4f9fb",
            edgecolor=LIGHT,
            lw=1.1,
        )
    )
    ax.text(
        0.62,
        1.92,
        "Readout definitions and capacity note",
        fontsize=8.8,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    ax.text(
        0.62,
        1.58,
        "z_cell = cell-encoder output (no TME input by construction)\nz = predictor output (combines cell and TME latents)\nTME branch changes predictor input 128→256 and adds 1,878,542 parameters",
        fontsize=7.8,
        color=INK,
        linespacing=1.5,
        va="top",
    )
    save(fig, out_dir, "architecture", png_dpi=110)


def make_timeline(out_dir: Path) -> None:
    import textwrap

    fig, ax = plt.subplots(figsize=(16, 7.4), dpi=100)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.text(
        0.4,
        7.0,
        "Tex-JEPA research journey: from an unexpected failure to a fair benchmark",
        fontsize=18,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.4,
        6.55,
        "Protocols differ across iterations and are not directly comparable; each value is shown with its protocol context.",
        fontsize=9.2,
        color=GREY,
    )
    steps = [
        (
            "1 · Initial hypothesis",
            "Can a self-supervised JEPA learn a more useful T-cell representation than PCA?",
            "Hypothesis",
            TEAL,
        ),
        (
            "2 · Unexpected result",
            "Legacy single seed: PCA 0.7822 vs JEPA+TME 0.6918.",
            "Simple baseline ahead",
            VERMILLION,
        ),
        (
            "3 · Independent audit",
            "Input budgets, transductive preprocessing, label ties, refit-probe ambiguity.",
            "Methodological risks",
            ORANGE,
        ),
        (
            "4 · Controlled re-evaluation",
            "Revised real data (430,966 cells): PCA50 0.8034 vs JEPA functional+TME 0.7802; TME−noTME +0.0161.",
            "Smaller gap; new questions",
            TEAL2,
        ),
        (
            "5 · Representation diagnostics",
            "JEPA effective rank 4.86–5.23 / 128 vs PCA512 219.14 / 512; capacity and frozen-vs-refit audits.",
            "Why does the gap persist?",
            PURPLE,
        ),
        (
            "6 · Fair final benchmark",
            "Fair PCA 0.8309 vs selected JEPA 0.8109 ± 0.0037; Δ −0.0201 [−0.0453, −0.0157].",
            "No uniform JEPA advantage",
            NAVY,
        ),
    ]
    n = len(steps)
    w = 2.38
    gap = 0.22
    x0 = 0.4
    y_line = 3.35
    ax.plot([x0, x0 + n * w + (n - 1) * gap], [y_line, y_line], color=LIGHT, lw=3.0, zorder=1)
    for i, (head, body, tag, col) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(Circle((x + w / 2, y_line), 0.12, color=col, zorder=4, ec="white", lw=1.5))
        up = i % 2 == 0
        by = 3.75 if up else 0.45
        ax.add_patch(
            FancyBboxPatch(
                (x, by),
                w,
                2.4,
                boxstyle="round,pad=0.025,rounding_size=0.09",
                facecolor="#f8fbfd",
                edgecolor=col,
                lw=1.4,
            )
        )
        ax.plot([x + w / 2, x + w / 2], [y_line + 0.10, by if up else by + 2.4], color=col, lw=1.1)
        ax.text(x + 0.12, by + 2.18, head, fontsize=7.6, fontweight="bold", color=col, va="top")
        wrapped = textwrap.fill(body, width=28)
        ax.text(x + 0.12, by + 1.78, wrapped, fontsize=6.6, color=INK, va="top", linespacing=1.35)
        ax.text(x + 0.12, by + 0.16, tag, fontsize=6.8, color=GREY, style="italic")
    save(fig, out_dir, "research_timeline", png_dpi=110)


def make_benchmark(out_dir: Path, comp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.35, 1]})
    keys = ["pca_fair", "autoencoder", "pca_hist", "selected_jepa", "mlp"]
    labels = {
        "pca_fair": "Fair PCA\n(validation-selected)",
        "autoencoder": "AutoEncoder\n(seed42 baseline)",
        "pca_hist": "Fixed PCA50\n(historical reference)",
        "selected_jepa": "Selected JEPA\n(5 seeds, mean ± SD)",
        "mlp": "Supervised MLP\n(supervised reference)",
    }
    colors = {
        "pca_fair": TEAL,
        "autoencoder": TEAL2,
        "pca_hist": GREY,
        "selected_jepa": ORANGE,
        "mlp": PURPLE,
    }
    rows = []
    for k in keys:
        hit = comp[comp["method_key"] == k]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rows.append(
            (
                k,
                labels[k],
                float(r["rc4_auroc_mean"]),
                float(r["rc4_auroc_sd"]) if pd.notna(r["rc4_auroc_sd"]) else 0.0,
            )
        )
    rows = rows[::-1]
    y = np.arange(len(rows))
    ax = axes[0]
    ax.barh(y, [r[2] for r in rows], color=[colors[r[0]] for r in rows], height=0.62)
    ax.errorbar([r[2] for r in rows], y, xerr=[r[3] for r in rows], fmt="none", ecolor=INK, capsize=3, lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=8.6)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Revised test AUROC (frozen train-fit probe)")
    for yi, (_, _, v, sd) in zip(y, rows):
        ax.text(
            min(v + sd + 0.012, 0.965),
            yi,
            f"{v:.3f}" + (f" ± {sd:.3f}" if sd > 0 else ""),
            va="center",
            fontsize=8.2,
        )
    ax.set_title("Frozen-probe AUROC (full 0–1 axis; previously inspected cohort)")
    ax.text(-0.09, 1.06, "A", transform=ax.transAxes, fontsize=13, fontweight="bold", color=NAVY)
    ax.set_xlim(0.0, 1.0)
    # Panel B: paired differences vs fair PCA for selected JEPA / fixed PCA50
    ax2 = axes[1]
    p = read_csv(out_dir.parent.parent / "benchmarks" / "results" / "paired_comparisons.csv")
    p = p[(p["metric"] == "auroc") & (p["seed"] == "mean5")]
    diffs = []
    for cid, lab, col in [
        (
            "selected_JEPA_vs_fair_PCA_full_input_frozen_train_fit_probe_mean5",
            "Selected JEPA − Fair PCA",
            ORANGE,
        ),
        (
            "selected_JEPA_vs_historical_PCA50_full_input_frozen_train_fit_probe_mean5",
            "Selected JEPA − Fixed PCA50",
            GREY,
        ),
    ]:
        hit = p[p["comparison_id"] == cid]
        if not hit.empty:
            r = hit.iloc[0]
            diffs.append((lab, float(r["observed_diff"]), float(r["ci_low"]), float(r["ci_high"]), col))
    yy = np.arange(len(diffs))
    for i, (lab, d, lo, hi, col) in enumerate(diffs):
        ax2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, capsize=4, markersize=7)
        ax2.text(hi + 0.006, i, f"{d:+.4f}\n[{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=7.4, color=INK)
    ax2.axvline(0.0, color=INK, ls="--", lw=1.0)
    ax2.set_yticks(yy)
    ax2.set_yticklabels([x[0] for x in diffs], fontsize=8.6)
    ax2.set_xlim(-0.075, 0.065)
    ax2.set_ylim(-0.6, len(diffs) - 0.4)
    ax2.set_xlabel("Paired AUROC difference (JEPA − PCA; negative = PCA higher)")
    ax2.set_title("Paired differences with 95% group-bootstrap CI")
    ax2.text(-0.20, 1.06, "B", transform=ax2.transAxes, fontsize=13, fontweight="bold", color=NAVY)
    ax2.text(
        0.02,
        0.03,
        "Primary endpoint: Δ = −0.0201 [−0.0453, −0.0157]\n5 seeds all negative; evidence level 0 (no JEPA advantage)",
        transform=ax2.transAxes,
        fontsize=7.6,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e8", edgecolor=ORANGE),
    )
    fig.suptitle(
        "Real controlled benchmark: validation-selected PCA remains stronger than selected JEPA",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, out_dir, "benchmark_main", png_dpi=160)


def make_geometry(out_dir: Path) -> None:
    root = out_dir.parent.parent
    rm = read_csv(root / "benchmarks" / "results" / "representation_metrics.csv")
    rl = read_csv(root / "benchmarks" / "results" / "representation_level_benchmark.csv")
    picks = [
        ("rc3_tme_s42", "z", "JEPA TME\npredictor z"),
        ("rc3_tme_s42", "z_cell", "JEPA TME\ncell z_cell"),
        ("ae_seed42", "ae_latent", "AutoEncoder\nlatent"),
        ("pca50", "pca_scores", "PCA(50)"),
        ("pca512", "pca_scores", "PCA(512)"),
    ]
    vals = []
    for mid, ro, lab in picks:
        hit = rl[(rl["model_id"] == mid) & (rl["readout"] == ro)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        top10 = np.nan
        hm = rm[
            (rm["model_id"] == mid)
            & (rm["readout"] == ro)
            & (rm["split"] == "test")
            & (rm["condition"] == "full_input")
        ]
        if not hm.empty:
            top10 = float(hm.iloc[0]["top10_energy_ratio"])
        vals.append(
            (
                lab,
                int(r["embedding_dim"]),
                float(r["effective_rank"]),
                top10,
                float(r["mean_pairwise_cosine"]),
                float(r["mean_abs_offdiag_corr"]),
            )
        )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), dpi=160)
    cols = [ORANGE, TEAL, TEAL2, GREY, NAVY][: len(vals)]
    y = np.arange(len(vals))
    axes[0].barh(y, [v[2] for v in vals], color=cols, height=0.62)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{v[0]}\n({v[2]:.2f} / {v[1]})" for v in vals], fontsize=7.8)
    axes[0].set_xlim(0, max(v[2] for v in vals) * 1.22)
    axes[0].set_xlabel("Effective rank (entropy-based; not literal gene count)")
    axes[0].set_title("Effective rank / nominal dimension")
    axes[0].invert_yaxis()
    axes[0].text(-0.18, 1.06, "A", transform=axes[0].transAxes, fontsize=13, fontweight="bold", color=NAVY)

    x = np.arange(len(vals))
    w = 0.36
    axes[1].bar(x - w / 2, [v[4] for v in vals], w, color=SKY, label="Mean pairwise cosine")
    axes[1].bar(x + w / 2, [v[5] for v in vals], w, color=PURPLE, label="Mean |off-diag correlation|")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([v[0].replace("\n", " ") for v in vals], rotation=25, ha="right", fontsize=7.0)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Value")
    axes[1].set_title("Anisotropy & redundancy")
    axes[1].legend(loc="upper right", fontsize=6.6)
    axes[1].text(-0.16, 1.06, "B", transform=axes[1].transAxes, fontsize=13, fontweight="bold", color=NAVY)

    top_vals = [(v[0], v[3]) for v in vals if np.isfinite(v[3])]
    yy = np.arange(len(top_vals))
    axes[2].barh(
        yy,
        [t[1] for t in top_vals],
        color=[cols[i] for i, v in enumerate(vals) if np.isfinite(v[3])],
        height=0.62,
    )
    axes[2].set_yticks(yy)
    axes[2].set_yticklabels([t[0].replace("\n", " ") for t in top_vals], fontsize=7.3)
    axes[2].set_xlim(0, 1.08)
    axes[2].set_xlabel("Top-10 spectral energy ratio")
    axes[2].set_title("Spectral concentration")
    axes[2].invert_yaxis()
    for i, (_, tv) in enumerate(top_vals):
        axes[2].text(tv + 0.015, i, f"{tv:.2f}", va="center", fontsize=7.2)
    axes[2].text(-0.18, 1.06, "C", transform=axes[2].transAxes, fontsize=13, fontweight="bold", color=NAVY)
    fig.suptitle(
        "Representation geometry: JEPA outputs are lower-rank, anisotropic and redundant vs PCA",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, out_dir, "representation_geometry", png_dpi=160)


def make_probe(out_dir: Path) -> None:
    pp = read_csv(out_dir.parent.parent / "benchmarks" / "results" / "probe_protocol_comparison.csv")
    sub = pp[(pp["model_id"] == "rc3_tme_s42") & (pp["readout"] == "z")]
    conds = [
        "full_input",
        "tme_shuffled_full_input",
        "tme_zero_full_input",
        "shared_random_mask50",
        "shared_functional_mask50",
    ]
    labs = ["Full input", "TME shuffled", "TME zero", "Shared random 50%", "Shared functional 50%"]
    frozen, refit = [], []
    for c in conds:
        f = sub[(sub["condition"] == c) & (sub["protocol"] == "frozen_train_fit_probe")]
        r = sub[(sub["condition"] == c) & (sub["protocol"] == "refit_group_oof_rc3style_C1")]
        frozen.append(float(f.iloc[0]["auroc"]) if not f.empty else np.nan)
        refit.append(float(r.iloc[0]["auroc"]) if not r.empty else np.nan)
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=170)
    x = np.arange(len(conds))
    w = 0.36
    ax.bar(x - w / 2, frozen, w, color=TEAL, label="Frozen train-fit probe (primary)")
    ax.bar(x + w / 2, refit, w, color=ORANGE, label="Refit GroupKFold OOF probe (RC3-style)")
    for xi, v in zip(x - w / 2, frozen):
        if np.isfinite(v):
            ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.8)
    for xi, v in zip(x + w / 2, refit):
        if np.isfinite(v):
            ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8.2)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Revised test AUROC (predictor z; seed42 reference)")
    ax.set_title(
        "Frozen vs refit probes: refit adaptation hides TME-zero degradation",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.legend(loc="upper right", fontsize=7.8)
    ax.text(
        0.015,
        0.965,
        "TME-zero: frozen 0.785→0.707; refit recovers 0.783\nSelected readout z_cell is TME-invariant by construction (zero deltas expected).",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=ORANGE, alpha=0.96),
    )
    fig.tight_layout()
    save(fig, out_dir, "frozen_vs_refit", png_dpi=170)


def make_evidence(out_dir: Path) -> None:
    ev = read_csv(out_dir.parent.parent / "benchmarks" / "results" / "evidence_levels.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.55, 1]})
    labels, diffs, los, his, levels = [], [], [], [], []
    for _, r in ev.iterrows():
        lab = str(r["comparison"])
        lab = lab.replace(
            "JEPA vs Fairly Selected PCA — full input (primary)", "Fair PCA full-input frozen (PRIMARY)"
        )
        lab = lab.replace("JEPA vs Fair PCA — full input, refit probe", "Fair PCA full-input refit")
        lab = lab.replace(
            "JEPA vs Fair PCA — shared random 50% mask, frozen", "Fair PCA shared-random frozen"
        )
        lab = lab.replace(
            "JEPA vs Fair PCA — shared functional 50% mask, frozen", "Fair PCA shared-functional frozen"
        )
        lab = lab.replace("JEPA vs Historical PCA(50)", "Historical PCA50 full-input frozen")
        if "external" in lab:
            lab = (
                lab.replace("JEPA vs Fair PCA — external ", "External ")
                .replace(" (cross_cohort_frozen_probe_train_fit)", " cross-cohort frozen")
                .replace(" (within_cohort_refit_group_oof_C1)", " within-cohort refit")
            )
        labels.append(lab[:62])
        diffs.append(float(r["mean_seed_auroc_diff"]))
        los.append(float(r["ci_low"]))
        his.append(float(r["ci_high"]))
        levels.append(int(r["evidence_level"]) if pd.notna(r["evidence_level"]) else 0)
    colmap = {0: GREY, 1: TEAL2, 2: ORANGE, 3: TEAL, 4: VERMILLION}
    ax = axes[0]
    for i in range(len(labels)):
        ax.errorbar(
            diffs[i],
            i,
            xerr=[[diffs[i] - los[i]], [his[i] - diffs[i]]],
            fmt="o",
            color=colmap.get(levels[i], GREY),
            ecolor=colmap.get(levels[i], GREY),
            capsize=2.8,
            markersize=5.5,
        )
        ax.text(
            his[i] + 0.008,
            i,
            f"L{levels[i]}",
            va="center",
            fontsize=7.3,
            color=colmap.get(levels[i], GREY),
            fontweight="bold",
        )
    ax.axvline(0, color=INK, ls="--", lw=1.0)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Paired AUROC difference (selected JEPA − PCA; negative = PCA higher)")
    ax.set_title("Evidence-level forest plot (mean over seeds; 95% group-bootstrap CI)")
    ax.text(-0.52, 1.06, "A", transform=ax.transAxes, fontsize=13, fontweight="bold", color=NAVY)
    ax2 = axes[1]
    ax2.axis("off")
    import textwrap

    blocks = [
        (
            "Observed (Level 0)",
            "No condition shows a statistically supported JEPA advantage over fairly selected PCA. All primary/secondary/external point differences are ≤ 0 except refit-probe shared-mask estimates with CIs including 0.",
            GREY,
        ),
        (
            "Repeatable / statistically supported (L2–L3)",
            "Not achieved for JEPA vs PCA. Five seeds and group-level CIs were pre-registered; multiplicity handled with Holm / BH-FDR.",
            ORANGE,
        ),
        (
            "Independent generalization (Level 4)",
            "Not achievable: the revised test split and both external cohorts were previously inspected; external independence is partial.",
            VERMILLION,
        ),
        (
            "Established boundaries",
            "Strong linear PCA baseline; low-rank/anisotropic JEPA readouts; TME capacity confounding; frozen vs refit probe sensitivity; transparent negative results.",
            TEAL,
        ),
    ]
    y = 0.99
    for head, body, col in blocks:
        wrapped = textwrap.fill(body, width=58)
        ax2.add_patch(
            FancyBboxPatch(
                (0.01, y - 0.205),
                0.97,
                0.195,
                boxstyle="round,pad=0.012,rounding_size=0.03",
                facecolor="#f8fbfd",
                edgecolor=col,
                lw=1.2,
                transform=ax2.transAxes,
                clip_on=False,
            )
        )
        ax2.text(
            0.035,
            y - 0.03,
            head,
            fontsize=7.9,
            fontweight="bold",
            color=col,
            transform=ax2.transAxes,
            va="top",
        )
        ax2.text(
            0.035,
            y - 0.08,
            wrapped,
            fontsize=6.4,
            color=INK,
            transform=ax2.transAxes,
            va="top",
            linespacing=1.35,
        )
        y -= 0.245
    ax2.text(-0.05, 1.06, "B", transform=ax2.transAxes, fontsize=13, fontweight="bold", color=NAVY)
    fig.suptitle(
        "Evidence summary and boundaries: no uniform JEPA advantage; Level 4 unavailable",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, out_dir, "limitations_evidence", png_dpi=160)


def make_badges(out_dir: Path) -> None:
    badges = {
        "badge_python.svg": ("Python", "3.10+ declared · 3.12 tested", TEAL),
        "badge_license.svg": ("License", "MIT", TEAL2),
        "badge_status.svg": ("Status", "Research Preview 1.0.0rc1", GREY),
        "badge_demo.svg": ("Demo", "CPU synthetic · no data download", ORANGE),
    }
    for name, (left, right, col) in badges.items():
        left_w = 74 + 7 * len(left)
        right_w = 90 + 6.0 * len(right)
        total = left_w + right_w
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{total:.0f}" height="26" role="img" aria-label="{left}: {right}">
<rect width="{total:.0f}" height="26" rx="5" fill="#eef4f7"/>
<rect x="0" width="{left_w:.0f}" height="26" rx="5" fill="{NAVY}"/>
<rect x="{left_w - 4:.0f}" width="4" height="26" fill="{col}"/>
<rect x="{left_w:.0f}" width="{right_w:.0f}" height="26" rx="5" fill="#e9f1f5"/>
<text x="{left_w / 2:.1f}" y="17" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-size="11" font-weight="700" fill="#ffffff">{left}</text>
<text x="{left_w + right_w / 2:.1f}" y="17" text-anchor="middle" font-family="DejaVu Sans,Arial,sans-serif" font-size="11" fill="{INK}">{right}</text>
</svg>
'''
        (out_dir / name).write_text(svg, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=None, help="Path to the tex-jepa repository root")
    args = ap.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[2]
    results = root / "benchmarks" / "results"
    assets = root / "assets"
    fig_dir = assets / "figures"
    banner_dir = assets / "banner"
    arch_dir = assets / "architecture"
    icon_dir = assets / "icons"
    for d in (fig_dir, banner_dir, arch_dir, icon_dir):
        d.mkdir(parents=True, exist_ok=True)
    comp = read_csv(results / "model_comparison.csv")
    make_logo(assets / "logo")
    make_banner(banner_dir)
    make_social(banner_dir)
    make_graphical_abstract(fig_dir, comp)
    make_architecture(arch_dir)
    make_timeline(fig_dir)
    make_benchmark(fig_dir, comp)
    make_geometry(fig_dir)
    make_probe(fig_dir)
    make_evidence(fig_dir)
    make_badges(icon_dir)
    # Copy core scientific figures to benchmarks/figures (same aggregate sources)
    bf = root / "benchmarks" / "figures"
    bf.mkdir(parents=True, exist_ok=True)
    for stem in [
        "benchmark_main",
        "representation_geometry",
        "frozen_vs_refit",
        "limitations_evidence",
        "research_timeline",
        "graphical_abstract",
    ]:
        for ext in (".png", ".svg"):
            src = fig_dir / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, bf / f"{stem}{ext}")
    # Copy README banner/logos to top-level assets/banner
    for p in sorted((assets / "logo").glob("*")):
        shutil.copy2(p, banner_dir / p.name)
    print(
        json.dumps(
            {"assets": str(assets), "figures": str(fig_dir), "files": len(list(assets.rglob("*")))}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

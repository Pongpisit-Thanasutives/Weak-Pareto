#!/usr/bin/env python3
"""Render manuscript Figures 2--4 from archived publication outputs.

This script is the fast, deterministic route for rebuilding the exact graphical
assets shipped with the submission.  It reads the archived CSV summaries under
``reproduce/reference_results/branch_aware_campaign/main`` and the
synthetic Burgers generator, then writes both vector PDF and high-resolution PNG files.

Use ``reproduce/make_figures.py`` to recompute the underlying results from the
full discovery pipeline before rendering them again.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from dataset_configs import load_benchmark

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reproduce" / "reference_results" / "branch_aware_campaign" / "main"

BLUE = "#0C5DA5"
RED = "#C83232"
ORANGE = "#E68613"
GREEN = "#1B9E77"
PURPLE = "#6A51A3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 14.5,
    "ytick.labelsize": 14.5,
    "legend.fontsize": 14.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save(fig: plt.Figure, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    padding = 0.18 if stem == "Fig3" else 0.12
    fig.savefig(outdir / f"{stem}.pdf", format="pdf", dpi=600, bbox_inches="tight",
                pad_inches=padding, metadata={"Creator": "Matplotlib from archived publication outputs"})
    fig.savefig(outdir / f"{stem}.png", format="png", dpi=600,
                bbox_inches="tight", pad_inches=padding)
    plt.close(fig)


def robustness(outdir: Path) -> None:
    df = pd.read_csv(ARCHIVE / "table_robustness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.15))
    for ax, benchmark, title in zip(
        axes,
        ["FADE", "Fractional Burgers"],
        ["FADE", "Fractional Burgers"],
    ):
        d = df[df["benchmark"] == benchmark].sort_values("noise_percent")
        ax.plot(d["noise_percent"], d["weak_e_xi_max"], "o-", color=BLUE)
        strong = d[np.isfinite(d["strong_e_xi_max"])]
        ax.plot(strong["noise_percent"], strong["strong_e_xi_max"], linestyle="none",
                marker="D", markersize=9, color=RED, markerfacecolor="none", markeredgewidth=1.5)
        ax.set_xlabel("noise level (%)")
        ax.set_ylabel(r"rel. coefficient error $e_{\xi}^{\max}$")
        ax.set_title(title)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(-0.14, 1.08, "(a)", transform=axes[0].transAxes,
                 fontsize=16, fontweight="bold")
    axes[1].text(-0.14, 1.08, "(b)", transform=axes[1].transAxes,
                 fontsize=16, fontweight="bold")
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", label="weak (proposed)"),
        Line2D([0], [0], color=RED, linestyle="none", marker="D", markersize=9,
               markerfacecolor="none", markeredgewidth=1.5, label="unregularised strong"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, outdir, "Fig2")


def pareto(outdir: Path) -> None:
    df = pd.read_csv(ARCHIVE / "table_progress.csv")
    fig, ax = plt.subplots(figsize=(5.3, 3.7))
    ax.plot(df["c"], df["val_rel_mse"], "o-", color=BLUE)
    sel = df[df["selected"].astype(str).str.lower().isin(["true", "1"])]
    if not sel.empty:
        row = sel.iloc[0]
        ax.scatter([row["c"]], [row["val_rel_mse"]], s=160,
                   facecolors="none", edgecolors=ORANGE, linewidths=2.3,
                   label="selected (elbow)", zorder=5)
    ax.set_xlabel("support size $c$")
    ax.set_ylabel(r"validation error $\mathcal{E}_{\mathrm{val}}$")
    ax.set_xticks(df["c"].astype(int).tolist())
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, outdir, "Fig3")


def burgers(outdir: Path) -> None:
    df = pd.read_csv(ARCHIVE / "figure_burgers_curve.csv").sort_values("noise_percent")
    data, _, _ = load_benchmark("synthetic_fractional_burgers", profile="paper", seed=0)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.15))
    im = axes[0].pcolormesh(data.x, data.t, data.U, shading="auto", cmap="RdBu_r", rasterized=True)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("t")
    axes[0].set_title("solution $u(t,x)$")
    fig.colorbar(im, ax=axes[0], shrink=0.84)
    axes[1].semilogy(df["noise_percent"], df["true_residual"], "o-",
                    color=GREEN, label="true structure")
    axes[1].semilogy(df["noise_percent"], df["closest_competing_residual"], "s--",
                    color=PURPLE, label="closest competing structure")
    axes[1].set_xlabel("noise level (%)")
    axes[1].set_ylabel("weak residual")
    axes[1].set_title("recovery margin")
    axes[1].grid(alpha=0.25, linewidth=0.6)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center",
               ncol=2, frameon=False)
    axes[0].text(-0.15, 1.08, "(a)", transform=axes[0].transAxes,
                 fontsize=16, fontweight="bold")
    axes[1].text(-0.15, 1.08, "(b)", transform=axes[1].transAxes,
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, outdir, "Fig4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figdir", default=str(ROOT / "results" / "figures"))
    parser.add_argument("--only", choices=["robustness", "pareto", "burgers"])
    args = parser.parse_args()
    outdir = Path(args.figdir).resolve()
    if args.only in (None, "robustness"):
        robustness(outdir)
    if args.only in (None, "pareto"):
        pareto(outdir)
    if args.only in (None, "burgers"):
        burgers(outdir)
    print(f"wrote publication figures to {outdir}")


if __name__ == "__main__":
    main()

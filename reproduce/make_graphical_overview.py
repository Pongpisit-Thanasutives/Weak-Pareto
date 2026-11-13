#!/usr/bin/env python3
"""Recreate manuscript Figure 1 from the fetched FADE field and archived fits.

The panels show an additive-noise field, a separate 5% multiplicative FADE
search, and complete recovery by Weak-Pareto and strong-form identification
on the same twenty raw FADE observations at 10% multiplicative noise.
Run ``python -m reproduce.make_graphical_overview`` from the repository root
after fetching the benchmark fields. Both outputs are written to results/figures/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fpde_datasets import load_paper_fade  # noqa: E402
from scripts.run_alternative_robustness import add_additive_gaussian_noise  # noqa: E402

REFERENCE = REPO / "reproduce" / "reference_results"
MAIN = REFERENCE / "branch_aware_campaign" / "main"
CONFIRMATION = REFERENCE / "revision_smoothing_confirmation"
RAW_FOLLOWUP = REFERENCE / "revision_raw_pointwise_followup"
OUTDIR = REPO / "results" / "figures"

BLUE = "#174A7E"
GREEN = "#1F7A4D"
ORANGE = "#D97904"
TEXT = "#171717"


def panel_box(ax: plt.Axes) -> None:
    """Draw a visible rounded outline in axes coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (0.008, 0.012),
            0.984,
            0.976,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            transform=ax.transAxes,
            linewidth=2.2,
            edgecolor=BLUE,
            facecolor="white",
            clip_on=False,
            zorder=-10,
        )
    )
    ax.set_axis_off()


def add_title(ax: plt.Axes, title: str) -> None:
    ax.text(
        0.040,
        0.957,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=16.0,
        fontweight="bold",
        color=TEXT,
    )


def recovery_table() -> list[tuple[str, str]]:
    """Read complete recovery for the two methods on the same twenty observations."""
    confirmation = json.loads((CONFIRMATION / "aggregate.json").read_text())
    followup = json.loads((RAW_FOLLOWUP / "aggregate.json").read_text())
    seeds = list(range(100, 120))
    rows = []
    for label, study, arm in [("Weak-Pareto", confirmation, "weak_raw"),
                              ("Unregularised strong-form", followup, "strong_raw")]:
        if study["completed_seeds"] != seeds or study["missing_seeds"]:
            raise ValueError(f"Incomplete or mismatched FADE observations for {label}.")
        count = study["arms"][arm]["complete"]
        if count["n"] != len(seeds) or not 0 <= count["k"] <= count["n"]:
            raise ValueError(f"Invalid complete-recovery count for {label}.")
        rows.append((label, f"{count['k']}/{count['n']}"))
    return rows


def example_equations() -> tuple[str, str, str]:
    """Read the representative FADE equation and the current 2D B seed-1 fit."""
    with (MAIN / "table_equations.csv").open(newline="") as file:
        fade_rows = [row for row in csv.DictReader(file)
                     if row["benchmark"] == "FADE" and int(row["noise"]) == 10]
    if len(fade_rows) != 1:
        raise ValueError("Expected one representative FADE fit at 10% noise.")
    fade = re.sub(r"\^\{([0-9.]+)\}", lambda m: f"^{{{float(m.group(1)):.2f}}}",
                  fade_rows[0]["discovered_eq"])

    path = REPO / "two_dimensional" / "reference_results" / "per_run_B.jsonl"
    with path.open() as file:
        records = (json.loads(line) for line in file)
        selected = [r for r in records
                    if r["benchmark"] == "B" and r["seed"] == 1 and r["noise"] == 0.1]
    if len(selected) != 1:
        raise ValueError("Expected a unique current 2D benchmark B fit for seed 1.")
    record = selected[0]
    terms = sorted(zip(record["terms"], record["xi"], strict=True),
                   key=lambda pair: (pair[0][0], pair[0][2]))
    if [(axis, power) for (axis, power, _), _ in terms] != [("x", 0), ("x", 0), ("y", 0)]:
        raise ValueError("The selected 2D example requires two x terms and one y term.")
    pieces = [rf"{coefficient:+.2f}D_{axis}^{{{order:.2f}}}u"
              for (axis, _, order), coefficient in terms]
    line1 = rf"D_t^{{{record['alpha']:.2f}}}u=" + "".join(pieces[:2]).lstrip("+")
    return f"${fade}$", f"${line1}$", f"${pieces[2]}$"


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(16, 8), facecolor="white")
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.00, 1.05, 1.16],
        left=0.012,
        right=0.988,
        top=0.985,
        bottom=0.015,
        wspace=0.018,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        panel_box(ax)

    # ------------------------------------------------------------------ (a)
    ax = axes[0]
    add_title(ax, "(a) Noisy FPDE observations")
    field_path = REPO / "data" / "tsfade_fft.dat"
    if not field_path.is_file():
        raise FileNotFoundError("Fetch the FADE field with python scripts/fetch_benchmark_data.py")
    field = load_paper_fade(field_path)
    noisy = add_additive_gaussian_noise(field.U, 10.0, seed=1)
    x, t = field.x, field.t

    hax = ax.inset_axes([0.125, 0.385, 0.770, 0.485])
    hax.imshow(
        noisy,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        extent=[
            float(x[0]),
            float(x[-1]),
            float(t[0]),
            float(t[-1]),
        ],
        interpolation="nearest",
        rasterized=True,
    )
    hax.set_xlabel("x", labelpad=2, fontsize=14.4)
    hax.set_ylabel("t", labelpad=2, fontsize=14.4)
    hax.tick_params(labelsize=12.4, length=2.6)
    for spine in hax.spines.values():
        spine.set_linewidth(0.8)

    ax.text(
        0.50,
        0.312,
        "FADE, 10% additive Gaussian noise",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        0.50,
        0.203,
        r"A spatial derivative of order $\beta$ multiplies" "\n"
        r"the amplitude at wavenumber $\kappa$ by $|\kappa|^\beta$." "\n"
        "Pointwise differentiation thus amplifies\n"
        "high-frequency measurement noise.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14.0,
        color=TEXT,
        linespacing=1.18,
    )
    ax.text(
        0.50,
        0.069,
        "We seek the active terms and their\nderivative orders from this noisy field.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14.0,
        color=TEXT,
        linespacing=1.18,
    )

    # ------------------------------------------------------------------ (b)
    ax = axes[1]
    add_title(ax, "(b) Weak formulation and selection")
    ax.text(
        0.50,
        0.855,
        r"$\langle \mathcal{X}_{\beta}u,\,\phi\rangle"
        r"=\langle u,\,\mathcal{X}_{\beta}^{*}\phi\rangle$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=20,
        color=BLUE,
    )

    bullets = [
        (0.796, "For linear terms, apply the spatial adjoint\nto smooth test functions"),
        (0.698, "Linear features average independent noise"),
        (0.636, "Nonlinear features can retain bias"),
    ]
    for y, txt in bullets:
        ax.text(0.073, y, "\u2022", transform=ax.transAxes, ha="left", va="top",
                fontsize=13.6, color=TEXT)
        ax.text(
            0.107,
            y,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=13.6,
            color=TEXT,
            linespacing=1.15,
        )

    ax.plot(
        [0.055, 0.945],
        [0.565, 0.565],
        transform=ax.transAxes,
        color="#8A8A8A",
        lw=0.9,
    )
    ax.text(
        0.50,
        0.525,
        "Branch-aware Pareto search",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT,
    )

    ax.text(0.50, 0.482, "FADE, 5% multiplicative noise", transform=ax.transAxes,
            ha="center", va="center", fontsize=13.6, color=TEXT)
    pax = ax.inset_axes([0.17, 0.145, 0.72, 0.29])
    with (MAIN / "table_progress.csv").open(newline="") as file:
        progress = sorted(csv.DictReader(file), key=lambda row: int(row["c"]))
    c = [int(row["c"]) for row in progress]
    err = [float(row["val_rel_mse"]) for row in progress]
    pax.semilogy(c, err, "o-", lw=2.2, ms=6.8, color=BLUE)

    selected_indices = [i for i, row in enumerate(progress) if row["selected"].lower() == "true"]
    if len(selected_indices) != 1:
        raise ValueError("Expected one selected elbow in the archived support curve.")
    selected_index = selected_indices[0]
    selected_support, selected_error = c[selected_index], err[selected_index]
    pax.scatter(
        [selected_support],
        [selected_error],
        s=170,
        facecolors="none",
        edgecolors=ORANGE,
        linewidths=2.2,
        zorder=5,
    )
    pax.annotate(
        "selected elbow",
        xy=(selected_support, selected_error),
        xytext=(selected_support + 0.20, 5.5e-4),
        fontsize=11.5,
        ha="left",
        arrowprops=dict(arrowstyle="->", lw=1.0, color=TEXT),
    )
    pax.set_xlabel("support size $c$", fontsize=13.0, labelpad=1)
    pax.set_ylabel("validation error", fontsize=13.0, labelpad=2)
    pax.set_xticks(c)
    pax.tick_params(labelsize=12.2, length=2.5)
    pax.grid(alpha=0.22, linewidth=0.6)
    pax.spines[["top", "right"]].set_visible(False)

    ax.text(
        0.50,
        0.070,
        "Select term types and continuous orders",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=13.0,
        color=TEXT,
    )

    # ------------------------------------------------------------------ (c)
    ax = axes[2]
    add_title(ax, "(c) Discovered FPDE in closed form")
    ax.text(
        0.50,
        0.872,
        r"$D_t^{\alpha}u=\sum_{j}\xi_j\,u^{p_j}D_x^{\beta_j}u$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=19.0,
        color=GREEN,
    )

    ax.text(0.070, 0.801, "Complete recovery on raw data (no denoising)",
            transform=ax.transAxes, ha="left", va="center", fontsize=13.5,
            fontweight="bold", color=TEXT)
    ax.text(0.070, 0.752, "FADE, 10% multiplicative noise", transform=ax.transAxes,
            ha="left", va="center", fontsize=14.0, color=TEXT)
    for x, label, alignment in [(0.070, "Method", "left"),
                                (0.71, "Complete recovery", "center")]:
        ax.text(x, 0.690, label, transform=ax.transAxes, ha=alignment,
                va="center", fontsize=14.0, fontweight="bold", color=TEXT)
    for y, (name, count) in zip([0.623, 0.550], recovery_table(), strict=True):
        ax.text(0.070, y, name, transform=ax.transAxes, ha="left", va="center",
                fontsize=15.0, color=TEXT)
        ax.text(0.71, y, count, transform=ax.transAxes, ha="center", va="center",
                fontsize=15.0, color=TEXT)

    ax.text(0.070, 0.455, "Example FADE equation", transform=ax.transAxes,
            ha="left", va="center", fontsize=14.0, fontweight="bold", color=TEXT)
    box1 = FancyBboxPatch(
        (0.066, 0.335),
        0.875,
        0.088,
        boxstyle="round,pad=0.009,rounding_size=0.008",
        transform=ax.transAxes,
        linewidth=1.7,
        edgecolor=GREEN,
        facecolor="white",
    )
    ax.add_patch(box1)

    fade_equation, twod_line1, twod_line2 = example_equations()
    ax.text(
        0.503,
        0.379,
        fade_equation,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=16.0,
        color=GREEN,
    )

    ax.plot(
        [0.055, 0.945],
        [0.300, 0.300],
        transform=ax.transAxes,
        color="#8A8A8A",
        lw=0.9,
    )
    ax.text(
        0.070,
        0.260,
        "Extension to 2D FPDEs",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        0.070,
        0.212,
        "Each spatial term carries a direction label",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=13.2,
        color=TEXT,
        linespacing=1.16,
    )

    box2 = FancyBboxPatch(
        (0.066, 0.045),
        0.875,
        0.135,
        boxstyle="round,pad=0.009,rounding_size=0.008",
        transform=ax.transAxes,
        linewidth=1.7,
        edgecolor=GREEN,
        facecolor="white",
    )
    ax.add_patch(box2)

    ax.text(
        0.503,
        0.132,
        twod_line1,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=15.0,
        color=GREEN,
    )
    ax.text(
        0.503,
        0.078,
        twod_line2,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=15.0,
        color=GREEN,
    )

    return fig


def main() -> None:
    fig = build_figure()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pdf, png = OUTDIR / "Fig1.pdf", OUTDIR / "Fig1.png"
    fig.savefig(pdf, dpi=600, metadata={
        "Title": "Weak-Pareto overview",
        "Creator": "Matplotlib and archived experimental results",
    })
    fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)
    print("wrote", pdf, png, sep="\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
GNN-ASE Figure 6 | Three-panel real-data ablation overview
============================================================

A publication-oriented redesign:
  a) A diverging task × ablation heatmap.
  b) Raincloud plots: half violins, task-level dots, mean and
     across-ENDPOINT bootstrap 95% interval.
  c) Task-wise outcome proportions as 100% horizontal stacked bars.

IMPORTANT: This script contains the ORIGINAL reported mean ± SD values
for 22 ADMET endpoints × five GNN-ASE configurations. THERE IS NO SIMULATED DATA.

Four ablations (in the order shown):
  Data-Only         = removes Abraham-informed / physics branch
  Physics-Only      = removes data-driven branch
  Single-Task       = removes multitask learning
  No-Physics        = removes the Abraham-informed components and physical
                      regularization; retains auxiliary-task supervision

Signed percentage difference vs Full, ORIGINAL full score as reference:
  For MAE (lower is better):
      delta_pct = 100 * (MAE_ablation - MAE_Full) / abs(MAE_Full)
  For AUROC, AUPRC, Spearman (higher is better):
      delta_pct = 100 * (score_Full - score_ablation) / abs(score_Full)
  In ALL tasks:
      positive = Full GNN-ASE has better mean;
      negative = ablation has better mean.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# OCEAN / BERRY / OCHRE — alternate restrained seven-color palette.
SAGE = "#A6B8B4"  # cool sage / near-tie category
TEAL = "#285C79"  # deep ocean blue / negative signed change
PLUM = "#302D49"  # ink violet / darkest positive extremes
BRICK = "#A34E70"  # berry red / positive signed change (Full better)
RUST = "#C08755"  # warm ochre / Single-Task
APRICOT = "#DFB48B"  # soft sand / intermediate positive differences
CREAM = "#F1E9DD"  # warm off-white / near-zero differences
WHITE = "#FFFFFF"

METHODS = (
    "Full GNN-ASE", "Data-Only", "Physics-Only",
    "Single-Task", "No-Physics"
)
ABLATIONS = METHODS[1:]

METHOD_LABELS = {
    "Data-Only": "Data-Only",
    "Physics-Only": "Physics-Only",
    "Single-Task": "Single-Task",
    "No-Physics": "No-Physics",
}
METHOD_SHORT = {
    "Data-Only": "Data-Only",
    "Physics-Only": "Physics-Only",
    "Single-Task": "Single-Task",
    "No-Physics": "No-Physics",
}
METHOD_COLORS = {
    "Data-Only": TEAL,
    "Physics-Only": BRICK,
    "Single-Task": RUST,
    "No-Physics": PLUM,
}

# Original source table (22 tasks, 5 model configurations, mean ± SD).
# Order of tuples per row: (Full GNN-ASE, Data-Only, Physics-Only, Single-Task, No-Physics)
RAW = [
    ("Absorption", "Caco2_Wang", "MAE",
     [(0.322, 0.006), (0.318, 0.007), (0.570, 0.004), (0.319, 0.005), (0.315, 0.008)]),
    ("Absorption", "Bioavailability_Ma", "AUROC",
     [(0.723, 0.016), (0.710, 0.009), (0.624, 0.039), (0.716, 0.012), (0.707, 0.011)]),
    ("Absorption", "Lipophilicity_AstraZeneca", "MAE",
     [(0.456, 0.003), (0.457, 0.004), (0.443, 0.004), (0.453, 0.002), (0.457, 0.002)]),
    ("Absorption", "Solubility_AqSolDB", "MAE",
     [(0.701, 0.004), (0.718, 0.002), (0.736, 0.005), (0.711, 0.004), (0.712, 0.007)]),
    ("Absorption", "HIA_Hou", "AUROC",
     [(0.989, 0.001), (0.980, 0.003), (0.992, 0.002), (0.982, 0.003), (0.990, 0.001)]),
    ("Absorption", "Pgp_Broccatelli", "AUROC",
     [(0.933, 0.005), (0.905, 0.005), (0.915, 0.004), (0.904, 0.005), (0.926, 0.004)]),
    ("Distribution", "BBB_Martins", "AUROC",
     [(0.936, 0.005), (0.918, 0.004), (0.736, 0.010), (0.921, 0.002), (0.920, 0.005)]),
    ("Distribution", "PPBR_AZ", "MAE",
     [(7.094, 0.146), (7.602, 0.133), (7.455, 0.087), (7.574, 0.087), (7.295, 0.065)]),
    ("Distribution", "VDss_Lombardo", "Spearman",
     [(0.570, 0.018), (0.534, 0.014), (0.384, 0.038), (0.540, 0.014), (0.591, 0.007)]),
    ("Metabolism", "CYP2C9_Veith", "AUPRC",
     [(0.788, 0.001), (0.768, 0.002), (0.766, 0.003), (0.773, 0.002), (0.786, 0.003)]),
    ("Metabolism", "CYP2D6_Veith", "AUPRC",
     [(0.662, 0.007), (0.671, 0.004), (0.317, 0.036), (0.653, 0.004), (0.669, 0.005)]),
    ("Metabolism", "CYP3A4_Veith", "AUPRC",
     [(0.878, 0.001), (0.868, 0.001), (0.864, 0.007), (0.867, 0.004), (0.876, 0.001)]),
    ("Metabolism", "CYP2C9_Substrate_CarbonMangels", "AUPRC",
     [(0.430, 0.011), (0.382, 0.018), (0.302, 0.044), (0.396, 0.021), (0.401, 0.020)]),
    ("Metabolism", "CYP2D6_Substrate_CarbonMangels", "AUPRC",
     [(0.726, 0.026), (0.654, 0.013), (0.394, 0.019), (0.607, 0.004), (0.711, 0.011)]),
    ("Metabolism", "CYP3A4_Substrate_CarbonMangels", "AUROC",
     [(0.711, 0.016), (0.661, 0.010), (0.676, 0.007), (0.669, 0.014), (0.687, 0.015)]),
    ("Excretion", "Half_Life_Obach", "Spearman",
     [(0.438, 0.016), (0.467, 0.027), (0.292, 0.026), (0.477, 0.010), (0.468, 0.015)]),
    ("Excretion", "Clearance_Hepatocyte_AZ", "Spearman",
     [(0.415, 0.010), (0.392, 0.010), (0.380, 0.007), (0.391, 0.006), (0.399, 0.013)]),
    ("Excretion", "Clearance_Microsome_AZ", "Spearman",
     [(0.654, 0.009), (0.604, 0.008), (0.162, 0.125), (0.608, 0.004), (0.655, 0.008)]),
    ("Toxicity", "LD50_Zhu", "MAE",
     [(0.593, 0.017), (0.626, 0.006), (0.635, 0.008), (0.619, 0.009), (0.606, 0.010)]),
    ("Toxicity", "hERG", "AUROC",
     [(0.843, 0.004), (0.836, 0.011), (0.771, 0.009), (0.842, 0.005), (0.831, 0.020)]),
    ("Toxicity", "AMES", "AUROC",
     [(0.859, 0.003), (0.857, 0.002), (0.767, 0.005), (0.858, 0.002), (0.854, 0.002)]),
    ("Toxicity", "DILI", "AUROC",
     [(0.910, 0.005), (0.891, 0.003), (0.741, 0.078), (0.903, 0.007), (0.910, 0.008)]),
]

GROUPS = [
    ("Absorption", TEAL, (
        "Caco2_Wang", "Bioavailability_Ma",
        "Lipophilicity_AstraZeneca", "Solubility_AqSolDB",
        "HIA_Hou", "Pgp_Broccatelli"
    )),
    ("Distribution", SAGE, (
        "BBB_Martins", "PPBR_AZ", "VDss_Lombardo"
    )),
    ("Metabolism", BRICK, (
        "CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith",
        "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels"
    )),
    ("Excretion", APRICOT, (
        "Half_Life_Obach", "Clearance_Hepatocyte_AZ",
        "Clearance_Microsome_AZ"
    )),
    ("Toxicity", PLUM, (
        "LD50_Zhu", "hERG", "AMES", "DILI"
    )),
]

TASK_SHORT = {
    "Caco2_Wang": "Caco2",
    "Bioavailability_Ma": "Bioavail.",
    "Lipophilicity_AstraZeneca": "Lipophilicity",
    "Solubility_AqSolDB": "Solubility",
    "HIA_Hou": "HIA",
    "Pgp_Broccatelli": "P-gp",
    "BBB_Martins": "BBB",
    "PPBR_AZ": "PPBR",
    "VDss_Lombardo": "VDss",
    "CYP2C9_Veith": "CYP2C9 (inh.)",
    "CYP2D6_Veith": "CYP2D6 (inh.)",
    "CYP3A4_Veith": "CYP3A4 (inh.)",
    "CYP2C9_Substrate_CarbonMangels": "CYP2C9 (sub.)",
    "CYP2D6_Substrate_CarbonMangels": "CYP2D6 (sub.)",
    "CYP3A4_Substrate_CarbonMangels": "CYP3A4 (sub.)",
    "Half_Life_Obach": "Half-life",
    "Clearance_Hepatocyte_AZ": "CL-hepatocyte",
    "Clearance_Microsome_AZ": "CL-microsome",
    "LD50_Zhu": "LD50",
    "hERG": "hERG",
    "AMES": "AMES",
    "DILI": "DILI",
}

MM_PER_INCH = 25.4
FULL_FIGSIZE = (190 / MM_PER_INCH, 165 / MM_PER_INCH)
FULL_DPI = 400
COLOR_POSMAX = 80.0
COLOR_NEGMAX = 10.0
COLOR_ASINH_C = 3.0
RAIN_ASINH_C = 5.0
HEATMAP_TEXT_SIZE = 5.95
BOOTSTRAP_SEED = 20261119


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": .73,
        "axes.edgecolor": PLUM,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "xtick.major.size": 2.9,
        "ytick.major.size": 2.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "text.color": PLUM,
        "axes.labelcolor": PLUM,
        "axes.titlecolor": PLUM,
        "xtick.color": PLUM,
        "ytick.color": PLUM,
        "savefig.facecolor": WHITE,
    })


def task_order():
    all_names = [n for _, _, names in GROUPS for n in names]
    original_names = [task for _, task, _, _ in RAW]
    assert len(all_names) == 22 and len(set(all_names)) == 22
    assert all_names == original_names
    return all_names


def compute_real_data():
    ordered = task_order()
    long = []
    for orig_category, task, metric, reported in RAW:
        if len(reported) != 5 or metric not in ("MAE", "AUROC", "AUPRC", "Spearman"):
            raise ValueError(f"Invalid source table row: {task}")
        values = np.asarray(reported, dtype=float)
        if values.shape != (5, 2) or not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid numeric results: {task}")
        if np.any(values[:, 1] < 0):
            raise ValueError(f"Negative reported SD for {task}")
        full = float(values[0, 0])
        if abs(full) < 1e-12:
            raise ValueError(f"Near-zero Full denominator in {task}: percent undefined.")

        for name, (mean, sd) in zip(METHODS, values):
            raw_degradation = (float(mean) - full if metric == "MAE" else full - float(mean))
            percent = 100. * raw_degradation / abs(full)
            long.append({
                "task": task,
                "short_task": TASK_SHORT[task],
                "original_ADMET_category": orig_category,
                "metric": metric,
                "method": name,
                "full_mean": full,
                "full_sd": float(values[0, 1]),
                "method_mean": float(mean),
                "method_sd": float(sd),
                "signed_raw_delta": raw_degradation,
                "signed_relative_delta_pct": percent,
                "normalization_denominator": "abs(Full mean)",
                "formula": ("100*(MAE(ablated)-MAE(Full))/abs(MAE(Full))"
                            if metric == "MAE" else
                            "100*(Score(Full)-Score(ablated))/abs(Score(Full))"),
            })

    df = pd.DataFrame(long)
    assert len(df) == 110 and df.task.nunique() == 22
    assert df.method.nunique() == 5
    assert df.groupby("metric").task.nunique().to_dict() == {
        "MAE": 5, "AUROC": 8, "AUPRC": 5, "Spearman": 4
    }
    assert np.allclose(df.loc[df.method == "Full GNN-ASE", "signed_relative_delta_pct"].values, 0.0)

    matrix = (df[df.method != "Full GNN-ASE"]
    .pivot(index="task", columns="method", values="signed_relative_delta_pct")
    .loc[ordered, list(ABLATIONS)])

    assert matrix.shape == (22, 4) and np.isfinite(matrix.to_numpy()).all()
    if matrix.to_numpy().min() < -COLOR_NEGMAX or matrix.to_numpy().max() > COLOR_POSMAX:
        raise RuntimeError("Figure colors bounds no longer enclose values.")
    return df, matrix


def diverging_norm():
    c = COLOR_ASINH_C
    pos_scale = np.arcsinh(COLOR_POSMAX / c)
    neg_scale = np.arcsinh(COLOR_NEGMAX / c)

    def forward(v):
        v = np.asarray(v, dtype=float)
        return np.where(
            v >= 0,
            .5 + .5 * np.arcsinh(np.maximum(v, 0) / c) / pos_scale,
            .5 - .5 * np.arcsinh(np.maximum(-v, 0) / c) / neg_scale
        )

    def inverse(u):
        u = np.asarray(u, dtype=float)
        return np.where(
            u >= .5,
            c * np.sinh((u - .5) * 2 * pos_scale),
            -c * np.sinh((.5 - u) * 2 * neg_scale)
        )

    norm = mcolors.FuncNorm((forward, inverse), vmin=-COLOR_NEGMAX, vmax=COLOR_POSMAX)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "GNNASE_signed",
        [
            (0., TEAL), (.36, SAGE), (.50, CREAM),
            (.64, APRICOT), (.80, BRICK), (1., PLUM)
        ], N=512
    )
    return norm, cmap


def tick_letter(ax, letter, title, annotated=True):
    if annotated:
        ax.text(-.145, 1.06, letter, transform=ax.transAxes,
                fontsize=11.2, fontweight="bold", va="bottom", ha="left",
                color=PLUM, clip_on=False)
        ax.text(-.049, 1.06, title, transform=ax.transAxes,
                fontsize=8.0, fontweight="semibold", va="bottom",
                ha="left", color=PLUM, clip_on=False)


def plot_heatmap(ax, df, matrix, annotated=True, cell_values=True, compact=False):
    norm, cmap = diverging_norm()
    arr = matrix.to_numpy()
    im = ax.pcolormesh(
        np.arange(5, dtype=float) - .5,
        np.arange(23, dtype=float) - .5,
        arr, cmap=cmap, norm=norm,
        shading="flat", rasterized=False, antialiased=False
    )
    ax.set_xlim(-.5, 3.5)
    ax.set_ylim(21.5, -.5)
    ax.set_xticks(range(4))
    ax.set_yticks(range(22))

    if annotated:
        ax.set_xticklabels(
            ["Data-Only", "Physics-Only", "Single-Task", "No-Physics"],
            fontsize=6.5, rotation=23, ha="right", rotation_mode="anchor"
        )
        ax.set_yticklabels(
            [TASK_SHORT[t] for t in matrix.index],
            fontsize=6.55 if not compact else 7.2, color=PLUM
        )
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])

    ax.tick_params(axis="both", length=0, pad=3.8)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 22, 1), minor=True)
    ax.grid(which="minor", color=WHITE, lw=1.35, zorder=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for side in ax.spines:
        ax.spines[side].set_visible(False)

    if annotated and cell_values:
        for i in range(22):
            for j in range(4):
                value = float(arr[i, j])
                rgba = cmap(norm(value))
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                label = ("0.0" if abs(value) < 0.05 else f"{value:+.1f}")
                ax.text(
                    j, i, label, ha="center", va="center",
                    fontsize=HEATMAP_TEXT_SIZE if not compact else 6.3,
                    color=WHITE if luminance < .48 else PLUM,
                    fontweight="medium", zorder=4
                )

    row = 0
    for gname, color, names in GROUPS:
        size = len(names)
        center = row + (size - 1) / 2
        strip_x = -.37 if compact else -.40
        name_x = -.445 if compact else -.51

        ax.add_patch(Rectangle(
            (strip_x, row - .42), .025, size - .16,
            transform=ax.get_yaxis_transform(),
            facecolor=color, edgecolor="none", clip_on=False, zorder=7
        ))

        if annotated:
            ax.text(name_x, center, gname,
                    transform=ax.get_yaxis_transform(),
                    rotation=90, ha="right", va="center",
                    fontsize=6.1, fontweight="semibold", color=color,
                    clip_on=False)

        if row:
            ax.axhline(row - .5, color=WHITE, lw=2.6, zorder=6)
        row += size
    return im


def make_colorbar(fig, im, ax, annotated=True):
    norm = im.norm
    cmap = im.cmap
    nsteps = 256
    for i in range(nsteps):
        a = i / nsteps
        b = (i + 1) / nsteps
        ax.add_patch(Rectangle(
            (a, 0), b - a + .00002, 1,
            transform=ax.transData,
            facecolor=cmap((a + b) * .5),
            edgecolor="none", lw=0, rasterized=False, zorder=1
        ))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    vals = [-10, -5, 0, 5, 10, 20, 40, 80]
    ax.set_xticks([float(norm(v)) for v in vals])

    if annotated:
        ax.set_xticklabels([str(v) for v in vals], fontsize=6.4)
        ax.tick_params(axis="x", labelsize=6.4, length=2.2, width=.6, pad=2)
        ax.set_xlabel("Signed relative change vs Full (%)", fontsize=7.0, labelpad=2)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="both", length=0)
        ax.set_xlabel("")

    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(PLUM)
        ax.spines[side].set_linewidth(.52)
    return ax


def asinh_forward(v):
    return np.arcsinh(np.asarray(v, dtype=float) / RAIN_ASINH_C)


def asinh_inverse(v):
    return RAIN_ASINH_C * np.sinh(np.asarray(v, dtype=float))


def kde_1d(vals, grid):
    vals = np.asarray(vals, dtype=float)
    grid = np.asarray(grid, dtype=float)
    sd = float(np.std(vals, ddof=1))
    bw = max(1.06 * sd * (len(vals) ** (-.2)), .13)
    z = (grid[:, None] - vals[None, :]) / bw
    return np.exp(-.5 * z * z).mean(axis=1) / (bw * np.sqrt(2 * np.pi))


def bootstrap_task_means(arr, n_boot=5000):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.shape != (22, 4):
        raise ValueError("Expected exactly 22 task values for 4 ablations.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty((n_boot, 4), dtype=float)
    for start in range(0, n_boot, 512):
        stop = min(n_boot, start + 512)
        idx = rng.integers(0, 22, (stop - start, 22))
        boot[start:stop] = arr[idx, :].mean(axis=1)
    ci = np.quantile(boot, [.025, .975], axis=0)
    return arr.mean(axis=0), ci


def plot_raincloud(ax, matrix, mean, ci, annotated=True, rain_scale="asinh"):
    use_asinh = (rain_scale == "asinh")
    cv = lambda v: asinh_forward(v) if use_asinh else np.asarray(v, float)
    values = matrix.to_numpy()
    ax.axhline(float(cv(0)), color=PLUM, ls=(0, (3, 3)), lw=.76, alpha=.66, zorder=1)
    point_rng = np.random.default_rng(4271)

    if use_asinh:
        grid = np.linspace(float(cv(-12)), float(cv(84)), 360)
        raw_ticks = np.array([-10, -5, 0, 5, 10, 20, 40, 80], dtype=float)
        ax.set_ylim(float(cv(-12)), float(cv(86)))
        ax.set_yticks(cv(raw_ticks))
        if annotated:
            ax.set_yticklabels([f"{int(v)}" for v in raw_ticks])
        else:
            ax.set_yticklabels([])
    else:
        grid = np.linspace(-13, 85, 360)
        ax.set_ylim(-12, 85)
        ax.set_yticks([-10, 0, 20, 40, 60, 80])
        if annotated:
            ax.set_yticklabels(["-10", "0", "20", "40", "60", "80"])
        else:
            ax.set_yticklabels([])

    for i, model in enumerate(ABLATIONS):
        original = values[:, i]
        transformed = cv(original)
        kde = kde_1d(transformed, grid)
        vmax = float(kde.max())
        width = (kde / max(vmax, 1e-12)) * .30
        color = METHOD_COLORS[model]

        ax.fill_betweenx(
            grid, i - width - .035, i - .035,
            facecolor=color, alpha=.30,
            edgecolor=color, lw=.85, zorder=2
        )

        jit = point_rng.uniform(.07, .24, len(original))
        ax.scatter(i + jit, transformed, s=13.7, color=color, alpha=.90,
                   edgecolors=PLUM, linewidth=.25, zorder=3)

        center = float(cv(mean[i]))
        low = float(cv(ci[0, i]))
        high = float(cv(ci[1, i]))

        ax.plot([i + .011, i + .011], [low, high], color=PLUM, lw=1.15, zorder=6)
        ax.plot([i - .036, i + .058], [low, low], color=PLUM, lw=1.0, zorder=6)
        ax.plot([i - .036, i + .058], [high, high], color=PLUM, lw=1.0, zorder=6)
        ax.scatter(i + .011, center, s=22, color=PLUM, edgecolors=WHITE, lw=.45, zorder=7)

    ax.set_xlim(-.52, 3.49)
    ax.set_xticks(range(4))

    if annotated:
        ax.set_xticklabels(["Data", "Physics", "Single", "No physics"], fontsize=6.75)
        ax.set_ylabel(
            "Signed relative change (%)" + (" · asinh display" if use_asinh else ""),
            fontsize=7.6, labelpad=3.6
        )
    else:
        ax.set_xticklabels([])
        ax.set_ylabel("")

    ax.tick_params(axis="both", labelsize=6.9, pad=3)
    ax.grid(axis="y", color=SAGE, lw=.70, alpha=.47, zorder=0)
    ax.set_axisbelow(True)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PLUM)
        ax.spines[side].set_linewidth(.7)


def compute_wins(matrix, tie_threshold=0.0):
    arr = matrix.to_numpy()
    if not np.isfinite(arr).all() or tie_threshold < 0:
        raise ValueError("All changes must be finite; tie threshold >= 0.")

    full = np.sum(arr > tie_threshold, axis=0)
    tie = np.sum(np.abs(arr) <= tie_threshold, axis=0)
    ablat = np.sum(arr < -tie_threshold, axis=0)

    if not np.all(full + tie + ablat == 22):
        raise RuntimeError("Counts do not sum to 22 endpoints.")

    return pd.DataFrame({
        "ablation": ABLATIONS,
        "n_endpoints": 22,
        "full_better_count": full.astype(int),
        "near_tie_count": tie.astype(int),
        "ablation_better_count": ablat.astype(int),
        "full_better_pct": full / 22 * 100.,
        "near_tie_pct": tie / 22 * 100.,
        "ablation_better_pct": ablat / 22 * 100.,
        "practical_tie_threshold_pct": tie_threshold,
    })


def tie_label(tie_threshold):
    return ("Equal reported means" if tie_threshold == 0
            else f"Near tie (±{tie_threshold:g}%)")


def plot_winbars(ax, win_df, annotated=True, tie_threshold=0.0):
    y = np.arange(4)
    full = win_df.full_better_pct.to_numpy()
    tie = win_df.near_tie_pct.to_numpy()
    ablat = win_df.ablation_better_pct.to_numpy()

    ax.barh(y, full, color=BRICK, height=.57, edgecolor=WHITE, lw=.8, label="Full better", zorder=3)
    ax.barh(y, tie, left=full, color=SAGE, height=.57, edgecolor=WHITE, lw=.8, label=tie_label(tie_threshold), zorder=3)
    ax.barh(y, ablat, left=full + tie, color=TEAL, height=.57, edgecolor=WHITE, lw=.8, label="Ablation better",
            zorder=3)
    ax.set_yticks(y)
    ax.set_ylim(3.55, -.55)

    if annotated:
        ax.set_yticklabels(["Data-Only", "Physics-Only", "Single-Task", "No-Physics"], fontsize=7.15)
        for i, row in win_df.iterrows():
            for number, pct, left in [
                (row.full_better_count, row.full_better_pct, 0),
                (row.near_tie_count, row.near_tie_pct, row.full_better_pct),
                (row.ablation_better_count, row.ablation_better_pct, row.full_better_pct + row.near_tie_pct),
            ]:
                if pct >= 11.0:
                    color = PLUM if abs(left - row.full_better_pct) < 1e-8 and pct == row.near_tie_pct else WHITE
                    ax.text(left + pct * .5, i, f"{pct:.0f}%", ha="center", va="center",
                            color=color, fontsize=7.5, fontweight="semibold", zorder=5)
        ax.set_xlabel("Proportion of 22 endpoints (%)", fontsize=7.6, labelpad=3)
    else:
        ax.set_yticklabels([])
        ax.set_xlabel("")

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    if not annotated:
        ax.set_xticklabels([])

    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=2.4, labelsize=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=SAGE, lw=.6, alpha=.5, zorder=0)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(PLUM)
    ax.spines["bottom"].set_linewidth(.7)


def draw_win_legend(ax, annotated=True, tie_threshold=0.0):
    if not annotated:
        return
    legend_handles = [
        Rectangle((0, 0), 1, 1, color=BRICK),
        Rectangle((0, 0), 1, 1, color=SAGE),
        Rectangle((0, 0), 1, 1, color=TEAL)
    ]
    ax.legend(legend_handles, ["Full better", tie_label(tie_threshold), "Ablation better"],
              loc="lower center", bbox_to_anchor=(.50, 1.025),
              ncol=3, fontsize=6.45, handlelength=1.0, columnspacing=.90, frameon=False)


def assembled_figure(df, matrix, mean, ci, win_df, annotated=True,
                     show_values=True, rain_scale="asinh", tie_threshold=0.0):
    style()
    fig = plt.figure(figsize=FULL_FIGSIZE, facecolor=WHITE)
    ax_hm = fig.add_axes([.204, .228, .298, .667], zorder=2)
    ax_cb = fig.add_axes([.209, .118, .289, .018], zorder=2)
    ax_rn = fig.add_axes([.640, .557, .318, .315], zorder=2)
    ax_wb = fig.add_axes([.640, .263, .318, .179], zorder=2)

    im = plot_heatmap(ax_hm, df, matrix, annotated, cell_values=show_values)
    make_colorbar(fig, im, ax_cb, annotated)
    plot_raincloud(ax_rn, matrix, mean, ci, annotated, rain_scale=rain_scale)
    plot_winbars(ax_wb, win_df, annotated, tie_threshold)
    draw_win_legend(ax_wb, annotated, tie_threshold)

    if annotated:
        fig.text(.019, .957, "a", fontsize=12.5, weight="bold", color=PLUM)
        fig.text(.211, .941, "Task-level relative performance change", fontsize=8.5, weight="semibold", color=PLUM)
        fig.text(.615, .920, "b", fontsize=12.5, weight="bold", color=PLUM)
        fig.text(.648, .919, "Overall ablation impact", fontsize=8.5, weight="semibold", color=PLUM)
        fig.text(.615, .490, "c", fontsize=12.5, weight="bold", color=PLUM)
        fig.text(.648, .487, "Outcome proportions across tasks", fontsize=8.5, weight="semibold", color=PLUM)

        fig.text(.641, .204,
                 ("Equal means at reported precision." if tie_threshold == 0 else
                  f"Near tie: |Δ| ≤ {tie_threshold:g}% (descriptive criterion)."),
                 fontsize=6.8, color=PLUM)

        fig.add_artist(Line2D([.039, .971], [.078, .078], transform=fig.transFigure, color=SAGE, lw=.75))

        fig.text(.039, .064,
                 "Δ% = 100 × [MAE(ablated) − MAE(Full)] / |MAE(Full)|; "
                 "for AUROC/AUPRC/Spearman, reverse the numerator. "
                 "Positive: Full better.",
                 fontsize=7.0, color=PLUM)
        fig.text(.039, .043,
                 "a: nonlinear, zero-centered color mapping; exact Δ% printed. "
                 "b: dots = tasks, black = mean ± task-bootstrap 95% interval (not seed SD).",
                 fontsize=6.8, color=PLUM)
        fig.text(.039, .023,
                 "Four ablations: no physics branch, no data branch, single-task, "
                 "No-Physics (auxiliary supervision retained). No significance stars or data clipping.",
                 fontsize=6.8, color=PLUM)
    return fig


def individual_panel(df, matrix, mean, ci, win_df, which, annotated=True,
                     show_values=True, rain_scale="asinh", tie_threshold=0.0):
    style()
    if which == "a":
        fig = plt.figure(figsize=(3.55, 7.10), facecolor="none")
        fig.patch.set_alpha(0)
        ax = fig.add_axes([.32, .130, .63, .835])
        cax = fig.add_axes([.32, .040, .63, .028])
        im = plot_heatmap(ax, df, matrix, annotated, cell_values=show_values, compact=True)
        make_colorbar(fig, im, cax, annotated)
    elif which == "b":
        fig = plt.figure(figsize=(4.5, 4.25), facecolor="none")
        fig.patch.set_alpha(0)
        ax = fig.add_axes([.16, .18, .80, .76])
        plot_raincloud(ax, matrix, mean, ci, annotated, rain_scale)
    elif which == "c":
        fig = plt.figure(figsize=(4.8, 2.65), facecolor="none")
        fig.patch.set_alpha(0)
        ax = fig.add_axes([.29, .18, .66, .64])
        plot_winbars(ax, win_df, annotated, tie_threshold)
        draw_win_legend(ax, annotated, tie_threshold)
    else:
        raise ValueError(which)
    return fig


def export(fig, prefix, dpi=400):
    transparent = fig.get_facecolor()[-1] < .5
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            prefix.with_suffix("." + ext),
            dpi=dpi if ext == "png" else None,
            facecolor="none" if transparent else WHITE,
            edgecolor="none", transparent=transparent,
            bbox_inches=None, pad_inches=0
        )


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 6 ablation overview.")
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "Figure6_ocean_berry_output"))
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--tie-threshold", type=float, default=0.0,
                        help="Relative-percent tie band; 0 matches the paper.")
    parser.add_argument("--rain-scale", choices=["asinh", "linear"], default="asinh")
    parser.add_argument("--hide-heatmap-values", action="store_true")
    parser.add_argument("--panels-only", action="store_true",
                        help="Do not render the combined figure.")
    args = parser.parse_args()

    if args.tie_threshold < 0 or args.n_bootstrap < 100:
        parser.error("Tie threshold must be >= 0 and bootstrap n >= 100.")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df, matrix = compute_real_data()
    means, ci = bootstrap_task_means(matrix.to_numpy(), args.n_bootstrap)
    wins = compute_wins(matrix, args.tie_threshold)

    df.to_csv(out / "F6_all_real_means_SD_and_deltas.csv", index=False, float_format="%.9f")
    matrix.to_csv(out / "F6_22x4_relative_change_pct.csv", float_format="%.9f")
    wins.to_csv(out / "F6_win_rate_summary.csv", index=False, float_format="%.9f")

    rain_summary = pd.DataFrame({
        "ablation": ABLATIONS,
        "n_tasks": 22,
        "mean_pct": means,
        "median_pct": matrix.median(axis=0).to_numpy(),
        "task_sd_pct": matrix.std(axis=0, ddof=1).to_numpy(),
        "bootstrap95_low_pct": ci[0],
        "bootstrap95_high_pct": ci[1],
        "bootstrap_resampling_unit": "ADMET endpoint (descriptive)",
    })
    rain_summary.to_csv(out / "F6_raincloud_summary_task_bootstrap.csv", index=False, float_format="%.9f")

    show_values = not args.hide_heatmap_values

    if not args.panels_only:
        figure_versions = [
            ("Figure6_ocean_berry_labeled", True, show_values),
            ("Figure6_ocean_berry_clean_heatmap", True, False),
            ("Figure6_ocean_berry_notext", False, False),
        ]
        for named, annotated, write_values in figure_versions:
            fig = assembled_figure(
                df, matrix, means, ci, wins, annotated=annotated,
                show_values=write_values, rain_scale=args.rain_scale,
                tie_threshold=args.tie_threshold
            )
            export(fig, out / named, args.dpi)
            plt.close(fig)
            print(f"Exported full: {named} PNG/PDF/SVG")

    for panel in ("a", "b", "c"):
        for kind, annotated in (("labeled", True), ("notext", False)):
            fig = individual_panel(
                df, matrix, means, ci, wins, panel, annotated=annotated,
                show_values=show_values, rain_scale=args.rain_scale,
                tie_threshold=args.tie_threshold
            )
            prefix = out / f"F6_panel_{panel}_{kind}"
            export(fig, prefix, args.dpi)
            plt.close(fig)
            print(f"Exported transparent: {prefix.name} PNG/PDF/SVG")

    print("\n=== VERIFIED REAL DATA SUMMARY ===")
    print(f"Total endpoints: {matrix.shape[0]}")
    print(f"Ablations: {matrix.shape[1]}")
    print(
        f"Range of actual relative changes (%): {float(matrix.to_numpy().min()):+.2f} to {float(matrix.to_numpy().max()):+.2f}")

    print("\n" + rain_summary[[
        "ablation", "mean_pct", "median_pct",
        "bootstrap95_low_pct", "bootstrap95_high_pct"
    ]].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print(f"\nWin proportions, relative-percent tie threshold: {args.tie_threshold}%")
    print(wins[[
        "ablation", "full_better_count", "near_tie_count", "ablation_better_count"
    ]].to_string(index=False))

    print("Full / ablation point estimates are original real table values.")
    print("No simulated data, no artificial significance stars.")
    print(f"Results saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
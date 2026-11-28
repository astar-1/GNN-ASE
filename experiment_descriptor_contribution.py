# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ===== Ocean-berry palette (same hues as Figure 6) =====
SAGE    = "#A6B8B4"  # cool sage
TEAL    = "#285C79"  # deep ocean blue (negative correlations)
PLUM    = "#302D49"  # dark violet ink
BRICK   = "#A34E70"  # berry red (positive associations)
RUST    = "#C08755"  # warm ochre
APRICOT = "#DFB48B"  # light sand
CREAM   = "#F1E9DD"  # ivory (zero)

# Use the EXACT same ocean-berry heatmap direction as the anchor panels:
# low value -> ocean blue/teal, high value -> berry/plum.
# Because descriptor contributions are non-negative, we map 0 directly to blue
# and the maximum contribution directly to purple.
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "GNNASE_OceanBerry_Diverging",
    [(0.00, TEAL), (0.36, SAGE), (0.50, CREAM),
     (0.64, APRICOT), (0.80, BRICK), (1.00, PLUM)],
    N=512,
)
HEATMAP_CMAP.set_bad("white")
CONTRIBUTION_CMAP = HEATMAP_CMAP

DESCRIPTORS = ["E", "S", "A", "B", "V"]

TASK_SPECS = [
    ("absorption", "caco2_wang", "Caco-2"),
    ("absorption", "bioavailability_ma", "Bioavailability"),
    ("absorption", "lipophilicity_astrazeneca", "Lipophilicity"),
    ("absorption", "solubility_aqsoldb", "Solubility"),
    ("absorption", "hia_hou", "HIA"),
    ("absorption", "pgp_broccatelli", "P-gp"),
    ("distribution", "bbb_martins", "BBB"),
    ("distribution", "ppbr_az", "PPBR"),
    ("distribution", "vdss_lombardo", "VDss"),
    ("metabolism", "cyp2c9_veith", "CYP2C9 inhibition"),
    ("metabolism", "cyp2d6_veith", "CYP2D6 inhibition"),
    ("metabolism", "cyp3a4_veith", "CYP3A4 inhibition"),
    ("metabolism", "cyp2c9_substrate_carbonmangels", "CYP2C9 substrate"),
    ("metabolism", "cyp2d6_substrate_carbonmangels", "CYP2D6 substrate"),
    ("metabolism", "cyp3a4_substrate_carbonmangels", "CYP3A4 substrate"),
    ("excretion", "half_life_obach", "Half-life"),
    ("excretion", "clearance_hepatocyte_az", "Clearance (hepatocyte)"),
    ("excretion", "clearance_microsome_az", "Clearance (microsome)"),
    ("toxicity", "ld50_zhu", "LD50"),
    ("toxicity", "herg", "hERG"),
    ("toxicity", "ames", "AMES"),
    ("toxicity", "dili", "DILI"),
]

SHORT_LABELS = {
    "Caco-2": "Caco-2",
    "Bioavailability": "Bioavail.",
    "Lipophilicity": "Lipophilicity",
    "Solubility": "Solubility",
    "HIA": "HIA",
    "P-gp": "P-gp",
    "BBB": "BBB",
    "PPBR": "PPBR",
    "VDss": "VDss",
    "CYP2C9 inhibition": "CYP2C9-I",
    "CYP2D6 inhibition": "CYP2D6-I",
    "CYP3A4 inhibition": "CYP3A4-I",
    "CYP2C9 substrate": "CYP2C9-S",
    "CYP2D6 substrate": "CYP2D6-S",
    "CYP3A4 substrate": "CYP3A4-S",
    "Half-life": "Half-life",
    "Clearance (hepatocyte)": "CL-hep",
    "Clearance (microsome)": "CL-mic",
    "LD50": "LD50",
    "hERG": "hERG",
    "AMES": "AMES",
    "DILI": "DILI",
}

def contribution_norm(maximum=75.0):
    # Match the anchor heatmap semantics exactly:
    # low contribution -> blue, high contribution -> purple.
    return Normalize(vmin=0.0, vmax=float(maximum))

def use_manuscript_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

def get_plot_task_specs(summary_df):
    available = set(summary_df["task"].astype(str))
    return [spec for spec in TASK_SPECS if spec[1] in available]

def build_matrices(summary_df):
    plot_specs = get_plot_task_specs(summary_df)
    task_order = [x[1] for x in plot_specs]

    mean_matrix = (
        summary_df
        .pivot(index="task", columns="descriptor", values="contribution_pct_mean")
        .reindex(index=task_order, columns=DESCRIPTORS)
    )

    if "contribution_pct_sd" in summary_df.columns:
        sd_matrix = (
            summary_df
            .pivot(index="task", columns="descriptor", values="contribution_pct_sd")
            .reindex(index=task_order, columns=DESCRIPTORS)
        )
    else:
        sd_matrix = pd.DataFrame(index=task_order, columns=DESCRIPTORS, dtype=float)

    return plot_specs, mean_matrix, sd_matrix

def export_figure(fig, out_dir, stem, dpi=450):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths

def plot_horizontal_contributions(summary_df, out_dir, dpi=450):
    use_manuscript_style()
    plot_specs, mean_matrix, sd_matrix = build_matrices(summary_df)
    if not plot_specs:
        raise ValueError("No task contribution data found in summary_csv.")

    mat = mean_matrix.to_numpy(dtype=float).T   # 5 x N
    cats = [spec[0] for spec in plot_specs]
    names = [spec[2] for spec in plot_specs]
    labels = [SHORT_LABELS.get(name, name) for name in names]
    n = len(plot_specs)

    fig = plt.figure(figsize=(7.08, 3.12), facecolor="white")
    ax = fig.add_axes([0.055, 0.39, 0.87, 0.38])

    max_val = max(75.0, float(np.nanmax(mat)))
    norm = contribution_norm(maximum=max_val)
    cmap = CONTRIBUTION_CMAP.copy()
    cmap.set_bad("white")

    im = ax.imshow(mat, cmap=cmap, norm=norm, origin="upper",
                   interpolation="nearest", aspect="auto")

    ax.set_yticks(np.arange(len(DESCRIPTORS)))
    ax.set_yticklabels(DESCRIPTORS, fontsize=8, fontweight="bold", color=PLUM)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(labels, fontsize=6.6, rotation=90, ha="center",
                       va="top", color=PLUM)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=0, pad=3)

    for sp in ax.spines.values():
        sp.set_visible(False)

    # Cell separators
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DESCRIPTORS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.67)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Values inside cells
    for j in range(n):
        finite = np.where(np.isfinite(mat[:, j]))[0]
        winner = finite[np.argmax(mat[finite, j])] if len(finite) else -1
        for i in range(len(DESCRIPTORS)):
            v = mat[i, j]
            if not np.isfinite(v):
                continue
            rgba = cmap(norm(v))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, f"{v:.1f}", fontsize=6.0,
                    color="white" if lum < 0.51 else PLUM,
                    ha="center", va="center",
                    fontweight="bold" if i == winner else "normal")

    # Category separators and labels
    starts = [0]
    for j in range(1, n):
        if cats[j] != cats[j - 1]:
            starts.append(j)
            ax.vlines(j - 0.5, -1.2, len(DESCRIPTORS) - 0.5,
                      color=PLUM, linewidth=0.95,
                      linestyles=(0, (3, 3)), clip_on=False, zorder=10)
    starts.append(n)

    for left, right in zip(starts[:-1], starts[1:]):
        center = (left + right - 1) / 2
        ax.text(center, -1.12, cats[left].capitalize(),
                ha="center", va="bottom", fontsize=7.3,
                fontweight="medium", color=PLUM, clip_on=False)

    # Colorbar
    cax = fig.add_axes([0.942, 0.39, 0.014, 0.38])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      ticks=[0, 20, 40, 60, max_val])
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=6, length=2, width=0.6, colors=PLUM)
    cb.ax.set_title("%", fontsize=7.3, color=PLUM, pad=3)
    cb.ax.axhline(20, color=PLUM, linestyle=(0, (2, 2)), linewidth=0.7)

    # Titles / notes
    fig.text(0.052, 0.965, "f", ha="left", va="center",
             fontsize=12, weight="bold", color=PLUM)
    fig.text(0.084, 0.965, "Task-specific use of Abraham-inspired descriptors",
             ha="left", va="center", fontsize=9.0, color=PLUM)
    fig.text(0.055, 0.045,
             "Five descriptor contributions sum to ~100% within the Abraham-informed branch; 20% marks equal share.",
             ha="left", fontsize=6.45, color=PLUM)

    return export_figure(fig, out_dir, "fig4f_horizontal_contributions", dpi=dpi)

def plot_horizontal_contributions_notext(summary_df, out_dir, dpi=450):
    """
    No-text version for manual typography editing.
    Keeps only colored cells + white cell grid + category separator lines.
    No axis labels, no cell values, no title, no panel letter, no colorbar text.
    """
    use_manuscript_style()
    plot_specs, mean_matrix, sd_matrix = build_matrices(summary_df)
    if not plot_specs:
        raise ValueError("No task contribution data found in summary_csv.")

    mat = mean_matrix.to_numpy(dtype=float).T   # 5 x N
    cats = [spec[0] for spec in plot_specs]
    n = len(plot_specs)

    fig = plt.figure(figsize=(7.08, 1.95), facecolor="white")
    ax = fig.add_axes([0.045, 0.16, 0.91, 0.70])

    max_val = max(75.0, float(np.nanmax(mat)))
    norm = contribution_norm(maximum=max_val)
    cmap = CONTRIBUTION_CMAP.copy()
    cmap.set_bad("white")

    ax.imshow(mat, cmap=cmap, norm=norm, origin="upper",
              interpolation="nearest", aspect="auto")

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # White grid between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DESCRIPTORS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.67)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Category separators only
    for j in range(1, n):
        if cats[j] != cats[j - 1]:
            ax.vlines(j - 0.5, -0.5, len(DESCRIPTORS) - 0.5,
                      color=PLUM, linewidth=0.95,
                      linestyles=(0, (3, 3)), clip_on=False, zorder=10)

    return export_figure(fig, out_dir, "fig4f_horizontal_contributions_notext", dpi=dpi)

def main():
    parser = argparse.ArgumentParser(
        description="Figure 4f horizontal heatmap + no-text version"
    )
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument(
        "--summary_csv",
        type=str,
        default=os.path.join(base_dir, "figure4f_measured_contributions_from_SI_table10.csv")
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(base_dir, "figure4f_output")
    )
    parser.add_argument("--dpi", type=int, default=450)
    args = parser.parse_args()

    if not os.path.isfile(args.summary_csv):
        raise FileNotFoundError(f"Contribution data file not found: {args.summary_csv}")

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.summary_csv)

    normal_paths = plot_horizontal_contributions(df, args.out_dir, dpi=args.dpi)
    notext_paths = plot_horizontal_contributions_notext(df, args.out_dir, dpi=args.dpi)

    print("Figure generation complete.")
    print("Normal version:")
    for p in normal_paths:
        print("  ", p)
    print("No-text version:")
    for p in notext_paths:
        print("  ", p)


if __name__ == "__main__":
    main()
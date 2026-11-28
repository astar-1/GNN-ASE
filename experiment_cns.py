# experiment_cns.py
# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
INPUT = HERE / "cns_strategy_comparison_full.csv"
OUTPUT = HERE
NUM_EXPECTED = 7374

FEATURES = [
    ("Pred_bbb_martins", "BBB"),
    ("Pred_lipophilicity_astrazeneca", "LogD"),
    ("Pred_solubility_aqsoldb", "LogS"),
    ("Delta_E", r"ASE ($\Delta E$)"),
    ("Abraham_E", "E"),
    ("Abraham_S", "S"),
    ("Abraham_A", "A"),
    ("Abraham_B", "B"),
    ("Abraham_V", "V")
]
FEATURE_COLS = [x[0] for x in FEATURES]
FEATURE_NAMES = [x[1] for x in FEATURES]
SCORE_COL = "Score_C_PhysicsGuided"
ENERGY_COL = "Delta_E"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white"
})


def load_data():
    df = pd.read_csv(INPUT)
    required = FEATURE_COLS + [SCORE_COL, "Name"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    if len(df) != NUM_EXPECTED:
        raise ValueError(f"Expected {NUM_EXPECTED} prediction rows, found {len(df)}.")
    if not np.isfinite(df[FEATURE_COLS + [SCORE_COL]].to_numpy(float)).all():
        raise ValueError("Required prediction columns contain NaN/Inf.")
    return df


def save(fig, base, with_text):
    suffix = "" if with_text else "_NoText"
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{base}{suffix}.{ext}", dpi=280, bbox_inches="tight")
    plt.close(fig)


def draw_heatmap(df, with_text=True):
    top = df.sort_values(SCORE_COL, ascending=False, kind="stable").head(10).copy()
    values = top[FEATURE_COLS].to_numpy(float)

    # Standardize features for DISTANCES using only the top 10.
    means = values.mean(axis=0)
    sd = values.std(axis=0, ddof=0)
    sd[sd < 1e-12] = 1.
    standardized = (values - means) / sd
    tree = linkage(standardized, method="ward", metric="euclidean", optimal_ordering=True)

    # Keep a proper tree, and impose the resulting leaf ordering on both blocks.
    fig = plt.figure(figsize=(14.5, 6.5))
    gs = fig.add_gridspec(
        1, 5, width_ratios=[1.2, 1.9, 4.5, 5.3, 0.25],
        left=.045, right=.97, top=.88, bottom=.13, wspace=.055
    )
    ax_tree = fig.add_subplot(gs[0, 0])
    dend = dendrogram(
        tree, orientation="left", no_labels=True, ax=ax_tree,
        color_threshold=0, above_threshold_color="#302D49",
        link_color_func=lambda k: "#302D49"
    )
    ordered_indices = dend["leaves"]
    ax_tree.invert_yaxis()
    ax_tree.axis("off")

    # Reserve a dedicated column between the tree and heatmap for long names.
    ax_labels = fig.add_subplot(gs[0, 1])
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(9.5, -.5)
    ax_labels.axis("off")

    # The 98th percentile scaling uses ALL 7,374 records per column.
    full_data = df[FEATURE_COLS].to_numpy(float)
    scale = np.percentile(np.abs(full_data), 98, axis=0)
    scale[scale < 1e-12] = 1.0
    color_values = np.clip(values[ordered_indices] / scale, -1.0, 1.0)
    raw_values = values[ordered_indices]
    row_names = top["Name"].astype(str).to_numpy()[ordered_indices]

    # Same Ocean-Berry heatmap palette as the previous GNN-ASE figures:
    # signed low/negative -> deep ocean blue; zero -> warm ivory;
    # high/positive -> dark berry/plum. The [-1, 1] signed normalization
    # is preserved because CNS feature values may be negative.
    cmap = LinearSegmentedColormap.from_list(
        "GNNASE_OceanBerry_Diverging",
        [
            (0.00, "#285C79"),  # deep ocean blue
            (0.36, "#A6B8B4"),  # cool sage
            (0.50, "#F1E9DD"),  # warm ivory at zero
            (0.64, "#DFB48B"),  # sand
            (0.80, "#A34E70"),  # berry red
            (1.00, "#302D49"),  # deep violet for strongest positives
        ],
        N=512,
    )
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    axs = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])]

    for j, (ax, a, b) in enumerate(zip(axs, [0, 4], [4, 9])):
        ax.imshow(color_values[:, a:b], cmap=cmap, norm=norm,
                  aspect="auto", origin="upper", interpolation="nearest")
        ax.set_xlim(-.5, (b - a) - .5)
        ax.set_ylim(9.5, -.5)
        ax.set_xticks(np.arange(-.5, b - a, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.7)
        ax.tick_params(which="minor", left=False, bottom=False)

        for spine in ax.spines.values():
            spine.set_visible(False)

        if with_text:
            ax.set_xticks(np.arange(b - a), FEATURE_NAMES[a:b])
            ax.xaxis.tick_bottom()
            ax.tick_params(axis="x", length=0, pad=9, labelsize=11)
            for i in range(10):
                for k in range(a, b):
                    raw = raw_values[i, k]
                    # Choose readable text contrast from the ACTUAL cell color,
                    # not from |value| (positive/negative hues differ).
                    rgba = cmap(norm(color_values[i, k]))
                    luminance = (
                            0.2126 * rgba[0] +
                            0.7152 * rgba[1] +
                            0.0722 * rgba[2]
                    )
                    ink = "white" if luminance < 0.48 else "#302D49"
                    ax.text(k - a, i, f"{raw:.2f}", ha="center", va="center",
                            color=ink, fontsize=9.4, fontweight="semibold")
        else:
            ax.set_xticks([])
        ax.set_yticks([])

    if with_text:
        # Labels in their own axis, so they never intersect the dendrogram.
        for i, name in enumerate(row_names):
            ax_labels.text(.97, i, name, ha="right", va="center", fontsize=9.3)
        axs[0].set_title("Scoring-related features", fontsize=12, fontweight="bold", pad=21)
        axs[1].set_title("Learned Abraham descriptors", fontsize=12, fontweight="bold", pad=21)

    cax = fig.add_subplot(gs[0, 4])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)

    if with_text:
        cbar.ax.set_title("Relative\nmagnitude", fontsize=9, pad=10)
        cbar.ax.tick_params(labelsize=9)
        fig.suptitle("Nine-feature molecular profiles of the top ten CNS candidates",
                     y=.985, fontsize=15, fontweight="bold")
        fig.text(.52, .035,
                 "Dendrogram: Ward clustering on nine z-scored features. "
                 "Colors: full-library 98th-percentile scaling; numbers: raw predictions.",
                 ha="center", fontsize=8.3, color="#555")
    else:
        cbar.set_ticks([])

    save(fig, "CNS_9Feature_Clustered_Heatmap", with_text)

    if with_text:
        out = top.iloc[ordered_indices][["Name", SCORE_COL] + FEATURE_COLS]
        out.to_csv(OUTPUT / "CNS_9Feature_Cluster_Order.csv", index=False)
    return row_names.tolist()


def chord_analysis(y):
    y = np.asarray(y, dtype=float)
    n = len(y)
    x = np.linspace(0, 1, n)
    yn = (y - np.min(y)) / (np.max(y) - np.min(y))
    slope = yn[-1] - yn[0]
    dist = np.abs(yn - yn[0] - slope * x) / np.sqrt(1 + slope ** 2)
    n_early = int(np.floor(n * .1))
    early = np.argmax(dist[:n_early])
    glob = np.argmax(dist)
    return dist, int(early), int(glob)


def draw_dual_elbow(df, with_text=True):
    fig = plt.figure(figsize=(15.2, 9.2))
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.65, 1], height_ratios=[1, 1],
        left=.075, right=.975, top=.92, bottom=.10,
        hspace=.47, wspace=.22
    )
    panels = [
        ("a", "Raw blood-to-lipid transfer surrogate", ENERGY_COL, True,
         r"$\Delta E$ (model units)", "#ad644b"),
        ("b", "Integrated CNS prioritization score", SCORE_COL, False,
         r"$S_{\mathrm{CNS}}$", "#286a91")
    ]
    records = []
    for i, (letter, title, key, ascending, y_lab, color) in enumerate(panels):
        curve = df[key].sort_values(ascending=ascending, kind="stable").to_numpy(float)
        rank = np.arange(1, len(curve) + 1)
        dist, early, glob = chord_analysis(curve)
        smooth = uniform_filter1d(curve, size=15, mode="nearest")

        a = fig.add_subplot(grid[i, 0])
        b = fig.add_subplot(grid[i, 1], sharex=a)

        a.plot(rank, curve, color=color, lw=2.0, label="Ranked values")
        a.plot(rank, smooth, color="#e7a34e", ls="--", lw=1.3, label="15-point moving average")
        b.plot(rank, dist, color=color, lw=1.7)

        for index, c in [(early, "#298ece"), (glob, "#9299a3")]:
            for axis in (a, b):
                axis.axvline(index + 1, c=c, lw=1.5, ls=":", alpha=.9)
            a.scatter(index + 1, curve[index], s=44, c=c, edgecolor="white", zorder=5)
            b.scatter(index + 1, dist[index], s=38, c=c, edgecolor="white", zorder=5)

        for axis in (a, b):
            axis.grid(alpha=.2, ls="--")
            axis.set_xlim(-80, len(df) + 80)

        if with_text:
            a.set_title(f"{letter}  {title}: ranking and geometric analysis",
                        loc="left", fontsize=12, fontweight="bold", pad=13)
            a.set_ylabel(y_lab, fontsize=11)
            b.set_ylabel("Distance to chord\n(normalized axes)", fontsize=10)
            a.set_xlabel("Candidate rank")
            b.set_xlabel("Candidate rank")

            a.annotate(f"Early-range geometric maximum\nRank {early + 1}  |  {curve[early]:.3f}",
                       xy=(rank[early], curve[early]), xytext=(.20, .38),
                       textcoords="axes fraction", fontsize=9,
                       bbox=dict(boxstyle="round,pad=.35", fc="#e1f1fc", ec="none"),
                       arrowprops=dict(arrowstyle="-", color="#298ece", lw=1))
            a.annotate(f"Global geometric maximum\nRank {glob + 1}  |  {curve[glob]:.3f}",
                       xy=(rank[glob], curve[glob]), xytext=(.47, .12),
                       textcoords="axes fraction", fontsize=9,
                       bbox=dict(boxstyle="round,pad=.35", fc="#eeeeee", ec="none"),
                       arrowprops=dict(arrowstyle="-", color="#9299a3", lw=1))
            if i == 0:
                a.legend(frameon=False, fontsize=8, loc="upper right")
        else:
            for axis in (a, b):
                axis.set_xticklabels([])
                axis.set_yticklabels([])

        records.append({"variable": key, "early_rank": early + 1,
                        "early_value": curve[early], "global_rank": glob + 1,
                        "global_value": curve[glob]})

    if with_text:
        fig.suptitle("Independent geometric analyses of CNS screening signals",
                     fontsize=16, fontweight="bold", y=.985)
        fig.text(.52, .025,
                 "Extrema are descriptive geometric features, not validated CNS screening thresholds.",
                 ha="center", fontsize=9, color="#555")

    save(fig, "CNS_Dual_Elbow", with_text)

    if with_text:
        pd.DataFrame(records).to_csv(OUTPUT / "CNS_Dual_Elbow_Summary.csv", index=False)

    return records


def main():
    df = load_data()
    for with_text in (True, False):
        if with_text:
            print("Nine-feature clustered row order:", draw_heatmap(df, True))
            print(pd.DataFrame(draw_dual_elbow(df, True)).to_string(index=False))
        else:
            draw_heatmap(df, False)
            draw_dual_elbow(df, False)
    print("Finished: 2 figures x 2 versions x PNG/PDF.")


if __name__ == "__main__":
    main()
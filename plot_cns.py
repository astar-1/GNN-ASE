# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. User settings
# ============================================================

INPUT_CSV = "cns_manifold_screening_ensemble.csv"
DELTAE_COL = "Delta_E_Blood_to_Brain"

LOWER_IS_BETTER = True

OUTPUT_PNG = "deltaE_elbow_clean.png"
OUTPUT_PDF = "deltaE_elbow_clean.pdf"
OUTPUT_SVG = "deltaE_elbow_clean.svg"

SMOOTH_WINDOW = 9

# 是否隐藏刻度数字
HIDE_TICK_LABELS = False

# 是否隐藏刻度线
HIDE_TICKS = False


# ============================================================
# 2. Plot style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 12,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 3. Helper functions
# ============================================================

def load_data(csv_path, deltae_col):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find file: {csv_path}")

    df = pd.read_csv(csv_path)

    if deltae_col not in df.columns:
        raise ValueError(f"Column '{deltae_col}' not found in CSV.")

    df[deltae_col] = pd.to_numeric(df[deltae_col], errors="coerce")
    df = df.dropna(subset=[deltae_col]).copy()

    return df


def sort_candidates(df, deltae_col, lower_is_better=True):
    df_sorted = df.sort_values(
        deltae_col,
        ascending=lower_is_better
    ).reset_index(drop=True)

    df_sorted["Rank"] = np.arange(1, len(df_sorted) + 1)
    return df_sorted


def moving_average(y, window=9):
    y = np.asarray(y, dtype=float)

    if window < 2:
        return y.copy()

    if window % 2 == 0:
        window += 1

    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    y_smooth = np.convolve(y_pad, kernel, mode="valid")
    return y_smooth


def find_elbow_by_max_distance(y):
    """
    Find elbow using the maximum perpendicular distance
    to the line connecting the first and last points.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    if n < 3:
        return 0, np.zeros(n)

    x = np.arange(n, dtype=float)

    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])

    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    distances = np.zeros(n)

    for i in range(n):
        p = np.array([x_norm[i], y_norm[i]])
        distances[i] = np.abs(np.cross(line_vec, p - p1)) / (line_len + 1e-12)

    elbow_idx = int(np.argmax(distances))
    return elbow_idx, distances


def compute_neighbor_gaps(y):
    y = np.asarray(y, dtype=float)
    return np.diff(y)


def strip_text_elements(ax):
    """
    Remove all text labels/titles from one axis.
    """
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")

    if HIDE_TICK_LABELS:
        ax.set_xticklabels([])
        ax.set_yticklabels([])

    if HIDE_TICKS:
        ax.tick_params(
            axis="both",
            which="both",
            length=0
        )


# ============================================================
# 4. Main plotting function
# ============================================================

def plot_elbow_clean(df_sorted, deltae_col, elbow_idx, distances):
    y = df_sorted[deltae_col].to_numpy(dtype=float)
    x = df_sorted["Rank"].to_numpy(dtype=int)

    y_smooth = moving_average(y, window=SMOOTH_WINDOW)
    gaps = compute_neighbor_gaps(y)

    elbow_rank = elbow_idx + 1
    elbow_value = y[elbow_idx]

    fig = plt.figure(figsize=(10.2, 6.8), dpi=180, facecolor="white")

    # ========================================================
    # Top panel
    # ========================================================
    ax1 = fig.add_axes([0.08, 0.42, 0.84, 0.50])

    ax1.plot(
        x, y,
        marker="o",
        markersize=3.2,
        linewidth=1.7
    )

    ax1.plot(
        x, y_smooth,
        linestyle="--",
        linewidth=1.8
    )

    ax1.axvline(
        elbow_rank,
        linestyle=":",
        linewidth=1.8
    )

    ax1.scatter(
        [elbow_rank],
        [elbow_value],
        s=60,
        zorder=5
    )

    ax1.grid(alpha=0.25)

    strip_text_elements(ax1)

    # ========================================================
    # Bottom-left panel
    # ========================================================
    ax2 = fig.add_axes([0.08, 0.10, 0.38, 0.20])

    ax2.plot(
        x, distances,
        marker="o",
        markersize=2.8,
        linewidth=1.5
    )

    ax2.axvline(
        elbow_rank,
        linestyle=":",
        linewidth=1.6
    )

    ax2.grid(alpha=0.25)

    strip_text_elements(ax2)

    # ========================================================
    # Bottom-right panel
    # ========================================================
    ax3 = fig.add_axes([0.52, 0.10, 0.40, 0.20])

    gap_x = np.arange(1, len(y))  # transition i -> i+1

    ax3.plot(
        gap_x,
        gaps,
        marker="o",
        markersize=2.8,
        linewidth=1.5
    )

    ax3.axvline(
        elbow_rank,
        linestyle=":",
        linewidth=1.6
    )

    ax3.grid(alpha=0.25)

    strip_text_elements(ax3)

    # ========================================================
    # Remove legend if any
    # ========================================================
    for ax in [ax1, ax2, ax3]:
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    # ========================================================
    # Save
    # ========================================================
    fig.savefig(OUTPUT_PNG, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_SVG, bbox_inches="tight", facecolor="white")

    print("=" * 70)
    print("Clean plot saved")
    print("=" * 70)
    print(f"Elbow rank: {elbow_rank}")
    print(f"Elbow ΔE  : {elbow_value:.6f}")
    print(f"PNG: {OUTPUT_PNG}")
    print(f"PDF: {OUTPUT_PDF}")
    print(f"SVG: {OUTPUT_SVG}")

    plt.show()


# ============================================================
# 5. Run
# ============================================================

def main():
    df = load_data(INPUT_CSV, DELTAE_COL)
    df_sorted = sort_candidates(df, DELTAE_COL, LOWER_IS_BETTER)

    y = df_sorted[DELTAE_COL].to_numpy(dtype=float)
    elbow_idx, distances = find_elbow_by_max_distance(y)

    plot_elbow_clean(df_sorted, DELTAE_COL, elbow_idx, distances)


if __name__ == "__main__":
    main()
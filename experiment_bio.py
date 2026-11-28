# -*- coding: utf-8 -*-

import os
import argparse
import warnings
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

TASK_TYPES = {
    "lipophilicity_astrazeneca": "regression", "solubility_aqsoldb": "regression",
    "caco2_wang": "regression", "ppbr_az": "regression", "vdss_lombardo": "regression",
    "half_life_obach": "regression", "clearance_hepatocyte_az": "regression",
    "clearance_microsome_az": "regression", "ld50_zhu": "regression",
    "hia_hou": "classification", "bbb_martins": "classification",
    "pgp_broccatelli": "classification",
}

MODELS = ["xgboost", "maplight", "scage", "molmcl", "data_only", "gnn_ase"]

# Only analyze these three task pairs; the order determines the figure layout.
SELECTED_PAIRS = [
    ("clearance_microsome_az", "lipophilicity_astrazeneca"),
    ("ld50_zhu", "solubility_aqsoldb"),
    ("lipophilicity_astrazeneca", "ppbr_az"),
]

# Only controls display names on the plot, without altering data reading or task matching.
TASK_DISPLAY_NAMES = {
    "clearance_microsome_az": "Clearance (Microsome)",
    "lipophilicity_astrazeneca": "Lipophilicity",
    "ld50_zhu": "LD50",
    "solubility_aqsoldb": "Solubility",
    "ppbr_az": "PPBR",
}

# Ground-truth source priority (use the first available, fallback to any available model).
REF_PRIORITY = ["gnn_ase", "data_only", "scage", "molmcl", "maplight", "xgboost"]

_TRAIN_DIST_CACHE = {}


def canonicalize_smiles(value):
    if pd.isna(value):
        return None
    try:
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol:
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        pass
    return None


# =========================================================
# Data Loading (with detailed diagnostics)
# =========================================================
def load_cached_data(cache_dir):
    data = {}
    cache_dir = Path(cache_dir).resolve()
    print(f"\n[Data Scan] Scanning cache directory: {cache_dir}")

    if not cache_dir.exists():
        print(f"[Data Scan] Cache directory does not exist! Please check the --cache_dir argument.")
        return data

    csv_files = sorted(cache_dir.glob("*.csv"))
    print(f"[Data Scan] Found {len(csv_files)} CSV files.")

    skipped = []
    for file in csv_files:
        parts = file.stem.split("__")
        if len(parts) != 2:
            skipped.append(f"{file.name} (naming convention does not match <model>__<endpoint>)")
            continue
        model, ep = parts[0], parts[1]
        if model not in MODELS:
            skipped.append(f"{file.name} (unknown model '{model}')")
            continue
        if ep not in TASK_TYPES:
            skipped.append(f"{file.name} (unknown endpoint '{ep}')")
            continue

        try:
            df = pd.read_csv(file)
        except Exception as e:
            skipped.append(f"{file.name} (read failed: {e})")
            continue

        if "smiles" not in df.columns or "y_pred" not in df.columns or "y_true" not in df.columns:
            skipped.append(f"{file.name} (missing smiles/y_pred/y_true columns)")
            continue

        if "canon_smiles" not in df.columns:
            df["canon_smiles"] = df["smiles"].map(canonicalize_smiles)
        df = (
            df.dropna(subset=["canon_smiles"])
            .groupby("canon_smiles")
            .agg({"y_pred": "mean", "y_true": "first"})
            .reset_index()
        )
        if df.empty:
            skipped.append(f"{file.name} (failed to parse all SMILES)")
            continue

        df["model"] = model
        df["endpoint"] = ep
        data.setdefault(ep, {})[model] = df

    if skipped:
        print(f"[Data Scan] Skipped {len(skipped)} files:")
        for s in skipped[:10]:
            print(f"    - {s}")
        if len(skipped) > 10:
            print(f"    ... and {len(skipped) - 10} more")

    if data:
        print(f"\n[Data Scan] Successfully loaded {len(data)} endpoints:")
        for ep in sorted(data.keys()):
            models_avail = sorted(data[ep].keys())
            print(f"    {ep:32s} -> {models_avail}")

        all_present = set()
        for ep in data:
            all_present.update(data[ep].keys())
        missing_models = [m for m in MODELS if m not in all_present]
        if missing_models:
            print(f"\n[Data Scan] Models completely missing from all endpoints: {missing_models}")
            print(f"           These models will not appear in the final plot.")
    else:
        print(f"\n[Data Scan] Directory exists, but no recognizable cache files found.")
        print(f"           Expected naming: <model>__<endpoint>.csv")
        print(f"           Available models: {MODELS}")
        print(f"           Available endpoints: {list(TASK_TYPES.keys())}")

    return data


# =========================================================
# Pair Discovery (No longer strictly requires gnn_ase)
# =========================================================
def discover_pairs(data, min_overlap=30):
    valid_pairs = []
    eps = sorted(data.keys())

    for i in range(len(eps)):
        for j in range(i + 1, len(eps)):
            ep1, ep2 = eps[i], eps[j]
            common_models = set(data[ep1].keys()) & set(data[ep2].keys())
            if not common_models:
                continue

            # Use the max overlap among common models as the pair overlap
            max_overlap = 0
            for m in common_models:
                s1 = set(data[ep1][m]["canon_smiles"])
                s2 = set(data[ep2][m]["canon_smiles"])
                max_overlap = max(max_overlap, len(s1 & s2))
            if max_overlap >= min_overlap:
                valid_pairs.append((ep1, ep2, f"{ep1}--{ep2}"))

    return valid_pairs


# =========================================================
# Property Reference Interval & Bootstrap CI
# =========================================================
def get_1d_extreme_mask(true_vals, train_vals, task_type, lower_q=0.025, upper_q=0.975):
    if task_type == "classification" or len(train_vals) == 0:
        return np.zeros(len(true_vals), dtype=bool)
    lo, hi = np.quantile(train_vals, [lower_q, upper_q])
    return (true_vals < lo) | (true_vals > hi)


def bootstrap_error_ci(y_true, y_pred, task_type, n_boot=2000, seed=42):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return np.nan, np.nan, np.nan
    errors = np.abs(y_true - y_pred) if task_type == "regression" else (y_true - y_pred) ** 2
    if len(y_true) == 1:
        return float(errors[0]), float(errors[0]), float(errors[0])

    rng = np.random.default_rng(seed)
    samples = rng.choice(errors, size=(n_boot, len(errors)), replace=True).mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(errors.mean()), float(lo), float(hi)


def get_training_distribution(data_dir, ep):
    """Read the raw Y distribution of TDC train_val to set the property reference interval."""
    key = (str(Path(data_dir).resolve()), ep)
    if key in _TRAIN_DIST_CACHE:
        return _TRAIN_DIST_CACHE[key]

    vals = np.array([])
    try:
        from tdc.benchmark_group import admet_group
        group = admet_group(path=data_dir)
        train_val = group.get(ep)["train_val"]
        vals = train_val["Y"].values
    except Exception as e:
        raise RuntimeError(
            f"Cannot read train_val distribution for {ep}; unable to reliably divide Typical/Extreme Range: {e}") from e

    vals = pd.to_numeric(pd.Series(vals), errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        raise RuntimeError(f"Train_val labels for {ep} are empty, cannot divide property reference intervals.")

    _TRAIN_DIST_CACHE[key] = vals
    return vals


# =========================================================
# Single Pair Evaluation (adaptive to available models/molecules)
# =========================================================
def evaluate_pair(data_cache, data_dir, ep1, ep2, label, args):
    common_models = set(data_cache[ep1].keys()) & set(data_cache[ep2].keys())
    if not common_models:
        return None, None

    # Select ground-truth source: prioritize gnn_ase, otherwise the first available in REF_PRIORITY.
    ref_model = None
    for m in REF_PRIORITY:
        if m in common_models:
            ref_model = m
            break
    if ref_model is None:
        ref_model = sorted(common_models)[0]

    # Intersect common models to get the molecule set aligned across all models.
    sets = []
    for ep in (ep1, ep2):
        for m in common_models:
            sets.append(set(data_cache[ep][m]["canon_smiles"]))
    common = set.intersection(*sets)
    if not common:
        return None, None

    # Construct ground truth
    gt = pd.DataFrame({"canon_smiles": sorted(common)})
    gt["true_x"] = gt["canon_smiles"].map(
        data_cache[ep1][ref_model].set_index("canon_smiles")["y_true"]
    )
    gt["true_y"] = gt["canon_smiles"].map(
        data_cache[ep2][ref_model].set_index("canon_smiles")["y_true"]
    )
    gt = gt.dropna(subset=["true_x", "true_y"]).reset_index(drop=True)
    if gt.empty:
        return None, None

    # Reference range assignment: if at least one endpoint is out of range, classify as Extreme Range.
    train_x = get_training_distribution(data_dir, ep1)
    train_y = get_training_distribution(data_dir, ep2)
    mask_x = get_1d_extreme_mask(gt["true_x"].values, train_x, TASK_TYPES[ep1], args.lower_q, args.upper_q)
    mask_y = get_1d_extreme_mask(gt["true_y"].values, train_y, TASK_TYPES[ep2], args.lower_q, args.upper_q)
    gt["extreme_flag"] = (mask_x | mask_y).astype(int)

    print(f"  [Pair] {label}: N={len(gt)} | Typical={(gt['extreme_flag'] == 0).sum()} "
          f"| Extreme={(gt['extreme_flag'] == 1).sum()} | ref={ref_model} "
          f"| Participating models={sorted(common_models)}")

    error_results, plot_data = [], []
    for model in MODELS:
        if model not in common_models:
            print(f"        Skipping {model} (missing cache for this pair)")
            continue

        preds_x = data_cache[ep1][model].set_index("canon_smiles")["y_pred"]
        preds_y = data_cache[ep2][model].set_index("canon_smiles")["y_pred"]
        merged = gt.copy()
        merged["pred_x"] = merged["canon_smiles"].map(preds_x)
        merged["pred_y"] = merged["canon_smiles"].map(preds_y)
        merged = merged.dropna(subset=["pred_x", "pred_y"]).reset_index(drop=True)

        if merged.empty:
            print(f"        Skipping {model} (missing predictions in intersection)")
            continue

        for subgroup, extreme_value in [("Typical Range", 0), ("Extreme Range", 1)]:
            subset = merged[merged["extreme_flag"] == extreme_value]
            n_samples = len(subset)

            if n_samples == 0:
                for ep_name in (ep1, ep2):
                    metric_name = "MAE" if TASK_TYPES[ep_name] == "regression" else "Brier Score"
                    plot_data.append({
                        "Pair": label, "Endpoint": ep_name, "Subgroup": subgroup,
                        "N_Molecules": 0, "Model": model, "Metric": metric_name,
                        "Error": np.nan, "CI_Low": np.nan, "CI_High": np.nan,
                    })
                continue

            for ep_name, p_col, t_col in ((ep1, "pred_x", "true_x"), (ep2, "pred_y", "true_y")):
                metric_name = "MAE" if TASK_TYPES[ep_name] == "regression" else "Brier Score"
                err_mean, lo, hi = bootstrap_error_ci(
                    subset[t_col], subset[p_col], TASK_TYPES[ep_name],
                    n_boot=args.n_boot, seed=args.seed,
                )
                res = {
                    "Pair": label, "Endpoint": ep_name, "Model": model,
                    "Subgroup": subgroup, "N_Molecules": n_samples,
                    "Metric": metric_name, "Error": err_mean,
                    "CI_Low": lo, "CI_High": hi,
                }
                error_results.append(res)
                plot_data.append(res)

    return pd.DataFrame(error_results), plot_data


def _sanitize_filename(text):
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _export_single_bar_clusters(df, out_dir, colors):
    """
    Export EACH SIX-MODEL BAR CLUSTER as its own transparent SVG:
      one (task pair, endpoint, Typical/Extreme Range) = one SVG.
    """
    cluster_dir = Path(out_dir) / "single_bar_clusters_svg"
    cluster_dir.mkdir(parents=True, exist_ok=True)

    n_saved = 0
    for pair in df["Pair"].dropna().unique():
        pair_df = df[df["Pair"] == pair]
        for endpoint in pair_df["Endpoint"].dropna().unique():
            endpoint_df = pair_df[pair_df["Endpoint"] == endpoint]

            # Use the same vertical scale for Typical and Extreme clusters of the same endpoint.
            values = pd.to_numeric(endpoint_df["Error"], errors="coerce")
            valid = values[np.isfinite(values)]
            if valid.empty:
                continue
            ymax = max(float(valid.max()) * 1.08, 1e-8)

            for subgroup in ("Typical Range", "Extreme Range"):
                group_df = endpoint_df[endpoint_df["Subgroup"] == subgroup]
                # Always reserve the same six fixed model positions.
                heights = []
                for model in MODELS:
                    model_rows = group_df.loc[group_df["Model"] == model, "Error"]
                    value = (float(model_rows.iloc[0])
                             if len(model_rows) and pd.notna(model_rows.iloc[0])
                             else np.nan)
                    heights.append(value)

                if all(not np.isfinite(v) for v in heights):
                    continue

                # 5.49 x 1.85 in is a convenient horizontal cluster aspect.
                fig_single, ax_single = plt.subplots(figsize=(5.49, 1.85))
                fig_single.patch.set_alpha(0)
                ax_single.patch.set_alpha(0)
                ax_single.set_position([0, 0, 1, 1])

                for k, (model, height) in enumerate(zip(MODELS, heights)):
                    if not np.isfinite(height):
                        continue
                    ax_single.bar(
                        k, height, width=1.0, align="center",
                        color=colors[model], alpha=0.9,
                        edgecolor="#303746", linewidth=0.9,
                        zorder=2,
                    )

                ax_single.set_xlim(-0.5, len(MODELS) - 0.5)
                ax_single.set_ylim(0, ymax)
                ax_single.axis("off")

                suffix = "typical" if subgroup == "Typical Range" else "extreme"
                stem = f"{_sanitize_filename(pair)}__{_sanitize_filename(endpoint)}__{suffix}"
                path = cluster_dir / f"{stem}.svg"
                fig_single.savefig(
                    path, format="svg", transparent=True,
                    bbox_inches=None, pad_inches=0,
                )
                plt.close(fig_single)
                n_saved += 1

    print(f"[Separate bar clusters] {n_saved} individual SVG files -> {cluster_dir}")


# =========================================================
# Plotting (Models without data will not be shown in the legend)
# =========================================================
def plot_unified_nature_style_figure(plot_data_list, out_dir, no_text=False):
    if not plot_data_list:
        print("\n[Plot] No plotting data, skipping figure generation.")
        return

    df = pd.DataFrame(plot_data_list)
    if df.empty:
        print("\n[Plot] Dataframe is empty, skipping figure generation.")
        return

    # Models with actual errors (at least one non-NaN Error)
    present_models = [
        m for m in MODELS
        if (df["Model"] == m).any() and df.loc[df["Model"] == m, "Error"].notna().any()
    ]
    if not present_models:
        print("\n[Plot] All model Errors are NaN, skipping figure generation.")
        return

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    })

    show_text = not no_text
    pairs = df["Pair"].unique()
    n_pairs = len(pairs)
    fig, axes = plt.subplots(n_pairs, 2, figsize=(7.0, 2.65 * n_pairs), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.075, top=0.84,
                        hspace=1.00, wspace=0.34)

    # Color mapping for the six models (consistent with the ocean-berry palette)
    colors = {
        "xgboost": "#DFB48B",  # apricot / warm sand
        "maplight": "#A6B8B4",  # sage
        "scage": "#302D49",  # plum / deep violet-gray
        "molmcl": "#285C79",  # ocean blue
        "data_only": "#F1E9DD",  # cream / light ivory
        "gnn_ase": "#A34E70",  # berry red
    }

    labels_map = {
        "xgboost": "XGBoost", "maplight": "MapLight", "scage": "SCAGE",
        "molmcl": "MolMCL", "data_only": "Data-Only", "gnn_ase": "GNN-ASE",
    }
    panel_labels = "abcdefghijklmnopqrstuvwxyz"

    for i, pair in enumerate(pairs):
        pair_df = df[df["Pair"] == pair]
        endpoints = list(pair_df["Endpoint"].unique())

        # Write title directly using figure coordinates without creating auxiliary axes.
        title_y = axes[i, 0].get_position().y1 + 0.030
        if show_text:
            fig.text(
                0.5, title_y,
                "Task Pair: " + " & ".join(
                    TASK_DISPLAY_NAMES.get(t, t.replace("_", " ").title())
                    for t in pair.split("--")
                ),
                ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color="#444444",
            )

        for j in range(2):
            ax = axes[i, j]
            if j >= len(endpoints):
                ax.axis("off")
                continue

            ep = endpoints[j]
            ep_df = pair_df[pair_df["Endpoint"] == ep]
            subgroups = ["Typical Range", "Extreme Range"]
            n_typical = ep_df[ep_df["Subgroup"] == "Typical Range"]["N_Molecules"].max()
            n_extreme = ep_df[ep_df["Subgroup"] == "Extreme Range"]["N_Molecules"].max()
            n_typical = 0 if pd.isna(n_typical) else int(n_typical)
            n_extreme = 0 if pd.isna(n_extreme) else int(n_extreme)

            # Models with actual bars for this endpoint
            ep_models = [m for m in present_models if (ep_df["Model"] == m).any()]
            if not ep_models:
                ax.axis("off")
                continue

            width = 0.8 / len(ep_models)
            x = np.arange(len(subgroups))
            metric = ep_df["Metric"].iloc[0] if len(ep_df) > 0 else "Error"

            for k, model in enumerate(ep_models):
                model_df = ep_df[ep_df["Model"] == model].set_index("Subgroup")
                if model_df.empty:
                    continue
                errs_val = [model_df.loc[sg, "Error"] if sg in model_df.index else np.nan for sg in subgroups]
                los = [model_df.loc[sg, "CI_Low"] if sg in model_df.index else np.nan for sg in subgroups]
                his = [model_df.loc[sg, "CI_High"] if sg in model_df.index else np.nan for sg in subgroups]

                for idx, (ev, lo, hi) in enumerate(zip(errs_val, los, his)):
                    if np.isnan(ev):
                        continue
                    pos = x[idx] - 0.4 + (k + 0.5) * width
                    ax.bar(
                        pos, ev, width,
                        label=labels_map[model] if (i == 0 and j == 0 and idx == 0) else "",
                        color=colors[model], alpha=0.9, edgecolor="#303746", linewidth=0.5,
                    )
                    err_bars = [[max(0, ev - lo)], [max(0, hi - ev)]]
                    ax.errorbar(pos, ev, yerr=err_bars, fmt="none", ecolor="#303746",
                                capsize=1.8, capthick=0.65, linewidth=0.7)

            if show_text and n_typical == 0:
                ax.text(x[0], 0, "N/A", ha="center", va="bottom", color="red",
                        fontsize=7, fontweight="bold")
            if show_text and n_extreme == 0:
                ax.text(x[1], 0, "N/A", ha="center", va="bottom", color="red",
                        fontsize=7, fontweight="bold")

            ax.set_xticks(x)
            if show_text:
                ax.set_xticklabels(
                    [f"Typical Range\n(N={n_typical})", f"Extreme Range\n(N={n_extreme})"],
                    fontsize=7,
                )
                ax.set_title(TASK_DISPLAY_NAMES.get(ep, ep.replace("_", " ").title()),
                             fontsize=8.5, fontweight="bold", pad=7)
                ax.set_ylabel(metric, fontsize=8, fontweight="bold")
                ax.text(-0.1, 1.1, panel_labels[(i * 2 + j) % len(panel_labels)],
                        transform=ax.transAxes, fontsize=9, fontweight="bold",
                        va="top", ha="right")
            else:
                ax.set_xticklabels([])
                ax.set_title("")
                ax.set_ylabel("")
                ax.set_yticklabels([])
            ax.grid(axis="y", linestyle="--", alpha=0.3, color="gray")

    # Construct legend directly to ensure models only appearing in later task pairs are not omitted.
    if show_text:
        from matplotlib.patches import Patch
        handles = [
            Patch(facecolor=colors[m], edgecolor="#303746", linewidth=0.5, label=labels_map[m])
            for m in present_models
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                   ncol=3, fontsize=7.5, frameon=False)

    # Publication output: PDF/SVG retain independent vector paths and text.
    stem = "Cross_Property_Prediction_Reliability_All_Models"
    if not show_text:
        stem += "_no_text"

    output_files = {
        "pdf": out_dir / f"{stem}.pdf",
        "svg": out_dir / f"{stem}.svg",
        "png": out_dir / f"{stem}.png",
    }
    for fmt, path in output_files.items():
        kwargs = dict(format=fmt, bbox_inches="tight",
                      pad_inches=0.03, facecolor="white",
                      edgecolor="white")
        if fmt == "png":
            kwargs["dpi"] = 600
        fig.savefig(path, **kwargs)

    if show_text:
        _export_single_bar_clusters(df, out_dir, colors)

    plt.close(fig)
    for fmt, path in output_files.items():
        print(f"\n[Figure export: {fmt.upper()}] {path}")
    if show_text:
        print(f"   Models involved in plotting: {present_models}")
    else:
        print("   This is the no-text version for manual annotation in Visio.")


# =========================================================
# Main
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/home/user/zwh/Molecule/task_34/data")
    ap.add_argument("--cache_dir",
                    default="/home/user/zwh/Molecule/task_34/ood_mixed_consistency_complete/endpoint_prediction_cache")
    ap.add_argument("--output_dir", default="/home/user/zwh/Molecule/task_34/ood_mixed_consistency_complete")
    ap.add_argument("--lower_q", type=float, default=0.025)
    ap.add_argument("--upper_q", type=float, default=0.975)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min_overlap", type=int, default=30,
                    help="Minimum molecule overlap in a pair (max intersection among common models)")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CROSS-PROPERTY PREDICTION RELIABILITY ANALYSIS (SIX MODELS)")
    print("=" * 78)

    data_cache = load_cached_data(args.cache_dir)
    if not data_cache:
        print("\nNo valid cache available, exiting.")
        print(f"    Please confirm that <model>__<endpoint>.csv exists in the directory pointed to by --cache_dir.")
        return

    discovered_pairs = discover_pairs(data_cache, min_overlap=args.min_overlap)

    # Keep only the three specified task pairs and display them in the fixed order of SELECTED_PAIRS.
    selected_order = {frozenset(p): index for index, p in enumerate(SELECTED_PAIRS)}
    discovered_pairs = [
        p for p in discovered_pairs if frozenset((p[0], p[1])) in selected_order
    ]
    discovered_pairs.sort(key=lambda p: selected_order[frozenset((p[0], p[1]))])

    if not discovered_pairs:
        print(
            f"\nNo endpoint pairs found matching the criteria (overlap >= {args.min_overlap} and at least one common model).")
        return

    print(f"\n[Pairs] Discovered {len(discovered_pairs)} evaluable endpoint pairs:")
    for a, b, label in discovered_pairs:
        print(f"    {label}")

    all_error_results, all_plot_data = [], []
    for a, b, label in discovered_pairs:
        print(f"\n[Eval] {label}")
        res, plot_data = evaluate_pair(data_cache, args.data_dir, a, b, label, args)
        if res is None or res.empty:
            print(f"        No valid results, skipping this pair.")
            continue
        all_error_results.append(res)
        all_plot_data.extend(plot_data)

    if not all_error_results:
        print("\nNo valid results for any pair, no CSV or figures generated.")
        return

    final_error_df = pd.concat(all_error_results, ignore_index=True)
    csv_path = out / "cross_property_prediction_reliability_all_models_results.csv"
    final_error_df.to_csv(csv_path, index=False)
    print(f"\nResult CSV: {csv_path}")

    # Generate version with text
    plot_unified_nature_style_figure(all_plot_data, out, no_text=False)
    # Generate version without text for manual annotation in Visio
    plot_unified_nature_style_figure(all_plot_data, out, no_text=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
plot_logd_baseline.py
===================================================
Standalone script for evaluating and plotting the Calibrated LogD baseline (ocean-berry palette).
Refactored the left panel into a back-to-back dual bar chart and standardized decimal formatting.
"""
import argparse
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr, pearsonr, gaussian_kde
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.decomposition import PCA

import torch
from torch.utils.data import DataLoader
from rdkit import Chem
import config as cfg
from model import GNN_ASE
from data_processor import MFEFADMETDataset, pad_collate_fn

# ------------------- Configuration --------------------
PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "figure5_output" / "solubility_transfer_probe"
CHECKPOINT_DIR = PROJECT_DIR / "result_review"
CACHE_FILE = "cached_admet_22_with_fp.pt"
SEEDS = (1, 2, 3, 4, 5)
FOLDS = (1, 2, 3, 4, 5)
BATCH_SIZE = 48
DEVICE = "auto"
DPI = 400
N_BOOTSTRAP = 1200
FORCE_RECOMPUTE = False
# Transfer probe: Solubility-trained checkpoints, Lipophilicity LogD labels.
# This is NOT a no-LogD-supervision experiment if the source model had LogD auxiliary labels.
MODEL_TASK = "lipophilicity_astrazeneca"
LABEL_TASK = "lipophilicity_astrazeneca"

SEED_CACHE_SCHEMA = "GNNASE_solubility_weights_lipo_labels_5D_v1"
CACHE_SCHEMA = "GNNASE_Figure5_true_transfer_v3"
SELECTED_SEED_PATHS = {"lipophilicity_astrazeneca": ("Water", "Lipid")}

# Figure 6-consistent ocean-berry color palette
SAGE, TEAL, PLUM, BRICK, RUST, APRICOT, CREAM, WHITE = (
    "#A6B8B4", "#285C79", "#302D49", "#A34E70",
    "#C08755", "#DFB48B", "#F1E9DD", "#FFFFFF"
)

TASKS = [{
    "name": LABEL_TASK,
    "positive": "High", "negative": "Low",
    "kind": "regression",
    "reference": "Water",
    "pairs": [("Water", "Lipid")],
}]
ENV_INDEX = {"Water": cfg.ENV_WATER, "Lipid": cfg.ENV_LIPO}


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.4, "axes.titlesize": 9, "axes.labelsize": 8, "axes.linewidth": 0.72,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 3, "xtick.major.width": 0.65,
        "ytick.major.width": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
    })


def canonicalize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is not None:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return str(smiles)


def local_csv_path(task, split):
    for path in [PROJECT_DIR / "admet_group" / task / f"{split}.csv",
                 PROJECT_DIR.parent / "admet_group" / task / f"{split}.csv",
                 PROJECT_DIR / "data" / "admet_group" / task / f"{split}.csv"]:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot find {task}/{split}.csv")


def load_local_csv(path):
    frame = pd.read_csv(path).rename(columns={"smiles": "Drug", "label": "Y"})
    frame["Y"] = pd.to_numeric(frame["Y"], errors="coerce")
    return frame.loc[frame["Y"].notna()].copy()


def master_cache_path():
    for path in [PROJECT_DIR / "admet_group" / CACHE_FILE, PROJECT_DIR.parent / "admet_group" / CACHE_FILE,
                 PROJECT_DIR / "data" / CACHE_FILE, PROJECT_DIR.parent / "data" / CACHE_FILE, PROJECT_DIR / CACHE_FILE]:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot locate {CACHE_FILE}")


def load_master_cache():
    path = master_cache_path()
    payload = torch.load(path, weights_only=False, map_location="cpu")
    frame = payload[0] if isinstance(payload, (tuple, list)) else payload
    frame = frame.copy()
    smiles_col = "smiles" if "smiles" in frame.columns else "SMILES"
    if "canon_smiles" not in frame.columns:
        frame["canon_smiles"] = frame[smiles_col].map(canonicalize_smiles)
    frame = frame.drop_duplicates("canon_smiles", keep="first")
    if "Y" in frame.columns:
        frame = frame.drop(columns="Y")
    return frame, path


def build_task_test_dataframe(task, master, audit_dir=None):
    test_path = local_csv_path(task["name"], "test")
    test_df = load_local_csv(test_path)
    test_df["canon_smiles"] = test_df["Drug"].map(canonicalize_smiles)
    joined = test_df[["canon_smiles", "Y"]].merge(master, on="canon_smiles", how="inner", validate="many_to_one",
                                                  sort=False).reset_index(drop=True)
    joined = joined.drop_duplicates(subset=["canon_smiles", "Y"], keep="first").reset_index(drop=True)

    train_path = local_csv_path(task["name"], "train_val")
    train = load_local_csv(train_path)
    y_train = train["Y"].to_numpy(float)
    q30, q70 = np.percentile(y_train, [30, 70])
    y_test = joined["Y"].to_numpy(float)

    joined["Cohort"] = np.where(y_test >= q70, task["positive"], np.where(y_test <= q30, task["negative"], "Neutral"))
    return joined.loc[joined["Cohort"] != "Neutral"].reset_index(drop=True), [test_path, train_path]


def checkpoint_paths(task_name):
    paths = []
    for seed in SEEDS:
        for fold in FOLDS:
            path = CHECKPOINT_DIR / task_name / f"best_seed{seed}_fold{fold}.pt"
            if not path.is_file():
                alt = PROJECT_DIR / "checkpoints" / task_name / path.name
                if alt.is_file():
                    path = alt
                else:
                    raise FileNotFoundError(f"Missing trained checkpoint: {path}")
            paths.append(path)
    return paths


def infer_num_layers(state):
    ids = [int(m.group(1)) for key in state if (m := re.search(r"convs\.(\d+)\.", key)) is not None]
    return max(ids) + 1 if ids else 3


def build_checkpoint_model(state, test_df, device):
    env = state.get("environment_embeddings")
    model = GNN_ASE(num_atom_features=int(test_df.iloc[0]["atom_features"].shape[1]), hidden_dim=int(env.shape[1]),
                    num_layers=infer_num_layers(state), num_environments=int(env.shape[0]),
                    task_to_env_map=cfg.TASK_MAP, task_types=cfg.TASK_TYPES,
                    encoder_type=cfg.ModelConfig.ENCODER_TYPE).to(device)
    return model


def strictly_load_checkpoint_with_legacy_scales(model, state, checkpoint_path):
    model_keys = set(model.state_dict())
    ckpt_keys = set(state)
    unexpected = sorted(ckpt_keys - model_keys)
    pat = re.compile(r"heads\.(\d+)\.energy_scale$")
    for key in unexpected:
        i = int(pat.fullmatch(key).group(1))
        head = model.heads[i]
        head.register_parameter("energy_scale", torch.nn.Parameter(
            torch.empty_like(state[key], device=next(model.parameters()).device)))
    model.load_state_dict(state, strict=True)
    return model


def detect_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else torch.device(DEVICE)


@torch.no_grad()
def _infer_model_full(model, loader, n_expected, device, need_descriptors=False):
    model.eval()
    transfer_chunks, descriptor_chunks, scale_sources = [], [], set()
    for inputs, _, _ in loader:
        geo = (inputs["painn_data"][0].to(device), inputs["painn_data"][1].to(device))
        gin = tuple(v.to(device) for v in inputs["gin_data"])
        fp = inputs.get("fp")
        fp = fp.to(device) if fp is not None else None
        out = model(geo, gin, fp)
        raw = out["transfer_matrix"]

        scale = out.get("energy_scales", None)
        if scale is not None:
            source = "output.energy_scales"
        elif hasattr(model, "energy_scaler"):
            scale = model.energy_scaler(out["mol_feat"])
            source = "model.energy_scaler"
        else:
            scale = torch.ones(raw.shape[0], dtype=raw.dtype, device=raw.device)
            source = "unscaled"
        scale_sources.add(source)
        vals = raw * scale.reshape(-1)[:, None, None]
        transfer_chunks.append(vals.detach().cpu().numpy().astype(np.float64))
        if need_descriptors:
            descriptor_chunks.append(out["static_descriptors"].detach().cpu().numpy().astype(np.float64))

    return np.concatenate(transfer_chunks, axis=0), (
        np.concatenate(descriptor_chunks, axis=0) if need_descriptors else None), next(iter(scale_sources))


def _seed_cache_path(cache_dir, task):
    return cache_dir / (MODEL_TASK + "__" + task["name"] + "_5D_transfer_v1.npz")


def _seed_cache_read(cache_path, task):
    with np.load(cache_path, allow_pickle=False) as z:
        required = {"schema", "model_task", "label_task", "train_5d_per_seed",
                    "test_5d_per_seed", "train_logd_per_seed",
                    "full_logd_per_seed", "train_y", "full_y"}
        if not required.issubset(z.files):
            raise RuntimeError("Old/incomplete cache: rerun with --recompute")
        if (str(z["schema"].item()) != SEED_CACHE_SCHEMA or
                str(z["model_task"].item()) != MODEL_TASK or
                str(z["label_task"].item()) != task["name"]):
            raise RuntimeError("Cached task/protocol mismatch: rerun with --recompute")
        out = {k: z[k].copy() for k in z.files
               if k not in ("schema", "task_name", "path_start", "path_end",
                            "model_task", "label_task")}
        out["scale_source"] = str(z["scale_source"].item())
    return out


def _canonical_unique_labels(task, split, out_dir):
    path = local_csv_path(task["name"], split)
    df = load_local_csv(path).copy()
    df["canon_smiles"] = df["Drug"].map(canonicalize_smiles)
    df = df.drop_duplicates(["canon_smiles", "Y"], keep="first").copy()
    duplicate_labels = df.groupby("canon_smiles")["Y"].nunique(dropna=False)
    ambiguous = set(duplicate_labels[duplicate_labels > 1].index.astype(str))
    if ambiguous:
        df = df.loc[~df["canon_smiles"].isin(ambiguous)].copy()
    return df[["canon_smiles", "Y"]].reset_index(drop=True)


def _features_for_labels(labels, master):
    return labels.merge(master, on="canon_smiles", how="inner", validate="one_to_one", sort=False).reset_index(
        drop=True)


def _compute_seed_level_logd(task, cache_dir, out_dir, master):
    extreme, _ = build_task_test_dataframe(task, master, audit_dir=Path(out_dir) / "qc")
    full_labels = _canonical_unique_labels(task, "test", out_dir)
    full = _features_for_labels(full_labels, master)

    train_raw = load_local_csv(local_csv_path(task["name"], "train_val"))
    q30, q70 = np.percentile(train_raw["Y"].to_numpy(float), [30, 70])
    full["Cohort"] = np.where(full["Y"].to_numpy(float) >= q70, task["positive"],
                              np.where(full["Y"].to_numpy(float) <= q30, task["negative"], "Neutral"))
    train_labels = _canonical_unique_labels(task, "train_val", out_dir)
    train = _features_for_labels(train_labels, master)

    full_loader = DataLoader(MFEFADMETDataset(full, []), batch_size=BATCH_SIZE, shuffle=False,
                             collate_fn=pad_collate_fn, drop_last=False)
    train_loader = DataLoader(MFEFADMETDataset(train, []), batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=pad_collate_fn, drop_last=False)

    device = detect_device()
    checkpoints = checkpoint_paths(MODEL_TASK)
    start, end = SELECTED_SEED_PATHS[task["name"]]
    i, j = ENV_INDEX[start], ENV_INDEX[end]

    per_seed_ext, per_seed_logd, per_seed_train_logd, per_seed_test_desc, per_seed_train_desc = [], [], [], [], []
    ensemble_ext = None
    sources = set()

    idx_map = {s: idx for idx, s in enumerate(full["canon_smiles"].astype(str).tolist())}
    indices = np.asarray([idx_map[s] for s in extreme["canon_smiles"].astype(str).tolist()], dtype=int)

    for seed_idx in range(len(SEEDS)):
        fold_tm, fold_train_tm, fold_test_d, fold_train_d = None, None, None, None
        for fold_idx in range(len(FOLDS)):
            path = checkpoints[seed_idx * len(FOLDS) + fold_idx]
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload)
            model = build_checkpoint_model(state, full, device)
            strictly_load_checkpoint_with_legacy_scales(model, state, path)

            tm, test_d, source = _infer_model_full(model, full_loader, len(full), device, need_descriptors=True)
            sources.add(source)
            fold_tm = tm if fold_tm is None else fold_tm + tm

            train_tm, train_d, _ = _infer_model_full(model, train_loader, len(train), device, need_descriptors=True)
            fold_train_tm = train_tm if fold_train_tm is None else fold_train_tm + train_tm
            fold_test_d = test_d if fold_test_d is None else fold_test_d + test_d
            fold_train_d = train_d if fold_train_d is None else fold_train_d + train_d

        seed_tm = fold_tm / len(FOLDS)
        seed_train_tm = fold_train_tm / len(FOLDS)
        if ensemble_ext is None:
            ensemble_ext = np.zeros((len(extreme), seed_tm.shape[1], seed_tm.shape[2]), dtype=np.float64)
        ensemble_ext += seed_tm[indices] / len(SEEDS)

        per_seed_ext.append(seed_tm[indices, i, j])
        per_seed_logd.append(seed_tm[:, i, j])
        per_seed_train_logd.append(seed_train_tm[:, i, j])
        per_seed_test_desc.append(fold_test_d / len(FOLDS))
        per_seed_train_desc.append(fold_train_d / len(FOLDS))

    scale_source = next(iter(sources))
    seed_cache = {
        "seed_ids": np.asarray(SEEDS, dtype=np.int32), "folds_each": np.full(len(SEEDS), len(FOLDS), dtype=np.int32),
        "ext_smiles": extreme["canon_smiles"].to_numpy(str), "ext_cohort": extreme["Cohort"].to_numpy(str),
        "selected_extreme_per_seed": np.column_stack(per_seed_ext), "ensemble_extreme_tm": ensemble_ext,
        "scale_source": scale_source, "pc1_enabled": np.asarray(True),
        "full_smiles": full["canon_smiles"].to_numpy(str), "full_y": full["Y"].to_numpy(float),
        "train_y": train["Y"].to_numpy(float), "train_smiles": train["canon_smiles"].to_numpy(str),
        "full_logd_per_seed": np.column_stack(per_seed_logd),
        "train_logd_per_seed": np.column_stack(per_seed_train_logd),
        "test_5d_per_seed": np.stack(per_seed_test_desc, axis=1),
        "train_5d_per_seed": np.stack(per_seed_train_desc, axis=1),
    }
    fn = _seed_cache_path(cache_dir, task)
    np.savez_compressed(fn, schema=SEED_CACHE_SCHEMA, task_name=task["name"], model_task=MODEL_TASK,
                        label_task=task["name"], path_start=start, path_end=end,
                        **seed_cache)
    return seed_cache


def _rdkit_two_descriptors(smiles):
    from rdkit.Chem import Descriptors
    logp = np.zeros(len(smiles), dtype=np.float64)
    mr = np.zeros(len(smiles), dtype=np.float64)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(text))
        logp[i] = float(Descriptors.MolLogP(mol))
        mr[i] = float(Descriptors.MolMR(mol))
    return logp, mr


def _rmse(y, p):
    return float(np.sqrt(np.mean(np.square(np.asarray(y, dtype=float) - np.asarray(p, dtype=float)))))


def _calibrated_logd_results(seed_cache, n_boot=1200):
    train_smiles = np.asarray(seed_cache["train_smiles"], dtype=str)
    test_smiles = np.asarray(seed_cache["full_smiles"], dtype=str)
    ytr = np.asarray(seed_cache["train_y"], dtype=np.float64)
    yte = np.asarray(seed_cache["full_y"], dtype=np.float64)
    train_E_seed = np.asarray(seed_cache["train_logd_per_seed"], dtype=np.float64)
    test_E_seed = np.asarray(seed_cache["full_logd_per_seed"], dtype=np.float64)

    gnn_train = train_E_seed.mean(axis=1)
    gnn_test = test_E_seed.mean(axis=1)

    train_logp, train_mr = _rdkit_two_descriptors(train_smiles)
    test_logp, test_mr = _rdkit_two_descriptors(test_smiles)

    methods_train = {"GNN-ASE ΔE (W→L)": gnn_train, "RDKit MolLogP": train_logp, "RDKit MolMR": train_mr}
    methods_test = {"GNN-ASE ΔE (W→L)": gnn_test, "RDKit MolLogP": test_logp, "RDKit MolMR": test_mr}

    if bool(seed_cache["pc1_enabled"].item()):
        train_desc = np.asarray(seed_cache["train_5d_per_seed"], dtype=np.float64).mean(axis=1)
        test_desc = np.asarray(seed_cache["test_5d_per_seed"], dtype=np.float64).mean(axis=1)
        pca = PCA(n_components=1, svd_solver="full")
        methods_train["5D descriptors PC1"] = pca.fit_transform(train_desc).reshape(-1)
        methods_test["5D descriptors PC1"] = pca.transform(test_desc).reshape(-1)

    # Full 5D learned-descriptor linear probe (not just unsupervised PC1).
    train_desc = np.asarray(seed_cache["train_5d_per_seed"], dtype=np.float64).mean(axis=1)
    test_desc = np.asarray(seed_cache["test_5d_per_seed"], dtype=np.float64).mean(axis=1)
    if train_desc.shape != (len(ytr), 5) or test_desc.shape != (len(yte), 5):
        raise ValueError(f"Unexpected descriptor shapes: {train_desc.shape}, {test_desc.shape}")
    methods_train["5D descriptors Linear"] = train_desc
    methods_test["5D descriptors Linear"] = test_desc

    order = list(methods_train.keys())
    predictions = {}
    coeff_rows = []
    for name in order:
        x_train = np.asarray(methods_train[name], dtype=float)
        x_test = np.asarray(methods_test[name], dtype=float)
        if x_train.ndim == 1:
            x_train, x_test = x_train.reshape(-1, 1), x_test.reshape(-1, 1)
        estimator = (make_pipeline(StandardScaler(), LinearRegression())
                     if name == "5D descriptors Linear" else LinearRegression())
        estimator.fit(x_train, ytr)
        predictions[name] = np.asarray(estimator.predict(x_test), dtype=float)
        fitted_lr = (estimator.named_steps["linearregression"]
                     if name == "5D descriptors Linear" else estimator)
        coeff_rows.append({
            "method": name, "n_input_features": x_train.shape[1],
            "linear_coef": ";".join(f"{v:.12g}" for v in np.ravel(fitted_lr.coef_)),
            "linear_intercept": float(fitted_lr.intercept_),
            "fit_n_trainval": int(len(ytr)), "eval_n_test": int(len(yte)),
            "fit_scope": "LogD train/validation only",
            "feature_scaling": ("train-fitted StandardScaler"
                                if name == "5D descriptors Linear" else "none"),
            "checkpoint_task": MODEL_TASK, "label_task": LABEL_TASK,
        })

    rng = np.random.default_rng(20261117)
    metric_names = ("Pearson_r", "Spearman_rho", "R2", "RMSE", "MAE")
    boot = {name: {k: np.empty(n_boot, dtype=float) for k in metric_names} for name in order}
    for b in range(n_boot):
        idx = rng.integers(0, len(yte), len(yte))
        yy = yte[idx]
        for name in order:
            pp = predictions[name][idx]
            if np.std(yy) > 1e-12 and np.std(pp) > 1e-12:
                boot[name]["Pearson_r"][b] = float(pearsonr(yy, pp).statistic)
                boot[name]["Spearman_rho"][b] = float(spearmanr(yy, pp).statistic)
                boot[name]["R2"][b] = float(r2_score(yy, pp))
            else:
                boot[name]["Pearson_r"][b] = np.nan
                boot[name]["Spearman_rho"][b] = np.nan
                boot[name]["R2"][b] = np.nan
            boot[name]["RMSE"][b] = _rmse(yy, pp)
            boot[name]["MAE"][b] = float(mean_absolute_error(yy, pp))

    rows = []
    for name in order:
        pred = predictions[name]
        pear = float(pearsonr(yte, pred).statistic)
        rho = float(spearmanr(yte, pred).statistic)
        r2 = float(r2_score(yte, pred))
        rmse = _rmse(yte, pred)
        mae = float(mean_absolute_error(yte, pred))
        row = {"method": name, "n_test": int(len(yte)), "pearson_r": pear, "spearman_rho": rho,
               "spearman_rho_abs": abs(rho), "r2_test": r2, "rmse_test": rmse, "mae_test": mae}
        for metric, exact in [("Pearson_r", pear), ("Spearman_rho", rho), ("R2", r2), ("RMSE", rmse), ("MAE", mae)]:
            lo, hi = np.nanquantile(boot[name][metric], [0.025, 0.975])
            row[f"{metric}_ci95_low"] = float(lo)
            row[f"{metric}_ci95_high"] = float(hi)
        abs_lo, abs_hi = np.nanquantile(np.abs(boot[name]["Spearman_rho"]), [0.025, 0.975])
        row["abs_rho_ci95_low"] = float(abs_lo)
        row["abs_rho_ci95_high"] = float(abs_hi)
        rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(coeff_rows), yte, predictions


def draw_logd_raw_baselines(summary, predictions, y, annotated=True):
    apply_style()
    ordered_methods = [m for m in ["GNN-ASE ΔE (W→L)", "5D descriptors Linear", "5D descriptors PC1", "RDKit MolLogP",
                                   "RDKit MolMR"] if m in list(summary["method"])]
    summary = summary.set_index("method").loc[ordered_methods].reset_index()

    fig = plt.figure(figsize=(16.5, 5.6), facecolor=WHITE)

    # 1. Back-to-back dual bar chart layout
    ax_l = fig.add_axes([0.15, 0.19, 0.15, 0.68])
    ax_r = fig.add_axes([0.30, 0.19, 0.15, 0.68], sharey=ax_l)

    yloc = np.arange(len(summary))

    # Emphasize the full GNN representation in berry red; baselines
    # use ocean blue, sage and ochre from the same seven-color palette.
    bar_colors = {
        "GNN-ASE ΔE (W→L)": BRICK,
        "RDKit MolLogP": TEAL,
        "RDKit MolMR": SAGE,
        "5D descriptors PC1": RUST,
        "5D descriptors Linear": PLUM,
    }
    display_names = {
        "GNN-ASE ΔE (W→L)": "GNN-ASE ΔE",
        "RDKit MolLogP": "RDKit MolLogP",
        "RDKit MolMR": "RDKit MolMR",
        "5D descriptors PC1": "5D descriptors PC1",
        "5D descriptors Linear": "5D descriptors (5D LR)",
    }

    # --- Left subplot (Inverted axis) ---
    ax_l.set_yticks(yloc)
    ax_l.set_ylim(len(summary) - 0.5, -0.5)
    ax_l.set_xlim(summary["abs_rho_ci95_high"].max() * 1.25, 0)

    if annotated:
        ax_l.set_yticklabels([display_names[n] for n in summary["method"]], fontsize=10.5, color=PLUM)
        ax_l.get_yticklabels()[0].set_fontweight("bold")
        ax_l.set_xlabel("Calibrated |Spearman ρ|", fontsize=10, color=PLUM, labelpad=8)
        ax_l.set_title("Calibrated Rank Correlation", fontsize=11.5, color=PLUM, pad=12)
    else:
        ax_l.set_yticklabels([])
        ax_l.set_xlabel("")
        ax_l.set_title("")

    # --- Right subplot (Standard axis) ---
    ax_r.set_ylim(len(summary) - 0.5, -0.5)
    ax_r.set_xlim(0, summary["RMSE_ci95_high"].max() * 1.25)

    if annotated:
        ax_r.set_xlabel("Test RMSE (logD)", fontsize=10, color=PLUM, labelpad=8)
        ax_r.set_title("Calibrated Prediction Error", fontsize=11.5, color=PLUM, pad=12)
    else:
        ax_r.set_xlabel("")
        ax_r.set_title("")

    # --- Styling ---
    for ax in (ax_l, ax_r):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=SAGE, alpha=0.40, ls=(0, (2.0, 4.0)), lw=0.8)
        ax.tick_params(axis="x", colors=PLUM, labelsize=9)
        ax.tick_params(axis="y", length=0)

    # Configure spines for the "back-to-back" effect
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["left"].set_color(PLUM)
    ax_l.spines["left"].set_linewidth(0.8)
    ax_l.spines["right"].set_visible(False)
    ax_l.spines["bottom"].set_color(PLUM)
    ax_l.spines["bottom"].set_linewidth(0.8)

    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_color(PLUM)
    ax_r.spines["left"].set_linewidth(0.8)
    ax_r.spines["right"].set_color(PLUM)
    ax_r.spines["right"].set_linewidth(0.8)
    ax_r.spines["bottom"].set_color(PLUM)
    ax_r.spines["bottom"].set_linewidth(0.8)

    ax_r.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)

    mean_rho = summary["spearman_rho_abs"].mean()
    mean_rmse = summary["rmse_test"].mean()
    ax_l.axvline(mean_rho, color=SAGE, ls=":", lw=1.2, alpha=0.8)
    ax_r.axvline(mean_rmse, color=SAGE, ls=":", lw=1.2, alpha=0.8)

    if annotated:
        ax_l.text(mean_rho, 1.02, f"Mean {mean_rho:.3f}", color=SAGE, fontsize=9, ha="center", va="bottom",
                  transform=ax_l.get_xaxis_transform())
        ax_r.text(mean_rmse, 1.02, f"Mean {mean_rmse:.3f}", color=SAGE, fontsize=9, ha="center", va="bottom",
                  transform=ax_r.get_xaxis_transform())

    # --- Plotting ---
    for i, row in summary.iterrows():
        name = row["method"]
        corr = float(row["spearman_rho_abs"])
        rmse = float(row["rmse_test"])
        a, b = float(row["abs_rho_ci95_low"]), float(row["abs_rho_ci95_high"])
        c, d = float(row["RMSE_ci95_low"]), float(row["RMSE_ci95_high"])

        ax_l.barh(i, corr, height=0.55, color=bar_colors[name], alpha=0.86, edgecolor=PLUM, linewidth=0.7)
        ax_l.hlines(i, a, b, colors=PLUM, lw=1.0)
        ax_l.vlines([a, b], i - 0.15, i + 0.15, colors=PLUM, lw=0.95)

        ax_r.barh(i, rmse, height=0.55, color=bar_colors[name], alpha=0.86, edgecolor=PLUM, linewidth=0.7)
        ax_r.hlines(i, c, d, colors=PLUM, lw=1.0)
        ax_r.vlines([c, d], i - 0.15, i + 0.15, colors=PLUM, lw=0.95)

        if annotated:
            ax_l.text(min(corr, a) - 0.04, i, f"{corr:.3f}", color=PLUM, fontsize=9.5, va="center", ha="right")
            ax_r.text(max(rmse, d) + 0.04, i, f"{rmse:.3f}", color=PLUM, fontsize=9.5, va="center")

    # 2. Integrated scatter plot
    ax_scatter = fig.add_axes([0.65, 0.19, 0.22, 0.68])

    x = np.asarray(predictions["GNN-ASE ΔE (W→L)"], dtype=float)
    y = np.asarray(y, dtype=float)
    xy = np.vstack((x, y))
    try:
        dens = gaussian_kde(xy)(xy)
        vlo, vhi = np.quantile(dens, [.02, .97])
        z = np.clip((dens - vlo) / max(vhi - vlo, 1e-12), 0, 1)
    except Exception:
        z = np.full(len(x), .50)

    density_cmap = LinearSegmentedColormap.from_list(
        "LogD_density_ocean_berry",
        [(0.00, TEAL), (0.36, SAGE), (0.50, CREAM), (0.64, APRICOT), (0.80, BRICK), (1.00, PLUM)],
        N=512,
    )
    drawing_order = np.argsort(z)
    ax_scatter.scatter(x[drawing_order], y[drawing_order], c=z[drawing_order], cmap=density_cmap, vmin=0, vmax=1,
                       s=14.0, alpha=0.84, edgecolors="none")

    extent = np.concatenate((x, y))
    pad = max(.18, .04 * float(np.ptp(extent)))
    lo = float(extent.min()) - pad
    hi = float(extent.max()) + pad
    ax_scatter.plot([lo, hi], [lo, hi], color=BRICK, ls=(0, (4, 3)), lw=1.6)

    ax_scatter.set_xlim(lo, hi)
    ax_scatter.set_ylim(lo, hi)
    ax_scatter.set_aspect("equal", adjustable="box")
    ax_scatter.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_scatter.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_scatter.set_axisbelow(True)
    ax_scatter.grid(color=SAGE, ls='--', lw=0.8, alpha=0.6)

    for side in ("top", "right", "left", "bottom"):
        ax_scatter.spines[side].set_visible(True)
        ax_scatter.spines[side].set_color(PLUM)
        ax_scatter.spines[side].set_linewidth(0.8)

    if annotated:
        ax_scatter.tick_params(axis="both", length=3.0, colors=PLUM, labelsize=9)
        ax_scatter.set_xlabel("Calibrated ΔE prediction (logD₇.₄)", fontsize=10, color=PLUM, labelpad=8)
        ax_scatter.set_ylabel("Experimental logD₇.₄", fontsize=10, color=PLUM, labelpad=8)
        ax_scatter.set_title("Calibrated LogD Test Parity", color=PLUM, fontsize=11.5, pad=12)

        gnn = summary.set_index("method").loc["GNN-ASE ΔE (W→L)"]

        def f(val):
            return f"{val:.3f}"

        box = (
            f"N = {int(gnn['n_test'])}\n"
            f"Pearson r: {f(gnn['pearson_r'])} [{f(gnn['Pearson_r_ci95_low'])}, {f(gnn['Pearson_r_ci95_high'])}]\n"
            f"Spearman ρ: {f(gnn['spearman_rho'])} [{f(gnn['Spearman_rho_ci95_low'])}, {f(gnn['Spearman_rho_ci95_high'])}]\n"
            f"R²: {f(gnn['r2_test'])} [{f(gnn['R2_ci95_low'])}, {f(gnn['R2_ci95_high'])}]\n"
            f"RMSE: {f(gnn['rmse_test'])} [{f(gnn['RMSE_ci95_low'])}, {f(gnn['RMSE_ci95_high'])}]\n"
            f"MAE: {f(gnn['mae_test'])} [{f(gnn['MAE_ci95_low'])}, {f(gnn['MAE_ci95_high'])}]"
        )
        ax_scatter.text(0.04, 0.96, box, transform=ax_scatter.transAxes, ha="left", va="top",
                        fontsize=8.5, linespacing=1.4, color=PLUM,
                        bbox=dict(boxstyle="round,pad=0.4", facecolor=WHITE, edgecolor=PLUM, lw=0.65, alpha=0.96))
    else:
        ax_scatter.set_xlabel("")
        ax_scatter.set_ylabel("")
        ax_scatter.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)

    return fig


def write_overlap_audit(out_dir):
    """Document observable dataset overlap; checkpoint's actual label exposure is not auditable here."""
    label_train = _canonical_unique_labels(TASKS[0], "train_val", out_dir)
    label_test = _canonical_unique_labels(TASKS[0], "test", out_dir)
    tr = set(label_train["canon_smiles"].astype(str))
    te = set(label_test["canon_smiles"].astype(str))
    src_train = _canonical_unique_labels({"name": MODEL_TASK}, "train_val", out_dir)
    src_test = _canonical_unique_labels({"name": MODEL_TASK}, "test", out_dir)
    src_tr = set(src_train["canon_smiles"].astype(str))
    src_te = set(src_test["canon_smiles"].astype(str))
    rows = [
        {"comparison": "LogD test vs LogD train/validation", "n_overlap": len(te & tr), "n_logd_test": len(te)},
        {"comparison": "LogD test vs Solubility train/validation", "n_overlap": len(te & src_tr),
         "n_logd_test": len(te)},
        {"comparison": "LogD test vs Solubility test", "n_overlap": len(te & src_te), "n_logd_test": len(te)},
    ]
    pd.DataFrame(rows).to_csv(out_dir / "LogD_dataset_overlap_audit.csv", index=False)

    print("Dataset identity overlap audit:")
    for row in rows:
        print(f"  {row['comparison']}: {row['n_overlap']}/{row['n_logd_test']}")

    if te & tr:
        raise RuntimeError("LogD label train/test identity overlap detected. Audit the source CSVs.")
    print("WARNING: The above overlaps do not establish whether the saved Solubility models")
    print("         saw LogD TEST LABELS through auxiliary/background training. Verify training")
    print("         data exclusion in the original training run before publication.")


def main():
    parser = argparse.ArgumentParser(description="Calibrated held-out-test LogD validation.")
    parser.add_argument("--replot_only", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--out_dir", default=str(OUT_DIR))
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args()

    global FORCE_RECOMPUTE
    FORCE_RECOMPUTE = args.recompute
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    write_overlap_audit(out)

    task = TASKS[0]
    print(f"Checkpoint task: {MODEL_TASK} | LogD label task: {LABEL_TASK}")
    print("NOTE: Auxiliary Lipophilicity supervision may exist in the Solubility checkpoints;")
    print("      this is a cross-task probe, not proof of label-free representation learning.")
    print(f"\n===== CALIBRATED LOGD: {task['name']} =====", flush=True)

    path = _seed_cache_path(cache_dir, task)
    if not args.recompute and path.is_file():
        seed_cache = _seed_cache_read(path, task)
        print("  Reusing verified per-seed model cache.")
    else:
        master, _ = load_master_cache()
        seed_cache = _compute_seed_level_logd(task, cache_dir, out, master)

    summary, coeffs, y, predictions = _calibrated_logd_results(seed_cache, n_boot=N_BOOTSTRAP)
    summary.to_csv(out / "LogD_calibrated_baseline_summary.csv", index=False)
    coeffs.to_csv(out / "LogD_linear_probe_coefficients.csv", index=False)
    print(summary[["method", "n_test", "spearman_rho", "rmse_test", "mae_test"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    for annotated, stem in [(True, "LogD_calibrated_mirrorbars_labeled"), (False, "LogD_calibrated_mirrorbars_notext")]:
        fig = draw_logd_raw_baselines(summary, predictions, y, annotated)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(out / f"{stem}.{ext}", dpi=args.dpi, facecolor="white")
        plt.close(fig)
        print("  Exported:", stem, "PNG/PDF/SVG")


if __name__ == "__main__":
    main()
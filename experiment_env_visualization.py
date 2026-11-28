# -*- coding: utf-8 -*-
"""
GNN-ASE Figure 5 | Environment responses and five-seed robustness
==================================================================

This is the Figure 5 ENVIRONMENT visualization script ONLY.
It does NOT train LogD calibrators, evaluate LogD baselines, or plot
LogD parity/scatter/bar charts. Standalone calibrated LogD evaluation
belongs in experiment_LogD_ocean_berry.py.

Three original Figure 5 experiments are preserved:
  a) Lipophilicity (logD): reference Water, signed W->L seed contrast.
  b) Microsomal clearance: reference Blood, signed B->Met contrast.
  c) hERG: reference Blood, signed B->Toxicity contrast.

For each task:
  - RADAR: original two-cohort mean |r_m DeltaE| with sqrt radial display
    and numerical ring labels in original transfer-surrogate model units.
  - UPPER RIGHT: signed cohort contrast for five independently trained
    seeds, each averaged across five folds (mean +/- sample seed SD).
  - BOTTOM: original molecule-level signed split violins and within-task
    BH-adjusted Mann-Whitney q-value stars.
  - Per-molecule model transfer surrogates are learned quantities,
    not experimentally calibrated physical free energies.

Caching:
  - New environment-only cache filename:
      <task>_five_seed_env_only.npz (schema v3)
  - Can READ preexisting v1/v2 five-seed cache files for --replot_only,
    including v2 caches carrying extra LogD fields.
  - NEVER writes or overwrites the separate LogD-specific seed cache
      <task>_five_seed_selected_path.npz.
  - Model inference is restricted to the extreme cohorts used in Figure 5;
    NO redundant LogD train/validation forward passes.

Usage:
    python experiment_env_visualization.py
    python experiment_env_visualization.py --replot_only

Output:
    figure5_output/Figure5_sqrtRadar_annotated_labeled.png/.pdf/.svg
    figure5_output/Figure5_sqrtRadar_annotated_notext.png/.pdf/.svg
    Numeric audit CSVs and model-level five-seed summary CSVs.
    NO LogD calibration plots, no LogD parity plots.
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
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import mannwhitneyu
import seaborn as sns

# First-party project modules, already present in task_34.
import torch
from torch.utils.data import DataLoader
from rdkit import Chem
import config as cfg
from model import GNN_ASE
from data_processor import MFEFADMETDataset, pad_collate_fn

warnings.filterwarnings("ignore")

# ------------------- PyCharm settings: edit only here --------------------
PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "figure5_output"
CHECKPOINT_DIR = PROJECT_DIR / "result_review"
CACHE_FILE = "cached_admet_22_with_fp.pt"
SEEDS = (1, 2, 3, 4, 5)
FOLDS = (1, 2, 3, 4, 5)
BATCH_SIZE = 48
DEVICE = "auto"
DPI = 400
N_BOOTSTRAP = 1200
FORCE_RECOMPUTE = False
SAVE_SEPARATE_PANELS = False

RADAR_RADIUS_MODE = "sqrt"
SHOW_VIOLIN_TOP_STATS = True
PANEL_WIDTH_INCHES = 16.2
PANEL_HEIGHT_INCHES = 8.1

SEED_CACHE_SCHEMA = "GNNASE_Figure5_selected_path_seed5_v3_env_only"
SELECTED_SEED_PATHS = {
    "lipophilicity_astrazeneca": ("Water", "Lipid"),
    "clearance_microsome_az": ("Blood", "Metabolism"),
    "herg": ("Blood", "Toxicity"),
}
CACHE_SCHEMA = "GNNASE_Figure5_true_transfer_v3"

# Ocean-berry palette: shared with Figure 6 and standalone LogD
SAGE = "#A6B8B4"
TEAL = "#285C79"
PLUM = "#302D49"
BRICK = "#A34E70"
RUST = "#C08755"
APRICOT = "#DFB48B"
CREAM = "#F1E9DD"
WHITE = "#FFFFFF"

TASKS = [
    {
        "name": "lipophilicity_astrazeneca",
        "panel": "a",
        "title": "Lipophilicity (logD)",
        "positive": "High",
        "negative": "Low",
        "kind": "regression",
        "reference": "Water",
        "pairs": [
            ("Water", "Lipid"),
            ("Water", "Membrane"),
            ("Water", "Blood"),
            ("Water", "Binding"),
            ("Lipid", "Blood"),
            ("Lipid", "Membrane"),
            ("Blood", "Binding"),
        ],
    },
    {
        "name": "clearance_microsome_az",
        "panel": "b",
        "title": "Microsomal clearance",
        "positive": "High",
        "negative": "Low",
        "kind": "regression",
        "reference": "Blood",
        "pairs": [
            ("Water", "Blood"),
            ("Water", "Lipid"),
            ("Blood", "Metabolism"),
            ("Blood", "Toxicity"),
            ("Blood", "Binding"),
            ("Blood", "Lipid"),
            ("Metabolism", "Water"),
            ("Binding", "Water"),
        ],
    },
    {
        "name": "herg",
        "panel": "c",
        "title": "hERG",
        "positive": "Active",
        "negative": "Inactive",
        "kind": "binary",
        "reference": "Blood",
        "pairs": [
            ("Blood", "Toxicity"),
            ("Blood", "Binding"),
            ("Water", "Lipid"),
            ("Membrane", "Binding"),
            ("Lipid", "Membrane"),
            ("Toxicity", "Binding"),
        ],
    },
]

RADAR_TARGETS = [
    "Water", "Lipid", "Metabolism", "Blood",
    "Membrane", "Start", "Toxicity", "Binding",
]
SHORT_ENV = {
    "Water": "W", "Lipid": "L", "Metabolism": "Met",
    "Blood": "B", "Membrane": "Mem", "Start": "St",
    "Toxicity": "T", "Binding": "Bd",
}

ENV_INDEX = {
    "Water": cfg.ENV_WATER,
    "Lipid": cfg.ENV_LIPO,
    "Metabolism": cfg.ENV_META,
    "Blood": cfg.ENV_BLOOD,
    "Membrane": cfg.ENV_MEMB,
    "Start": cfg.ENV_START,
    "Toxicity": cfg.ENV_TOX,
    "Binding": cfg.ENV_BINDING,
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.72,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 3,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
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
    candidates = [
        PROJECT_DIR / "admet_group" / task / f"{split}.csv",
        PROJECT_DIR.parent / "admet_group" / task / f"{split}.csv",
        PROJECT_DIR / "data" / "admet_group" / task / f"{split}.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot find {task}/{split}.csv; checked:\n" + "\n".join(str(x) for x in candidates)
    )


def load_local_csv(path):
    frame = pd.read_csv(path)
    frame = frame.rename(columns={"smiles": "Drug", "label": "Y"})
    if not {"Drug", "Y"}.issubset(frame.columns):
        raise ValueError(f"{path} must have Drug and Y fields; got {frame.columns.tolist()}")
    frame["Y"] = pd.to_numeric(frame["Y"], errors="coerce")
    frame = frame.loc[frame["Y"].notna()].copy()
    return frame


def master_cache_path():
    candidates = [
        PROJECT_DIR / "admet_group" / CACHE_FILE,
        PROJECT_DIR.parent / "admet_group" / CACHE_FILE,
        PROJECT_DIR / "data" / CACHE_FILE,
        PROJECT_DIR.parent / "data" / CACHE_FILE,
        PROJECT_DIR / CACHE_FILE,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot locate {CACHE_FILE}:\n" + "\n".join(map(str, candidates)))


def load_master_cache():
    path = master_cache_path()
    print("Loading master molecular feature cache:", path, flush=True)
    payload = torch.load(path, weights_only=False, map_location="cpu")
    frame = payload[0] if isinstance(payload, (tuple, list)) else payload

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Unexpected cache type: {type(frame)}")
    frame = frame.copy()

    smiles_col = "smiles" if "smiles" in frame.columns else "SMILES"
    if "canon_smiles" not in frame.columns:
        frame["canon_smiles"] = frame[smiles_col].map(canonicalize_smiles)

    duplicates = frame["canon_smiles"].duplicated().sum()
    if duplicates:
        print(f"Note: deduplicating {duplicates} cached SMILES entries to avoid repeated test molecules.")
        frame = frame.drop_duplicates("canon_smiles", keep="first")

    if "Y" in frame.columns:
        frame = frame.drop(columns="Y")
    return frame, path


def build_task_test_dataframe(task, master, audit_dir=None):
    task_name = task["name"]
    test_path = local_csv_path(task_name, "test")
    test_df = load_local_csv(test_path)
    test_df["canon_smiles"] = test_df["Drug"].map(canonicalize_smiles)

    before = len(test_df)
    joined = test_df[["canon_smiles", "Y"]].merge(
        master, on="canon_smiles", how="inner", validate="many_to_one", sort=False
    )
    if joined.empty:
        raise RuntimeError(f"{task_name}: no test molecules matched the feature cache.")
    if len(joined) < before:
        print(f"Warning {task_name}: {before - len(joined)} test rows were absent from cache.")

    joined = joined.reset_index(drop=True)
    repeated_identical = joined.duplicated(subset=["canon_smiles", "Y"]).sum()

    if repeated_identical:
        print(f"  Deduplicating {repeated_identical} repeated SMILES/label rows.")
        joined = joined.drop_duplicates(subset=["canon_smiles", "Y"], keep="first").reset_index(drop=True)

    unique_label_count = joined.groupby("canon_smiles", sort=False)["Y"].nunique(dropna=False)
    conflict_smiles = unique_label_count[unique_label_count > 1].index.tolist()

    if conflict_smiles:
        if task["kind"] != "binary":
            raise ValueError(
                f"{task_name}: {len(conflict_smiles)} repeated molecular structures have differing regression labels."
            )
        audit_folder = Path(audit_dir) if audit_dir is not None else OUT_DIR / "qc"
        audit_folder.mkdir(parents=True, exist_ok=True)
        audit_file = audit_folder / f"{task_name}_conflicting_test_labels.csv"

        audit_rows = test_df.loc[
            test_df["canon_smiles"].isin(conflict_smiles), ["Drug", "canon_smiles", "Y"]
        ].copy()
        audit_rows.insert(0, "Issue", "Identical canonical SMILES with conflicting binary labels")
        audit_rows.to_csv(audit_file, index=False)

        exclude = joined["canon_smiles"].isin(conflict_smiles)
        n_excluded = int(exclude.sum())
        joined = joined.loc[~exclude].reset_index(drop=True)

        print(f"  QC {task_name}: excluding {len(conflict_smiles)} canonical SMILES ({n_excluded} rows removed).")
        print(f"  Conflict audit saved to: {audit_file}")

        if joined.empty:
            raise RuntimeError(f"{task_name}: no unambiguous molecules remain after QC.")

    assert not joined["canon_smiles"].duplicated().any(), f"{task_name}: duplicated canonical molecule remained."

    if task["kind"] == "binary":
        if not set(joined["Y"].unique()).issubset({0.0, 1.0}):
            raise ValueError(f"{task_name}: binary assay has non-binary labels.")
        joined["Cohort"] = np.where(
            joined["Y"].to_numpy(float) == 1.0, task["positive"], task["negative"]
        )
        cutoff = (float("nan"), float("nan"))
    else:
        train_path = local_csv_path(task_name, "train_val")
        train = load_local_csv(train_path)
        y_train = train["Y"].to_numpy(float)
        if len(y_train) < 10:
            raise RuntimeError(f"{task_name}: too few train_val labels for cohort thresholds.")
        q30, q70 = np.percentile(y_train, [30, 70])
        if not q30 < q70:
            raise ValueError(f"{task_name}: invalid cohort cutoffs {q30} and {q70}.")
        y_test = joined["Y"].to_numpy(float)
        joined["Cohort"] = np.where(
            y_test >= q70, task["positive"],
            np.where(y_test <= q30, task["negative"], "Neutral")
        )
        cutoff = (float(q30), float(q70))
        joined = joined.loc[joined["Cohort"] != "Neutral"].reset_index(drop=True)

    n_pos = int((joined["Cohort"] == task["positive"]).sum())
    n_neg = int((joined["Cohort"] == task["negative"]).sum())
    print(f"  {task_name}: n_pos={n_pos}, n_neg={n_neg}, train_val quantiles={cutoff}")

    if min(n_pos, n_neg) < 4:
        raise RuntimeError(f"{task_name}: fewer than four molecules in a cohort.")

    return joined, [test_path] + (
        [local_csv_path(task_name, "train_val")] if task["kind"] == "regression" else []
    )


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
    if env is None:
        raise KeyError("Checkpoint has no environment_embeddings.")
    hidden_dim = int(env.shape[1])
    num_envs = int(env.shape[0])
    num_layers = infer_num_layers(state)
    atom_dim = int(test_df.iloc[0]["atom_features"].shape[1])

    model = GNN_ASE(
        num_atom_features=atom_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_environments=num_envs,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)
    return model


def strictly_load_checkpoint_with_legacy_scales(model, state, checkpoint_path):
    model_keys = set(model.state_dict())
    ckpt_keys = set(state)
    unexpected = sorted(ckpt_keys - model_keys)
    missing = sorted(model_keys - ckpt_keys)

    pat = re.compile(r"heads\.(\d+)\.energy_scale$")
    if missing or any(not pat.fullmatch(key) for key in unexpected):
        raise RuntimeError(f"Checkpoint/model.py structural mismatch: {checkpoint_path}")

    for key in unexpected:
        i = int(pat.fullmatch(key).group(1))
        head = model.heads[i]
        model_device = next(model.parameters()).device
        head.register_parameter(
            "energy_scale",
            torch.nn.Parameter(torch.empty_like(state[key], device=model_device))
        )
    model.load_state_dict(state, strict=True)
    return model


def detect_device():
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


@torch.no_grad()
def infer_one_model(model, loader, n_test, device):
    model.eval()
    chunks = []
    scaling_sources = []

    for inputs, _labels, _masks in loader:
        geo = (inputs["painn_data"][0].to(device), inputs["painn_data"][1].to(device))
        gin = tuple(value.to(device) for value in inputs["gin_data"])
        fp = inputs.get("fp")
        fp = fp.to(device) if fp is not None else None

        out = model(geo, gin, fp)
        if "transfer_matrix" not in out:
            raise KeyError("Model forward() did not return 'transfer_matrix'.")
        raw = out["transfer_matrix"]

        scale = out.get("energy_scales", None)
        if scale is not None:
            scaling_sources.append("output.energy_scales")
        elif hasattr(model, "energy_scaler"):
            scale = model.energy_scaler(out["mol_feat"])
            scaling_sources.append("model.energy_scaler")
        else:
            scale = torch.ones(raw.shape[0], device=raw.device, dtype=raw.dtype)
            scaling_sources.append("unscaled (no energy_scaler available)")

        scale = scale.reshape(-1)
        scaled = raw * scale[:, None, None]
        chunks.append(scaled.detach().cpu().numpy())

    values = np.concatenate(chunks, axis=0)
    return values, scaling_sources[0]


def cache_is_fresh(cache_path, required_input_paths):
    if FORCE_RECOMPUTE or not cache_path.is_file():
        return False
    modified = cache_path.stat().st_mtime
    return all(path.is_file() and path.stat().st_mtime <= modified for path in required_input_paths)


def read_cached_task(cache_path, task):
    with np.load(cache_path, allow_pickle=False) as z:
        if str(z["schema"].item()) != CACHE_SCHEMA:
            raise ValueError("Old cache schema.")
        tm = z["transfer"].astype(np.float64)
        cohorts = z["cohort"].astype(str)
        smiles = z["smiles"].astype(str)
        n_models = int(z["n_models"].item())
        scale_source = str(z["scale_source"].item())
    return {"transfer": tm, "cohort": cohorts, "smiles": smiles, "n_models": n_models, "scale_source": scale_source}


def compute_task_transfer(task, master, cache_dir, master_path, replot_only=False):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / (task["name"] + "_ensemble_transfer.npz")
    if replot_only:
        if not cache.is_file():
            raise FileNotFoundError(f"Missing cached inference file: {cache}")
        return read_cached_task(cache, task)

    checkpoints = checkpoint_paths(task["name"])
    csv_paths = [local_csv_path(task["name"], "test")]
    if task["kind"] == "regression":
        csv_paths.append(local_csv_path(task["name"], "train_val"))

    required = [master_path] + csv_paths + checkpoints
    if cache_is_fresh(cache, required):
        try:
            return read_cached_task(cache, task)
        except (ValueError, RuntimeError, KeyError) as exc:
            print("Cache validation failed; rebuilding:", exc)

    df, _ = build_task_test_dataframe(task, master, audit_dir=cache_dir.parent / "qc")
    loader = DataLoader(MFEFADMETDataset(df, []), batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)
    device = detect_device()

    summed = None
    model_count = 0
    sources = set()

    for i, path in enumerate(checkpoints, 1):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model = build_checkpoint_model(state, df, device)
        strictly_load_checkpoint_with_legacy_scales(model, state, path)

        vals, scale_source = infer_one_model(model, loader, len(df), device)
        sources.add(scale_source)
        summed = vals.astype(np.float64) if summed is None else summed + vals
        model_count += 1

        del model, vals, checkpoint, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = {
        "transfer": summed / model_count,
        "cohort": df["Cohort"].to_numpy(dtype=str),
        "smiles": df["canon_smiles"].to_numpy(dtype=str),
        "n_models": model_count,
        "scale_source": next(iter(sources)),
    }
    np.savez_compressed(
        cache,
        schema=np.asarray(CACHE_SCHEMA),
        task_name=np.asarray(task["name"]),
        transfer=result["transfer"],
        cohort=result["cohort"],
        smiles=result["smiles"],
        n_models=np.asarray(model_count),
        scale_source=np.asarray(result["scale_source"]),
    )
    return result


def cohort_radar_profiles(task, result):
    tm, cohorts = result["transfer"], result["cohort"]
    ref = ENV_INDEX[task["reference"]]
    targets = [ENV_INDEX[name] for name in RADAR_TARGETS]
    vals = np.abs(tm[:, ref, targets])
    vals[:, targets.index(ref)] = 0.0
    positive = vals[cohorts == task["positive"]].mean(axis=0)
    negative = vals[cohorts == task["negative"]].mean(axis=0)
    return positive, negative


def task_long_dataframe(task, result):
    tm, cohorts = result["transfer"], result["cohort"]
    records = []
    for j, (start, end) in enumerate(task["pairs"]):
        x = tm[:, ENV_INDEX[start], ENV_INDEX[end]]
        pair_label = f"{SHORT_ENV[start]}->{SHORT_ENV[end]}"
        for mol_id, value in enumerate(x):
            records.append({
                "MoleculeIndex": mol_id, "Cohort": str(cohorts[mol_id]),
                "Pair": pair_label, "PairIndex": j, "EnergyDiff": float(value), "Task": task["name"],
            })
    return pd.DataFrame(records)


def bootstrap_delta_mean_ci(x, y, n_boot=1200, seed=2026):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    delta = float(x.mean() - y.mean())
    estimates = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        estimates[b] = (x[rng.integers(0, len(x), size=len(x))].mean() - y[rng.integers(0, len(y), size=len(y))].mean())
    ci = np.quantile(estimates, [.025, .975])
    return delta, float(ci[0]), float(ci[1])


def bh_qvalues(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    q = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0, 1)
    return out


def calculate_real_path_stats(task, long_df):
    values = []
    for i, (start, end) in enumerate(task["pairs"]):
        pair = f"{SHORT_ENV[start]}->{SHORT_ENV[end]}"
        sub = long_df[long_df["Pair"] == pair]
        positive = sub.loc[sub.Cohort == task["positive"], "EnergyDiff"].to_numpy()
        negative = sub.loc[sub.Cohort == task["negative"], "EnergyDiff"].to_numpy()

        delta, lo, hi = bootstrap_delta_mean_ci(positive, negative, n_boot=N_BOOTSTRAP, seed=2026 + i)
        p = float(mannwhitneyu(positive, negative, alternative="two-sided").pvalue)
        values.append({
            "task": task["name"], "pair": pair, "start": start, "end": end,
            "n_positive": len(positive), "n_negative": len(negative),
            "mean_positive": float(positive.mean()), "mean_negative": float(negative.mean()),
            "delta_mean_positive_minus_negative": delta,
            "delta_ci95_low": lo, "delta_ci95_high": hi,
            "mannwhitney_p": p,
        })
    frame = pd.DataFrame(values)
    frame["bh_q_within_task"] = bh_qvalues(frame["mannwhitney_p"].to_numpy())
    return frame


def q_stars(q):
    if q < 0.001: return "***"
    if q < 0.01: return "**"
    if q < 0.05: return "*"
    return ""


def signed_number(value):
    value = float(value)
    if abs(value) >= 0.095: return f"{value:+.2f}"
    if abs(value) >= 0.0095: return f"{value:+.3f}"
    if abs(value) >= 0.00095: return f"{value:+.4f}"
    return f"{value:+.2g}"


def sorted_effects(frame):
    result = frame.copy()
    result["_abs_delta"] = result["delta_mean_positive_minus_negative"].abs()
    result = result.sort_values("_abs_delta", ascending=False, kind="mergesort").drop(columns="_abs_delta").reset_index(
        drop=True)
    return result


def radar_series(task, result):
    return cohort_radar_profiles(task, result)


def draw_radar_scientific(fig, x0, task, result, show_text=True):
    high, low = radar_series(task, result)
    values = np.concatenate([high, low])
    real_max = max(float(np.max(values)), 1e-9)
    real_limit = real_max * 1.075

    if RADAR_RADIUS_MODE == "sqrt":
        display = lambda v: np.sqrt(np.maximum(v, 0.0))
    else:
        display = lambda v: np.asarray(v, dtype=float)

    ax = fig.add_axes([x0 + .009, .545, .157, .297], projection="polar")
    angles = np.linspace(0, 2 * np.pi, len(RADAR_TARGETS), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    real_ticks = np.linspace(0.0, real_limit, 5)[1:4]
    ax.set_ylim(0, float(display(real_limit)))
    ax.set_yticks(display(real_ticks))
    ax.set_rlabel_position(69)

    if show_text:
        short_radar = {"Metabolism": "Metab.", "Membrane": "Memb.", "Binding": "Binding"}
        ax.set_xticks(angles)
        ax.set_xticklabels([short_radar.get(n, n) for n in RADAR_TARGETS], fontsize=10.5, color=PLUM)
        ax.tick_params(axis="x", pad=3)
        ax.set_yticklabels([f"{v:.2g}" for v in real_ticks], fontsize=8.7, color=PLUM)
    else:
        ax.set_xticks(angles)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis="x", length=0)

    ax.grid(True, alpha=.58, color=SAGE, linewidth=.72, linestyle=(0, (3, 3)))
    ax.spines["polar"].set_color(SAGE)
    ax.spines["polar"].set_linewidth(.8)

    for data, color, marker, hollow in [(low, TEAL, "D", False), (high, BRICK, "o", True)]:
        display_data = display(data)
        line = np.r_[display_data, display_data[0]]
        ax.fill(closed_angles, line, color=color, alpha=.075, zorder=2)
        ax.plot(closed_angles, line, color=color, lw=2.25 if color == BRICK else 2.0,
                marker=marker, markersize=4.8 if color == BRICK else 4.2,
                markeredgewidth=1.0, markeredgecolor=color,
                markerfacecolor="white" if hollow else color, zorder=4)
    return ax


def draw_ranked_effect_summary(fig, x0, stats, annotated=True):
    ranked = sorted_effects(stats)
    n = len(ranked)
    ax = fig.add_axes([x0 + .213, .563, .067, .272])
    y = np.arange(n, dtype=float)

    delta = ranked["delta_mean_positive_minus_negative"].to_numpy(float)
    lows = ranked["delta_ci95_low"].to_numpy(float)
    highs = ranked["delta_ci95_high"].to_numpy(float)

    all_abs = np.abs(np.r_[delta, lows, highs])
    lim = max(float(all_abs.max()) * 1.22, 1e-8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(n - .52, -.54)
    ax.axvline(0, color=PLUM, linewidth=.75, alpha=.65, linestyle=(0, (3, 2)), zorder=1)

    for i, (d, lo, hi) in enumerate(zip(delta, lows, highs)):
        color = BRICK if d >= 0 else TEAL
        ax.barh(i, d, height=.62, color=color, alpha=.89, zorder=2, edgecolor="none")
        ax.plot([lo, hi], [i, i], color=PLUM, linewidth=.9, zorder=4)
        ax.plot([lo, lo], [i - .105, i + .105], color=PLUM, linewidth=.8, zorder=4)
        ax.plot([hi, hi], [i - .105, i + .105], color=PLUM, linewidth=.8, zorder=4)
        ax.plot(d, i, marker="o", markersize=2.65, zorder=5, color=PLUM, linestyle="none")

    ax.set_xticks([])
    if annotated:
        ax.set_yticks(y, ranked["pair"].tolist(), fontsize=9.35, color=PLUM)
        ax.tick_params(axis="y", length=0, pad=3)

        for i, row in ranked.iterrows():
            delta_str = signed_number(row["delta_mean_positive_minus_negative"])
            stars = q_stars(row["bh_q_within_task"])
            ax.text(1.10, i, delta_str, transform=ax.get_yaxis_transform(), fontsize=9.0, color=PLUM, ha="left",
                    va="center", clip_on=False)
            if stars:
                ax.text(1.48, i, stars, transform=ax.get_yaxis_transform(), fontsize=9.0, fontweight="bold",
                        color=BRICK, ha="left", va="center", clip_on=False)
        fig.text(x0 + .186, .854, "Δ (95% CI)", fontsize=10, color=PLUM, weight="medium")
    else:
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    for sp in ax.spines.values():
        sp.set_visible(False)
    return ranked


def violin_with_true_values(ax, task, long_df, ranked, annotated=True):
    pairs = ranked["pair"].tolist()
    all_vals = long_df["EnergyDiff"].to_numpy(float)
    lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
    data_range = max(hi - lo, 1e-5)

    ax.axhline(0, linestyle=(0, (3, 3)), linewidth=.85, color=PLUM, alpha=.65)
    for j, pair in enumerate(pairs):
        sub = long_df[long_df["Pair"] == pair]
        for cohort, xoff, color in [(task["positive"], -.185, BRICK), (task["negative"], .185, TEAL)]:
            values = sub.loc[sub.Cohort == cohort, "EnergyDiff"].to_numpy(float)
            position = j + xoff
            if np.ptp(values) < 1e-12:
                ax.plot([position - .10, position + .10], [float(values[0])] * 2, color=color, lw=2.0)
            else:
                parts = ax.violinplot([values], positions=[position], widths=.33, showmeans=False, showmedians=False,
                                      showextrema=False, points=85, bw_method="scott")
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(PLUM)
                    body.set_linewidth(.47)
                    body.set_alpha(.78)
            quartiles = np.quantile(values, [.25, .5, .75])
            ax.plot([position, position], [quartiles[0], quartiles[2]], lw=1.9, color=PLUM, zorder=5)
            ax.scatter([position], [quartiles[1]], s=25, marker="o", color="white", edgecolor=PLUM, linewidth=.85,
                       zorder=6)

    ax.set_xlim(-.55, len(pairs) - .45)
    ax.set_ylim(lo - .09 * data_range, hi + .11 * data_range)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_linewidth(.72)
        ax.spines[sp].set_color(PLUM)
    ax.grid(axis="y", linestyle=(0, (2, 4)), color=SAGE, alpha=.31, linewidth=.6)
    ax.set_axisbelow(True)

    ax.set_xticks(range(len(pairs)))
    if annotated:
        ax.set_xticklabels(pairs, fontsize=10.1, color=PLUM)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.tick_params(axis="y", labelsize=9.5, colors=PLUM, length=2.5, pad=3)
        ax.set_ylabel("Signed ΔE (model units)", fontsize=10, color=PLUM)

        if SHOW_VIOLIN_TOP_STATS:
            for j, row in ranked.iterrows():
                value = row["delta_mean_positive_minus_negative"]
                star = q_stars(row["bh_q_within_task"])
                ax.text(j, 1.09, signed_number(value), transform=ax.get_xaxis_transform(), fontsize=8.5, color=PLUM,
                        ha="center", va="bottom", clip_on=False)
                if star:
                    ax.text(j, 1.027, star, transform=ax.get_xaxis_transform(), fontsize=9.0, fontweight="bold",
                            color=BRICK, ha="center", va="bottom", clip_on=False)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="both", which="both", length=0, labelleft=False)
        ax.set_ylabel("")
    return ax


def _save_original_ensemble_cache(task, result, cache_dir):
    path = cache_dir / (task["name"] + "_ensemble_transfer.npz")
    np.savez_compressed(
        path, schema=CACHE_SCHEMA, task_name=task["name"],
        transfer=np.asarray(result["transfer"], dtype=np.float64),
        cohort=np.asarray(result["cohort"], dtype=str),
        smiles=np.asarray(result["smiles"], dtype=str),
        n_models=len(SEEDS) * len(FOLDS),
        scale_source=result["scale_source"],
    )


def _seed_cache_path(cache_dir, task, for_write=False):
    preferred = cache_dir / (task["name"] + "_five_seed_env_only.npz")
    if for_write or preferred.is_file():
        return preferred
    legacy = cache_dir / (task["name"] + "_five_seed_selected_path.npz")
    if legacy.is_file():
        return legacy
    return preferred


def _seed_cache_read(cache_path, task):
    legacy_v1 = "GNNASE_Figure5_selected_path_seed5_v1"
    legacy_v2 = "GNNASE_Figure5_selected_path_seed5_v2_absradar_calibratedlogd"
    allowed = {legacy_v1, legacy_v2, SEED_CACHE_SCHEMA}
    with np.load(cache_path, allow_pickle=False) as z:
        schema = str(z["schema"].item())
        if schema not in allowed:
            raise ValueError(f"Unsupported 5-seed environment cache schema {schema!r}")
        keys = (
        "seed_ids", "folds_each", "ext_smiles", "ext_cohort", "selected_extreme_per_seed", "ensemble_extreme_tm")
        out = {key: z[key].copy() for key in keys}
        out["scale_source"] = str(z["scale_source"].item())

    out["ext_smiles"] = out["ext_smiles"].astype(str)
    out["ext_cohort"] = out["ext_cohort"].astype(str)
    out["seed_ids"] = out["seed_ids"].astype(int)
    return out


def _check_seed_against_ensemble(task, seed_cache, ensemble):
    cache_ids = list(map(str, seed_cache["ext_smiles"]))
    ensemble_ids = list(map(str, ensemble["smiles"]))
    if cache_ids != ensemble_ids or list(seed_cache["ext_cohort"]) != list(map(str, ensemble["cohort"])):
        raise RuntimeError(
            f"{task['name']}: five-seed cache and violin cache have different molecular identities/order.")

    newer = np.asarray(seed_cache["ensemble_extreme_tm"], dtype=np.float64)
    older = np.asarray(ensemble["transfer"], dtype=np.float64)
    if not np.allclose(newer, older, rtol=3e-5, atol=3e-6):
        raise RuntimeError(
            f"{task['name']}: the five-seed ensemble and existing violin transfer data differ numerically.")

    path = SELECTED_SEED_PATHS[task["name"]]
    i, j = ENV_INDEX[path[0]], ENV_INDEX[path[1]]
    group = np.asarray(ensemble["cohort"], dtype=str)
    positive = (group == task["positive"])
    negative = (group == task["negative"])

    seed_effect = (seed_cache["selected_extreme_per_seed"][positive].mean(axis=0) -
                   seed_cache["selected_extreme_per_seed"][negative].mean(axis=0))
    ensemble_effect = (ensemble["transfer"][positive, i, j].mean() - ensemble["transfer"][negative, i, j].mean())
    return seed_effect, float(ensemble_effect)


def _reconcile_ensemble_cache(task, seed_cache, existing, cache_dir, out_dir):
    import shutil
    reconstructed = {
        "transfer": np.asarray(seed_cache["ensemble_extreme_tm"], dtype=np.float64),
        "cohort": np.asarray(seed_cache["ext_cohort"], dtype=str),
        "smiles": np.asarray(seed_cache["ext_smiles"], dtype=str),
        "n_models": len(SEEDS) * len(FOLDS),
        "scale_source": str(seed_cache["scale_source"]),
    }
    _save_original_ensemble_cache(task, reconstructed, cache_dir)
    _check_seed_against_ensemble(task, seed_cache, reconstructed)
    return reconstructed


def _compute_seed_level(task, existing, cache_dir, out_dir, master):
    extreme, _ = build_task_test_dataframe(task, master, audit_dir=Path(out_dir) / "qc")
    smiles = extreme["canon_smiles"].to_numpy(str)
    cohorts = extreme["Cohort"].to_numpy(str)

    loader = DataLoader(MFEFADMETDataset(extreme, []), batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)
    device = detect_device()
    paths = checkpoint_paths(task["name"])

    path_from, path_to = SELECTED_SEED_PATHS[task["name"]]
    i, j = ENV_INDEX[path_from], ENV_INDEX[path_to]

    per_seed = []
    ensemble_sum = None
    scale_sources = set()
    checkpoint_count = 0

    for seed_index, seed in enumerate(SEEDS):
        fold_sum = None
        for fold_index, fold in enumerate(FOLDS):
            path = paths[seed_index * len(FOLDS) + fold_index]
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            state = checkpoint.get("model_state_dict", checkpoint)
            model = build_checkpoint_model(state, extreme, device)
            strictly_load_checkpoint_with_legacy_scales(model, state, path)

            values, scale_source = infer_one_model(model, loader, len(extreme), device)
            scale_sources.add(scale_source)
            fold_sum = values if fold_sum is None else fold_sum + values
            checkpoint_count += 1

            del model, checkpoint, state, values
            if device.type == "cuda":
                torch.cuda.empty_cache()

        seed_mean = fold_sum / len(FOLDS)
        per_seed.append(seed_mean[:, i, j])
        ensemble_sum = fold_sum if ensemble_sum is None else ensemble_sum + fold_sum

    ensemble = ensemble_sum / checkpoint_count
    seed_cache = {
        "seed_ids": np.asarray(SEEDS, dtype=np.int32),
        "folds_each": np.full(len(SEEDS), len(FOLDS), dtype=np.int32),
        "ext_smiles": smiles,
        "ext_cohort": cohorts,
        "selected_extreme_per_seed": np.column_stack(per_seed),
        "ensemble_extreme_tm": ensemble,
        "scale_source": next(iter(scale_sources)),
    }

    cache_path = _seed_cache_path(cache_dir, task, for_write=True)
    np.savez_compressed(
        cache_path,
        schema=np.asarray(SEED_CACHE_SCHEMA),
        task_name=np.asarray(task["name"]),
        path_start=np.asarray(path_from),
        path_end=np.asarray(path_to),
        **seed_cache,
    )

    ensemble_result = _reconcile_ensemble_cache(task, seed_cache, existing, cache_dir, out_dir)
    return ensemble_result, seed_cache


def _load_or_compute_task_seed(task, cache_dir, out_dir, args, master_supplier):
    original = available_cached_result(task, cache_dir, args)
    seed_path = _seed_cache_path(cache_dir, task)
    seed_cache = None

    if not args.recompute and seed_path.is_file():
        try:
            is_recent = args.replot_only
            if not args.replot_only:
                required = [master_cache_path(), local_csv_path(task["name"], "test")]
                required.extend(checkpoint_paths(task["name"]))
                is_recent = cache_is_fresh(seed_path, required)

            if is_recent:
                seed_cache = _seed_cache_read(seed_path, task)
                original = _reconcile_ensemble_cache(task, seed_cache, original, cache_dir, out_dir)
        except (FileNotFoundError, ValueError, RuntimeError, KeyError):
            if args.replot_only:
                raise
            seed_cache = None

    if seed_cache is None:
        if args.replot_only:
            raise FileNotFoundError(f"Missing usable FIVE-SEED Figure 5 cache: {seed_path}")
        original, seed_cache = _compute_seed_level(task, original, cache_dir, out_dir, master_supplier())

    effects, ensemble_delta = _check_seed_against_ensemble(task, seed_cache, original)
    return original, seed_cache, effects, ensemble_delta


def _seed_summary_frame(task, seed_effect, ensemble_delta):
    n = len(seed_effect)
    mean = float(np.mean(seed_effect))
    sd = float(np.std(seed_effect, ddof=1))
    path = SELECTED_SEED_PATHS[task["name"]]
    same_direction = int(np.sum(np.sign(seed_effect) == np.sign(mean)))
    return {
        "task": task["name"],
        "path": f"{path[0]}->{path[1]}",
        "cohort_contrast": f"{task['positive']}-{task['negative']}",
        "mean_delta_five_seeds": mean,
        "sd_across_five_seeds_ddof1": sd,
        "n_seeds": n,
        "same_sign_as_five_seed_mean": same_direction,
        "ensemble_violin_delta": ensemble_delta,
        "max_abs_seed_delta_deviation": float(np.max(np.abs(seed_effect - mean))),
    }


def draw_seed_stability(fig, x0, item, show_text=True):
    task = item["task"]
    effects = np.asarray(item["seed_effect"], dtype=float)
    mean = float(np.mean(effects))
    sd = float(np.std(effects, ddof=1))
    path = SELECTED_SEED_PATHS[task["name"]]
    path_title = f"{SHORT_ENV[path[0]]}->{SHORT_ENV[path[1]]}"

    ax = fig.add_axes([x0 + .207, .571, .074, .246])
    y = np.arange(1, 6, dtype=float)

    ax.axvspan(mean - sd, mean + sd, color=CREAM, alpha=.48, zorder=0)
    ax.axvline(0, color=SAGE, linewidth=.85, linestyle=(0, (3, 3)), zorder=1)
    ax.axvline(mean, color=PLUM, linewidth=.9, linestyle=(0, (2.0, 3.2)), alpha=.66, zorder=1)
    ax.hlines(y, 0, effects, color=SAGE, linewidth=.75, alpha=.73, zorder=2)

    colors = [BRICK if v >= 0 else TEAL for v in effects]
    ax.scatter(effects, y, s=35, c=colors, edgecolors=PLUM, linewidths=.65, zorder=5)

    lim = max(float(np.abs(np.r_[effects, 0]).max()), 1e-5)
    pad = lim * .30
    lo = min(0, float(effects.min())) - pad
    hi = max(0, float(effects.max())) + pad
    ax.set_xlim(lo, hi)
    ax.set_ylim(5.60, .35)
    ax.set_yticks(y)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(PLUM)
    ax.spines["bottom"].set_linewidth(.7)

    if show_text:
        ax.set_yticklabels([str(int(v)) for v in y], fontsize=8.2, color=PLUM)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2.5, labelsize=7.4, colors=PLUM, pad=3)
        fig.text(x0 + .190, .865, path_title + " - 5 seeds", fontsize=9.55, color=PLUM, weight="medium")
        fig.text(x0 + .187, .841, "Signed Delta mu: " + task["positive"] + " - " + task["negative"], fontsize=7.25,
                 color=PLUM)
    else:
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.tick_params(axis="both", length=0)
    return ax


def draw_page(data, annotated=True):
    apply_style()
    fig = plt.figure(figsize=(PANEL_WIDTH_INCHES, PANEL_HEIGHT_INCHES), facecolor="white")
    panel_lefts = [.023, .354, .685]

    for x0, item in zip(panel_lefts, data):
        task = item["task"]
        result = item["result"]
        long_df = item["long"]
        ranked = item["ranked"]

        if x0 != panel_lefts[0]:
            fig.add_artist(
                Line2D([x0 - .020, x0 - .020], [.126, .960], transform=fig.transFigure, color=SAGE, lw=.64, alpha=.72))

        if annotated:
            np_ = int(np.sum(result["cohort"] == task["positive"]))
            nn_ = int(np.sum(result["cohort"] == task["negative"]))
            fig.text(x0 + .006, .956, task["panel"], fontsize=17, color=PLUM, weight="bold", va="center")
            fig.text(x0 + .037, .954, task["title"], fontsize=15.1, color=PLUM, weight="medium", va="center")
            fig.text(x0 + .006, .904,
                     f"Ref. {task['reference']}   -   {task['positive']} n={np_:,}    {task['negative']} n={nn_:,}",
                     fontsize=10.4, color=PLUM, va="center")

        draw_radar_scientific(fig, x0, task, result, show_text=annotated)
        draw_seed_stability(fig, x0, item, show_text=annotated)

        ax = fig.add_axes([x0 + .025, .207, .253, .246])
        violin_with_true_values(ax, task, long_df, ranked, annotated)

    fig.add_artist(Line2D([.023, .974], [.133, .133], transform=fig.transFigure, color=SAGE, lw=.75))
    fig.patches.extend([
        Rectangle((.045, .100), .014, .015, transform=fig.transFigure, facecolor=BRICK, edgecolor="none"),
        Rectangle((.169, .100), .014, .015, transform=fig.transFigure, facecolor=TEAL, edgecolor="none"),
    ])

    if annotated:
        fig.text(.065, .108, "High / Active", color=PLUM, fontsize=9.6, va="center")
        fig.text(.189, .108, "Low / Inactive", color=PLUM, fontsize=9.6, va="center")
        fig.text(.378, .108, "Upper-right dots: one five-fold-averaged seed each; shaded band: mean +/- 1 seed SD",
                 fontsize=8.65, color=PLUM, va="center")
        fig.text(.028, .071,
                 "Radar ring values = cohort mean |r_m DeltaE| (model units); radial distance proportional to sqrt(value). Ref. = source environment.",
                 fontsize=8.7, color=PLUM, va="center")
        fig.text(.028, .043,
                 "Numbers above violins = signed Delta mu (High - Low / Active - Inactive); stars = within-task BH-adjusted Mann-Whitney q:",
                 fontsize=8.7, color=PLUM, va="center")
        fig.text(.028, .017,
                 "* q < 0.05; ** q < 0.01; *** q < 0.001. Violin and seed values retain signs; radar shows magnitudes only. Learned transfer surrogates are not calibrated Delta G.",
                 fontsize=8.45, color=PLUM, va="center")
    return fig


def save_figure(fig, path, dpi=400, transparent=False):
    fig.savefig(path, dpi=dpi, transparent=transparent, facecolor="none" if transparent else "white")


def export_results(data, out_dir, dpi):
    for annotated, stem in [(True, "Figure5_sqrtRadar_annotated_labeled"),
                            (False, "Figure5_sqrtRadar_annotated_notext")]:
        fig = draw_page(data, annotated=annotated)
        for ext in ["png", "pdf", "svg"]:
            save_figure(fig, out_dir / f"{stem}.{ext}", dpi=dpi)
        if not annotated:
            save_figure(fig, out_dir / "Figure5_sqrtRadar_annotated_notext_transparent.png", dpi=dpi, transparent=True)
        plt.close(fig)
        print("  Exported:", stem, "PNG/PDF/SVG", flush=True)

    if SAVE_SEPARATE_PANELS:
        panel_dir = out_dir / "panels"
        panel_dir.mkdir(parents=True, exist_ok=True)
        for annotated, label in [(True, "labeled"), (False, "notext")]:
            fig = draw_page(data, annotated=annotated)
            for x0, item in zip([.023, .354, .685], data):
                bbox = mpl.transforms.Bbox.from_bounds(
                    (x0 - .008) * fig.get_figwidth(), .126 * fig.get_figheight(),
                    .306 * fig.get_figwidth(), .855 * fig.get_figheight()
                )
                fig.savefig(panel_dir / f"Figure5_seedSD_{item['task']['panel']}_{label}.svg", bbox_inches=bbox,
                            facecolor="white")
            plt.close(fig)


def available_cached_result(task, cache_dir, args):
    path = cache_dir / (task["name"] + "_ensemble_transfer.npz")
    if not path.exists() or args.recompute:
        return None
    try:
        if args.replot_only:
            return read_cached_task(path, task)
        required = [master_cache_path(), local_csv_path(task["name"], "test")]
        required.extend(checkpoint_paths(task["name"]))
        if cache_is_fresh(path, required):
            return read_cached_task(path, task)
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as e:
        print(f"Cache check for {task['name']}: {e}")
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Figure 5 only: cohort mean |transfer| radar, signed five-seed robustness, and molecular split violins.")
    parser.add_argument("--replot_only", action="store_true",
                        help="No inference; requires new per-seed model caches from first run.")
    parser.add_argument("--recompute", action="store_true",
                        help="Force real 25-checkpoint inference per task; rebuild seed+ensemble caches.")
    parser.add_argument("--out_dir", default=str(OUT_DIR))
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args()

    if args.recompute and args.replot_only:
        parser.error("--recompute and --replot_only are mutually exclusive.")

    global FORCE_RECOMPUTE
    FORCE_RECOMPUTE = args.recompute
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    feature_store = [None]

    def master_once():
        if feature_store[0] is None:
            feature_store[0], _cache_path = load_master_cache()
        return feature_store[0]

    data_for_figure = []
    summaries = []
    manuscript_audits = []

    for task in TASKS:
        print(f"\n===== 5-SEED ENVIRONMENT ROBUSTNESS: {task['name']} =====", flush=True)
        data, seed_cache, effects, ensemble_delta = _load_or_compute_task_seed(task, cache_dir, out, args, master_once)
        summary = _seed_summary_frame(task, effects, ensemble_delta)

        long_df = task_long_dataframe(task, data)
        stats = calculate_real_path_stats(task, long_df)
        ranked = sorted_effects(stats)

        pd.DataFrame([summary]).to_csv(out / f"{task['name']}_selected_path_seed_summary.csv", index=False)
        long_df.to_csv(out / f"{task['name']}_molecule_transfer.csv", index=False)
        stats.to_csv(out / f"{task['name']}_path_statistics.csv", index=False)
        ranked.to_csv(out / f"{task['name']}_ranked_effects.csv", index=False)

        print(
            f"Selected path {summary['path']} - 5-seed mean Delta = {summary['mean_delta_five_seeds']:+.6f} (SD = {summary['sd_across_five_seeds_ddof1']:.6f})")

        data_for_figure.append({
            "task": task, "result": data, "long": long_df, "stats": stats, "ranked": ranked, "seed_effect": effects,
        })
        summaries.append(summary)

    pd.DataFrame(summaries).to_csv(out / "Figure5_all_three_seed_stability_summary.csv", index=False)
    export_results(data_for_figure, out, dpi=args.dpi)

    print("\n===== SCIENTIFIC INTERPRETATION =====")
    print("1. RADAR: group-wise mean(|r_m DeltaE|) for both experimental cohorts.")
    print("2. Seed inset + violins: signed High-Low/Active-Inactive contrast.")
    print("3. Seed SD is sample SD across five independent five-fold seed ensembles.")
    print("4. Violin q-value stars are within-task BH-adjusted Mann-Whitney tests.")
    print("5. Transfer surrogate scores are not measured physical Delta G.")
    print("6. Calibrated LogD validation is generated separately; no LogD plot here.")
    print("\nAll results saved to:", out.resolve())


if __name__ == "__main__":
    main()
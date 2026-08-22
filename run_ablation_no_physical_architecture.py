# run_ablation_no_phys_loss.py
"""
Ablation: Disable physics loss only.
The full MFEF architecture is kept, but phys_weight and related terms are set to zero.
"""
import os
import copy
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from tdc.benchmark_group import admet_group
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error
from scipy.stats import spearmanr

import config as cfg
import utils as utils_mod
from model import MFEFModel
from utils import mfef_loss_function, OFFICIAL_METRIC_MAP
from data_processor import MFEFADMETDataset, pad_collate_fn

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# ============================================================
# Configuration (adjustable at top of file)
# ============================================================
RUN_TASK = "all"                 # "all" or a specific task name
SEEDS = [1, 2, 3, 4, 5]
SPLIT_TYPE = "scaffold"
BEST_K = 3
MAX_BG = 0                       # -1 means all available background molecules
RESULT_DIR = "result_ablation_no_phys_loss"
LOG_SCALE_TASKS = {
    "vdss_lombardo",
    "half_life_obach",
    "clearance_hepatocyte_az",
    "clearance_microsome_az",
}

# Globals
MASTER_DF = None
SMILES_COL = None
TOTAL_ENVS = 9
_ORIGINAL_GET_TASK_PARAMS = cfg.get_task_params


# ============================================================
# Helper functions
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def canonicalize_smiles(s):
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return str(s)


def load_master_cache():
    global MASTER_DF, SMILES_COL, TOTAL_ENVS
    data_path = os.path.join(os.path.dirname(__file__), "..", "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")
    print(f"\nLoading master cache: {cache_path}...")
    loaded = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded[0] if isinstance(loaded, tuple) else loaded
    TOTAL_ENVS = 9
    SMILES_COL = "smiles" if "smiles" in MASTER_DF.columns else "SMILES"

    # Ensure canonical SMILES
    if "canon_smiles" not in MASTER_DF.columns:
        tqdm.pandas(desc="Canonicalizing SMILES")
        MASTER_DF["canon_smiles"] = MASTER_DF[SMILES_COL].progress_apply(canonicalize_smiles)
    print(f"Loaded {len(MASTER_DF)} molecules.")


def extract_df_by_tdc_list(tdc_df, target_task):
    tdc_canon = [canonicalize_smiles(s) for s in tdc_df["Drug"].tolist()]
    ordered = pd.DataFrame({"canon_smiles": tdc_canon})
    master_unique = MASTER_DF.drop_duplicates(subset=["canon_smiles"])
    merged = pd.merge(ordered, master_unique, on="canon_smiles", how="left")
    label_map = {canonicalize_smiles(row["Drug"]): float(row["Y"]) for _, row in tdc_df.iterrows()}
    merged[target_task] = merged["canon_smiles"].map(label_map)
    return merged.dropna(subset=["pyg_data"]).reset_index(drop=True)


def scaffold_kfold_split(df, smiles_col='Drug', k=5, seed=42):
    scaffolds = defaultdict(list)
    for idx, row in df.iterrows():
        try:
            mol = Chem.MolFromSmiles(str(row.get(smiles_col, '')))
            if mol:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                scaffolds[sc].append(idx)
        except Exception:
            continue
    scaffold_sets = sorted(scaffolds.values(), key=len, reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(scaffold_sets)
    folds = [[] for _ in range(k)]
    for sc_set in scaffold_sets:
        min_fold = np.argmin([len(f) for f in folds])
        folds[min_fold].extend(sc_set)
    splits = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = [idx for j in range(k) if j != i for idx in folds[j]]
        train_df = df.loc[train_idx].reset_index(drop=True)
        val_df = df.loc[val_idx].reset_index(drop=True)
        splits.append((train_df, val_df))
    return splits


class RegressionScaler:
    def __init__(self, log=False):
        self.log = log
        self.offset = 0.0
        self.mean = 0.0
        self.std = 1.0

    def fit(self, y):
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) == 0:
            return self
        self.offset = float(min(np.min(y), 0.0))
        z = y - self.offset
        if self.log:
            z = np.log10(z + 1.0)
        self.mean = float(np.mean(z))
        self.std = float(np.std(z)) or 1.0
        return self

    def transform(self, y):
        y = np.asarray(y, dtype=float)
        z = y - self.offset
        if self.log:
            z = np.log10(z + 1.0)
        return (z - self.mean) / self.std

    def inverse_transform(self, y_scaled):
        y_scaled = np.asarray(y_scaled, dtype=float)
        z = y_scaled * self.std + self.mean
        if self.log:
            z = np.power(10.0, z) - 1.0
        return z + self.offset


def fit_scalers_and_cls_stats(train_df, active_tasks):
    reg_scalers = {}
    cls_stats = {}
    for t in active_tasks:
        if t not in train_df.columns:
            continue
        vals = train_df[t].dropna().values.astype(float)
        if len(vals) == 0:
            continue
        if cfg.TASK_TYPES.get(t) == "regression":
            reg_scalers[t] = RegressionScaler(log=t in LOG_SCALE_TASKS).fit(vals)
        elif cfg.TASK_TYPES.get(t) == "classification":
            pos_ratio = float(np.mean(vals == 1.0))
            cls_stats[t] = {"alpha": float(np.clip(1.0 - pos_ratio, 0.1, 0.9))}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == "classification" and t not in cls_stats:
            cls_stats[t] = {"alpha": 0.5}
    return reg_scalers, cls_stats


def apply_regression_scalers(df, reg_scalers):
    out = df.copy()
    for t, scaler in reg_scalers.items():
        if t in out.columns:
            mask = out[t].notna()
            if mask.sum() > 0:
                out.loc[mask, t] = scaler.transform(out.loc[mask, t].values.astype(float))
    return out


def get_active_tasks(target_task):
    # Task-only ablation: only the target task, no auxiliaries.
    return [target_task] if target_task in cfg.TASK_TYPES else []


def make_task_only_params(params):
    out = copy.deepcopy(params)
    # Zero out all physics-related weights
    for key in ["phys_weight", "bio_weight", "phys_scale", "cycle_weight", "consist_weight"]:
        out[key] = 0.0
    return out


def build_model(task_params, device):
    actual_node_dim = None
    for _, row in MASTER_DF.iterrows():
        if "atom_features" in row and row["atom_features"] is not None:
            actual_node_dim = row["atom_features"].shape[1]
            break
    if actual_node_dim is None:
        raise RuntimeError("Cannot infer atom feature dimension.")
    hidden_dim = int(task_params.get("hidden_dim", cfg.DEFAULT_PARAMS.get("hidden_dim", 64)))
    num_layers = int(task_params.get("num_layers", 3))
    return MFEFModel(
        num_atom_features=actual_node_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_environments=TOTAL_ENVS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=task_params.get("dropout", cfg.TrainingConfig.DROPOUT),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)


def build_optimizer(model, lr, weight_decay):
    if hasattr(model, "encoder_3d"):
        enc_params = list(model.encoder_3d.parameters())
        base_params = [p for p in model.parameters() if p not in enc_params]
        return optim.Adam(
            [{"params": enc_params, "lr": lr * 0.1}, {"params": base_params, "lr": lr}],
            weight_decay=weight_decay,
        )
    return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def get_metric_score(y_true, y_pred, metric_name):
    if len(y_true) == 0:
        return 0.0
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    metric = metric_name.lower()
    try:
        if metric in ["auc", "auroc"]:
            return roc_auc_score(y_true, y_pred)
        if metric == "auprc":
            return average_precision_score(y_true, y_pred)
        if metric == "mae":
            return mean_absolute_error(y_true, y_pred)
        if metric == "spearman":
            s, _ = spearmanr(y_true, y_pred)
            return 0.0 if np.isnan(s) else float(s)
    except Exception:
        return 0.0
    return 0.0


def predict_full_dataset(model, loader, target_task, task_type, reg_scalers, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch_data, labels, _ in loader:
            x3d = batch_data["painn_data"][0].to(device)
            coords = batch_data["painn_data"][1].to(device)
            gin_data = tuple(x.to(device) for x in batch_data["gin_data"])
            fp_data = batch_data.get("fp")
            if fp_data is not None:
                fp_data = fp_data.to(device)
            out = model((x3d, coords), gin_data, fp_data)
            if target_task not in out["preds"]:
                continue
            pred = out["preds"][target_task].cpu().view(-1).numpy()
            label = labels[target_task].cpu().view(-1).numpy()
            y_pred.extend(pred)
            y_true.extend(label)
    y_pred, y_true = np.asarray(y_pred), np.asarray(y_true)
    if task_type == "classification":
        return y_true, torch.sigmoid(torch.tensor(y_pred)).numpy()
    scaler = reg_scalers.get(target_task)
    if scaler is not None:
        return scaler.inverse_transform(y_true), scaler.inverse_transform(y_pred)
    return y_true, y_pred


def train_one_seed(model, train_loader, valid_loader, test_loader,
                   target_task, task_type, metric_name, higher_is_better,
                   reg_scalers, cls_stats, task_params, device):
    epochs = int(task_params.get("max_epochs", 60))
    lr = float(task_params.get("lr", 1e-4))
    wd = float(task_params.get("weight_decay", 1e-3))
    grad_clip = float(task_params.get("grad_clip", 1.0))
    accum_steps = int(getattr(cfg.TrainingConfig, "ACCUMULATION_STEPS", 1))

    optimizer = build_optimizer(model, lr, wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    top_states = []
    best_score = -float("inf") if higher_is_better else float("inf")

    for epoch in range(1, epochs + 1):
        epoch_params = make_task_only_params(task_params)
        model.train()
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Ep {epoch:02d}", leave=False)
        epoch_loss = 0.0

        for batch_idx, (batch_data, labels, masks) in enumerate(pbar):
            x3d = batch_data["painn_data"][0].to(device)
            coords = batch_data["painn_data"][1].to(device)
            gin_data = tuple(x.to(device) for x in batch_data["gin_data"])
            fp_data = batch_data.get("fp")
            if fp_data is not None:
                fp_data = fp_data.to(device)
            labels = {k: v.to(device) for k, v in labels.items()}
            masks = {k: v.to(device) for k, v in masks.items()}

            out = model((x3d, coords), gin_data, fp_data)
            loss, _, _, _ = mfef_loss_function(
                out["preds"], labels, masks, model, epoch_params, out,
                cls_stats=cls_stats,
            )
            if torch.isnan(loss):
                continue
            loss = loss / accum_steps
            loss.backward()
            if (batch_idx + 1) % accum_steps == 0 or batch_idx == len(train_loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad()
            epoch_loss += loss.item() * accum_steps

        scheduler.step()

        # Validation
        y_val_true, y_val_pred = predict_full_dataset(model, valid_loader, target_task,
                                                      task_type, reg_scalers, device)
        val_score = get_metric_score(y_val_true, y_val_pred, metric_name)

        # Keep top-K checkpoints
        top_states.append({
            "score": float(val_score),
            "epoch": epoch,
            "state": copy.deepcopy({k: v.cpu().clone() for k, v in model.state_dict().items()}),
        })
        top_states = sorted(top_states, key=lambda x: x["score"], reverse=higher_is_better)[:BEST_K]

        # Test monitoring
        y_test_true, y_test_pred = predict_full_dataset(model, test_loader, target_task,
                                                        task_type, reg_scalers, device)
        test_score = get_metric_score(y_test_true, y_test_pred, metric_name)
        print(f"Ep {epoch:02d} | Loss: {epoch_loss/len(train_loader):.3f} | "
              f"Val: {val_score:.4f} | Test: {test_score:.4f}")

    return top_states


def run_task(target_task):
    group = admet_group(path="data/")
    benchmark = group.get(target_task)
    benchmark_name = benchmark["name"]
    device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 90)
    print(f"Task-only ablation (no physics loss) | {target_task}")
    print("=" * 90)

    test_df_tdc = benchmark["test"]
    train_raw, valid_raw = group.get_train_valid_split(benchmark_name, split_type='default', seed=42)
    full_tv = pd.concat([train_raw, valid_raw]).reset_index(drop=True)

    all_predictions = []
    for seed in SEEDS:
        set_seed(seed)
        splits = scaffold_kfold_split(full_tv, smiles_col='Drug', k=5, seed=seed)
        train_fold, valid_fold = splits[0]   # use first fold for this seed

        task_params = copy.deepcopy(cfg.get_task_params(target_task))
        task_type = cfg.TASK_TYPES[target_task]
        metric_name = OFFICIAL_METRIC_MAP.get(target_task.lower(),
                                              "auroc" if task_type == "classification" else "mae")
        higher_better = metric_name.lower() in ["auc", "auroc", "auprc", "spearman"]

        active_tasks = [target_task]   # no auxiliaries in task-only ablation

        # Build dataframes with scaling
        proc_train = extract_df_by_tdc_list(train_fold, target_task)
        proc_valid = extract_df_by_tdc_list(valid_fold, target_task)
        proc_test = extract_df_by_tdc_list(test_df_tdc, target_task)

        # Combine with background (if MAX_BG != -1)
        if MAX_BG != -1:
            used_smiles = set(proc_train["canon_smiles"]) | set(proc_valid["canon_smiles"]) | set(proc_test["canon_smiles"])
            bg = MASTER_DF[~MASTER_DF["canon_smiles"].isin(used_smiles)].copy()
            available = [t for t in active_tasks if t in bg.columns]
            if available:
                bg = bg.dropna(subset=available, how="all")
            else:
                bg = bg.iloc[:0]
            if MAX_BG > 0 and len(bg) > MAX_BG:
                bg = bg.sample(n=MAX_BG, random_state=seed)
            train_df = pd.concat([proc_train, bg], ignore_index=True)
        else:
            train_df = proc_train

        reg_scalers, cls_stats = fit_scalers_and_cls_stats(train_df, active_tasks)
        train_norm = apply_regression_scalers(train_df, reg_scalers)
        valid_norm = apply_regression_scalers(proc_valid, reg_scalers)
        test_norm = apply_regression_scalers(proc_test, reg_scalers)

        # DataLoaders
        batch_size = int(task_params.get("batch_size", cfg.TrainingConfig.BATCH_SIZE))
        train_loader = DataLoader(
            MFEFADMETDataset(train_norm, active_tasks),
            batch_size=batch_size, shuffle=True, collate_fn=pad_collate_fn, drop_last=True
        )
        valid_loader = DataLoader(
            MFEFADMETDataset(valid_norm, active_tasks),
            batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn
        )
        test_loader = DataLoader(
            MFEFADMETDataset(test_norm, active_tasks),
            batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn
        )

        model = build_model(task_params, device)
        top_states = train_one_seed(
            model=model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            test_loader=test_loader,
            target_task=target_task,
            task_type=task_type,
            metric_name=metric_name,
            higher_is_better=higher_better,
            reg_scalers=reg_scalers,
            cls_stats=cls_stats,
            task_params=task_params,
            device=device,
        )

        # Ensemble top-K states
        states = [s["state"] for s in top_states[:BEST_K]]
        y_true, y_pred = None, []
        for state in states:
            model.load_state_dict(state, strict=True)
            _, pred = predict_full_dataset(model, test_loader, target_task,
                                           task_type, reg_scalers, device)
            y_pred.append(pred)
        y_pred = np.mean(np.vstack(y_pred), axis=0)
        all_predictions.append({benchmark_name: y_pred.tolist()})

        # Save model
        save_dir = os.path.join(os.path.dirname(__file__), RESULT_DIR, target_task)
        os.makedirs(save_dir, exist_ok=True)
        torch.save({
            "seed": seed,
            "top_states": top_states,
        }, os.path.join(save_dir, f"seed{seed}.pt"))

    print("\n" + "=" * 80)
    print(f"Submitting {len(all_predictions)} seeds to TDC evaluate_many...")
    results = group.evaluate_many(all_predictions)
    print("Official results (mean ± std):")
    print(results)
    with open(os.path.join(save_dir, "official_results.txt"), "w") as f:
        f.write(str(results))
    return results


def main():
    load_master_cache()
    tasks = list(cfg.TASK_TYPES.keys()) if RUN_TASK == "all" else [RUN_TASK]
    all_results = {}
    for task in tasks:
        all_results[task] = run_task(task)
    summary_path = os.path.join(os.path.dirname(__file__), RESULT_DIR, "summary.txt")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        for task, res in all_results.items():
            f.write(f"{task}: {res}\n")
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
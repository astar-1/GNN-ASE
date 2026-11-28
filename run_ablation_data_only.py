# -*- coding: utf-8 -*-
# run_ablation_data_only.py
"""
Strict single-task Data-Only ablation script.

This script intentionally removes:
1) Abraham / physical branch
2) Physics supervision / physics loss
3) Auxiliary tasks from config.py
4) Multi-task uncertainty weighting
5) Background molecule multitask pool
6) All prediction heads except the target task.

Retained:
- The same 1D + 2D + 3D molecular encoder used by DataOnlyModel
- Task-level hyperparameters
- TDC split protocol
- 5 seeds x 5 scaffold folds
- Intra-seed 5-fold prediction ensembling
- TDC group.evaluate() / group.evaluate_many()
"""

import os
import copy
import random
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from tdc.benchmark_group import admet_group
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
from sklearn.metrics import (
    roc_auc_score,
    mean_absolute_error,
    average_precision_score,
)
from scipy.stats import spearmanr

import config as cfg
from utils import ASE_loss_function, OFFICIAL_METRIC_MAP
from data_processor import MFEFADMETDataset, pad_collate_fn
from model_data_only import DataOnlyModel

# Suppress RDKit warnings
RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")

# Global variables
MASTER_DF = None
SMILES_COL = None
TOTAL_ENVS = cfg.NUM_ENVIRONMENTS


# ============================================================
# Reproducibility & Acceleration
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# ============================================================
# Data Utilities
# ============================================================
def canonicalize_smiles(s):
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return str(s)


def load_perfect_master_cache():
    global MASTER_DF, SMILES_COL, TOTAL_ENVS

    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt"),
        os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt"),
    ]

    cache_path = next((p for p in candidates if os.path.exists(p)), None)
    if cache_path is None:
        raise FileNotFoundError("Cannot find cached_admet_22_with_fp.pt")

    print(f"Loading master cache: {cache_path} ...")
    loaded_data = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data

    TOTAL_ENVS = 9
    SMILES_COL = "smiles" if "smiles" in MASTER_DF.columns else "SMILES"

    if "fp" not in MASTER_DF.columns:
        from data_processor import get_morgan_fingerprint
        MASTER_DF["fp"] = MASTER_DF[SMILES_COL].apply(
            lambda s: (
                get_morgan_fingerprint(Chem.MolFromSmiles(str(s)))
                if Chem.MolFromSmiles(str(s))
                else [0.0] * 210
            )
        )

    MASTER_DF["canon_smiles"] = MASTER_DF[SMILES_COL].apply(canonicalize_smiles)
    print(f"Successfully loaded {len(MASTER_DF)} molecules.\n")


def extract_df_by_tdc_list(tdc_df, task_name):
    canon_list = [canonicalize_smiles(s) for s in tdc_df["Drug"].tolist()]
    ordered_df = pd.DataFrame({"canon_smiles": canon_list})

    master_unique = MASTER_DF.drop_duplicates(subset=["canon_smiles"])
    target_df = pd.merge(ordered_df, master_unique, on="canon_smiles", how="left")

    label_map = {
        canonicalize_smiles(row["Drug"]): float(row["Y"])
        for _, row in tdc_df.iterrows()
    }
    target_df[task_name] = target_df["canon_smiles"].map(label_map)

    missing = (
        target_df[SMILES_COL].isna().sum()
        if SMILES_COL in target_df.columns
        else 0
    )
    if missing > 0:
        raise RuntimeError(f"{task_name}: {missing} TDC molecules could not match cached features.")
    return target_df


# ============================================================
# Metrics
# ============================================================
def get_metric_score(y_true, y_pred, metric_name):
    if len(y_true) == 0:
        return 0.0

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metric_name = metric_name.lower()

    try:
        if metric_name in ("auc", "auroc"):
            return roc_auc_score(y_true, y_pred)
        if metric_name == "auprc":
            return average_precision_score(y_true, y_pred)
        if metric_name == "mae":
            return mean_absolute_error(y_true, y_pred)
        if metric_name == "spearman":
            v, _ = spearmanr(y_true, y_pred)
            return v if not np.isnan(v) else 0.0
    except Exception:
        return 0.0
    return 0.0


@torch.no_grad()
def predict_full_dataset(model, loader, target_task, task_type, reg_stats, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        for batch_data, labels, masks in loader:
            painn_data = (
                batch_data["painn_data"][0].to(device),
                batch_data["painn_data"][1].to(device),
            )
            gin_data = tuple(x.to(device) for x in batch_data["gin_data"])
            fp_data = batch_data["fp"].to(device)

            out = model(painn_data, gin_data, fp_data)
            pred = out["preds"][target_task]

            if task_type == "classification":
                pred = torch.sigmoid(pred)

            pred = pred.detach().cpu().view(-1).numpy()
            label = labels[target_task].cpu().view(-1).numpy()
            mask = masks[target_task].cpu().view(-1).numpy().astype(bool)

            if mask.sum() > 0:
                y_pred.extend(pred[mask].tolist())
                y_true.extend(label[mask].tolist())

    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    if task_type == "regression":
        stats = reg_stats.get(target_task, {"mean": 0.0, "std": 1.0})
        y_pred = y_pred * stats["std"] + stats["mean"]
        y_true = y_true * stats["std"] + stats["mean"]

    return y_true, y_pred


# ============================================================
# Scaffold split
# ============================================================
def scaffold_kfold_split(df, smiles_col="Drug", k=5, seed=42):
    scaffolds = defaultdict(list)
    for idx, row in df.iterrows():
        try:
            s = row.get(smiles_col)
            if not s:
                continue
            mol = Chem.MolFromSmiles(str(s))
            if mol:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                scaffolds[sc].append(idx)
        except Exception:
            pass

    scaffold_sets = sorted(scaffolds.values(), key=lambda x: len(x), reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(scaffold_sets)

    folds = [[] for _ in range(k)]
    for scaffold_set in scaffold_sets:
        min_fold_idx = np.argmin([len(f) for f in folds])
        folds[min_fold_idx].extend(scaffold_set)

    splits = []
    for i in range(k):
        valid_indices = folds[i]
        train_indices = []
        for j in range(k):
            if i != j:
                train_indices.extend(folds[j])

        train_df = df.loc[train_indices].reset_index(drop=True)
        valid_df = df.loc[valid_indices].reset_index(drop=True)
        splits.append((train_df, valid_df))
    return splits


# ============================================================
# Single-fold training: strict single-task + Data-Only
# ============================================================
def train_one_fold(train_df_tdc, valid_df_tdc, test_df_tdc, task_name, device, args, fold_idx, seed):
    task_params = copy.deepcopy(cfg.get_task_params(task_name))

    # Force strict single-task / Data-Only
    task_params["aux_tasks"] = []
    task_params["phys_weight"] = 0.0
    task_params["bio_weight"] = 0.0
    task_params["disable_uncertainty"] = True

    max_epochs = args.epochs if args.epochs is not None else task_params.get("max_epochs", 100)
    lr = task_params.get("lr", 1e-4)
    weight_decay = task_params.get("weight_decay", 1e-4)
    batch_size_train = args.batch_size if args.batch_size is not None else task_params.get("batch_size", 32)
    batch_size_eval = args.batch_size_eval
    ACCUMULATION_STEPS = getattr(cfg.TrainingConfig, "ACCUMULATION_STEPS", 1)

    task_type = cfg.TASK_TYPES.get(task_name, "regression")
    active_tasks = [task_name]

    train_df = extract_df_by_tdc_list(train_df_tdc, task_name)
    valid_df = extract_df_by_tdc_list(valid_df_tdc, task_name)
    test_df = extract_df_by_tdc_list(test_df_tdc, task_name)

    reg_stats, cls_stats = {}, {}

    if task_type == "regression":
        vals = train_df[task_name].dropna().values.astype(float)
        if len(vals) == 0:
            raise RuntimeError(f"{task_name}: no regression labels in training fold.")
        std = float(np.std(vals))
        if std < 1e-12:
            std = 1.0

        reg_stats[task_name] = {"mean": float(np.mean(vals)), "std": std}
        stats = reg_stats[task_name]

        for df_ptr in (train_df, valid_df, test_df):
            mask = df_ptr[task_name].notna()
            df_ptr.loc[mask, task_name] = (df_ptr.loc[mask, task_name] - stats["mean"]) / stats["std"]
    else:
        labels = train_df[task_name].dropna().values.astype(float)
        if len(labels) > 0:
            pos_ratio = np.mean(labels == 1.0)
            cls_stats[task_name] = {"alpha": float(np.clip(1.0 - pos_ratio, 0.1, 0.9))}
        else:
            cls_stats[task_name] = {"alpha": 0.5}

    loader_kwargs = dict(
        collate_fn=pad_collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        MFEFADMETDataset(train_df, active_tasks),
        batch_size=batch_size_train,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    valid_loader = DataLoader(
        MFEFADMETDataset(valid_df, active_tasks),
        batch_size=batch_size_eval,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        MFEFADMETDataset(test_df, active_tasks),
        batch_size=batch_size_eval,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    actual_node_dim = train_df.iloc[0]["atom_features"].shape[1]
    single_task_map = {task_name: cfg.TASK_MAP[task_name]}

    model = DataOnlyModel(
        num_atom_features=actual_node_dim,
        hidden_dim=task_params.get("hidden_dim", args.hidden_dim),
        num_layers=task_params.get("num_layers", args.num_layers),
        num_environments=TOTAL_ENVS,
        task_to_env_map=single_task_map,
        task_types={task_name: cfg.TASK_TYPES[task_name]},
        dropout=task_params.get("dropout", 0.5),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)

    official_metric = OFFICIAL_METRIC_MAP.get(
        task_name.lower(),
        "auroc" if task_type == "classification" else "mae",
    )
    metric_name = official_metric.lower()
    higher_is_better = metric_name in ("auc", "auroc", "auprc", "spearman")

    save_dir = os.path.join(args.save_dir, task_name)
    os.makedirs(save_dir, exist_ok=True)
    weight_path = os.path.join(save_dir, f"best_seed{seed}_fold{fold_idx}.pt")

    # Silent checkpoint resume
    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        else:
            model.load_state_dict(checkpoint, strict=True)

        _, y_test_pred_final = predict_full_dataset(
            model, test_loader, task_name, task_type, reg_stats, device
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return y_test_pred_final

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_score = -float("inf") if higher_is_better else float("inf")
    best_model_state = None
    best_epoch = 0

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"   fold {fold_idx}",
            leave=False,
            dynamic_ncols=True,
            bar_format='{desc} |{bar:20}| {rate_fmt}'
        )

        for batch_idx, (batch_data, labels, masks) in enumerate(pbar):
            x_3d = batch_data["painn_data"][0].to(device)
            coords_3d = batch_data["painn_data"][1].to(device)

            if model.training:
                coords_3d = coords_3d + torch.randn_like(coords_3d) * 0.05

            painn_data = (x_3d, coords_3d)
            gin_data = tuple(x.to(device) for x in batch_data["gin_data"])
            fp_data = batch_data["fp"].to(device)

            labels = {task_name: labels[task_name].to(device)}
            masks = {task_name: masks[task_name].to(device)}

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(painn_data, gin_data, fp_data)

                loss, task_loss, phys_loss, loss_dict = ASE_loss_function(
                    predictions=out["preds"],
                    labels=labels,
                    masks=masks,
                    model=model,
                    task_params=task_params,
                    outputs=out,
                    cls_stats=cls_stats,
                    anchors=None,
                    task_name=task_name,
                )

                if torch.isnan(loss):
                    continue

                loss_scaled = loss / ACCUMULATION_STEPS

            scaler.scale(loss_scaled).backward()

            should_step = (
                (batch_idx + 1) % ACCUMULATION_STEPS == 0
                or (batch_idx + 1) == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        scheduler.step()

        y_val_true, y_val_pred = predict_full_dataset(
            model, valid_loader, task_name, task_type, reg_stats, device
        )
        val_score = get_metric_score(y_val_true, y_val_pred, metric_name)

        is_better = (
            val_score > best_val_score if higher_is_better
            else val_score < best_val_score
        )
        if is_better:
            best_val_score = val_score
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy({
                k: v.cpu().clone() for k, v in model.state_dict().items()
            })

    if best_model_state is None:
        raise RuntimeError(f"{task_name} seed={seed} fold={fold_idx}: no valid checkpoint.")

    model.load_state_dict(best_model_state, strict=True)

    torch.save(
        {
            "model_state_dict": best_model_state,
            "task": task_name,
            "seed": seed,
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "best_val_score": float(best_val_score),
            "setting": "single_task_data_only",
        },
        weight_path,
    )

    _, y_test_pred = predict_full_dataset(
        model, test_loader, task_name, task_type, reg_stats, device
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return y_test_pred


# ============================================================
# Official 5 seeds x 5 folds benchmark
# ============================================================
def run_official_benchmark(args):
    load_perfect_master_cache()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    group = admet_group(path=args.tdc_path)
    tdc_task_name = args.task
    internal_task_name = args.task.lower()
    benchmark = group.get(tdc_task_name)

    repetitions = args.seeds
    ensemble_size = args.folds
    predictions_list = []

    print(f"[{tdc_task_name.upper()}] | seeds={repetitions}")

    for seed in range(1, repetitions + 1):
        set_seed(seed)

        test_df = benchmark["test"]
        train_df_raw, valid_df_raw = group.get_train_valid_split(
            benchmark=benchmark["name"],
            split_type="default",
            seed=seed,
        )

        full_tv_df = pd.concat([train_df_raw, valid_df_raw]).reset_index(drop=True)

        cv_splits = scaffold_kfold_split(
            full_tv_df, smiles_col="Drug", k=ensemble_size, seed=seed
        )

        fold_predictions = []
        with tqdm(cv_splits, desc=f"   seed {seed}", leave=False,
                  dynamic_ncols=True, bar_format='{desc} |{bar:20}| {rate_fmt}') as progress:
            for fold_idx, (train_fold, valid_fold) in enumerate(progress, start=1):
                y_pred_fold = train_one_fold(
                    train_fold, valid_fold, test_df,
                    internal_task_name, device, args,
                    fold_idx=fold_idx, seed=seed,
                )
                fold_predictions.append(y_pred_fold)

        y_pred_ensemble = np.mean(np.vstack(fold_predictions), axis=0).tolist()
        predictions = {benchmark["name"]: y_pred_ensemble}
        predictions_list.append(predictions)

        seed_score = group.evaluate(predictions)
        metric_name = list(seed_score[benchmark['name']].keys())[0]
        val = seed_score[benchmark['name']][metric_name]
        print(f"seed={seed}: {metric_name.upper()}={val:.6f}")

    official_results = group.evaluate_many(predictions_list)
    print(official_results)

    return official_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", type=str, default="dili")
    parser.add_argument("--save_dir", type=str, default="result_ablation_data_only")
    parser.add_argument("--tdc_path", type=str, default="data/")
    parser.add_argument(
        "--device", type=str, default="cuda:1",
        help='e.g. "auto", "cuda", "cuda:0", "cuda:1", or "cpu"'
    )

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--batch_size_eval", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)

    args = parser.parse_args()
    run_official_benchmark(args)
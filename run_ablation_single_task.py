# run_ablation_single_task.py
# -*- coding: utf-8 -*-

import os
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
import copy
import random
import json
from collections import defaultdict

from tdc.benchmark_group import admet_group
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
from sklearn.metrics import roc_auc_score, mean_absolute_error, average_precision_score
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

import config as cfg
from model import GNN_ASE
from utils import ASE_loss_function, OFFICIAL_METRIC_MAP
from data_processor import MFEFADMETDataset, pad_collate_fn

# Suppress RDKit warnings
RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")

MASTER_DF = None
SMILES_COL = None
TOTAL_ENVS = cfg.NUM_ENVIRONMENTS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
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


def load_perfect_master_cache():
    global MASTER_DF, SMILES_COL, TOTAL_ENVS
    data_path = os.path.join(os.path.dirname(__file__), "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")

    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")

    print(f"Loading master cache: {cache_path} ...")
    loaded_data = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data
    TOTAL_ENVS = cfg.NUM_ENVIRONMENTS
    SMILES_COL = 'smiles' if 'smiles' in MASTER_DF.columns else 'SMILES'

    if 'anchors' not in MASTER_DF.columns:
        from data_processor import calculate_physical_anchors
        MASTER_DF['anchors'] = MASTER_DF[SMILES_COL].apply(
            lambda s: calculate_physical_anchors(Chem.MolFromSmiles(str(s)))
            if Chem.MolFromSmiles(str(s)) else [0.0] * 5
        )
    if 'fp' not in MASTER_DF.columns:
        from data_processor import get_morgan_fingerprint
        MASTER_DF['fp'] = MASTER_DF[SMILES_COL].apply(
            lambda s: get_morgan_fingerprint(Chem.MolFromSmiles(str(s)))
            if Chem.MolFromSmiles(str(s)) else [0.0] * 210
        )

    MASTER_DF['canon_smiles'] = MASTER_DF[SMILES_COL].apply(canonicalize_smiles)
    print(f"Successfully loaded {len(MASTER_DF)} molecules.\n")


def extract_df_by_tdc_list(tdc_df, task_name):
    tdc_canon_list = [canonicalize_smiles(s) for s in tdc_df['Drug'].tolist()]
    ordered_df = pd.DataFrame({'canon_smiles': tdc_canon_list})
    master_unique = MASTER_DF.drop_duplicates(subset=['canon_smiles'])
    target_df = pd.merge(ordered_df, master_unique, on='canon_smiles', how='left')
    tdc_label_map = {
        canonicalize_smiles(row['Drug']): float(row['Y'])
        for _, row in tdc_df.iterrows()
    }
    target_df[task_name] = target_df['canon_smiles'].map(tdc_label_map)
    return target_df


def get_metric_score(y_true, y_pred, metric_name):
    if len(y_true) == 0:
        return 0.0
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    metric_name = metric_name.lower()
    try:
        if metric_name in ('auc', 'auroc'):
            return roc_auc_score(y_true, y_pred)
        if metric_name == 'auprc':
            return average_precision_score(y_true, y_pred)
        if metric_name == 'mae':
            return mean_absolute_error(y_true, y_pred)
        if metric_name == 'spearman':
            s, _ = spearmanr(y_true, y_pred)
            return s if not np.isnan(s) else 0.0
    except Exception:
        return 0.0
    return 0.0


def predict_full_dataset(model, loader, target_task, task_type, reg_stats, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for batch_data, labels, masks in loader:
                painn_data = (batch_data['painn_data'][0].to(device), batch_data['painn_data'][1].to(device))
                gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
                fp_data = batch_data['fp'].to(device)
                output_dict = model(painn_data, gin_data, fp_data)

                if target_task not in output_dict['preds']:
                    continue

                pred_logits = output_dict['preds'][target_task]
                prob = torch.sigmoid(pred_logits).cpu().view(-1).numpy() \
                    if task_type == 'classification' else pred_logits.cpu().view(-1).numpy()

                raw_label = labels[target_task].cpu().view(-1).numpy()
                mask_arr = masks[target_task].cpu().view(-1).numpy().astype(bool)
                if mask_arr.sum() > 0:
                    y_pred.extend(prob[mask_arr].tolist())
                    y_true.extend(raw_label[mask_arr].tolist())

    y_pred, y_true = np.array(y_pred), np.array(y_true)
    if task_type == 'regression':
        stats = reg_stats.get(target_task, {'mean': 0.0, 'std': 1.0})
        y_pred = y_pred * stats['std'] + stats['mean']
        y_true = y_true * stats['std'] + stats['mean']
    return y_true, y_pred


def scaffold_kfold_split(df, smiles_col='Drug', k=5, seed=42):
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
        val_indices = folds[i]
        train_indices = []
        for j in range(k):
            if i != j:
                train_indices.extend(folds[j])
        splits.append((df.loc[train_indices].reset_index(drop=True), df.loc[val_indices].reset_index(drop=True)))
    return splits


def train_one_fold(train_df_tdc, valid_df_tdc, test_df_tdc, task_name, device, args, fold_idx, seed):
    task_params = cfg.get_task_params(task_name)
    max_epochs = args.epochs if args.epochs else task_params.get('max_epochs', 100)
    lr = task_params.get('lr', 1e-4)
    weight_decay = task_params.get('weight_decay', 1e-4)
    batch_size_train = args.batch_size or task_params.get('batch_size', 32)
    batch_size_eval = 16
    ACCUMULATION_STEPS = getattr(cfg.TrainingConfig, "ACCUMULATION_STEPS", 1)
    task_type = cfg.TASK_TYPES.get(task_name, 'regression')

    active_tasks = [task_name]

    proc_train_df = extract_df_by_tdc_list(train_df_tdc, task_name)
    proc_valid_df = extract_df_by_tdc_list(valid_df_tdc, task_name)
    proc_test_df = extract_df_by_tdc_list(test_df_tdc, task_name)

    # Core change: Isolate background molecules, only use target task training data
    final_train_df = proc_train_df.copy()

    current_reg_stats = {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == 'regression':
            vals = final_train_df[t].dropna().values.astype(float)
            if len(vals) > 0:
                current_reg_stats[t] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}

    current_cls_stats = {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == 'classification':
            labels = final_train_df[t].dropna().values.astype(float)
            if len(labels) > 0:
                current_cls_stats[t] = {'alpha': float(np.clip(1.0 - np.mean(labels == 1.0), 0.1, 0.9))}
            else:
                current_cls_stats[t] = {'alpha': 0.5}

    train_norm = final_train_df.copy()
    val_norm = proc_valid_df.copy()
    test_norm = proc_test_df.copy()
    for t, stats in current_reg_stats.items():
        for df_ptr in [train_norm, val_norm, test_norm]:
            if t in df_ptr.columns:
                mask = df_ptr[t].notna()
                df_ptr.loc[mask, t] = (df_ptr.loc[mask, t] - stats['mean']) / stats['std']

    # No WeightedRandomSampler needed as there is no background pool
    train_loader = DataLoader(
        MFEFADMETDataset(train_norm, active_tasks),
        batch_size=batch_size_train, shuffle=True,
        collate_fn=pad_collate_fn, drop_last=True
    )
    valid_loader = DataLoader(
        MFEFADMETDataset(val_norm, active_tasks),
        batch_size=batch_size_eval, shuffle=False, collate_fn=pad_collate_fn
    )
    test_loader = DataLoader(
        MFEFADMETDataset(test_norm, active_tasks),
        batch_size=batch_size_eval, shuffle=False, collate_fn=pad_collate_fn
    )

    actual_node_dim = final_train_df.iloc[0]['atom_features'].shape[1]

    model = GNN_ASE(
        num_atom_features=actual_node_dim,
        hidden_dim=task_params.get('hidden_dim', args.hidden_dim),
        num_layers=args.num_layers,
        num_environments=TOTAL_ENVS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=task_params.get('dropout', 0.5),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)

    metric_name = OFFICIAL_METRIC_MAP.get(task_name.lower(),
                                          'auroc' if task_type == 'classification' else 'mae').lower()
    higher_is_better = metric_name in ('auc', 'auroc', 'auprc', 'spearman')

    # Checkpoint resume
    save_dir = os.path.join(args.save_dir, task_name)
    os.makedirs(save_dir, exist_ok=True)
    weight_path = os.path.join(save_dir, f"best_single_task_seed{seed}_fold{fold_idx}.pt")

    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        y_test_true_final, y_test_pred_final = predict_full_dataset(model, test_loader, task_name, task_type,
                                                                    current_reg_stats, device)
        return y_test_pred_final

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    best_val_score = -float('inf') if higher_is_better else float('inf')
    best_model_state = None

    for epoch in range(max_epochs):
        current_epoch_params = copy.deepcopy(task_params)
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
            x_3d = batch_data['painn_data'][0].to(device)
            coords_3d = batch_data['painn_data'][1].to(device)
            if model.training:
                coords_3d = coords_3d + torch.randn_like(coords_3d) * 0.05
            painn_data = (x_3d, coords_3d)
            gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
            fp_data = batch_data['fp'].to(device)

            anchors = batch_data.get('anchors', None)
            if anchors is not None:
                anchors = anchors.to(device)

            labels_t = {k: v.to(device) for k, v in labels.items()}
            masks_t = {k: v.to(device) for k, v in masks.items()}

            with torch.cuda.amp.autocast():
                out = model(painn_data, gin_data, fp_data)

                loss, task_loss, phys_loss, _ = ASE_loss_function(
                    predictions=out['preds'], labels=labels_t, masks=masks_t, model=model,
                    task_params=current_epoch_params, outputs=out, cls_stats=current_cls_stats,
                    anchors=anchors, task_name=task_name
                )

                aux_branch = torch.zeros((), device=device)
                if not torch.isnan(loss) and 'extras' in out and 'train' in out['extras'] and task_name in \
                        out['extras']['train'].get('data_preds', {}):
                    d_pred = out['extras']['train']['data_preds'][task_name]
                    p_pred = out['extras']['train']['phys_preds'][task_name]
                    label_k = labels_t[task_name]
                    mask_k = masks_t[task_name].bool()

                    if mask_k.any():
                        if task_type == 'regression':
                            aux_data = F.smooth_l1_loss(d_pred[mask_k], label_k[mask_k])
                            aux_phys = F.smooth_l1_loss(p_pred[mask_k], label_k[mask_k])
                        else:
                            aux_data = F.binary_cross_entropy_with_logits(d_pred[mask_k], label_k[mask_k])
                            aux_phys = F.binary_cross_entropy_with_logits(p_pred[mask_k], label_k[mask_k])
                        aux_branch = 0.5 * (aux_data + aux_phys)
                        loss = loss + 0.5 * aux_branch

                if not torch.isnan(loss):
                    loss = loss / ACCUMULATION_STEPS

            if not torch.isnan(loss):
                scaler.scale(loss).backward()
                if (batch_idx + 1) % ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

        lr_scheduler.step()

        y_val_true, y_val_pred = predict_full_dataset(model, valid_loader, task_name, task_type, current_reg_stats,
                                                      device)
        val_score = get_metric_score(y_val_true, y_val_pred, metric_name)

        is_better = (val_score > best_val_score) if higher_is_better else (val_score < best_val_score)
        if is_better:
            best_val_score = val_score
            best_model_state = copy.deepcopy({k: v.cpu().clone() for k, v in model.state_dict().items()})

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        torch.save({'model_state_dict': best_model_state}, weight_path)

    y_test_true_final, y_test_pred_final = predict_full_dataset(model, test_loader, task_name, task_type,
                                                                current_reg_stats, device)
    del model, optimizer
    torch.cuda.empty_cache()

    return y_test_pred_final


def main(args):
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.save_dir, exist_ok=True)

    load_perfect_master_cache()
    group = admet_group(path='data/')

    if args.task.lower() == 'all':
        tasks_to_run = list(cfg.TASK_TYPES.keys())
    else:
        tasks_to_run = [args.task]

    for task_name in tasks_to_run:
        benchmark = group.get(task_name)
        test_df_tdc = benchmark['test']
        predictions_list = []

        print(f"[{task_name.upper()}] | seeds=5")

        for rep_i, seed in enumerate(range(1, 6)):
            set_seed(seed)

            train_df_raw, valid_df_raw = group.get_train_valid_split(
                benchmark=benchmark['name'], split_type='default', seed=seed
            )
            full_tv_df = pd.concat([train_df_raw, valid_df_raw]).reset_index(drop=True)
            cv_splits = scaffold_kfold_split(full_tv_df, smiles_col='Drug', k=5, seed=seed)

            fold_preds = []

            with tqdm(cv_splits, desc=f"   seed {seed}", leave=False,
                      dynamic_ncols=True, bar_format='{desc} |{bar:20}| {rate_fmt}') as progress:
                for fold_i, (train_fold, valid_fold) in enumerate(progress):
                    y_pred = train_one_fold(
                        train_fold, valid_fold, test_df_tdc, task_name, device, args,
                        fold_idx=fold_i + 1, seed=seed
                    )
                    fold_preds.append(y_pred)

            y_pred_ensemble = np.mean(np.vstack(fold_preds), axis=0)
            predictions_dict = {benchmark['name']: y_pred_ensemble.tolist()}
            predictions_list.append(predictions_dict)

            seed_score = group.evaluate(predictions_dict)
            metric_key = list(seed_score[benchmark['name']].keys())[0]
            val = seed_score[benchmark['name']][metric_key]
            print(f"seed={seed}: {metric_key.upper()}={val:.6f}")

        official_results = group.evaluate_many(predictions_list)
        print(official_results)

        save_file = os.path.join(args.save_dir, f"{task_name}_single_task_results.json")
        with open(save_file, 'w') as f:
            json.dump(official_results, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='cyp3a4_veith', help='Task name, or "all" for all tasks')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--save_dir', type=str, default='./result_ablation_single_task')
    args = parser.parse_args()
    main(args)
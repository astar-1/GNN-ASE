# run_ablation.py
"""
Ablation: Replace physics-informed heads with vanilla MLP heads.
This removes the Abraham-derived physical pathway entirely.
"""
import os
import copy
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tdc.benchmark_group import admet_group

import config as cfg
from model import MFEFModel
from utils import mfef_loss_function, OFFICIAL_METRIC_MAP
from data_processor import MFEFADMETDataset, pad_collate_fn
from run_tdc_leaderboard import (
    set_seed,
    load_perfect_master_cache,
    extract_df_by_tdc_list,
    get_metric_score,
    predict_full_dataset,
    TOTAL_ENVS,
)


def scaffold_kfold_split(df, smiles_col='Drug', k=5, seed=42):
    """Scaffold-based k-fold split."""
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


class VanillaMLPHead(nn.Module):
    """Data-only prediction head that ignores physics inputs."""
    def __init__(self, feature_dim, hidden_dim, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, global_feat, description, env_emb_a, env_emb_b, energy_diff):
        # Only use global features, ignore all physical inputs
        return self.net(global_feat).squeeze(-1)


def train_one_fold_ablation(train_df_tdc, valid_df_tdc, test_df_tdc, task_name,
                            device, args, fold_idx, seed, save_dir):
    task_params = cfg.get_task_params(task_name)
    max_epochs = args.epochs or task_params.get('max_epochs', 100)
    task_type = cfg.TASK_TYPES.get(task_name, 'regression')
    task_params['phys_weight'] = 0.0  # ensure physical loss is off

    proc_train = extract_df_by_tdc_list(train_df_tdc, task_name)
    proc_valid = extract_df_by_tdc_list(valid_df_tdc, task_name)
    proc_test = extract_df_by_tdc_list(test_df_tdc, task_name)

    actual_node_dim = proc_train.iloc[0]['atom_features'].shape[1]

    model = MFEFModel(
        num_atom_features=actual_node_dim,
        hidden_dim=task_params.get('hidden_dim', 128),
        num_layers=args.num_layers,
        num_environments=TOTAL_ENVS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    # Replace heads with vanilla MLP
    for i, name in enumerate(model.task_names):
        feat_dim = model.heads[i].data_stream[0].in_features
        model.heads[i] = VanillaMLPHead(
            feature_dim=feat_dim,
            hidden_dim=task_params.get('hidden_dim', 128),
            dropout=task_params.get('dropout', 0.5)
        ).to(device)

    train_loader = DataLoader(
        MFEFADMETDataset(proc_train, [task_name]),
        batch_size=args.batch_size, shuffle=True, collate_fn=pad_collate_fn
    )
    valid_loader = DataLoader(
        MFEFADMETDataset(proc_valid, [task_name]),
        batch_size=32, collate_fn=pad_collate_fn
    )
    test_loader = DataLoader(
        MFEFADMETDataset(proc_test, [task_name]),
        batch_size=32, collate_fn=pad_collate_fn
    )

    optimizer = optim.AdamW(model.parameters(), lr=task_params.get('lr', 1e-4))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    metric_name = OFFICIAL_METRIC_MAP.get(task_name.lower(), 'mae')
    higher_better = metric_name.lower() in ['auc', 'auroc', 'auprc', 'spearman']
    best_score = -1e9 if higher_better else 1e9
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        for batch_data, labels, masks in train_loader:
            optimizer.zero_grad()
            painn_data = (batch_data['painn_data'][0].to(device),
                          batch_data['painn_data'][1].to(device))
            gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
            fp_data = batch_data['fp'].to(device)
            out = model(painn_data, gin_data, fp_data=fp_data)

            loss, _, _, _ = mfef_loss_function(
                out['preds'],
                {k: v.to(device) for k, v in labels.items()},
                {k: v.to(device) for k, v in masks.items()},
                model,
                task_params,
                out,
                cls_stats={},
                anchors=None,
                task_name=task_name
            )
            loss.backward()
            optimizer.step()
        scheduler.step()

        _, y_val = predict_full_dataset(model, valid_loader, task_name,
                                        task_type, {}, device)
        val_score = get_metric_score(proc_valid[task_name].values, y_val, metric_name)

        if (val_score > best_score) if higher_better else (val_score < best_score):
            best_score = val_score
            best_state = copy.deepcopy(model.state_dict())

    os.makedirs(save_dir, exist_ok=True)
    torch.save(best_state, os.path.join(save_dir, f"fold{fold_idx}.pt"))

    model.load_state_dict(best_state)
    _, y_test = predict_full_dataset(model, test_loader, task_name,
                                     task_type, {}, device)
    return y_test


def run_ablation_benchmark(args):
    load_perfect_master_cache()
    group = admet_group(path='data/')
    benchmark = group.get(args.task)
    task_name = args.task.lower()
    set_seed(1)

    print("\n" + "=" * 60)
    print(f"Ablation (Vanilla MLP head) on {args.task}")
    print("=" * 60)

    test_df = benchmark['test']
    train_raw, valid_raw = group.get_train_valid_split(
        benchmark=benchmark['name'], split_type='default', seed=1
    )
    full_tv = pd.concat([train_raw, valid_raw]).reset_index(drop=True)
    splits = scaffold_kfold_split(full_tv, k=5, seed=1)

    save_root = os.path.join(os.path.dirname(__file__), "result_ablation", task_name)
    fold_scores = []
    for i, (train_fold, valid_fold) in enumerate(splits):
        print(f"\n>>> Fold {i+1}/5")
        y_pred = train_one_fold_ablation(
            train_fold, valid_fold, test_df, task_name,
            device='cuda', args=args, fold_idx=i+1, seed=1,
            save_dir=save_root
        )
        score = get_metric_score(test_df['Y'].values, y_pred,
                                 OFFICIAL_METRIC_MAP.get(task_name, 'mae'))
        fold_scores.append(score)
        print(f"--- Fold {i+1} score: {score:.4f}")

    print("\n" + "=" * 50)
    print(f"Summary: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print("=" * 50)

    with open(os.path.join(save_root, "summary.txt"), "w") as f:
        f.write(f"Task: {args.task}\nMean: {np.mean(fold_scores):.4f}\nStd: {np.std(fold_scores):.4f}\nFolds: {fold_scores}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='bbb_martins')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()
    run_ablation_benchmark(args)
# run_data_only_mtl_robustness.py
# -*- coding: utf-8 -*-
"""
纯数据基线 + 多任务学习 (Data-Only MTL) 鲁棒性测试脚本
保留：辅助任务 (aux_tasks)、背景分子池 (raw_bg)、多任务不确定性加权。
移除：所有物理引擎组件、物理预测头、物理约束 Loss。
数据协议：与完整模型 (run_tdc_robustness_2.py) 绝对对齐的严格 20% 目标数据抽样和防泄漏机制。
"""

import os
import copy
import json
import random
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score, mean_absolute_error, average_precision_score
from scipy.stats import spearmanr

import config as cfg
import utils
from data_processor import MFEFADMETDataset, pad_collate_fn
from tdc.benchmark_group import admet_group

# 🚨 核心导入：纯数据驱动模型 🚨
from model_data_only import DataOnlyModel

MASTER_DF = None
SMILES_COL = None
TOTAL_ENVS = 9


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

    print(f"\n>>> 加载主缓存: {cache_path} ...")
    loaded_data = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data
    TOTAL_ENVS = 9
    SMILES_COL = 'smiles' if 'smiles' in MASTER_DF.columns else 'SMILES'

    if 'fp' not in MASTER_DF.columns:
        from data_processor import get_morgan_fingerprint
        MASTER_DF['fp'] = MASTER_DF[SMILES_COL].apply(
            lambda s: get_morgan_fingerprint(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) else [0.0] * 210
        )
    MASTER_DF['canon_smiles'] = MASTER_DF[SMILES_COL].apply(canonicalize_smiles)
    print(f">>> 成功加载 {len(MASTER_DF)} 个分子。")


def extract_df_by_tdc_list(tdc_df, task_name):
    tdc_canon_list = [canonicalize_smiles(s) for s in tdc_df['Drug'].tolist()]
    ordered_df = pd.DataFrame({'canon_smiles': tdc_canon_list})
    master_unique = MASTER_DF.drop_duplicates(subset=['canon_smiles'])
    target_df = pd.merge(ordered_df, master_unique, on='canon_smiles', how='left')
    tdc_label_map = {canonicalize_smiles(row['Drug']): float(row['Y']) for _, row in tdc_df.iterrows()}
    target_df[task_name] = target_df['canon_smiles'].map(tdc_label_map)
    return target_df


def get_metric_score(y_true, y_pred, metric_name):
    if len(y_true) == 0: return 0.0
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    metric_name = metric_name.lower()
    try:
        if metric_name in ('auc', 'auroc'): return roc_auc_score(y_true, y_pred)
        if metric_name == 'auprc': return average_precision_score(y_true, y_pred)
        if metric_name == 'mae': return mean_absolute_error(y_true, y_pred)
        if metric_name == 'spearman':
            s, _ = spearmanr(y_true, y_pred)
            return s if not np.isnan(s) else 0.0
    except Exception:
        return 0.0
    return 0.0


def predict_full_dataset(model_inst, loader, target_task, task_type, reg_stats, device):
    model_inst.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for batch_data, labels, masks in loader:
                painn_data = (batch_data['painn_data'][0].to(device), batch_data['painn_data'][1].to(device))
                gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
                fp_data = batch_data['fp'].to(device)

                output_dict = model_inst(painn_data, gin_data, fp_data)

                if target_task not in output_dict['preds']: continue

                pred_logits = output_dict['preds'][target_task]
                prob = torch.sigmoid(pred_logits).cpu().view(
                    -1).numpy() if task_type == 'classification' else pred_logits.cpu().view(-1).numpy()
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
            if not s: continue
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
            if i != j: train_indices.extend(folds[j])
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

    # 🚨 保留 MTL：加载配置中的辅助任务
    aux_tasks = task_params.get('aux_tasks', [])
    active_tasks = [task_name] + aux_tasks

    if not (0.0 < args.train_ratio <= 1.0):
        raise ValueError("train_ratio must be in (0, 1].")

    full_train_df = extract_df_by_tdc_list(train_df_tdc, task_name)
    proc_train_df = full_train_df.copy()

    # 🚨 仅对主任务进行数据缩水抽样 🚨
    if args.train_ratio < 1.0:
        original_size = len(proc_train_df)
        proc_train_df = proc_train_df.sample(frac=args.train_ratio, random_state=seed)
        print(
            f"   [数据稀疏化] 主任务目标数据从 {original_size} 缩减至 {len(proc_train_df)} ({args.train_ratio * 100}%)")

    proc_valid_df = extract_df_by_tdc_list(valid_df_tdc, task_name)
    proc_test_df = extract_df_by_tdc_list(test_df_tdc, task_name)

    # 🚨 严格防泄漏 MTL 数据准备逻辑 (同 run_tdc_robustness_2.py) 🚨
    full_train_keys = set(full_train_df["canon_smiles"])
    retained_keys = set(proc_train_df["canon_smiles"])
    valid_keys = set(proc_valid_df["canon_smiles"])
    test_keys = set(proc_test_df["canon_smiles"])

    if (full_train_keys & valid_keys) or (full_train_keys & test_keys) or (valid_keys & test_keys):
        raise RuntimeError("Cross-split canonical SMILES overlap detected!")

    if aux_tasks:
        forbidden = valid_keys | test_keys | retained_keys
        raw_bg = MASTER_DF.loc[~MASTER_DF["canon_smiles"].isin(forbidden)].copy()

        # 确保背景分子中绝对不包含主任务的标签
        if task_name not in raw_bg.columns:
            raw_bg[task_name] = np.nan
        raw_bg.loc[:, task_name] = np.nan

        for t in aux_tasks:
            if t not in raw_bg.columns:
                raw_bg[t] = np.nan
        raw_bg = raw_bg.dropna(subset=aux_tasks, how="all").copy()

        if set(raw_bg["canon_smiles"]) & (retained_keys | valid_keys | test_keys):
            raise RuntimeError("Leakage: Auxiliary background contains retained/validation/test molecules")
    else:
        raw_bg = proc_train_df.iloc[0:0].copy()

    final_train_df = pd.concat([proc_train_df, raw_bg], ignore_index=True)
    n_tgt, n_bg = len(proc_train_df), len(raw_bg)

    counts = {t: int(final_train_df[t].notna().sum()) if t in final_train_df else 0 for t in active_tasks}
    print(f"   [STRICT MTL LOW-DATA] retained_primary={n_tgt}; auxiliary_background={n_bg}")
    print(f"   [STRICT MTL AUDIT] supervised label counts: {counts}")
    assert counts[task_name] == n_tgt

    current_reg_stats, current_cls_stats = {}, {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == 'regression':
            vals = final_train_df[t].dropna().values.astype(float)
            if len(vals) > 0: current_reg_stats[t] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
        elif cfg.TASK_TYPES.get(t) == 'classification':
            labels = final_train_df[t].dropna().values.astype(float)
            if len(labels) > 0:
                current_cls_stats[t] = {'alpha': float(np.clip(1.0 - np.mean(labels == 1.0), 0.1, 0.9))}
            else:
                current_cls_stats[t] = {'alpha': 0.5}

    train_norm, val_norm, test_norm = final_train_df.copy(), proc_valid_df.copy(), proc_test_df.copy()
    for t, stats in current_reg_stats.items():
        for df_ptr in [train_norm, val_norm, test_norm]:
            if t in df_ptr.columns:
                mask = df_ptr[t].notna()
                df_ptr.loc[mask, t] = (df_ptr.loc[mask, t] - stats['mean']) / stats['std']

    # 🚨 保留多任务采样器 🚨
    if n_tgt > 0 and n_bg > 0:
        weights = [1.0 / n_tgt] * n_tgt + [1.0 / n_bg] * n_bg
    else:
        weights = [1.0] * (n_tgt + n_bg)
    sampler = WeightedRandomSampler(torch.DoubleTensor(weights), len(weights), replacement=True)

    train_loader = DataLoader(
        MFEFADMETDataset(train_norm, active_tasks),
        batch_size=batch_size_train, sampler=sampler,
        collate_fn=pad_collate_fn, drop_last=True
    )
    valid_loader = DataLoader(MFEFADMETDataset(val_norm, active_tasks), batch_size=batch_size_eval, shuffle=False,
                              collate_fn=pad_collate_fn)
    test_loader = DataLoader(MFEFADMETDataset(test_norm, active_tasks), batch_size=batch_size_eval, shuffle=False,
                             collate_fn=pad_collate_fn)

    actual_node_dim = final_train_df.iloc[0]['atom_features'].shape[1]

    # 🚨 实例化纯数据驱动模型 🚨
    model_inst = DataOnlyModel(
        num_atom_features=actual_node_dim, hidden_dim=task_params.get('hidden_dim', args.hidden_dim),
        num_layers=args.num_layers, num_environments=TOTAL_ENVS, task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES, dropout=task_params.get('dropout', 0.5), encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)

    metric_name = utils.OFFICIAL_METRIC_MAP.get(task_name.lower(),
                                                'auroc' if task_type == 'classification' else 'mae').lower()
    higher_is_better = metric_name in ('auc', 'auroc', 'auprc', 'spearman')

    save_dir = os.path.join(args.out_dir, f"{task_name}_mtl_strict20_ratio_{args.train_ratio}")
    os.makedirs(save_dir, exist_ok=True)
    weight_path = os.path.join(save_dir, f"data_only_mtl_seed{seed}_fold{fold_idx}.pt")

    # 断点续跑
    if os.path.exists(weight_path):
        print(f"      ✅ 检测到已存在权重: {weight_path}")
        print(f"      ⏩ 跳过训练，直接加载进行推理...")
        checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        model_inst.load_state_dict(checkpoint['model_state_dict'])

        y_test_true_raw, y_test_pred_raw = predict_full_dataset(
            model_inst, test_loader, task_name, task_type, current_reg_stats, device
        )
        full_score = get_metric_score(y_test_true_raw, y_test_pred_raw, metric_name)
        print(f"      🏁 [Fold {fold_idx} Loaded from Checkpoint] Test={full_score:.4f}")
        del model_inst
        torch.cuda.empty_cache()
        return y_test_pred_raw

    optimizer = optim.Adam(model_inst.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    best_val_score = -float('inf') if higher_is_better else float('inf')
    best_model_state = None
    best_epoch = 0

    for epoch in range(max_epochs):
        model_inst.train()
        epoch_loss = epoch_task_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"   [Fold {fold_idx} Ep {epoch + 1:02d}]", leave=False)

        for batch_idx, (batch_data, labels, masks) in enumerate(pbar):
            painn_data = (batch_data['painn_data'][0].to(device), batch_data['painn_data'][1].to(device))
            if model_inst.training:
                painn_data = (painn_data[0], painn_data[1] + torch.randn_like(painn_data[1]) * 0.05)
            gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
            fp_data = batch_data['fp'].to(device)
            labels_t = {k: v.to(device) for k, v in labels.items()}
            masks_t = {k: v.to(device) for k, v in masks.items()}

            with torch.cuda.amp.autocast():
                out = model_inst(painn_data, gin_data, fp_data)

                loss, task_loss, phys_loss, _ = utils.ASE_loss_function(
                    predictions=out['preds'], labels=labels_t, masks=masks_t, model=model_inst,
                    task_params=task_params, outputs=out, cls_stats=current_cls_stats, task_name=task_name
                )

                if not torch.isnan(loss):
                    loss = loss / ACCUMULATION_STEPS

            if not torch.isnan(loss):
                scaler.scale(loss).backward()
                if (batch_idx + 1) % ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model_inst.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                epoch_loss += loss.item() * ACCUMULATION_STEPS
                epoch_task_loss += task_loss.item()
                pbar.set_postfix({'L': f"{loss.item() * ACCUMULATION_STEPS:.3f}", 'Tsk': f"{task_loss.item():.3f}"})

        lr_scheduler.step()

        y_val_true, y_val_pred = predict_full_dataset(model_inst, valid_loader, task_name, task_type, current_reg_stats,
                                                      device)
        val_score = get_metric_score(y_val_true, y_val_pred, metric_name)
        is_better = (val_score > best_val_score) if higher_is_better else (val_score < best_val_score)

        if is_better:
            best_val_score = val_score
            best_model_state = copy.deepcopy({k: v.cpu().clone() for k, v in model_inst.state_dict().items()})
            best_epoch = epoch + 1

    if best_model_state is not None:
        model_inst.load_state_dict(best_model_state)
        torch.save({'model_state_dict': best_model_state}, weight_path)

    y_test_true, y_test_pred = predict_full_dataset(model_inst, test_loader, task_name, task_type, current_reg_stats,
                                                    device)
    full_score = get_metric_score(y_test_true, y_test_pred, metric_name)
    print(f"      🏁 [Fold {fold_idx} Summary] Best Val @ Ep {best_epoch:02d} | Full Test={full_score:.4f}")

    del model_inst, optimizer
    torch.cuda.empty_cache()
    return y_test_pred


def main(args):
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  🔥 Data-Only MTL 基线鲁棒性测试 (保留辅助任务，无物理约束)")
    print(f"  Target Data Ratio: {args.train_ratio * 100}%")
    print(f"{'=' * 70}\n")

    load_perfect_master_cache()
    group = admet_group(path='data/')

    if args.task.lower() == 'all':
        tasks_to_run = list(cfg.TASK_TYPES.keys())
    else:
        tasks_to_run = [args.task]

    for task_name in tasks_to_run:
        print(f"\n" + "⭐" * 35)
        print(f"  🚀 正在启动任务: {task_name}")
        print("⭐" * 35 + "\n")

        benchmark = group.get(task_name)
        test_df_tdc = benchmark['test']
        predictions_list = []

        for rep_i, seed in enumerate(range(1, 6)):
            set_seed(seed)
            print(f"\n🚀 [{task_name} Run {rep_i + 1}/5] | Seed {seed} | 5x5 Scaffold CV")

            train_df_raw, valid_df_raw = group.get_train_valid_split(benchmark=benchmark['name'], split_type='default',
                                                                     seed=seed)
            full_tv_df = pd.concat([train_df_raw, valid_df_raw]).reset_index(drop=True)
            cv_splits = scaffold_kfold_split(full_tv_df, smiles_col='Drug', k=5, seed=seed)

            fold_preds = []
            for fold_i, (train_fold, valid_fold) in enumerate(cv_splits):
                print(f"   🔄 Fold {fold_i + 1}/5")
                y_pred = train_one_fold(train_fold, valid_fold, test_df_tdc, task_name, device, args,
                                        fold_idx=fold_i + 1, seed=seed)
                fold_preds.append(y_pred)

            y_pred_ensemble = np.mean(np.vstack(fold_preds), axis=0)
            predictions_dict = {benchmark['name']: y_pred_ensemble.tolist()}
            predictions_list.append(predictions_dict)

            seed_score = group.evaluate(predictions_dict)
            metric_key = list(seed_score[benchmark['name']].keys())[0]
            val = seed_score[benchmark['name']][metric_key]
            print(f"   🎯 {task_name} Run {rep_i + 1} (Seed {seed}) 集成得分 ({metric_key}): {val:.4f}")

        print(f"\n🎉 5x5 Data-Only MTL 小样本鲁棒性测试完毕 [{task_name}]：")
        official_results = group.evaluate_many(predictions_list)
        print(official_results)

        save_file = os.path.join(args.out_dir,
                                 f"{task_name}_data_only_mtl_strict20_ratio_{args.train_ratio}_results.json")
        with open(save_file, 'w') as f:
            json.dump(official_results, f, indent=2)
        print(f"💾 结果已保存至: {save_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='ames', help='指定任务名，或输入 "all" 运行全部 22 个任务')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--out_dir', type=str, default='./result_robustness_data_mtl_strict20')
    parser.add_argument('--train_ratio', type=float, default=0.2,
                        help='Fraction of training data to use (e.g., 0.2 for 20%)')
    args = parser.parse_args()
    main(args)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate saved GNN-ASE checkpoints only (never trains)."""
from __future__ import annotations

import argparse
import csv
import io
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tdc.benchmark_group import admet_group
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error
from scipy.stats import spearmanr
from tqdm.auto import tqdm

import config as cfg
import run_tdc_leaderboard as runner
from data_processor import MFEFADMETDataset, pad_collate_fn
from model import GNN_ASE
from model_data_only import DataOnlyModel
from model_physics_only import PhysicsOnlyModel
from utils import OFFICIAL_METRIC_MAP

# Silence repetitive RDKit messages without affecting evaluation.
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")


@contextlib.contextmanager
def quiet_output(enabled=True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


# 🚨 预设的标准命名规则
EXPERIMENTS = {
    'full': ('Full_model', 'best_seed{seed}_fold{fold}.pt'),
    'data_only': ('Data_only', 'best_seed{seed}_fold{fold}.pt'),
    'no_physics_loss': ('No_physics', 'data_only_mtl_seed{seed}_fold{fold}.pt'),
    'physics_only': ('Physics_only', 'best_seed{seed}_fold{fold}.pt'),
    'single_task': ('Single_task', 'best_single_task_seed{seed}_fold{fold}.pt'),
    'no_anchor': ('No_anchor', 'best_no_anchor_seed{seed}_fold{fold}.pt'),

    # Robustness 实验的文件夹映射
    'data_robustness': ('Data_only_robustness', 'data_only_seed{seed}_fold{fold}.pt'),
    'tdc_robustness': ('Full_model_robustness', 'best_fold{fold}.pt'),
    'no_physics_robustness': ('No_physics_robustness', 'data_only_mtl_seed{seed}_fold{fold}.pt'),
}
FOLD_PATTERNS = {k: v[1] for k, v in EXPERIMENTS.items()}
DIR_NAMES = {k: v[0] for k, v in EXPERIMENTS.items()}
LOW_DATA = {'data_robustness', 'tdc_robustness', 'no_physics_robustness'}
STRICT_LOW_DATA = {'tdc_robustness', 'no_physics_robustness'}

SINGLE_TASK = {'data_only', 'single_task', 'data_robustness'}
MODEL_CLASSES = {
    'full': GNN_ASE,
    'data_only': DataOnlyModel,
    'no_physics_loss': DataOnlyModel,
    'physics_only': PhysicsOnlyModel,
    'single_task': GNN_ASE,
    'no_anchor': GNN_ASE,
    'data_robustness': DataOnlyModel,
    'tdc_robustness': GNN_ASE,
    'no_physics_robustness': DataOnlyModel,
}
CANONICAL_ORDER = [
    'caco2_wang', 'bioavailability_ma', 'lipophilicity_astrazeneca',
    'solubility_aqsoldb', 'hia_hou', 'pgp_broccatelli', 'bbb_martins',
    'ppbr_az', 'vdss_lombardo', 'cyp2c9_veith', 'cyp2d6_veith',
    'cyp3a4_veith', 'cyp2c9_substrate_carbonmangels',
    'cyp2d6_substrate_carbonmangels', 'cyp3a4_substrate_carbonmangels',
    'half_life_obach', 'clearance_hepatocyte_az',
    'clearance_microsome_az', 'ld50_zhu', 'herg', 'ames', 'dili',
]

PER_SEED_COLS = ['experiment', 'task', 'metric', 'seed', 'folds_used', 'score', 'complete']
SUMMARY_COLS = ['experiment', 'task', 'metric', 'seeds_used', 'mean', 'std', 'mean_std', 'complete', 'skipped_seeds']
PRED_COLS = ['experiment', 'task', 'seed', 'index', 'y_true', 'y_pred']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root', default='checkpoints', type=Path)
    p.add_argument('--experiment', default='all')
    p.add_argument('--task', default='all')
    p.add_argument('--list-experiments', action='store_true')
    p.add_argument('--train-ratio', type=float, default=0.2)
    p.add_argument('--scan-only', action='store_true')
    p.add_argument('--data-root', default='data', type=Path)
    p.add_argument('--out-dir', default='test_results', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    p.add_argument('--folds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    p.add_argument('--num-layers', type=int, default=3)
    p.add_argument('--cv-folds', type=int, default=5)
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='auto')
    p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--skip-tested', dest='skip_tested', action='store_true', default=True)
    p.add_argument('--no-skip-tested', dest='skip_tested', action='store_false')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--continue-on-error', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--save-predictions', action='store_true')
    return p.parse_args()


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)


def load_existing_csv(path):
    if not path.is_file():
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict('records')
    except Exception:
        return []


def experiment_dir(root, exp, override=None):
    return (Path(override) if override else Path(root) / DIR_NAMES[exp]).resolve()


def path_for(root, exp, task, seed, fold, train_ratio=0.2):
    """定位具体的权重文件路径：先精确匹配，失败则自动模糊匹配。"""
    filename = FOLD_PATTERNS[exp].format(seed=seed, fold=fold)
    base = experiment_dir(root, exp)

    # 1. 精确匹配路径
    if exp == 'data_robustness':
        candidates = [base / f'{task}_strict20_ratio_{train_ratio}' / filename, base / task / filename]
    elif exp == 'tdc_robustness':
        candidates = [base / f'{task}_ratio_{train_ratio:g}' / f'seed_{seed}' / filename, base / task / filename]
    elif exp == 'no_physics_robustness':
        candidates = [base / f'{task}_mtl_strict20_ratio_{train_ratio}' / filename, base / task / filename]
    else:
        candidates = [base / task / filename, base / filename]

    for p in candidates:
        if p.is_file():
            return p

    # 2. 🚨 模糊匹配兜底：如果命名不规则，自动搜索
    search_dir = base / task if (base / task).is_dir() else base
    if not search_dir.is_dir():
        return None

    # 构造模糊搜索的 glob 模式
    if exp == 'tdc_robustness':
        # 这类实验文件名可能只有 fold，seed 在外层目录
        patterns = [f'*fold{fold}*.pt', f'*fold_{fold}*.pt']
    else:
        # 常规实验：需要包含 seed 和 fold
        patterns = [
            f'*seed{seed}*fold{fold}*.pt',
            f'*seed{seed}*fold_{fold}*.pt',
            f'*seed_{seed}*fold{fold}*.pt',
            f'*seed_{seed}*fold_{fold}*.pt'
        ]

    found_files = []
    for pat in patterns:
        for p in search_dir.rglob(pat):
            # tdc_robustness 必须要求路径里也带有 seed 标记，防止错认
            if exp == 'tdc_robustness' and f'seed_{seed}' not in str(p) and f'seed{seed}' not in str(p):
                continue
            found_files.append(p)

    if found_files:
        # 如果有多个，优先选择带 best 的文件名
        best_files = [p for p in found_files if 'best' in p.name.lower()]
        chosen = best_files[0] if best_files else found_files[0]

        # 打印一次提示，避免用户觉得莫名其妙
        if not hasattr(path_for, '_warned'):
            path_for._warned = set()
        if (exp, task) not in path_for._warned:
            print(f'   ⚠️ [自动模糊匹配] {exp}/{task} 标准命名不存在，识别到: {chosen.name}')
            path_for._warned.add((exp, task))

        return chosen

    return None


def available_tasks(root, exp, train_ratio=0.2):
    base = experiment_dir(root, exp)
    if not base.is_dir():
        return set()
    if exp == 'data_robustness':
        suffix = f'_strict20_ratio_{train_ratio}'
        tasks = {p.name[:-len(suffix)] for p in base.iterdir() if
                 p.is_dir() and p.name.endswith(suffix) and any(p.glob('*.pt'))}
        tasks.update({p.name.lower() for p in base.iterdir() if
                      p.is_dir() and any(p.glob('*.pt')) and not p.name.endswith(suffix)})
        return tasks
    if exp == 'tdc_robustness':
        suffix = f'_ratio_{train_ratio:g}'
        tasks = {p.name[:-len(suffix)] for p in base.iterdir() if
                 p.is_dir() and p.name.endswith(suffix) and any(p.rglob('best_fold*.pt'))}
        tasks.update({p.name.lower() for p in base.iterdir() if
                      p.is_dir() and any(p.glob('*.pt')) and not p.name.endswith(suffix)})
        return tasks
    if exp == 'no_physics_robustness':
        suffix = f'_mtl_strict20_ratio_{train_ratio}'
        tasks = {p.name[:-len(suffix)] for p in base.iterdir() if
                 p.is_dir() and p.name.endswith(suffix) and any(p.glob('*.pt'))}
        tasks.update({p.name.lower() for p in base.iterdir() if
                      p.is_dir() and any(p.glob('*.pt')) and not p.name.endswith(suffix)})
        return tasks

    return {p.name.lower() for p in base.iterdir() if p.is_dir() and any(p.glob('*.pt'))}


def score(y, pred, metric):
    metric = metric.lower()
    if metric in ('auc', 'auroc'): return float(roc_auc_score(y, pred))
    if metric == 'auprc': return float(average_precision_score(y, pred))
    if metric == 'mae': return float(mean_absolute_error(y, pred))
    if metric == 'spearman':
        result = float(spearmanr(y, pred).statistic)
        if not np.isfinite(result): raise ValueError('Spearman is undefined')
        return result
    raise ValueError(f'Unsupported metric: {metric}')


def fold_context(group, benchmark, exp, task, seed, fold, args):
    with quiet_output(not args.verbose):
        train_raw, val_raw = group.get_train_valid_split(
            benchmark=benchmark['name'], split_type='default', seed=seed)
        tv = pd.concat([train_raw, val_raw], ignore_index=True)
        splits = runner.scaffold_kfold_split(tv, smiles_col='Drug', k=args.cv_folds, seed=seed)
    train_tdc, valid_tdc = splits[fold - 1]
    params = cfg.get_task_params(task)
    tasks = [task] if exp in SINGLE_TASK else [task] + params.get('aux_tasks', [])

    train_df = runner.extract_df_by_tdc_list(train_tdc, task)
    valid_df = runner.extract_df_by_tdc_list(valid_tdc, task)
    test_df = runner.extract_df_by_tdc_list(benchmark['test'], task)

    if exp in SINGLE_TASK:
        combined = train_df.copy()
        if exp == 'data_robustness' and args.train_ratio < 1:
            combined = combined.sample(frac=args.train_ratio, random_state=seed)
    elif exp in STRICT_LOW_DATA:
        retained = (
            train_df.sample(frac=args.train_ratio, random_state=seed) if args.train_ratio < 1 else train_df.copy())
        aux = params.get('aux_tasks', [])
        if aux:
            forbidden = set(pd.concat([retained['canon_smiles'], valid_df['canon_smiles'], test_df['canon_smiles']]))
            bg = runner.MASTER_DF[~runner.MASTER_DF['canon_smiles'].isin(forbidden)].copy()
            bg[task] = np.nan
            for col in aux:
                if col not in bg: bg[col] = np.nan
            bg = bg.dropna(subset=aux, how='all')
            combined = pd.concat([retained, bg], ignore_index=True)
        else:
            combined = retained
    else:
        used = set(pd.concat([train_df['canon_smiles'], valid_df['canon_smiles'], test_df['canon_smiles']]).tolist())
        bg = runner.MASTER_DF[~runner.MASTER_DF['canon_smiles'].isin(used)].copy()
        cols = [t for t in tasks if t in bg.columns]
        if not cols: raise RuntimeError('No aux columns available')
        bg = bg.dropna(subset=cols, how='all')
        combined = pd.concat([train_df, bg], ignore_index=True)

    if len(combined) == 0: raise RuntimeError('Empty training set')

    stats = {}
    for t in tasks:
        if cfg.TASK_TYPES.get(t) == 'regression':
            values = combined[t].dropna().to_numpy(dtype=float)
            if len(values) == 0: raise RuntimeError(f'No labels for {t}')
            mu, sd = float(np.mean(values)), float(np.std(values))
            if sd < 1e-12: raise RuntimeError(f'Zero SD for {t}')
            stats[t] = {'mean': mu, 'std': sd}
            if t in test_df:
                mask = test_df[t].notna()
                test_df.loc[mask, t] = (test_df.loc[mask, t] - mu) / sd

    loader = DataLoader(MFEFADMETDataset(test_df, tasks), batch_size=args.batch_size, shuffle=False,
                        collate_fn=pad_collate_fn)
    node_dim = int(combined.iloc[0]['atom_features'].shape[1])
    return loader, stats, node_dim, params


def make_model(exp, task, node_dim, params, args, device):
    kwargs = dict(num_atom_features=node_dim, hidden_dim=params.get('hidden_dim', args.hidden_dim),
                  num_layers=(params.get('num_layers', args.num_layers) if exp in {'data_only',
                                                                                   'physics_only'} else args.num_layers),
                  num_environments=runner.TOTAL_ENVS,
                  task_to_env_map=({task: cfg.TASK_MAP[task]} if exp == 'data_only' else cfg.TASK_MAP),
                  task_types=({task: cfg.TASK_TYPES[task]} if exp == 'data_only' else cfg.TASK_TYPES),
                  dropout=params.get('dropout', 0.5), encoder_type=cfg.ModelConfig.ENCODER_TYPE)
    return MODEL_CLASSES[exp](**kwargs).to(device)


@torch.inference_mode()
def infer(model, loader, task, stats, device):
    model.eval()
    yp, yt = [], []
    for batch, labels, masks in loader:
        three_d = tuple(t.to(device) for t in batch['painn_data'])
        two_d = tuple(t.to(device) for t in batch['gin_data'])
        fp = batch['fp'].to(device) if batch.get('fp') is not None else None
        out = model(three_d, two_d, fp)
        preds = out['preds'][task].detach().float().view(-1)
        if cfg.TASK_TYPES[task] == 'classification': preds = preds.sigmoid()
        y = labels[task].detach().float().view(-1)
        mask = masks[task].detach().bool().view(-1)
        yp.extend(preds.cpu().numpy()[mask.cpu().numpy()].tolist())
        yt.extend(y.cpu().numpy()[mask.cpu().numpy()].tolist())
    yp, yt = np.asarray(yp, float), np.asarray(yt, float)
    if cfg.TASK_TYPES[task] == 'regression':
        mu = stats[task]['mean'];
        sd = stats[task]['std']
        yp, yt = yp * sd + mu, yt * sd + mu
    return yt, yp


def evaluate_task(group, exp, task, args, device, prediction_rows):
    with quiet_output(not args.verbose):
        benchmark = group.get(task)
    metric = OFFICIAL_METRIC_MAP.get(task.lower(),
                                     'auroc' if cfg.TASK_TYPES[task] == 'classification' else 'mae').lower()
    per_seed = []
    skipped_seeds = []
    for seed in args.seeds:
        available = {}
        for fold in args.folds:
            available[fold] = path_for(args.checkpoint_root, exp, task, seed, fold, args.train_ratio)
        if not any(p is not None for p in available.values()):
            print(f'   seed={seed}: SKIP (no checkpoints)')
            skipped_seeds.append(seed)
            continue
        missing = [f'{seed}:{fold}' for fold in args.folds if available[fold] is None]
        if missing and not args.allow_partial:
            print(f'   seed={seed}: SKIP (missing folds: {missing})')
            skipped_seeds.append(seed)
            continue

        fold_preds, fold_y = [], None
        label = f'{exp.upper()} | {task} | seed {seed}'
        with tqdm(args.folds, desc=label, unit='model', dynamic_ncols=True, leave=False, mininterval=0.15) as progress:
            for fold in progress:
                ckpt = available[fold]
                if ckpt is None: continue
                loader, stats, node_dim, params = fold_context(group, benchmark, exp, task, seed, fold, args)
                model = make_model(exp, task, node_dim, params, args, device)
                saved = torch.load(ckpt, map_location='cpu', weights_only=False)
                model.load_state_dict(saved.get('model_state_dict', saved), strict=True)
                true, pred = infer(model, loader, task, stats, device)
                del model
                if device.type == 'cuda': torch.cuda.empty_cache()
                fold_y = true
                fold_preds.append(pred)
        if not fold_preds: continue

        avg_pred = np.mean(np.stack(fold_preds), axis=0)
        result = score(fold_y, avg_pred, metric)
        per_seed.append({'experiment': exp, 'task': task, 'metric': metric, 'seed': seed, 'folds_used': len(fold_preds),
                         'score': result, 'complete': not bool(missing)})
        if args.save_predictions:
            prediction_rows.extend(
                dict(experiment=exp, task=task, seed=seed, index=i, y_true=float(y), y_pred=float(p)) for i, (y, p) in
                enumerate(zip(fold_y, avg_pred)))

    if not per_seed:
        return [], None

    vals = np.array([r['score'] for r in per_seed], float)
    mean = float(vals.mean());
    sd = float(vals.std(ddof=0))
    summary = dict(experiment=exp, task=task, metric=metric, seeds_used=len(vals), mean=mean, std=sd,
                   mean_std=f'{mean:.3f} +/- {sd:.3f}',
                   complete=(all(r['complete'] for r in per_seed) and len(per_seed) == len(args.seeds)),
                   skipped_seeds=len(skipped_seeds))
    print(f'{exp:18} {task:34} {metric.upper():8} {summary["mean_std"]}' + (
        f'   [{len(vals)}/{len(args.seeds)} seeds]' if len(vals) != len(args.seeds) else ''))
    return per_seed, summary


def main():
    args = parse_args()
    if args.overwrite: args.skip_tested = False
    if args.list_experiments:
        for k, v in DIR_NAMES.items(): print(f'{k:18} -> {v}  [{FOLD_PATTERNS[k]}]')
        return
    requested = list(FOLD_PATTERNS) if args.experiment.lower() == 'all' else [x.strip().lower() for x in
                                                                              args.experiment.split(',') if x.strip()]
    aliases = {'nophysicsloss': 'no_physics_loss', 'dataonly': 'data_only', 'full_model': 'full',
               'noanchor': 'no_anchor', 'nophysicsrobustness': 'no_physics_robustness'}
    requested = [aliases.get(x, x) for x in requested]
    unsupported = set(requested) - set(FOLD_PATTERNS)
    if unsupported: raise ValueError(f'Unsupported experiments: {sorted(unsupported)}')

    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(
        args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.scan_only:
        print('Checkpoint inventory (no training or inference):')
        for exp in requested:
            print(f'\n[{exp}] {experiment_dir(args.checkpoint_root, exp)}')
            tasks = ([t for t in CANONICAL_ORDER if t in available_tasks(args.checkpoint_root, exp,
                                                                         args.train_ratio)] if args.task.lower() == 'all' else [
                x.strip().lower() for x in args.task.split(',') if x.strip()])
            for task in tasks:
                found = [(seed, fold) for seed in args.seeds for fold in args.folds if
                         path_for(args.checkpoint_root, exp, task, seed, fold, args.train_ratio)]
                print(f'  {task}: {len(found)}/{len(args.seeds) * len(args.folds)} checkpoints')
        return

    per_seed_path = args.out_dir / 'per_seed.csv'
    summary_path = args.out_dir / 'summary.csv'
    all_seeds = [] if args.overwrite else load_existing_csv(per_seed_path)
    all_summary = [] if args.overwrite else load_existing_csv(summary_path)
    done_tasks = {(str(r['experiment']), str(r['task'])) for r in all_summary}

    with quiet_output(not args.verbose):
        runner.load_perfect_master_cache()
        group = admet_group(path=str(args.data_root))
    print("GNN-ASE checkpoint evaluation\n" + "-" * 76)

    prediction_rows = []
    failures = []
    for exp in requested:
        exp_dir = experiment_dir(args.checkpoint_root, exp)
        if not exp_dir.is_dir():
            print(f'SKIP: Missing experiment directory: {exp_dir}')
            continue
        if args.task.lower() == 'all':
            tasks = [t for t in CANONICAL_ORDER if t in available_tasks(args.checkpoint_root, exp, args.train_ratio)]
        else:
            tasks = [x.strip().lower() for x in args.task.split(',') if x.strip()]

        for task in tasks:
            if args.skip_tested and (exp, task) in done_tasks:
                print(f'\nSKIP (already in {summary_path.name}): {exp} / {task}')
                continue
            print(f'\n[{exp.upper()}] Task: {task} | seeds={len(args.seeds)}', flush=True)
            try:
                seeds, summary = evaluate_task(group, exp, task, args, device, prediction_rows)
                if summary is None:
                    print(f'SKIP: {exp} / {task} (insufficient checkpoints)')
                    continue
                all_seeds.extend(seeds)
                all_summary.append(summary)
                done_tasks.add((exp, task))
            except Exception as e:
                if not args.continue_on_error: raise
                failures.append(dict(experiment=exp, task=task, error=f'{type(e).__name__}: {e}'))
                print('ERROR:', failures[-1])

            # 每处理完一个任务立刻保存
            write_csv(per_seed_path, all_seeds, PER_SEED_COLS)
            write_csv(summary_path, all_summary, SUMMARY_COLS)

    print(f'\nFinished. CSV files: {args.out_dir.resolve()}')


if __name__ == '__main__':
    main()
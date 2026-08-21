# run_tdc_leaderboard.py
import os
import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
import copy
import random
from tdc.benchmark_group import admet_group
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
from sklearn.metrics import roc_auc_score, mean_absolute_error, average_precision_score
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, WeightedRandomSampler

import config as cfg
from model import MFEFModel
from utils import mfef_loss_function, OFFICIAL_METRIC_MAP
from data_processor import MFEFADMETDataset, pad_collate_fn

# Global variables
MASTER_DF = None
SMILES_COL = None
TOTAL_ENVS = 9

def set_seed(seed):
    """Fix random seed"""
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
    except:
        pass
    return str(s)

def load_perfect_master_cache():
    """Load preprocessed molecule cache (including features, fingerprints, etc.)"""
    global MASTER_DF, SMILES_COL, TOTAL_ENVS
    # Adjust according to actual paths
    data_path = os.path.join(os.path.dirname(__file__), "..", "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")
    print(f"\nLoading master cache: {cache_path} ...")
    loaded_data = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data
    TOTAL_ENVS = 9
    SMILES_COL = 'smiles' if 'smiles' in MASTER_DF.columns else 'SMILES'

    # If physical anchors or fingerprints are missing, complete them in real-time (assuming cache already contains them)
    if 'anchors' not in MASTER_DF.columns:
        from data_processor import calculate_physical_anchors
        print("Calculating physical anchors...")
        MASTER_DF['anchors'] = MASTER_DF[SMILES_COL].apply(
            lambda s: calculate_physical_anchors(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) else [0.0]*5
        )
    if 'fp' not in MASTER_DF.columns:
        from data_processor import get_morgan_fingerprint
        print("Generating Morgan fingerprints...")
        MASTER_DF['fp'] = MASTER_DF[SMILES_COL].apply(
            lambda s: get_morgan_fingerprint(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) else [0.0]*210
        )

    MASTER_DF['canon_smiles'] = MASTER_DF[SMILES_COL].apply(canonicalize_smiles)
    print(f"Successfully loaded {len(MASTER_DF)} molecules.")

def extract_df_by_tdc_list(tdc_df, task_name):
    """Extract corresponding rows from master based on TDC Drug list"""
    tdc_canon_list = [canonicalize_smiles(s) for s in tdc_df['Drug'].tolist()]
    ordered_df = pd.DataFrame({'canon_smiles': tdc_canon_list})
    master_unique = MASTER_DF.drop_duplicates(subset=['canon_smiles'])
    target_df = pd.merge(ordered_df, master_unique, on='canon_smiles', how='left')
    tdc_label_map = {canonicalize_smiles(row['Drug']): float(row['Y']) for _, row in tdc_df.iterrows()}
    target_df[task_name] = target_df['canon_smiles'].map(tdc_label_map)
    return target_df

def get_metric_score(y_true, y_pred, metric_name):
    if len(y_true) == 0:
        return 0.0
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    metric_name = metric_name.lower()
    try:
        if metric_name in ['auc', 'auroc']:
            return roc_auc_score(y_true, y_pred)
        elif metric_name == 'auprc':
            return average_precision_score(y_true, y_pred)
        elif metric_name == 'mae':
            return mean_absolute_error(y_true, y_pred)
        elif metric_name == 'spearman':
            s, _ = spearmanr(y_true, y_pred)
            return s if not np.isnan(s) else 0.0
    except:
        return 0.0
    return 0.0

def predict_full_dataset(model, loader, target_task, task_type, reg_stats, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch_data, labels, masks in loader:
            painn_data = (batch_data['painn_data'][0].to(device), batch_data['painn_data'][1].to(device))
            gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
            fp_data = batch_data['fp'].to(device)
            output_dict = model(painn_data, gin_data, fp_data)
            if target_task not in output_dict['preds']:
                continue
            pred_logits = output_dict['preds'][target_task]  # (B,)
            if task_type == 'classification':
                prob = torch.sigmoid(pred_logits).cpu().view(-1).numpy()
            else:
                prob = pred_logits.cpu().view(-1).numpy()
            raw_label = labels[target_task].cpu().view(-1).numpy()
            mask_arr = masks[target_task].cpu().view(-1).numpy().astype(bool)
            if mask_arr.sum() > 0:
                y_pred.extend(prob[mask_arr].tolist())
                y_true.extend(raw_label[mask_arr].tolist())
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    if task_type == 'regression':
        stats = reg_stats.get(target_task, {'mean': 0.0, 'std': 1.0})
        y_pred = y_pred * stats['std'] + stats['mean']
        y_true = y_true * stats['std'] + stats['mean']
    return y_true, y_pred

def train_one_fold(train_df_tdc, valid_df_tdc, test_df_tdc, task_name, device, args, fold_idx, seed):
    """Single fold training, returns test set predictions"""
    task_params = cfg.get_task_params(task_name)
    max_epochs = args.epochs if args.epochs else task_params.get('max_epochs', 100)
    lr = task_params.get('lr', 1e-4)
    weight_decay = task_params.get('weight_decay', 1e-4)
    batch_size_train = task_params.get('batch_size', 64)
    batch_size_eval = 16
    ACCUMULATION_STEPS = getattr(cfg.TrainingConfig, "ACCUMULATION_STEPS", 1)

    task_type = cfg.TASK_TYPES.get(task_name, 'regression')
    aux_tasks = task_params.get('aux_tasks', [])
    active_tasks = [task_name] + aux_tasks

    # Extract data from TDC splits
    proc_train_df = extract_df_by_tdc_list(train_df_tdc, task_name)
    proc_valid_df = extract_df_by_tdc_list(valid_df_tdc, task_name)
    proc_test_df = extract_df_by_tdc_list(test_df_tdc, task_name)

    # Get unused background molecules (for auxiliary multitask learning)
    used_smiles_set = set(proc_train_df['canon_smiles'].tolist() +
                          proc_valid_df['canon_smiles'].tolist() +
                          proc_test_df['canon_smiles'].tolist())
    raw_bg = MASTER_DF[~MASTER_DF['canon_smiles'].isin(used_smiles_set)].copy()
    available_cols = [t for t in active_tasks if t in raw_bg.columns]
    raw_bg = raw_bg.dropna(subset=available_cols, how='all')
    final_train_df = pd.concat([proc_train_df, raw_bg], ignore_index=True)

    # Calculate mean and std for regression tasks (for normalization)
    current_reg_stats = {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == 'regression':
            vals = final_train_df[t].dropna().values.astype(float)
            if len(vals) > 0:
                current_reg_stats[t] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}

    # For classification tasks, no normalization needed, but keep stats for reference
    current_cls_stats = {}
    for t in active_tasks:
        if cfg.TASK_TYPES.get(t) == 'classification':
            labels = final_train_df[t].dropna().values.astype(float)
            if len(labels) > 0:
                pos_ratio = np.mean(labels == 1.0)
                alpha_val = float(np.clip(1.0 - pos_ratio, 0.1, 0.9))
                current_cls_stats[t] = {'alpha': alpha_val}
            else:
                current_cls_stats[t] = {'alpha': 0.5}

    # Normalize regression task labels
    train_norm = final_train_df.copy()
    val_norm = proc_valid_df.copy()
    test_norm = proc_test_df.copy()
    for t, stats in current_reg_stats.items():
        for df_ptr in [train_norm, val_norm, test_norm]:
            if t in df_ptr.columns:
                mask = df_ptr[t].notna()
                df_ptr.loc[mask, t] = (df_ptr.loc[mask, t] - stats['mean']) / stats['std']

    # Build sampler: balance main task and background molecules
    n_tgt, n_bg = len(proc_train_df), len(raw_bg)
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
    train_eval_loader = DataLoader(
        MFEFADMETDataset(train_norm.iloc[:n_tgt], active_tasks),
        batch_size=batch_size_eval, shuffle=False, collate_fn=pad_collate_fn
    )
    valid_loader = DataLoader(
        MFEFADMETDataset(val_norm, active_tasks),
        batch_size=batch_size_eval, shuffle=False, collate_fn=pad_collate_fn
    )
    test_loader = DataLoader(
        MFEFADMETDataset(test_norm, active_tasks),
        batch_size=batch_size_eval, shuffle=False, collate_fn=pad_collate_fn
    )

    # Get atom feature dimensions
    actual_node_dim = final_train_df.iloc[0]['atom_features'].shape[1]

    # Initialize model
    model = MFEFModel(
        num_atom_features=actual_node_dim,
        hidden_dim=task_params.get('hidden_dim', args.hidden_dim),
        num_layers=args.num_layers,
        num_environments=TOTAL_ENVS,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=task_params.get('dropout', 0.5),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    # Optimizer (can keep unified LR, or use lower LR for 3D encoder)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    # Evaluation metrics configuration
    official_metric = OFFICIAL_METRIC_MAP.get(task_name.lower(),
                                              'auroc' if task_type == 'classification' else 'mae')
    metric_name = official_metric.lower()
    higher_is_better = metric_name in ['auc', 'auroc', 'auprc', 'spearman']
    best_val_score = -float('inf') if higher_is_better else float('inf')
    best_model_state = None
    best_epoch = 0

    # Training loop
    for epoch in range(max_epochs):
        current_epoch_params = copy.deepcopy(task_params)
        # Optional curriculum learning (e.g., turn off auxiliary tasks later)
        if args.use_curriculum and epoch >= int(max_epochs * 0.9):
            # Last 10% epochs, train main task only
            active_masks = {t: (t == task_name) for t in active_tasks}
            # Controlled via masks in the loss function, recorded here only
            pass

        model.train()
        epoch_loss = 0.0
        epoch_task_loss = 0.0
        epoch_phys_loss = 0.0
        epoch_anchor_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"   [Fold {fold_idx} Ep {epoch+1:02d}]", leave=False)
        for batch_idx, (batch_data, labels, masks) in enumerate(pbar):
            x_3d = batch_data['painn_data'][0].to(device)
            coords_3d = batch_data['painn_data'][1].to(device)
            painn_data = (x_3d, coords_3d)
            gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
            fp_data = batch_data['fp'].to(device)
            anchors = batch_data.get('anchors', None)
            if anchors is not None:
                anchors = anchors.to(device)

            labels = {k: v.to(device) for k, v in labels.items()}
            masks = {k: v.to(device) for k, v in masks.items()}

            # Forward pass
            out = model(painn_data, gin_data, fp_data)

            # Calculate loss
            loss, task_loss, phys_loss, loss_dict = mfef_loss_function(
                predictions=out['preds'],
                labels=labels,
                masks=masks,
                model=model,
                task_params=current_epoch_params,
                outputs=out,
                cls_stats=current_cls_stats,
                anchors=anchors,
                task_name=task_name
            )

            if not torch.isnan(loss):
                loss = loss / ACCUMULATION_STEPS
                loss.backward()
                if (batch_idx + 1) % ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                epoch_loss += loss.item() * ACCUMULATION_STEPS
                epoch_task_loss += task_loss.item()
                epoch_phys_loss += phys_loss.item()
                epoch_anchor_loss += loss_dict.get('anchor', 0.0)
                pbar.set_postfix({
                    'Loss': f"{loss.item() * ACCUMULATION_STEPS:.3f}",
                    'Tsk': f"{task_loss.item():.3f}",
                    'Phy': f"{phys_loss.item():.4f}"
                })

        lr_scheduler.step()

        # Evaluate training, validation, testing
        y_train_true, y_train_pred = predict_full_dataset(model, train_eval_loader, task_name, task_type,
                                                          current_reg_stats, device)
        train_score = get_metric_score(y_train_true, y_train_pred, metric_name)

        y_val_true, y_val_pred = predict_full_dataset(model, valid_loader, task_name, task_type,
                                                      current_reg_stats, device)
        val_score = get_metric_score(y_val_true, y_val_pred, metric_name)

        y_test_true, y_test_pred = predict_full_dataset(model, test_loader, task_name, task_type,
                                                        current_reg_stats, device)
        test_score = get_metric_score(y_test_true, y_test_pred, metric_name)

        # Early stopping / save best model
        is_better = (val_score > best_val_score) if higher_is_better else (val_score < best_val_score)
        if is_better:
            best_val_score = val_score
            best_model_state = copy.deepcopy({k: v.cpu().clone() for k, v in model.state_dict().items()})
            best_epoch = epoch + 1

        print(f"      Fold {fold_idx} | Ep {epoch+1:02d} | L_All: {epoch_loss/len(train_loader):.3f} "
              f"(Tsk:{epoch_task_loss/len(train_loader):.3f} Phy:{epoch_phys_loss/len(train_loader):.4f}) "
              f"Train: {train_score:.4f} | Val: {val_score:.4f} | Test: {test_score:.4f} {'[Best]' if is_better else ''}")

    # Load best model and return test set predictions
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        save_dir = os.path.join("result", task_name)
        os.makedirs(save_dir, exist_ok=True)
        torch.save({'model_state_dict': best_model_state}, os.path.join(save_dir, f"best_fold{fold_idx}.pt"))

    _, y_test_pred_final = predict_full_dataset(model, test_loader, task_name, task_type, current_reg_stats, device)
    return y_test_pred_final

def scaffold_kfold_split(df, smiles_col='Drug', k=5, seed=42):
    """Scaffold-based splitting, returns list of (train_df, val_df)"""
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
        except:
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
        train_df = df.loc[train_indices].reset_index(drop=True)
        val_df = df.loc[val_indices].reset_index(drop=True)
        splits.append((train_df, val_df))
    return splits

def run_official_benchmark(args):
    """Run official TDC leaderboard pipeline: 5 repetitions, each with 5-fold cross-validation ensemble"""
    load_perfect_master_cache()
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    group = admet_group(path='data/')
    tdc_task_name = args.task
    internal_task_name = args.task.lower()
    benchmark = group.get(tdc_task_name)

    REPETITIONS = 5
    ENSEMBLE_SIZE = 5
    predictions_list = []

    for rep_i, seed1 in enumerate(range(1, REPETITIONS + 1)):
        set_seed(seed1)
        print("\n" + "=" * 60)
        print(f"[TDC Run {rep_i+1}/{REPETITIONS}] | Seed {seed1} | Starting 5x5 cross-validation ensemble")
        print("=" * 60)

        test_df = benchmark['test']
        train_df_raw, valid_df_raw = group.get_train_valid_split(
            benchmark=benchmark['name'], split_type='default', seed=seed1
        )
        full_tv_df = pd.concat([train_df_raw, valid_df_raw]).reset_index(drop=True)

        # Scaffold-based cross-validation splitting
        cv_splits = scaffold_kfold_split(full_tv_df, smiles_col='Drug', k=ENSEMBLE_SIZE, seed=seed1)

        fold_predictions = []
        for fold_i, (train_fold, valid_fold) in enumerate(cv_splits):
            print(f"\n   Training Fold {fold_i+1}/{ENSEMBLE_SIZE}")
            y_pred_fold = train_one_fold(
                train_fold, valid_fold, test_df, internal_task_name, device, args,
                fold_idx=fold_i+1, seed=seed1
            )
            fold_predictions.append(y_pred_fold)

        # Ensemble: average predictions of 5 folds
        y_pred_ensemble = np.mean(np.vstack(fold_predictions), axis=0).tolist()
        predictions = {benchmark['name']: y_pred_ensemble}
        predictions_list.append(predictions)

        seed_score = group.evaluate(predictions)
        print(f"   Run {rep_i+1} Score: {seed_score}")

    print("\n" + "=" * 50)
    print("5x5 ensemble run completed, calculating final official score...")
    official_results = group.evaluate_many(predictions_list)
    print("=" * 50)
    print("Official Benchmark Score:")
    print(official_results)
    print("=" * 50)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='ames', help='TDC task name (e.g., ames, herg, caco2_wang, etc.)')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=None, help='Override default max epochs for task')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension (if not specified in task config)')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--use_curriculum', action='store_true', default=False, help='Enable curriculum learning (turn off auxiliary tasks later)')
    args = parser.parse_args()
    run_official_benchmark(args)
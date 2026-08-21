import os
import torch
import numpy as np
import pandas as pd
from tdc.benchmark_group import admet_group
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, mean_absolute_error, average_precision_score
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import MFEFADMETDataset, pad_collate_fn
from utils import OFFICIAL_METRIC_MAP

# ------------------- 辅助函数 -------------------
def canonicalize_smiles(s):
    from rdkit import Chem
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except:
        pass
    return str(s)

def load_perfect_master_cache():
    """加载预处理缓存（包含所有特征和标签）"""
    data_path = os.path.join(os.path.dirname(__file__), "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        data_path = os.path.join(os.path.dirname(__file__), "..", "admet_group")
        cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")
    loaded_data = torch.load(cache_path, weights_only=False)
    df = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data
    if 'canon_smiles' not in df.columns:
        df['canon_smiles'] = df['smiles'].apply(canonicalize_smiles)
    return df

def extract_df_by_tdc_list(tdc_df, master_df, task_name):
    """根据TDC的Drug列表从master中提取对应行，并添加标签"""
    tdc_canon_list = [canonicalize_smiles(s) for s in tdc_df['Drug'].tolist()]
    ordered_df = pd.DataFrame({'canon_smiles': tdc_canon_list})
    master_unique = master_df.drop_duplicates(subset=['canon_smiles'])
    target_df = pd.merge(ordered_df, master_unique, on='canon_smiles', how='left')
    tdc_label_map = {canonicalize_smiles(row['Drug']): float(row['Y']) for _, row in tdc_df.iterrows()}
    target_df[task_name] = target_df['canon_smiles'].map(tdc_label_map)
    return target_df

def get_metric_score(y_true, y_pred, metric_name):
    """根据指标名称计算得分"""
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
    """对完整数据集进行预测，返回真实值和预测值（已反归一化）"""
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

# ------------------- 加载MFEF模型（动态解析头结构） -------------------
def load_mfef_model(task_name, fold, device):
    """加载指定折的模型，自动匹配头部维度"""
    cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    loaded_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    checkpoint_path = os.path.join(os.path.dirname(__file__), "result", task_name, f"best_fold{fold}.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    env_emb = state_dict.get('environment_embeddings')
    if env_emb is None:
        raise KeyError("Checkpoint missing 'environment_embeddings'")
    num_environments = env_emb.shape[0]
    global_hidden = env_emb.shape[1]

    task_names = sorted(cfg.TASK_MAP.keys())
    override_params = {}
    for i, tname in enumerate(task_names):
        prefix = f'heads.{i}.'
        linear_keys = [k for k in state_dict.keys()
                       if k.startswith(prefix + 'data_stream.') and k.endswith('.weight') and state_dict[k].dim() == 2]
        if not linear_keys:
            continue
        head_hidden = state_dict[prefix + 'data_stream.0.weight'].shape[0]
        head_depth = len(linear_keys)
        override_params[tname] = {'hidden_dim': head_hidden, 'head_depth': head_depth}

    original_params = {}
    for tname, params in override_params.items():
        if tname in cfg.TASK_SPECIFIC_PARAMS:
            original_params[tname] = cfg.TASK_SPECIFIC_PARAMS[tname].copy()
            cfg.TASK_SPECIFIC_PARAMS[tname]['hidden_dim'] = params['hidden_dim']
            cfg.TASK_SPECIFIC_PARAMS[tname]['head_depth'] = params['head_depth']
        else:
            cfg.TASK_SPECIFIC_PARAMS[tname] = params.copy()

    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=global_hidden,
        num_layers=3,
        num_environments=num_environments,
        task_to_env_map=cfg.TASK_MAP,
        task_types=loaded_data[3] if len(loaded_data) > 3 else cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    for tname, orig in original_params.items():
        cfg.TASK_SPECIFIC_PARAMS[tname] = orig

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model

# ------------------- 主测试函数 -------------------
def test_task(task_name, device='cuda:0', ensemble=True):
    """评估指定任务在测试集上的性能"""
    # 1. 加载缓存
    master_df = load_perfect_master_cache()
    task_type = cfg.TASK_TYPES.get(task_name, 'regression')
    metric_name = OFFICIAL_METRIC_MAP.get(task_name.lower(), 'auroc' if task_type == 'classification' else 'mae')

    # 2. 获取测试集
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    test_df_tdc = benchmark['test']
    test_df = extract_df_by_tdc_list(test_df_tdc, master_df, task_name)

    # 3. 计算回归统计量（仅使用训练+验证集，不含测试集）
    train_df_tdc, valid_df_tdc = group.get_train_valid_split(
        benchmark=benchmark['name'], split_type='default', seed=42
    )
    train_valid_smiles = set(canonicalize_smiles(s) for s in train_df_tdc['Drug'].tolist()) | \
                         set(canonicalize_smiles(s) for s in valid_df_tdc['Drug'].tolist())
    master_train_valid = master_df[
        master_df['canon_smiles'].isin(train_valid_smiles) & master_df[task_name].notna()
    ]
    if len(master_train_valid) == 0:
        test_smiles = set(canonicalize_smiles(s) for s in test_df_tdc['Drug'].tolist())
        master_train_valid = master_df[
            ~master_df['canon_smiles'].isin(test_smiles) & master_df[task_name].notna()
        ]
    vals = master_train_valid[task_name].values.astype(float)
    if len(vals) > 0:
        reg_stats = {task_name: {'mean': np.mean(vals), 'std': np.std(vals)}}
    else:
        reg_stats = {task_name: {'mean': 0.0, 'std': 1.0}}

    # 归一化测试集标签（用于模型预测，但预测结果会反归一化）
    test_df_norm = test_df.copy()
    if task_type == 'regression':
        mask = test_df_norm[task_name].notna()
        test_df_norm.loc[mask, task_name] = (test_df_norm.loc[mask, task_name] - reg_stats[task_name]['mean']) / reg_stats[task_name]['std']

    # 4. 创建DataLoader
    loader = DataLoader(
        MFEFADMETDataset(test_df_norm, [task_name]),
        batch_size=16,
        shuffle=False,
        collate_fn=pad_collate_fn
    )

    # 5. 加载各折模型并预测
    fold_preds = []
    print(f"Evaluating {task_name} on test set...")
    for fold in range(1, 6):
        model = load_mfef_model(task_name, fold, device)
        y_true, y_pred = predict_full_dataset(model, loader, task_name, task_type, reg_stats, device)
        fold_preds.append((y_true, y_pred))
        score = get_metric_score(y_true, y_pred, metric_name)
        print(f"Fold {fold} {metric_name}: {score:.4f}")

    # 6. 集成预测
    y_true = fold_preds[0][0]  # 所有fold的y_true相同
    y_preds_avg = np.mean([fp[1] for fp in fold_preds], axis=0)
    ensemble_score = get_metric_score(y_true, y_preds_avg, metric_name)
    print(f"\nEnsemble {metric_name}: {ensemble_score:.4f}")

    # 7. 返回结果字典
    return {
        'task': task_name,
        'metric': metric_name,
        'fold_scores': [get_metric_score(yt, yp, metric_name) for yt, yp in fold_preds],
        'ensemble_score': ensemble_score
    }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Test trained MFEF models on TDC test set')
    parser.add_argument('--task', type=str, default='ames', help='Task name (e.g., ames, herg)')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device (cuda:0, cpu)')
    args = parser.parse_args()
    results = test_task(args.task, device=args.device)
    print("\nFinal Results:")
    print(f"Task: {results['task']}, Metric: {results['metric']}")
    print(f"Fold scores: {[f'{s:.4f}' for s in results['fold_scores']]}")
    print(f"Ensemble score: {results['ensemble_score']:.4f}")
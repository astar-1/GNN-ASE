# -*- coding: utf-8 -*-
"""
Figure 1 终极方案：物理耦合 2D 密度等高线图 (2D KDE Density Contours)
用等高线的“形状收敛”和 R^2 (解释方差) 展现物理引擎对多任务关联的强力约束。
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
import torch
from torch.utils.data import DataLoader
from rdkit import Chem

from tdc.benchmark_group import admet_group
import config as cfg
from model import GNN_ASE
from model_data_only import DataOnlyModel
from data_processor import MFEFADMETDataset, pad_collate_fn

MASTER_DF = None
TOTAL_ENVS = 9

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.2
sns.set_style("ticks")


def canonicalize_smiles(s):
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol: return Chem.MolToSmiles(mol, isomericSmiles=True)
    except:
        pass
    return str(s)


def load_perfect_master_cache():
    global MASTER_DF
    data_path = os.path.join(os.path.dirname(__file__), "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    loaded_data = torch.load(cache_path, weights_only=False)
    MASTER_DF = loaded_data[0] if isinstance(loaded_data, tuple) else loaded_data
    SMILES_COL = 'smiles' if 'smiles' in MASTER_DF.columns else 'SMILES'
    MASTER_DF['canon_smiles'] = MASTER_DF[SMILES_COL].apply(canonicalize_smiles)


def extract_df_by_tdc_list(tdc_df, task_name):
    tdc_canon_list = [canonicalize_smiles(s) for s in tdc_df['Drug'].tolist()]
    ordered_df = pd.DataFrame({'canon_smiles': tdc_canon_list})
    master_unique = MASTER_DF.drop_duplicates(subset=['canon_smiles'])
    target_df = pd.merge(ordered_df, master_unique, on='canon_smiles', how='left')
    tdc_label_map = {canonicalize_smiles(row['Drug']): float(row['Y']) for _, row in tdc_df.iterrows()}
    target_df[task_name] = target_df['canon_smiles'].map(tdc_label_map)
    return target_df


def get_reg_stats(group, task_name, seed):
    benchmark = group.get(task_name)
    train_df_raw, _ = group.get_train_valid_split(benchmark=benchmark['name'], split_type='default', seed=seed)
    proc_train_df = extract_df_by_tdc_list(train_df_raw, task_name)
    vals = proc_train_df[task_name].dropna().values.astype(float)
    std = float(np.std(vals))
    return {'mean': float(np.mean(vals)), 'std': std if std > 1e-12 else 1.0}


@torch.no_grad()
def get_ensemble_predictions(model_type, task_list, save_dir, target_smiles, device, args):
    """提取 25 个模型的超级集成预测"""
    group = admet_group(path='data/')
    preds_dict = {task: [] for task in task_list}

    for task_name in task_list:
        test_df = pd.DataFrame({'canon_smiles': target_smiles})
        master_unique = MASTER_DF.drop_duplicates(subset=['canon_smiles'])
        test_norm = pd.merge(test_df, master_unique, on='canon_smiles', how='left')
        test_norm[task_name] = 0.0

        loader = DataLoader(
            MFEFADMETDataset(test_norm, [task_name]),
            batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate_fn
        )

        actual_node_dim = test_norm.iloc[0]['atom_features'].shape[1]
        task_params = cfg.get_task_params(task_name)
        current_hidden_dim = task_params.get('hidden_dim', args.hidden_dim)
        current_num_layers = task_params.get('num_layers', args.num_layers)

        all_fold_preds = []

        for seed in range(1, 6):
            reg_stats = get_reg_stats(group, task_name, seed)
            for fold in range(1, 6):
                if model_type == 'full':
                    model = GNN_ASE(
                        num_atom_features=actual_node_dim, hidden_dim=current_hidden_dim, num_layers=current_num_layers,
                        num_environments=TOTAL_ENVS, task_to_env_map=cfg.TASK_MAP, task_types=cfg.TASK_TYPES,
                        dropout=0.0, encoder_type=cfg.ModelConfig.ENCODER_TYPE
                    ).to(device)
                else:
                    model = DataOnlyModel(
                        num_atom_features=actual_node_dim, hidden_dim=current_hidden_dim, num_layers=current_num_layers,
                        num_environments=TOTAL_ENVS, task_to_env_map={task_name: cfg.TASK_MAP[task_name]},
                        task_types={task_name: cfg.TASK_TYPES[task_name]}, dropout=0.0,
                        encoder_type=cfg.ModelConfig.ENCODER_TYPE
                    ).to(device)

                weight_path = os.path.join(save_dir, task_name, f"best_seed{seed}_fold{fold}.pt")
                if not os.path.exists(weight_path): continue

                checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=True)
                model.eval()

                preds = []
                with torch.cuda.amp.autocast():
                    for batch_data, _, _ in loader:
                        painn_data = (batch_data['painn_data'][0].to(device), batch_data['painn_data'][1].to(device))
                        gin_data = tuple(x.to(device) for x in batch_data['gin_data'])
                        fp_data = batch_data['fp'].to(device) if 'fp' in batch_data else None
                        out = model(painn_data, gin_data, fp_data)
                        p = out['preds'][task_name].detach().cpu().view(-1).numpy()
                        preds.extend(p.tolist())

                preds = np.array(preds) * reg_stats['std'] + reg_stats['mean']
                all_fold_preds.append(preds)
                del model
                torch.cuda.empty_cache()

        if all_fold_preds:
            preds_dict[task_name] = np.mean(all_fold_preds, axis=0)
        else:
            preds_dict[task_name] = np.full(len(target_smiles), np.nan)

    return preds_dict


def plot_pairwise_kde_comparison(preds_data, preds_full, task_names, save_path='property_coupling_kde.png'):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    pairs = [(0, 1), (1, 2), (0, 2)]

    display_names = {
        'clearance_microsome_az': 'Clearance (AZ)',
        'lipophilicity_astrazeneca': 'Lipophilicity (logD)',
        'ppbr_az': 'PPBR'
    }

    fig.suptitle("Physical Coupling Enforced by Abraham Framework: From Dispersed Clouds to Correlated Manifolds",
                 fontsize=18, fontweight='bold', y=0.98)

    for col, (i, j) in enumerate(pairs):
        task_x, task_y = task_names[i], task_names[j]
        label_x, label_y = display_names[task_x], display_names[task_y]

        # =======================
        # Data-Only (第一行) - 灰色星云
        # =======================
        ax1 = axes[0, col]
        x_d, y_d = preds_data[task_x], preds_data[task_y]
        valid_d = ~(np.isnan(x_d) | np.isnan(y_d))
        x_d, y_d = x_d[valid_d], y_d[valid_d]

        sns.kdeplot(x=x_d, y=y_d, ax=ax1, cmap="Greys", fill=True, thresh=0.05, levels=8, alpha=0.7)
        ax1.scatter(x_d, y_d, s=2, alpha=0.15, color='gray')

        ax1.set_title(f'Data-Only (Without Physics)\n{label_x} vs {label_y}', fontsize=12, fontweight='bold', pad=10)
        ax1.set_xlabel(label_x, fontweight='bold')
        ax1.set_ylabel(label_y, fontweight='bold')

        if len(x_d) > 1:
            corr_d, _ = pearsonr(x_d, y_d)
            r2_d = corr_d ** 2 * 100
        else:
            r2_d = 0

        ax1.text(0.05, 0.95, f'$R^2$ = {r2_d:.1f}% (Explained Var)', transform=ax1.transAxes,
                 fontsize=12, fontweight='bold', color='#525252',
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
        ax1.grid(True, alpha=0.3)

        # =======================
        # GNN-ASE (第二行) - 蓝色强耦合山脊
        # =======================
        ax2 = axes[1, col]
        x_t, y_t = preds_full[task_x], preds_full[task_y]
        valid_t = ~(np.isnan(x_t) | np.isnan(y_t))
        x_t, y_t = x_t[valid_t], y_t[valid_t]

        sns.kdeplot(x=x_t, y=y_t, ax=ax2, cmap="Blues", fill=True, thresh=0.05, levels=8, alpha=0.85)
        ax2.scatter(x_t, y_t, s=2, alpha=0.15, color='#08519c')

        if len(x_t) > 1:
            lr_t = LinearRegression().fit(x_t.reshape(-1, 1), y_t)
            x_line = np.linspace(x_t.min(), x_t.max(), 100)
            y_line = lr_t.predict(x_line.reshape(-1, 1))
            ax2.plot(x_line, y_line, color='#d73027', linestyle='--', lw=2.5, alpha=0.9)

            corr_t, _ = pearsonr(x_t, y_t)
            r2_t = corr_t ** 2 * 100
        else:
            r2_t = 0

        ax2.set_title(f'GNN-ASE (With Physics)\n{label_x} vs {label_y}', fontsize=12, fontweight='bold', pad=10)
        ax2.set_xlabel(label_x, fontweight='bold')
        ax2.set_ylabel(label_y, fontweight='bold')

        improvement = ((r2_t - r2_d) / r2_d * 100) if r2_d > 0 else 0

        ax2.text(0.05, 0.95, f'$R^2$ = {r2_t:.1f}% (+{improvement:.0f}% relative)', transform=ax2.transAxes,
                 fontsize=12, fontweight='bold', color='#08519c',
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#08519c'))
        ax2.grid(True, alpha=0.3)

        # 统一上下两行的坐标轴范围
        x_min = min(ax1.get_xlim()[0], ax2.get_xlim()[0])
        x_max = max(ax1.get_xlim()[1], ax2.get_xlim()[1])
        y_min = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
        y_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1])

        ax1.set_xlim(x_min, x_max)
        ax1.set_ylim(y_min, y_max)
        ax2.set_xlim(x_min, x_max)
        ax2.set_ylim(y_min, y_max)

    plt.tight_layout()

    # ---------- 1. 保存带文字版本 ----------
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    print(f"✅ 2D密度流形图(带文字)已保存至 {save_path}")

    # ---------- 2. 生成并保存无文字版本 ----------
    # 清除总标题
    fig.suptitle('')
    for ax in axes.flat:
        ax.set_title('')
        ax.set_xlabel('')
        ax.set_ylabel('')
        # 只隐藏刻度数字，保留刻度线和网格，方便 Visio 里重新标注
        ax.tick_params(labelbottom=False, labelleft=False)
        # 隐藏所有通过 ax.text() 添加的标注（R² 文本框等）
        for txt in ax.texts:
            txt.set_visible(False)

    no_text_path = save_path.replace('.png', '_no_text.png')
    plt.savefig(no_text_path, dpi=300, bbox_inches='tight')
    plt.savefig(no_text_path.replace('.png', '_no_text.pdf'), dpi=300, bbox_inches='tight')
    print(f"✅ 2D密度流形图(无文字)已保存至 {no_text_path}")

    plt.close(fig)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    load_perfect_master_cache()

    sample_size = min(args.sample_size, len(MASTER_DF))
    sampled_df = MASTER_DF.sample(n=sample_size, random_state=args.seed)
    target_smiles = sampled_df['canon_smiles'].dropna().tolist()
    print(f"[*] 成功随机抽取 {len(target_smiles)} 个分子进行测试。")

    tasks = ['clearance_microsome_az', 'lipophilicity_astrazeneca', 'ppbr_az']

    print("\n🚀 开始收集 [Data-Only] 模型的 25次超级集成 预测数据...")
    preds_data = get_ensemble_predictions('data', tasks, args.dir_data_only, target_smiles, device, args)

    print("\n🚀 开始收集 [GNN-ASE] 模型的 25次超级集成 预测数据...")
    preds_full = get_ensemble_predictions('full', tasks, args.dir_full, target_smiles, device, args)

    print("\n🔥 开始绘制 2D KDE 密度流形图...")
    plot_pairwise_kde_comparison(preds_data, preds_full, tasks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir_data_only', type=str, default='result_ablation_data_only')
    parser.add_argument('--dir_full', type=str, default='result_review')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample_size', type=int, default=1500)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    args = parser.parse_args()
    main(args)
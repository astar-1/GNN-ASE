# experiment_X_molmcl_plots.py (样式统一版)
import os
import copy
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

from tdc.benchmark_group import admet_group
from evaluate_tdc_baseline import TDCPyGDataset, custom_evaluate, get_tdc_predictions
from molmcl.finetune.model import GNNPredictor
from molmcl.utils.data import *
from scripts.finetune import get_optimizer, train, set_seed

# ==========================================
# 设置绘图风格（与完整模型实验完全一致）
# ==========================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.2
sns.set_style("ticks")          # 无网格，只有刻度线


def save_stats_box_png(stats_text, filename):
    """将统计文本单独保存为高清 PNG（透明背景）"""
    fig, ax = plt.subplots(figsize=(2.5, 1.2))
    ax.axis('off')
    ax.text(0.5, 0.5, stats_text, transform=ax.transAxes, fontsize=14,
            horizontalalignment='center', verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#bcbcbc', linewidth=1.5))
    plt.savefig(filename, dpi=400, bbox_inches='tight', transparent=True)
    plt.close(fig)


def train_and_predict_molmcl(task_name, target_smiles):
    """训练 MolMCL 模型并返回对 target_smiles 的预测值"""
    print(f"\n[*] MolMCL 训练: {task_name} ...")
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    train_df, valid_df = group.get_train_valid_split(benchmark=benchmark['name'], split_type='default', seed=1)
    target_df = pd.DataFrame({'Drug': target_smiles, 'Y': 0})
    df_full = pd.concat([train_df, valid_df, target_df]).drop_duplicates(subset=['Drug']).reset_index(drop=True)

    regression_tasks = ['caco2_wang', 'lipophilicity_astrazeneca', 'solubility_aqsoldb', 'ppbr_az', 'vdss_lombardo',
                        'half_life_obach', 'clearance_hepatocyte_az', 'clearance_microsome_az', 'ld50_zhu']
    task_type = 'regression' if task_name.lower() in regression_tasks else 'classification'

    dataroot = "./data/tdc_baseline_temp"
    os.makedirs(dataroot, exist_ok=True)
    cache_path = os.path.join(dataroot, f"{task_name}_molmcl_plot_temp.pkl")

    if os.path.exists(cache_path):
        print(f"[*] 使用缓存: {cache_path}")
        with open(cache_path, 'rb') as f:
            full_dataset = pickle.load(f)
    else:
        print(f"[*] 构建 PyG 数据集...")
        full_dataset = TDCPyGDataset(df_full, task_type, feat_type='basic')
        with open(cache_path, 'wb') as f:
            pickle.dump(full_dataset, f)

    smiles_to_idx = {smi: idx for idx, smi in enumerate(full_dataset.smiles)}
    train_idx = [smiles_to_idx[smi] for smi in train_df['Drug'].tolist() if smi in smiles_to_idx]
    valid_idx = [smiles_to_idx[smi] for smi in valid_df['Drug'].tolist() if smi in smiles_to_idx]
    test_idx = [smiles_to_idx[smi] for smi in target_smiles if smi in smiles_to_idx]

    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, valid_idx), batch_size=32, shuffle=False)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=32, shuffle=False)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'epochs': 15,
        'batch_size': 32,
        'verbose': False,
        'dataset': {'task': task_type, 'data_name': task_name},
        'model': {
            'num_layer': 5, 'emb_dim': 300, 'dropout_ratio': 0.5, 'attn_dropout_ratio': 0.5,
            'temperature': 0.1, 'use_prompt': False, 'heads': 4, 'layernorm': True,
            'backbone': 'gnn', 'checkpoint': '', 'normalize': False
        },
        'optim': {'finetune_lr': 0.001, 'pretrain_lr': 0.0001, 'prompt_lr': 0.001,
                  'decay': 0.0001, 'scheduler': 'none', 'gradient_clip': -1}
    }

    model = GNNPredictor(num_layer=config['model']['num_layer'], emb_dim=config['model']['emb_dim'],
                         num_tasks=1, normalize=config['model']['normalize'],
                         atom_feat_dim=None, bond_feat_dim=None, drop_ratio=config['model']['dropout_ratio'],
                         attn_drop_ratio=config['model']['attn_dropout_ratio'], temperature=config['model']['temperature'],
                         use_prompt=config['model']['use_prompt'], model_head=config['model']['heads'],
                         layer_norm_out=config['model']['layernorm'], backbone=config['model']['backbone'])
    model.to(config['device'])

    if task_type == 'regression':
        criterion = nn.MSELoss(reduction='none')
    else:
        criterion = nn.BCEWithLogitsLoss(reduction='none')

    optimizer = get_optimizer(model, config['optim'])
    best_score = -float('inf')
    best_checkpoint = None
    set_seed(1)

    for epoch in range(1, config['epochs'] + 1):
        train_loss, _ = train(model, train_loader, criterion, optimizer, None, config)
        val_score = custom_evaluate(model, val_loader, config)
        if val_score > best_score:
            best_score = val_score
            best_checkpoint = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_checkpoint)
    y_pred_test = get_tdc_predictions(model, test_loader, config)
    torch.cuda.empty_cache()
    return y_pred_test


def generate_molmcl_plots():
    print("=" * 60)
    print(">>> MolMCL 基线: Sol vs HIA 和 HIA vs BBB")

    # 获取测试分子（与完整模型实验相同来源）
    group = admet_group(path='data/')
    caco = group.get('caco2_wang')
    full_df = pd.concat([caco['train_val'], caco['test']])
    full_df = full_df.drop_duplicates(subset=['Drug']).reset_index(drop=True)
    sample_size = min(1000, len(full_df))
    test_df = full_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    target_smiles = test_df['Drug'].tolist()

    # 训练三个模型
    print("\n>>> 开始训练 solubility model")
    test_df['Pred_solubility_aqsoldb'] = train_and_predict_molmcl('solubility_aqsoldb', target_smiles)
    print("\n>>> 开始训练 HIA model")
    test_df['Pred_hia_hou'] = train_and_predict_molmcl('hia_hou', target_smiles)
    print("\n>>> 开始训练 BBB model")
    test_df['Pred_bbb_martins'] = train_and_predict_molmcl('bbb_martins', target_smiles)

    # 计算 Confidence
    c_hia = np.abs(test_df['Pred_hia_hou'] - 0.5) * 2.0
    c_bbb = np.abs(test_df['Pred_bbb_martins'] - 0.5) * 2.0
    test_df['Confidence'] = (c_hia + c_bbb) / 2.0
    # === 新增：扒出 MolMcl 的违规分子 ===
    viol_mask_B_molmcl = (test_df['Pred_hia_hou'] < 0.3) & (test_df['Pred_bbb_martins'] > 0.7)
    viol_mols_molmcl = test_df[viol_mask_B_molmcl]
    print("\n" + "=" * 50)
    print("🔥 MolMcl Case B 违规分子 (低HIA + 高BBB) 🔥")
    print(viol_mols_molmcl[['Drug', 'Pred_hia_hou', 'Pred_bbb_martins']])
    print("=" * 50 + "\n")
    # 共享的颜色定义（与完整模型实验一致）
    colors = {'Normal': '#7F7F7F', 'Violation (Unlikely)': '#d62728', 'Compliant': '#2ca02c'}

    # ==========================================
    # Plot A: Solubility vs HIA
    # ==========================================
    print("\n绘制 Plot A: Solubility vs HIA")
    subset_a = test_df[['Pred_solubility_aqsoldb', 'Pred_hia_hou', 'Confidence']].copy()
    subset_a['Status'] = 'Normal'
    subset_a.loc[(subset_a['Pred_solubility_aqsoldb'] < -4.0) & (subset_a['Pred_hia_hou'] > 0.8), 'Status'] = 'Violation (Unlikely)'
    subset_a.loc[(subset_a['Pred_solubility_aqsoldb'] < -4.0) & (subset_a['Pred_hia_hou'] < 0.5), 'Status'] = 'Compliant'

    N_a = len(subset_a)
    n_viol_a = (subset_a['Status'] == 'Violation (Unlikely)').sum()
    rate_a = (n_viol_a / N_a) * 100
    c_viol_a = subset_a.loc[subset_a['Status'] == 'Violation (Unlikely)', 'Confidence'].mean() if n_viol_a > 0 else 0.0
    stats_text_a = (f"$n_{{\\mathrm{{viol}}}}/N = {n_viol_a}/{N_a}$\n"
                    f"Violation rate = {rate_a:.1f}%\n"
                    f"$\\bar{{c}}_{{\\mathrm{{viol}}}} = {c_viol_a:.2f}$")
    save_stats_box_png(stats_text_a, "molmcl_stats_A.png")

    plt.figure(figsize=(7, 6))
    # 注意：必须使用与完整实验完全相同的绘图参数
    sns.scatterplot(data=subset_a[subset_a['Status'] == 'Normal'], x='Pred_solubility_aqsoldb', y='Pred_hia_hou',
                    color=colors['Normal'], alpha=0.8, s=35, edgecolor='none', label='_nolegend_')
    sns.scatterplot(data=subset_a[subset_a['Status'] == 'Violation (Unlikely)'], x='Pred_solubility_aqsoldb', y='Pred_hia_hou',
                    color=colors['Violation (Unlikely)'], alpha=0.8, s=35, edgecolor='none', label='_nolegend_')
    # 添加矩形框（与原图一致）
    import matplotlib.patches as patches
    rect_a = patches.Rectangle((-8.5, 0.8), 4.5, 0.25, linewidth=2.5, edgecolor='#d73027', facecolor='none', linestyle='--')
    plt.gca().add_patch(rect_a)
    plt.axvline(-4.0, color='k', linestyle='--', alpha=0.5)
    plt.axhline(0.8, color='k', linestyle=':', alpha=0.5)
    plt.xlim(-8.5, 1.0)
    plt.ylim(-0.05, 1.05)
    plt.xlabel('Predicted Log Solubility (LogS)', fontweight='bold')
    plt.ylabel('Predicted HIA Probability', fontweight='bold')
    plt.tight_layout()
    plt.savefig('molmcl_sol_vs_hia.png', dpi=400)
    plt.close()

    # ==========================================
    # Plot B: HIA vs BBB
    # ==========================================
    print("\n绘制 Plot B: HIA vs BBB")
    subset_b = test_df[['Pred_hia_hou', 'Pred_bbb_martins', 'Confidence']].copy()
    subset_b['Status'] = 'Normal'
    subset_b.loc[(subset_b['Pred_hia_hou'] < 0.3) & (subset_b['Pred_bbb_martins'] > 0.7), 'Status'] = 'Violation (Unlikely)'
    subset_b.loc[(subset_b['Pred_hia_hou'] < 0.3) & (subset_b['Pred_bbb_martins'] < 0.3), 'Status'] = 'Compliant'

    N_b = len(subset_b)
    n_viol_b = (subset_b['Status'] == 'Violation (Unlikely)').sum()
    rate_b = (n_viol_b / N_b) * 100
    c_viol_b = subset_b.loc[subset_b['Status'] == 'Violation (Unlikely)', 'Confidence'].mean() if n_viol_b > 0 else 0.0
    stats_text_b = (f"$n_{{\\mathrm{{viol}}}}/N = {n_viol_b}/{N_b}$\n"
                    f"Violation rate = {rate_b:.1f}%\n"
                    f"$\\bar{{c}}_{{\\mathrm{{viol}}}} = {c_viol_b:.2f}$")
    save_stats_box_png(stats_text_b, "molmcl_stats_B.png")

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=subset_b[subset_b['Status'] == 'Normal'], x='Pred_hia_hou', y='Pred_bbb_martins',
                    color=colors['Normal'], alpha=0.8, s=35, edgecolor='none', label='_nolegend_')
    sns.scatterplot(data=subset_b[subset_b['Status'] == 'Violation (Unlikely)'], x='Pred_hia_hou', y='Pred_bbb_martins',
                    color=colors['Violation (Unlikely)'], alpha=0.8, s=35, edgecolor='none', label='_nolegend_')
    rect_b = patches.Rectangle((-0.05, 0.7), 0.35, 0.35, linewidth=2.5, edgecolor='#d73027', facecolor='none', linestyle='--')
    plt.gca().add_patch(rect_b)
    plt.axvline(0.3, color='k', linestyle='--', alpha=0.5)
    plt.axhline(0.7, color='k', linestyle=':', alpha=0.5)
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.xlabel('Predicted HIA Probability', fontweight='bold')
    plt.ylabel('Predicted BBB Probability', fontweight='bold')
    plt.tight_layout()
    plt.savefig('molmcl_hia_vs_bbb.png', dpi=400)
    plt.close()

    print("\n✅ 完成！")
    print("   散点图: molmcl_sol_vs_hia.png , molmcl_hia_vs_bbb.png")
    print("   统计框: molmcl_stats_A.png , molmcl_stats_B.png")


if __name__ == '__main__':
    generate_molmcl_plots()
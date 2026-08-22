# experiment_X_scage_plots.py
import os
import pickle
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns

from tdc.benchmark_group import admet_group

# SCAGE 依赖
import _config
from datasets.dataloader import FinetuneDataset as FinetuneDataset_pkl
from utils.global_var_util import GlobalVar, set_dist_bar_two, RoutineControl
from utils.userconfig_util import config_current_user, config_dataset_form, drop_last_flag
from utils.public_util import set_seed

from rdkit.Chem import AllChem
from data_process.compound_tools import mol_to_data_pkl
import finetune_mpp
from finetune_mpp import Trainer

# ==========================================
# 绘图风格
# ==========================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.2
sns.set_style("ticks")

# ==========================================
# SCAGE 底层防崩补丁 (Monkey Patch)
# ==========================================
import data_process.data_collator

original_padding_pair = data_process.data_collator.padding_pair_distances_loong

def safe_padding_wrapper(pair_distances, edges, max_edges, padding_value):
    safe_edges = []
    if edges is not None:
        for edge in edges:
            try:
                u = int(float(np.array(edge[0]).item()))
                v = int(float(np.array(edge[1]).item()))
                safe_edges.append([u, v])
            except Exception:
                safe_edges.append([0, 0])
    if not safe_edges:
        safe_edges = [[0, 0]]
    try:
        return original_padding_pair(pair_distances, safe_edges, max_edges, padding_value)
    except Exception:
        return np.full((max_edges,), padding_value)

data_process.data_collator.padding_pair_distances_loong = safe_padding_wrapper

original_padding_fg = data_process.data_collator.padding_function_group_index

def safe_padding_fg_wrapper(fg_index, max_len):
    safe_fg = []
    if fg_index is not None:
        if isinstance(fg_index, (list, tuple, np.ndarray)):
            for group in fg_index:
                safe_group = []
                if isinstance(group, (list, tuple, np.ndarray)):
                    for item in group:
                        try:
                            safe_group.append(int(float(np.array(item).item())))
                        except:
                            pass
                elif isinstance(group, dict):
                    for k in group.keys():
                        try:
                            safe_group.append(int(float(k)))
                        except:
                            pass
                else:
                    try:
                        safe_group.append(int(float(group)))
                    except:
                        pass
                if not safe_group:
                    safe_group = [0]
                safe_fg.append(safe_group)
        else:
            safe_fg = [[0]]
    else:
        safe_fg = [[0]]
    try:
        return original_padding_fg(safe_fg, max_len)
    except Exception:
        length = len(safe_fg) if len(safe_fg) > 0 else 1
        return np.zeros((length, max_len), dtype=int)

data_process.data_collator.padding_function_group_index = safe_padding_fg_wrapper

from data_process.data_collator import collator_finetune_pkl

def safe_collator(batch):
    for item in batch:
        if 'label' in item and not isinstance(item['label'], (list, tuple, np.ndarray)):
            item['label'] = [float(item['label'])]
    return collator_finetune_pkl(batch)

def _process_tdc_smiles_parallel(args):
    smi, label = args
    mol = AllChem.MolFromSmiles(smi)
    if mol is not None:
        data = mol_to_data_pkl(mol)
        data['smiles'] = smi
        data['label'] = label
        return data
    return None

class TDCTrainer(Trainer):
    def __init__(self, config, file_path, train_dataset, val_dataset, test_dataset):
        self.tdc_train = train_dataset
        self.tdc_val = val_dataset
        self.tdc_test = test_dataset
        super().__init__(config, file_path)

    def get_data_loaders(self):
        num_workers = self.config['dataloader_num_workers']
        bsz = self.config['batch_size']
        train_loader = DataLoader(self.tdc_train, batch_size=bsz, shuffle=True,
                                  num_workers=num_workers, collate_fn=safe_collator,
                                  pin_memory=True, drop_last=drop_last_flag(len(self.tdc_train), bsz))
        val_loader = DataLoader(self.tdc_val, batch_size=bsz, shuffle=False,
                                num_workers=num_workers, collate_fn=safe_collator,
                                pin_memory=True, drop_last=drop_last_flag(len(self.tdc_val), bsz))
        test_loader = DataLoader(self.tdc_test, batch_size=bsz, shuffle=False,
                                 num_workers=num_workers, collate_fn=safe_collator,
                                 drop_last=drop_last_flag(len(self.tdc_test), bsz))
        return train_loader, val_loader, test_loader

    def get_test_predictions(self):
        self.net.eval()
        y_pred_list = []
        with torch.no_grad():
            for batch in self.test_loader:
                batch = {key: value.to('cuda') for key, value in batch.items() if
                         value is not None and not isinstance(value, list)}
                batch['edge_weight'] = None
                _, pred = self._step(self.net, batch)
                if self.config['task'] == 'classification':
                    pred = torch.sigmoid(pred)
                y_pred_list.append(pred.cpu().numpy())
        return np.concatenate(y_pred_list, axis=0).flatten()

# ==========================================
# 虚拟参数配置
# ==========================================
class DummyArgs:
    dataroot = "./data/scage_plot_temp"
    batch_size = 32
    lr = 0.0001
    optim_type = 'adam'
    weight_decay = 0.0001
    dropout = 0.1
    dataloader_num_workers = 4
    emdedding_dim = 512
    hidden_dim = 256
    layer_num = 6
    num_heads = 16
    patience = 5
    gpus = '3'
    ckpt = 'pretrain'
    dist_bar = [20, 100]

def setup_scage_config(args, task_name):
    from _config import pdir
    path = Path(pdir) / "config" / "config_finetune.yaml"
    config = yaml.load(open(path, "r", encoding="utf-8"), Loader=yaml.FullLoader)
    base_task_name = task_name.replace('_scage_plot_temp', '')
    regression_tasks = ['caco2_wang', 'lipophilicity_astrazeneca', 'solubility_aqsoldb', 'ppbr_az', 'vdss_lombardo',
                        'half_life_obach', 'clearance_hepatocyte_az', 'clearance_microsome_az']
    task_type = 'regression' if base_task_name.lower() in regression_tasks else 'classification'
    loss_type = 'mse' if task_type == 'regression' else 'bce'
    _config.task_configs[task_name] = (['Y'], task_type, loss_type)
    config['task_name'] = task_name
    config = _config.get_downstream_task_names(config)
    user = 'mpp'
    config['userconfig'][user]['dataset_dir'] = args.dataroot
    config['userconfig'][user]['split_dir'] = "tdc_dynamic"
    config = config_current_user(user, config)
    config = config_dataset_form('pkl', config)
    config['batch_size'] = args.batch_size
    config['optim']['init_lr'] = args.lr
    config['optim']['type'] = args.optim_type
    config['optim']['weight_decay'] = args.weight_decay
    config['dropout'] = args.dropout
    config['dataloader_num_workers'] = args.dataloader_num_workers
    config['checkpoint'] = f'./weights/pretrain/{args.ckpt}.pth' if args.ckpt != 'None' else None
    GlobalVar.use_ckpt = (args.ckpt != 'None')
    GlobalVar.patience = args.patience
    config['patience'] = GlobalVar.patience
    RoutineControl.save_best_ckpt = False
    set_dist_bar_two(args.dist_bar[0], args.dist_bar[1])
    GlobalVar.transformer_dim = args.emdedding_dim
    GlobalVar.ffn_dim = args.hidden_dim
    GlobalVar.num_heads = args.num_heads
    GlobalVar.layer_num = args.layer_num
    config['model']['atom_embed_dim'] = GlobalVar.transformer_dim
    config['model']['bond_embed_dim'] = GlobalVar.transformer_dim
    config['model']['hidden_size'] = GlobalVar.ffn_dim
    config['model']['num_heads'] = GlobalVar.num_heads
    config['model']['layer_num'] = args.layer_num
    config['fg_num_'] = _config.nfg() + 1
    config['freeze_layers'] = 0
    config['loss_style'] = "mse"
    config['epochs'] = 15
    return config, path

def train_and_predict_scage(task_name, target_smiles, args):
    print(f"\n[*] 正在训练 SCAGE 基线: {task_name} ...")
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    train_df, valid_df = group.get_train_valid_split(benchmark=benchmark['name'], split_type='default', seed=1)
    target_df = pd.DataFrame({'Drug': target_smiles, 'Y': 0})
    df_full = pd.concat([train_df, valid_df, target_df]).drop_duplicates(subset=['Drug']).reset_index(drop=True)
    os.makedirs(args.dataroot, exist_ok=True)
    temp_task_name = f"{task_name}_scage_plot_temp"
    temp_pkl_path = os.path.join(args.dataroot, f"{temp_task_name}.pkl")
    if not os.path.exists(temp_pkl_path):
        args_list = [(row['Drug'], row['Y']) for _, row in df_full.iterrows()]
        num_cores = max(1, multiprocessing.cpu_count() - 2)
        with ProcessPoolExecutor(max_workers=num_cores) as executor:
            results = list(tqdm(executor.map(_process_tdc_smiles_parallel, args_list), total=len(args_list)))
        total_data = [res for res in results if res is not None]
        with open(temp_pkl_path, 'wb') as f:
            pickle.dump(total_data, f)
    full_scage_dataset = FinetuneDataset_pkl(root=args.dataroot, task_name=temp_task_name)
    smiles_to_idx = {smi: idx for idx, smi in enumerate(df_full['Drug'].tolist())}
    train_idx = [smiles_to_idx[smi] for smi in train_df['Drug'].tolist() if smi in smiles_to_idx]
    valid_idx = [smiles_to_idx[smi] for smi in valid_df['Drug'].tolist() if smi in smiles_to_idx]
    test_idx = [smiles_to_idx[smi] for smi in target_smiles if smi in smiles_to_idx]
    train_dataset = Subset(full_scage_dataset, train_idx)
    val_dataset = Subset(full_scage_dataset, valid_idx)
    test_dataset = Subset(full_scage_dataset, test_idx)
    set_seed(1)
    config, yaml_path = setup_scage_config(args, temp_task_name)
    config['seed'] = 1
    finetune_mpp.config = config
    trainer = TDCTrainer(config, yaml_path, train_dataset, val_dataset, test_dataset)
    trainer.train()
    y_pred_test = trainer.get_test_predictions()
    torch.cuda.empty_cache()
    return y_pred_test

# ==========================================
# 统计框保存函数
# ==========================================
def save_stats_box_png(stats_text, filename):
    fig, ax = plt.subplots(figsize=(2.5, 1.2))
    ax.axis('off')
    ax.text(0.5, 0.5, stats_text, transform=ax.transAxes, fontsize=14,
            horizontalalignment='center', verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#bcbcbc', linewidth=1.5))
    plt.savefig(filename, dpi=400, bbox_inches='tight', transparent=True)
    plt.close(fig)

# ==========================================
# 绘图核心函数
# ==========================================
def plot_with_stats(df, x_col, y_col, case_type, ax, title, box_filename=None):
    df = df.copy()
    df['Status'] = 'Normal'
    if case_type == 'A':   # solubility vs HIA
        viol_mask = (df[x_col] < -4.0) & (df[y_col] > 0.8)
        comp_mask = (df[x_col] < -4.0) & (df[y_col] < 0.5)
        rect_coords = (-8.5, 0.8, 4.5, 0.25)
        ax.set_xlim(-8.5, 1.0)
        ax.axvline(-4.0, color='k', linestyle='--', alpha=0.5, zorder=1)
        ax.axhline(0.8, color='k', linestyle=':', alpha=0.5, zorder=1)
    elif case_type == 'B':   # solubility vs lipophilicity
        # 违反：高水溶性 (>0) 且 高脂溶性 (>3)
        viol_mask = (df[x_col] > 0.0) & (df[y_col] > 3.0)
        # 合规：极难溶 (<-4) 且 极性 (<1)
        comp_mask = (df[x_col] < -4.0) & (df[y_col] < 1.0)
        rect_coords = (0.0, 3.0, 2.0, 1.5)
        ax.set_xlim(-8.5, 4.0)
        ax.set_ylim(-2.0, 6.0)
        ax.axvline(0.0, color='k', linestyle='--', alpha=0.5, zorder=1)
        ax.axhline(3.0, color='k', linestyle=':', alpha=0.5, zorder=1)
    else:
        raise ValueError("case_type must be 'A' or 'B'")

    df.loc[viol_mask, 'Status'] = 'Violation (Unlikely)'
    df.loc[comp_mask, 'Status'] = 'Compliant'

    N = len(df)
    n_viol = viol_mask.sum()
    violation_rate = (n_viol / N) * 100
    c_viol_mean = df.loc[viol_mask, 'Confidence'].mean() if n_viol > 0 else 0.0

    colors = {'Normal': '#7F7F7F', 'Violation (Unlikely)': '#d62728', 'Compliant': '#2ca02c'}
    sns.scatterplot(data=df, x=x_col, y=y_col, hue='Status', palette=colors,
                    alpha=0.8, s=35, edgecolor='none', ax=ax,
                    hue_order=['Normal', 'Compliant', 'Violation (Unlikely)'], zorder=3)

    rect = patches.Rectangle((rect_coords[0], rect_coords[1]), rect_coords[2], rect_coords[3],
                             linewidth=2.5, edgecolor='#d73027', facecolor='none', linestyle='--', zorder=5)
    ax.add_patch(rect)

    stats_text = (f"$n_{{\\mathrm{{viol}}}}/N = {n_viol}/{N}$\n"
                  f"Violation rate = {violation_rate:.1f}%\n"
                  f"$\\bar{{c}}_{{\\mathrm{{viol}}}} = {c_viol_mean:.2f}$")
    # 主图上显示统计框（便于查看）
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    if box_filename:
        save_stats_box_png(stats_text, box_filename)

    ax.set_title(title, fontweight='bold', size=14, pad=12)
    ax.set_xlabel(x_col.replace('Pred_', '').capitalize(), fontweight='bold')
    ax.set_ylabel(y_col.replace('Pred_', '').capitalize(), fontweight='bold')
    if case_type == 'A':
        ax.set_ylim(-0.05, 1.05)
    else:
        ax.set_ylim(-2.0, 6.0)
    ax.legend(bbox_to_anchor=(0.5, -0.15), loc='upper center', ncol=3, frameon=False, fontsize=11)

# ==========================================
# 主函数
# ==========================================
def generate_scage_plots():
    print("=" * 60)
    print(">>> 生成 SCAGE 基线对比图")
    print(">>> Case A: Solubility vs HIA")
    print(">>> Case B: Solubility vs Lipophilicity")

    args = DummyArgs()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # 获取分子集合（使用caco2_wang作为底库）
    group = admet_group(path='data/')
    full_df = pd.concat([group.get('caco2_wang')['train_val'], group.get('caco2_wang')['test']])
    full_df = full_df.drop_duplicates(subset=['Drug']).reset_index(drop=True)
    sample_size = min(1000, len(full_df))
    test_df = full_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    target_smiles = test_df['Drug'].tolist()

    # 训练并预测三个任务
    print("\n>>> 训练 Solubility 模型")
    test_df['Pred_solubility_aqsoldb'] = train_and_predict_scage('solubility_aqsoldb', target_smiles, args)
    print("\n>>> 训练 Lipophilicity 模型")
    test_df['Pred_lipophilicity_astrazeneca'] = train_and_predict_scage('lipophilicity_astrazeneca', target_smiles, args)
    print("\n>>> 训练 HIA 模型")
    test_df['Pred_hia_hou'] = train_and_predict_scage('hia_hou', target_smiles, args)

    # 置信度（分类任务的确定性）
    test_df['Confidence'] = np.abs(test_df['Pred_hia_hou'] - 0.5) * 2.0

    # 绘制双图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    plot_with_stats(test_df, 'Pred_solubility_aqsoldb', 'Pred_hia_hou', 'A', axes[0],
                    "Baseline (SCAGE): Solubility vs HIA", box_filename="scage_box_caseA.png")
    plot_with_stats(test_df, 'Pred_solubility_aqsoldb', 'Pred_lipophilicity_astrazeneca', 'B', axes[1],
                    "Baseline (SCAGE): Solubility vs Lipophilicity", box_filename="scage_box_caseB.png")

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)
    save_path = 'scage_sol_vs_lipo.png'
    plt.savefig(save_path, dpi=400)
    print(f"\n✅ 完成！组合图保存为: {save_path}")
    print("   独立统计框: scage_box_caseA.png, scage_box_caseB.png")

if __name__ == '__main__':
    generate_scage_plots()
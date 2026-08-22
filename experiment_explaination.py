import os
import io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from tdc.benchmark_group import admet_group
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import get_graph_structure, get_3d_coordinates, get_atom_features

plt.style.use('default')
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['figure.dpi'] = 300
GLOBAL_CMAP = "OrRd"

def get_truncated_cmap(cmap_name, min_val=0.15, max_val=0.9):
    orig_cmap = plt.get_cmap(cmap_name)
    return mpl.colors.LinearSegmentedColormap.from_list(f'truncated_{cmap_name}',
                                                        orig_cmap(np.linspace(min_val, max_val, 256)))

def process_smiles(smiles, device):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None, None
    mol_h = Chem.AddHs(mol)
    success = AllChem.EmbedMolecule(mol_h, AllChem.ETKDG())
    if success == -1:
        AllChem.Compute2DCoords(mol_h)
    else:
        try:
            AllChem.UFFOptimizeMolecule(mol_h)
        except:
            pass

    mol_exact = Chem.RemoveHs(mol_h)
    coords = get_3d_coordinates(mol_exact).to(device)
    atom_feats = torch.tensor([get_atom_features(a) for a in mol_exact.GetAtoms()], dtype=torch.float).to(device)
    edge_index, edge_attr = get_graph_structure(mol_exact)
    edge_index, edge_attr = edge_index.to(device), edge_attr.to(device)
    batch = torch.zeros(atom_feats.shape[0], dtype=torch.long).to(device)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol_exact, 2, nBits=210)
    fp_tensor = torch.tensor(list(fp), dtype=torch.float).unsqueeze(0).to(device)

    mol_draw = Chem.Mol(mol_exact)
    AllChem.Compute2DCoords(mol_draw)

    return (atom_feats.unsqueeze(0), coords.unsqueeze(0)), \
           (atom_feats, edge_index, edge_attr, batch), fp_tensor, mol_draw

# ==========================================
# 加载MFEF模型（动态解析头部结构）
# ==========================================
def load_mfef_model(task_name, device):
    cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    loaded_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    checkpoint = torch.load(os.path.join(os.path.dirname(__file__), "result", task_name, "best_fold1.pt"),
                            map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # 提取环境数量和全局隐藏维度
    env_emb = state_dict.get('environment_embeddings')
    if env_emb is None:
        raise KeyError("Checkpoint missing 'environment_embeddings'")
    num_environments = env_emb.shape[0]
    global_hidden = env_emb.shape[1]

    # 获取任务列表（必须与训练时排序一致）
    task_names = sorted(cfg.TASK_MAP.keys())

    # 解析每个头的结构参数
    override_params = {}
    for i, tname in enumerate(task_names):
        prefix = f'heads.{i}.'
        # 只统计二维的weight（即Linear层的权重）
        linear_keys = [k for k in state_dict.keys()
                       if k.startswith(prefix + 'data_stream.') and k.endswith('.weight') and state_dict[k].dim() == 2]
        if not linear_keys:
            continue
        head_hidden = state_dict[prefix + 'data_stream.0.weight'].shape[0]  # 第一个Linear的输出维度
        head_depth = len(linear_keys)  # 线性层总数
        override_params[tname] = {'hidden_dim': head_hidden, 'head_depth': head_depth}

    # 临时覆盖全局配置
    original_params = {}
    for tname, params in override_params.items():
        if tname in cfg.TASK_SPECIFIC_PARAMS:
            original_params[tname] = cfg.TASK_SPECIFIC_PARAMS[tname].copy()
            cfg.TASK_SPECIFIC_PARAMS[tname]['hidden_dim'] = params['hidden_dim']
            cfg.TASK_SPECIFIC_PARAMS[tname]['head_depth'] = params['head_depth']
        else:
            cfg.TASK_SPECIFIC_PARAMS[tname] = params.copy()

    # 创建模型
    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=global_hidden,
        num_layers=3,
        num_environments=num_environments,
        task_to_env_map=cfg.TASK_MAP,
        task_types=loaded_data[3] if len(loaded_data) > 3 else cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    # 恢复原始配置
    for tname, orig in original_params.items():
        cfg.TASK_SPECIFIC_PARAMS[tname] = orig

    # 加载全部权重（strict=False容忍部分不匹配）
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model

# ==========================================
# 提取注意力（仅MFEF的三种方法）
# ==========================================
def get_all_attributions(mfef_model, x3d, x2d, fp_data, device, task_name='ames'):
    gin_x, gin_edge_index, gin_edge_attr, gin_batch = x2d
    x3d_tensor, coords_3d = x3d
    num_atoms = gin_x.shape[0]
    steps = 15

    # --- MFEF Model (2D IG) ---
    ig_sum_m = torch.zeros_like(gin_x)
    for alpha in np.linspace(0.1, 1.0, steps):
        gin_a = (gin_x * alpha).clone().detach().requires_grad_(True)
        p_a = mfef_model((x3d_tensor, coords_3d), (gin_a, gin_edge_index, gin_edge_attr, gin_batch), fp_data)['preds'][task_name].flatten()[0]
        mfef_model.zero_grad()
        p_a.backward()
        if gin_a.grad is not None:
            ig_sum_m += gin_a.grad
    att_mfef_ig = (ig_sum_m / steps * gin_x).sum(dim=-1).clip(min=0).detach().cpu().numpy().flatten()

    # --- MFEF Model (3D 梯度) ---
    mfef_model.zero_grad()
    gin_req_m = gin_x.clone().detach().requires_grad_(True)
    coords_req_m = coords_3d.clone().detach().requires_grad_(True)
    out_m = mfef_model((x3d_tensor, coords_req_m), (gin_req_m, gin_edge_index, gin_edge_attr, gin_batch), fp_data)
    mfef_orig = out_m['preds'][task_name].flatten()[0].item()
    out_m['preds'][task_name].flatten()[0].backward()
    att_3d_m = coords_req_m.grad.norm(dim=-1).detach().cpu().numpy().flatten()[:num_atoms]

    # CTMRL 融合
    norm_2d = att_mfef_ig / (att_mfef_ig.max() + 1e-8)
    norm_3d = att_3d_m / (att_3d_m.max() + 1e-8)
    att_ctmrl = norm_2d * (1.0 + norm_3d * 2.0)

    # MFEF GNNExplainer
    node_mask_m = torch.ones(num_atoms, 1, requires_grad=True, device=device)
    opt_m = torch.optim.Adam([node_mask_m], lr=0.1)
    for _ in range(25):
        opt_m.zero_grad()
        m = torch.sigmoid(node_mask_m)
        loss = (mfef_model((x3d_tensor, coords_3d), (gin_x * m, gin_edge_index, gin_edge_attr, gin_batch), fp_data)['preds'][task_name].flatten()[0] - mfef_orig) ** 2 + 0.1 * m.sum()
        loss.backward()
        opt_m.step()
    att_mfef_exp = torch.sigmoid(node_mask_m).detach().cpu().numpy().flatten()

    return {"mfef_ig": att_mfef_ig, "mfef_exp": att_mfef_exp, "mfef_ctmrl": att_ctmrl}

# ==========================================
# Top-20% 归一化
# ==========================================
def get_top_percent_rank_normalized(scores, percent=0.20):
    total_atoms = len(scores)
    actual_k = max(1, int(total_atoms * percent))
    new_scores = np.zeros_like(scores)
    non_zero_indices = np.where(scores > 1e-5)[0]
    if len(non_zero_indices) == 0:
        return new_scores
    actual_k = min(actual_k, len(non_zero_indices))
    top_k_indices = np.argsort(scores)[-actual_k:]
    for rank_idx, atom_idx in enumerate(top_k_indices):
        if actual_k > 1:
            norm_val = 0.3 + 0.7 * (rank_idx / (actual_k - 1))
        else:
            norm_val = 1.0
        new_scores[atom_idx] = norm_val
    return new_scores

# ==========================================
# 获取测试集分子（AMES阳性，尺寸适中）
# ==========================================
def get_test_set_molecules():
    group = admet_group(path='data/')
    pos_df = group.get('ames')['test'][group.get('ames')['test']['Y'] == 1].reset_index(drop=True)
    selected_mols = []
    for idx, row in pos_df.iterrows():
        smiles, name = row['Drug'], str(row.get('Drug_ID', f"Mol_{idx}"))
        if len(name) > 18 and not name.startswith("CHEMBL"):
            name = name[:15] + "..."
        mol = Chem.MolFromSmiles(smiles)
        if mol and 15 <= mol.GetNumHeavyAtoms() <= 28:
            selected_mols.append((name, smiles))
            if len(selected_mols) == 5:
                break
    return selected_mols

# ==========================================
# 主函数：生成5x3热力图矩阵
# ==========================================
def run_cross_system_visualizations():
    device = cfg.TrainingConfig.DEVICE
    os.makedirs("experiment_attention_cross_system", exist_ok=True)
    custom_cmap = get_truncated_cmap(GLOBAL_CMAP)

    methods_list = [
        {"key": "mfef_ig", "title": "MFEF (+ IG)"},
        {"key": "mfef_exp", "title": "MFEF (+ GNNExp)"},
        {"key": "mfef_ctmrl", "title": "MFEF (+ CTMRL)"}
    ]

    mfef_model = load_mfef_model('ames', device)
    molecules = get_test_set_molecules()
    master_images_dict = {m["key"]: [] for m in methods_list}
    mol_names = []

    for name, smiles in tqdm(molecules, desc="绘图进度"):
        mol_names.append(name)
        x3d, x2d, fp_data, mol_draw = process_smiles(smiles, device)
        if x3d is None:
            continue

        att_dict = get_all_attributions(mfef_model, x3d, x2d, fp_data, device)

        for m_config in methods_list:
            norm_grads = get_top_percent_rank_normalized(att_dict[m_config["key"]], percent=0.20)
            atom_colors, highlight_radii = {}, {}
            for i, weight in enumerate(norm_grads):
                if weight > 0:
                    atom_colors[i] = tuple(custom_cmap(weight))
                    highlight_radii[i] = 0.55

            d2d = rdMolDraw2D.MolDraw2DCairo(600, 600)
            opts = d2d.drawOptions()
            opts.clearBackground = False
            opts.bondLineWidth = 2.5
            opts.scale = 1.1
            d2d.DrawMolecule(mol_draw, highlightAtoms=list(atom_colors.keys()),
                             highlightAtomColors=atom_colors, highlightAtomRadii=highlight_radii)
            d2d.FinishDrawing()
            master_images_dict[m_config["key"]].append(Image.open(io.BytesIO(d2d.GetDrawingText())))

    # 绘图布局：3行，5列+colorbar
    fig = plt.figure(figsize=(21, len(methods_list) * 3.5))
    gs = gridspec.GridSpec(len(methods_list), 6,
                           width_ratios=[1, 1, 1, 1, 1, 0.15],
                           wspace=0.05, hspace=0.2)

    for row_idx, config in enumerate(methods_list):
        imgs = master_images_dict[config["key"]]
        for col_idx in range(5):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.axis('off')
            if col_idx < len(imgs):
                ax.imshow(imgs[col_idx])
            if row_idx == 0 and col_idx < len(mol_names):
                ax.set_title(mol_names[col_idx], fontsize=16, fontweight='bold', pad=15)
            if col_idx == 0:
                ax.text(-0.1, 0.5, config["title"], rotation=90, va='center', ha='right',
                        fontsize=18, fontweight='bold',
                        color='#E64B35' if 'CTMRL' in config["title"] else '#333333',
                        transform=ax.transAxes)

        ax_cbar = fig.add_subplot(gs[row_idx, 5])
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=0, vmax=1), cmap=custom_cmap),
                            cax=ax_cbar)
        cbar.set_ticks([0, 1.0])
        cbar.set_ticklabels(['Lowest in Top 20%', 'Rank 1'])
        if row_idx == 0:
            cbar.set_label('Top-20% Intensity', fontsize=12, fontweight='bold')

    plt.savefig("experiment_attention_5x5_matrix.png", dpi=300, bbox_inches='tight')
    print("\n🎉 MFEF + CTMRL 5×5 矩阵图已生成！")

if __name__ == '__main__':
    run_cross_system_visualizations()

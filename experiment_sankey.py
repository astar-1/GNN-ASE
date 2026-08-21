# experiment_sankey.py

import os
import torch
import numpy as np
import pandas as pd
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.EState import EState
from torch.utils.data import DataLoader
import warnings

# Import the powerful Plotly library to draw Sankey diagrams
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import MFEFADMETDataset, pad_collate_fn

# ==========================================
# Top-tier journal color configuration
# ==========================================
COLOR_L1 = '#E64B35'  # Red tone (Latent Space)
COLOR_L2 = '#4DBBD5'  # Blue tone (Anchor Properties)
COLOR_L3 = '#00A087'  # Green tone (Extended Properties)

# ==========================================
# 1. Strictly partitioned physical and chemical property calculation engine
# ==========================================
def calc_all_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return [np.nan] * 5, [np.nan] * 4

    molmr = Descriptors.MolMR(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    mw = Descriptors.MolWt(mol)
    anchors = [molmr, tpsa, hbd, hba, mw]

    rot_bonds = Descriptors.NumRotatableBonds(mol)
    labute = rdMolDescriptors.CalcLabuteASA(mol)
    try:
        peoe_vsa1 = Descriptors.PEOE_VSA1(mol)
    except:
        peoe_vsa1 = 0.0
    try:
        estate_indices = EState.EStateIndices(mol)
        min_estate = min(estate_indices) if len(estate_indices) > 0 else 0.0
    except:
        min_estate = 0.0

    holdouts = [rot_bonds, labute, peoe_vsa1, min_estate]
    return anchors, holdouts


# ==========================================
# 2. Model loading and data extraction (Single model version)
# ==========================================
def safe_pearson(x, y):
    mask = ~np.isnan(x) & ~np.isnan(y)
    if mask.sum() < 2:
        return 0.0
    r, _ = stats.pearsonr(x[mask], y[mask])
    return r


def load_trained_model(task_name, fold, device, ablation_mode=False):
    """
    Load a single best_fold{fold+1}.pt model
    fold: 0-based index, corresponding to best_fold1.pt
    """
    model_path = os.path.join(os.path.dirname(__file__), "result", task_name, f"best_fold{fold+1}.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Remove 'heads.' prefix (heads are not loaded)
    clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('heads.')}

    env_emb = state_dict.get('environment_embeddings')
    if env_emb is None:
        raise KeyError("environment_embeddings not found in checkpoint")
    num_envs = env_emb.shape[0]
    hidden_dim = env_emb.shape[1]

    # Optional: Infer num_layers from state_dict (via number of convs)
    import re
    pattern = re.compile(r'convs\.(\d+)\.')
    max_layer = 0
    for key in state_dict.keys():
        match = pattern.search(key)
        if match:
            layer_idx = int(match.group(1))
            max_layer = max(max_layer, layer_idx + 1)
    num_layers = max_layer if max_layer > 0 else 3

    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_environments=num_envs,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()
    return model

# Add after existing imports
from experiment_env_visualization import canonicalize_smiles
from tdc.benchmark_group import admet_group

def extract_real_data_pooled(task_name='ppbr_az', fold=0, ablation_mode=False):
    device = torch.device('cpu')
    mode_str = "Ablation(No-Thermo)" if ablation_mode else "Full"
    print(f"Extracting {mode_str} model features (using fold {fold+1})...")

    # 1. Get TDC test set (Keep unchanged)
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    test_df_bench = benchmark['test']
    sm_col_bench = 'smiles' if 'smiles' in test_df_bench.columns else 'Drug'
    test_df_bench['canon_smiles'] = test_df_bench[sm_col_bench].apply(canonicalize_smiles)

    # 2. Load main cache (Keep unchanged)
    cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    master_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    master_df = master_data[0] if isinstance(master_data, tuple) else master_data
    sm_col_m = 'smiles' if 'smiles' in master_df.columns else 'SMILES'
    master_df['canon_smiles'] = master_df[sm_col_m].apply(canonicalize_smiles)
    test_df = pd.merge(test_df_bench[['canon_smiles', 'Y']], master_df, on='canon_smiles', how='inner')

    # 3. Build DataLoader
    dataset = MFEFADMETDataset(test_df, [])
    loader = DataLoader(dataset, batch_size=16, collate_fn=pad_collate_fn, shuffle=False)

    # 4. Load only one model (fold + 1)
    model = load_trained_model(task_name, fold, device, ablation_mode)
    seed_d_static = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch[0] if len(batch) == 3 else batch[0]
            x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
            x2d = tuple(x.to(device) for x in inputs['gin_data'])
            fp_data = inputs.get('fp', None)
            if fp_data is not None:
                fp_data = fp_data.to(device)
            out = model(x3d, x2d, fp_data)
            seed_d_static.append(out['static_descriptors'].cpu().numpy())
    pooled_d_static = np.concatenate(seed_d_static, axis=0)

    # 5. Calculate external RDKit features (Keep unchanged)
    rdkit_anchors, rdkit_holdouts = [], []
    valid_indices = []
    for i, sm in enumerate(test_df['canon_smiles']):
        sm_str = str(sm)
        if not sm_str.strip() or sm_str.lower() == "nan":
            continue
        anc, hold = calc_all_properties(sm_str)
        if not np.isnan(anc[0]):
            rdkit_anchors.append(anc)
            rdkit_holdouts.append(hold)
            valid_indices.append(i)

    final_learned = pooled_d_static[valid_indices]
    return final_learned, np.array(rdkit_anchors), np.array(rdkit_holdouts)


# ==========================================
# 3. Sankey diagram generation function (with text)
# ==========================================
def generate_sankey_diagram(ablation_mode=False, threshold_left=0.45, threshold_right=3):
    learned_matrix, anchors_matrix, holdouts_matrix = extract_real_data_pooled(
        task_name='clearance_microsome_az',  # Can be changed to other tasks
        fold=0,
        ablation_mode=ablation_mode
    )
    prefix = "ablation_" if ablation_mode else "strict_"

    print(f"\nGenerating Sankey diagram with text annotations...")

    layer_anchors = ['MolMR<br>(Volume)', 'TPSA<br>(Polarity)', 'NumHDonors<br>(Acidity)',
                     'NumHAcceptors<br>(Basicity)', 'MolWt<br>(Mass)']
    layer_latents = ['Latent E<br>(Refraction)', 'Latent S<br>(Polarity)', 'Latent A<br>(Acidity)',
                     'Latent B<br>(Basicity)', 'Latent V<br>(Volume)']
    layer_extended = ['Num RotBonds<br>(Flexibility)', 'Labute ASA<br>(Surface Area)', 'PEOE VSA1<br>(Charge Dist.)']

    all_nodes = layer_anchors + layer_latents + layer_extended
    node_colors = [COLOR_L2] * len(layer_anchors) + [COLOR_L1] * len(layer_latents) + [COLOR_L3] * len(layer_extended)

    sources, targets, values, link_colors, hover_texts = [], [], [], [], []

    def calc_exponential_alpha(r_val, min_r, max_r=1.0):
        normalized = (abs(r_val) - min_r) / (max_r - min_r)
        alpha = 0.15 + (normalized ** 2) * 0.75
        return np.clip(alpha, 0.15, 0.90)

    # Left half: Anchors -> Latents
    for i, anc in enumerate(layer_anchors):
        for j, lat in enumerate(layer_latents):
            r = safe_pearson(anchors_matrix[:, i], learned_matrix[:, j])
            if abs(r) >= threshold_left:
                sources.append(i)
                targets.append(len(layer_anchors) + j)
                values.append(abs(r) ** 4)
                alpha = calc_exponential_alpha(r, min_r=threshold_left)
                link_colors.append(f'rgba(77, 187, 213, {alpha:.3f})')
                hover_texts.append(f"Pearson r: {r:.3f}")

    # Right half: Latents -> Extended
    for i, lat in enumerate(layer_latents):
        for j, ext in enumerate(layer_extended):
            r = safe_pearson(learned_matrix[:, i], holdouts_matrix[:, j])
            if abs(r) >= threshold_right:
                sources.append(len(layer_anchors) + i)
                targets.append(len(layer_anchors) + len(layer_latents) + j)
                values.append(abs(r) ** 4)
                alpha = calc_exponential_alpha(r, min_r=threshold_right)
                link_colors.append(f'rgba(230, 75, 53, {alpha:.3f})')
                hover_texts.append(f"Pearson r: {r:.3f}")

    # Layout position
    x_coords = [0.01] * len(layer_anchors) + [0.5] * len(layer_latents) + [0.99] * len(layer_extended)
    y_l1 = np.linspace(0.05, 0.95, len(layer_anchors))
    y_l2 = np.linspace(0.05, 0.95, len(layer_latents))
    y_l3 = np.linspace(0.2, 0.8, len(layer_extended))
    y_coords = list(y_l1) + list(y_l2) + list(y_l3)

    fig = go.Figure(data=[go.Sankey(
        arrangement="fixed",
        node=dict(
            pad=30, thickness=25,
            line=dict(color="black", width=0.5),
            label=all_nodes, color=node_colors,
            x=x_coords, y=y_coords
        ),
        link=dict(
            source=sources, target=targets,
            value=values, color=link_colors,
            customdata=hover_texts,
            hovertemplate='%{source.label} -> %{target.label}<br><b>%{customdata}</b><extra></extra>'
        )
    )])

    fig.update_layout(
        title_text="<b>Figure 3a | Information Flow: Physical Anchors (Ground Truth) -> Latent Thermodynamics -> Extended Features</b>",
        title_font_size=18, title_x=0.5,
        font=dict(size=14, family="Arial"),
        height=700, width=1100,
        plot_bgcolor='white', paper_bgcolor='white'
    )

    fig.add_annotation(x=0.01, y=1.05, text="<b>Layer 1: Physical Anchors</b>", showarrow=False,
                       font=dict(size=15, color=COLOR_L2))
    fig.add_annotation(x=0.5, y=1.05, text="<b>Layer 2: Latent Thermodynamics</b>", showarrow=False,
                       font=dict(size=15, color=COLOR_L1))
    fig.add_annotation(x=0.99, y=1.05, text="<b>Layer 3: Extended Features</b>", showarrow=False,
                       font=dict(size=15, color=COLOR_L3))

    fig.add_annotation(x=0.5, y=-0.08,
                       text=f"* Left flow |r| >= {threshold_left}. Right flow |r| >= {threshold_right}. Width and exponential opacity scaled by r. <span style='color:#4DBBD5'>Blue: Physics Injection</span> | <span style='color:#E64B35'>Red: Latent Projection</span>",
                       showarrow=False, font=dict(size=13))

    html_path = f"Figure3_Sankey_{prefix}Interactive.html"
    png_path = f"Figure3_Sankey_{prefix}HighRes.png"

    fig.write_html(html_path)
    try:
        fig.write_image(png_path, scale=3)
        print(f"Static high-res image saved: {png_path}")
    except Exception as e:
        print(f"Failed to export static image, error: {e}")


if __name__ == "__main__":
    generate_sankey_diagram(ablation_mode=False, threshold_left=0.5, threshold_right=0.65)
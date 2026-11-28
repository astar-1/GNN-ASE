# -*- coding: utf-8 -*-
# experiment_physics_anchor_no_anchor_only.py
# Internal Alignment Heatmap Comparison: Anchored (Original) vs No-Anchor Ablation
#   left  panel : 25-Ensemble Anchored   (result_review/)
#   right panel : 25-Ensemble No-Anchor  (ablation_no_anchor_ensemble/)
#   training-aligned anchors: MolMR, TPSA, HBD, HBA, LabuteASA

import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.EState import EState
from torch.utils.data import DataLoader
import warnings

warnings.filterwarnings('ignore')

import config as cfg
from model import GNN_ASE
from data_processor import MFEFADMETDataset, pad_collate_fn

# ==========================================
# Global Publication Style Settings
# ==========================================
plt.style.use('default')
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['figure.dpi'] = 300

# ==========================================
# Ocean-berry manuscript palette (matches Figure 6)
# ==========================================
SAGE = "#A6B8B4"  # cool sage
TEAL = "#285C79"  # deep ocean blue (negative correlations)
PLUM = "#302D49"  # dark violet ink
BRICK = "#A34E70"  # berry red (positive associations)
RUST = "#C08755"  # warm ochre
APRICOT = "#DFB48B"  # light sand
CREAM = "#F1E9DD"  # ivory (zero)

# Same six-stop ocean-berry heatmap as the revised Figure 6.
# For the internal-alignment heatmaps we display correlations on [0, 1],
# because the reported anchor / no-anchor correlations are non-negative here:
# low correlation -> ocean blue/teal, high correlation -> berry/plum.
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "GNNASE_OceanBerry_Diverging",
    [(0.00, TEAL), (0.36, SAGE), (0.50, CREAM),
     (0.64, APRICOT), (0.80, BRICK), (1.00, PLUM)],
    N=512,
)
HEATMAP_CMAP.set_bad("white")
CONTRIBUTION_CMAP = HEATMAP_CMAP


def canonicalize_smiles(s):
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return str(s)


# ==========================================
# 1. Physicochemical Property Calculation Engine
# ==========================================
def calc_all_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return [np.nan] * 5, [np.nan] * 4

    molmr = Descriptors.MolMR(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)

    # Training-aligned reference properties (unscaled here for Pearson analysis).
    # The corresponding training proxies are MolMR/10, TPSA/40, HBD, HBA/2, and LabuteASA/100.
    labute = rdMolDescriptors.CalcLabuteASA(mol)
    anchors = [molmr, tpsa, hbd, hba, labute]

    # Additional structure-derived properties NOT used directly as anchors.
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    mw = Descriptors.MolWt(mol)
    try:
        peoe_vsa1 = Descriptors.PEOE_VSA1(mol)
    except Exception:
        peoe_vsa1 = 0.0
    try:
        estate_indices = EState.EStateIndices(mol)
        min_estate = min(estate_indices) if len(estate_indices) > 0 else 0.0
    except Exception:
        min_estate = 0.0

    holdouts = [rot_bonds, mw, peoe_vsa1, min_estate]
    return anchors, holdouts


# ==========================================
# 2. Model Loading (Anchored vs No-Anchor)
# ==========================================
def load_trained_model(task_name, seed, fold, device, no_anchor=False):
    base_dir = os.path.dirname(__file__)
    if no_anchor:
        model_path = os.path.join(base_dir, "ablation_no_anchor_ensemble", task_name,
                                  f"best_no_anchor_seed{seed}_fold{fold}.pt")
    else:
        model_path = os.path.join(base_dir, "result_review", task_name,
                                  f"best_seed{seed}_fold{fold}.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weight not found: {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('heads.')}

    env_emb = state_dict.get('environment_embeddings')
    if env_emb is None:
        raise KeyError("environment_embeddings not found in checkpoint")
    num_envs = env_emb.shape[0]
    hidden_dim = env_emb.shape[1]

    model = GNN_ASE(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=hidden_dim,
        num_layers=3,
        num_environments=num_envs,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()
    return model


def _run_ensemble(loader, task_name, device, no_anchor):
    """Run 25 models on the same DataLoader, returning the pooled static_descriptors matrix."""
    tag = "No-Anchor" if no_anchor else "Anchored"
    all_learned = []

    for seed in range(1, 6):
        for fold in range(1, 6):
            try:
                model = load_trained_model(task_name, seed, fold, device, no_anchor=no_anchor)
            except Exception as e:
                print(f"Skipping {tag} seed{seed}_fold{fold}: {e}")
                continue

            seed_d = []
            with torch.no_grad():
                for inputs, _, _ in loader:
                    x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
                    x2d = tuple(x.to(device) for x in inputs['gin_data'])
                    fp_data = inputs.get('fp', None)
                    if fp_data is not None:
                        fp_data = fp_data.to(device)
                    out = model(x3d, x2d, fp_data)
                    seed_d.append(out['static_descriptors'].cpu().numpy())

            all_learned.append(np.concatenate(seed_d, axis=0))

    if not all_learned:
        raise RuntimeError(f"No {tag} models extracted. Please check the weight directory.")

    print(f"{tag}: Averaged features from {len(all_learned)} integrated models.")
    return np.mean(all_learned, axis=0)


def prepare_all(task_name='lipophilicity_astrazeneca'):
    """Prepare data and RDKit features once, then run both Anchored and No-Anchor ensembles."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Preparing {task_name} data and extracting mechanism features for both Anchored and No-Anchor...")

    from tdc.benchmark_group import admet_group
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    test_df_bench = benchmark['test'].copy()
    sm_col_bench = 'smiles' if 'smiles' in test_df_bench.columns else 'Drug'
    test_df_bench['canon_smiles'] = test_df_bench[sm_col_bench].apply(canonicalize_smiles)

    cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = "data/cached_admet_22_with_fp.pt"

    master_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    master_df = master_data[0] if isinstance(master_data, tuple) else master_data
    sm_col_m = 'smiles' if 'smiles' in master_df.columns else 'SMILES'
    master_df['canon_smiles'] = master_df[sm_col_m].apply(canonicalize_smiles)
    master_unique = master_df.drop_duplicates(subset=['canon_smiles']).copy()

    if task_name in master_unique.columns:
        master_unique = master_unique.drop(columns=[task_name])
    if 'Y' in master_unique.columns:
        master_unique = master_unique.drop(columns=['Y'])

    test_df = pd.merge(test_df_bench[['canon_smiles', 'Y']], master_unique, on='canon_smiles', how='inner')

    dataset = MFEFADMETDataset(test_df, [])
    loader = DataLoader(dataset, batch_size=32, collate_fn=pad_collate_fn, shuffle=False)

    # Calculate RDKit features only once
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

    learned_anchor = _run_ensemble(loader, task_name, device, no_anchor=False)
    learned_noanchor = _run_ensemble(loader, task_name, device, no_anchor=True)

    final_anchor = learned_anchor[valid_indices]
    final_noanchor = learned_noanchor[valid_indices]

    return final_anchor, final_noanchor, np.array(rdkit_anchors)


# ==========================================
# 3. Plotting: Dual Heatmap Comparison
# ==========================================
def _corr_df(learned, anchors, col_model, col_anchors):
    df = pd.DataFrame({**{m: learned[:, i] for i, m in enumerate(col_model)},
                       **{r: anchors[:, i] for i, r in enumerate(col_anchors)}})
    return df.corr(method='pearson').loc[col_model, col_anchors]


def _autocolor_annot(ax, cmap, vmin=0.0, vmax=1.0):
    norm = Normalize(vmin=vmin, vmax=vmax)
    for text in ax.texts:
        try:
            v = float(text.get_text())
        except ValueError:
            continue
        rgba = cmap(norm(v))
        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        text.set_color("white" if lum < 0.51 else PLUM)


def generate_figure(task_name='lipophilicity_astrazeneca'):
    learned_anchor, learned_noanchor, anchors_matrix = prepare_all(task_name)

    col_model = ['Latent E\n(Excess Refraction-like)', 'Latent S\n(Polarity Proxy)',
                 'Latent A\n(Acidity-like)', 'Latent B\n(Basicity-like)', 'Latent V\n(Volume Proxy)']
    col_anchors = ['MolMR', 'TPSA', 'HBD', 'HBA', 'LabuteASA']

    corr_anchor = _corr_df(learned_anchor, anchors_matrix, col_model, col_anchors)
    corr_noanchor = _corr_df(learned_noanchor, anchors_matrix, col_model, col_anchors).abs()

    print("\n[Anchored Pearson r Matrix]")
    print(corr_anchor.round(4).to_string())
    print("\n[No-Anchor |Pearson r| Matrix]")
    print(corr_noanchor.round(4).to_string())

    # ==========================================
    # Stage 1: Annotated Comparison Figure
    # ==========================================
    print("\nGenerating dual heatmap comparison for Anchored vs No-Anchor (annotated)...")
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 5.8))

    heat_kw = dict(annot=True, fmt=".2f", cmap=CONTRIBUTION_CMAP,
                   vmin=0.0, vmax=1.0,
                   linewidths=1.5, linecolor='white', square=True,
                   annot_kws={"size": 11, "weight": "bold"})

    sns.heatmap(corr_anchor, ax=ax_l, cbar_kws={"shrink": 0.8, "label": "Pearson r", "ticks": np.linspace(0, 1, 6)},
                **heat_kw)
    ax_l.set_title("a | Anchored (25-Ensemble)", fontsize=14, fontweight='bold', pad=15, loc='left', color=PLUM)

    sns.heatmap(corr_noanchor, ax=ax_r, cbar_kws={"shrink": 0.8, "label": "Pearson r", "ticks": np.linspace(0, 1, 6)},
                **heat_kw)
    ax_r.set_title("b | No-Anchor Ablation (25-Ensemble)", fontsize=14, fontweight='bold', pad=15, loc='left',
                   color=PLUM)

    _autocolor_annot(ax_l, CONTRIBUTION_CMAP)
    _autocolor_annot(ax_r, CONTRIBUTION_CMAP)

    plt.tight_layout()
    out_ref = f"experiment_physics_anchor_vs_noanchor_heatmaps_{task_name}.png"
    plt.savefig(out_ref, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"   Annotated comparison figure saved: {out_ref}")

    # ==========================================
    # Stage 2: Unannotated Comparison Figure (for Visio)
    # ==========================================
    print("\nGenerating unannotated comparison figure (Visio components)...")
    fig2, (bx_l, bx_r) = plt.subplots(1, 2, figsize=(13, 5.4))

    blank_kw = dict(annot=False, cmap=CONTRIBUTION_CMAP,
                    vmin=0.0, vmax=1.0,
                    linewidths=1.5, linecolor='white', square=True,
                    cbar_kws={"shrink": 0.8, "ticks": []})

    sns.heatmap(corr_anchor, ax=bx_l, **blank_kw)
    sns.heatmap(corr_noanchor, ax=bx_r, **blank_kw)

    for ax in (bx_l, bx_r):
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xticklabels([])
        ax.set_yticklabels([])

    plt.tight_layout()
    out_blank = f"experiment_physics_anchor_vs_noanchor_heatmaps_notext_{task_name}.png"
    plt.savefig(out_blank, dpi=400, bbox_inches='tight', transparent=True)
    plt.close(fig2)
    print(f"   Unannotated comparison figure saved: {out_blank}")

    print("Anchored vs No-Anchor dual heatmap comparison completed.")


if __name__ == "__main__":
    generate_figure(task_name='lipophilicity_astrazeneca')
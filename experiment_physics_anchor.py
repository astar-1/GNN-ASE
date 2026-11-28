# -*- coding: utf-8 -*-
# experiment_physics_anchor.py (25-Model Ensemble Version)

import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import stats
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
# because the reported anchor correlations are non-negative in this figure:
# low correlation -> ocean blue/teal, high correlation -> berry/plum.
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "GNNASE_OceanBerry_Diverging",
    [(0.00, TEAL), (0.36, SAGE), (0.50, CREAM),
     (0.64, APRICOT), (0.80, BRICK), (1.00, PLUM)],
    N=512,
)
HEATMAP_CMAP.set_bad("white")
CONTRIBUTION_CMAP = HEATMAP_CMAP

# KDE fill: same color family, light to dark
KDE_CMAP = LinearSegmentedColormap.from_list(
    "GNNASE_KDE",
    [CREAM, SAGE, TEAL]
)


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
# 2. Rigorous Statistical Testing (Pearson + Spearman + Bootstrap)
# ==========================================
def rigorous_correlation(x, y, n_bootstraps=1000, seed=42):
    np.random.seed(seed)
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return 0, 0, (0, 0), (0, 0)

    pearson_r, _ = stats.pearsonr(x, y)
    spearman_rho, _ = stats.spearmanr(x, y)

    boot_pearson, boot_spearman = [], []
    indices = np.arange(len(x))

    for _ in range(n_bootstraps):
        boot_idx = np.random.choice(indices, size=len(x), replace=True)
        if np.std(x[boot_idx]) > 1e-5 and np.std(y[boot_idx]) > 1e-5:
            boot_pearson.append(stats.pearsonr(x[boot_idx], y[boot_idx])[0])
            boot_spearman.append(stats.spearmanr(x[boot_idx], y[boot_idx])[0])

    ci_p_low, ci_p_high = np.percentile(boot_pearson, [2.5, 97.5]) if boot_pearson else (pearson_r, pearson_r)
    ci_s_low, ci_s_high = np.percentile(boot_spearman, [2.5, 97.5]) if boot_spearman else (spearman_rho, spearman_rho)

    return pearson_r, spearman_rho, (ci_p_low, ci_p_high), (ci_s_low, ci_s_high)


def load_trained_model(task_name, seed, fold, device, ablation_mode=False):
    model_path = os.path.join(os.path.dirname(__file__), "result_review", task_name, f"best_seed{seed}_fold{fold}.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weight not found: {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Filter out redundant prediction head parameters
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


# ==========================================
# Core: Extract and Average Features from 25 Models
# ==========================================
def extract_real_data_pooled(task_name='lipophilicity_astrazeneca', ablation_mode=False):
    device = torch.device('cpu')
    print(f"Extracting mechanism features from all 25 models for task {task_name}...")

    # 1. Load TDC test set
    from tdc.benchmark_group import admet_group
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    test_df_bench = benchmark['test'].copy()
    sm_col_bench = 'smiles' if 'smiles' in test_df_bench.columns else 'Drug'
    test_df_bench['canon_smiles'] = test_df_bench[sm_col_bench].apply(canonicalize_smiles)

    # 2. Load master cache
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

    # Prevent duplicate column names during merge
    if task_name in master_unique.columns:
        master_unique = master_unique.drop(columns=[task_name])
    if 'Y' in master_unique.columns:
        master_unique = master_unique.drop(columns=['Y'])

    test_df = pd.merge(test_df_bench[['canon_smiles', 'Y']], master_unique, on='canon_smiles', how='inner')

    # 3. Build DataLoader
    dataset = MFEFADMETDataset(test_df, [])
    loader = DataLoader(dataset, batch_size=32, collate_fn=pad_collate_fn, shuffle=False)

    # 4. Extract from 25 models
    all_learned = []
    for seed in range(1, 6):
        for fold in range(1, 6):
            try:
                model = load_trained_model(task_name, seed, fold, device, ablation_mode)
            except Exception as e:
                print(f"Skipping seed{seed}_fold{fold}: {e}")
                continue

            seed_d_static = []
            with torch.no_grad():
                for inputs, _, _ in loader:
                    x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
                    x2d = tuple(x.to(device) for x in inputs['gin_data'])
                    fp_data = inputs.get('fp', None)
                    if fp_data is not None:
                        fp_data = fp_data.to(device)
                    out = model(x3d, x2d, fp_data)
                    seed_d_static.append(out['static_descriptors'].cpu().numpy())

            all_learned.append(np.concatenate(seed_d_static, axis=0))

    if not all_learned:
        raise RuntimeError("No valid models extracted! Please check the result_review folder!")

    print(f"Successfully integrated {len(all_learned)} models, averaging features...")
    pooled_learned_matrix = np.mean(all_learned, axis=0)

    # 5. Calculate external RDKit features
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

    final_learned = pooled_learned_matrix[valid_indices]
    return final_learned, np.array(rdkit_anchors), np.array(rdkit_holdouts)


# ==========================================
# 3. Final Plotting: Annotated Reference + Unannotated Components
# ==========================================
def generate_figure(ablation_mode=False, task_name='lipophilicity_astrazeneca'):
    learned_matrix, anchors_matrix, holdouts_matrix = extract_real_data_pooled(
        task_name=task_name,
        ablation_mode=ablation_mode
    )
    prefix = "ablation_training_aligned_" if ablation_mode else "strict_training_aligned_"

    col_model = ['Latent E\n(Excess Refraction-like)', 'Latent S\n(Polarity Proxy)',
                 'Latent A\n(Acidity-like)', 'Latent B\n(Basicity-like)', 'Latent V\n(Volume Proxy)']
    col_anchors = ['MolMR', 'TPSA', 'HBD', 'HBA', 'LabuteASA']

    df_anc = pd.DataFrame({**{m: learned_matrix[:, i] for i, m in enumerate(col_model)},
                           **{r: anchors_matrix[:, i] for i, r in enumerate(col_anchors)}})
    corr_anc = df_anc.corr(method='pearson').loc[col_model, col_anchors]

    experiments = [
        (4, 1, 'Latent V (Volume Proxy)', 'MolWt (Molecular Weight)', False, 'v_vs_molwt'),
        (0, 0, 'Latent E (Refraction-like)', 'Num Rotatable Bonds (Flexibility)', True, 'e_vs_rotbonds'),
        (1, 2, 'Latent S (Polarity Proxy)', 'PEOE_VSA1 (Charge Dist.)', False, 's_vs_peoevsa1'),
        (2, 3, 'Latent A (Acidity-like)', 'Min EState Index (Electronic)', False, 'a_vs_minestate')
    ]

    # ==========================================
    # Stage 1: Plot Annotated Reference Figure
    # ==========================================
    print(f"\nGenerating annotated reference figure for 25-model ensemble...")
    fig_ref = plt.figure(figsize=(15, 6.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.3], wspace=0.3)

    ax_heat = fig_ref.add_subplot(gs[0])
    sns.heatmap(corr_anc, annot=True, fmt=".2f", cmap=CONTRIBUTION_CMAP,
                vmin=0.0, vmax=1.0,
                linewidths=1.5, linecolor='white', square=True, ax=ax_heat,
                cbar_kws={"shrink": 0.8, "label": "Pearson r", "ticks": np.linspace(0, 1, 6)},
                annot_kws={"size": 11, "weight": "bold"})
    ax_heat.set_title("a | Training-anchor Alignment (25-Ensemble)", fontsize=14,
                      fontweight='bold', pad=15, loc='left', color=PLUM)

    # Automatically switch text color (black/white) based on background luminance
    _norm = Normalize(vmin=0.0, vmax=1.0)
    for text in ax_heat.texts:
        try:
            v = float(text.get_text())
        except ValueError:
            continue
        rgba = CONTRIBUTION_CMAP(_norm(v))
        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        text.set_color("white" if lum < 0.51 else PLUM)

    # Keep an independent numerical audit of BOTH coefficients so a
    # 2-decimal figure annotation cannot conceal their difference.
    # Statistics are calculated from the SAME molecule arrays, before
    # y-jitter is added to the display scatter.
    correlation_audit = []
    gs_scatter = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], wspace=0.3, hspace=0.4)

    for i, (l_idx, h_idx, l_name, h_name, is_discrete, _) in enumerate(experiments):
        ax_s = fig_ref.add_subplot(gs_scatter[i // 2, i % 2])
        x_data, y_data = learned_matrix[:, l_idx], holdouts_matrix[:, h_idx]
        p_r, s_rho, ci_p, ci_s = rigorous_correlation(x_data, y_data)

        finite = np.isfinite(x_data) & np.isfinite(y_data)
        sample_n = int(finite.sum())
        entry = {
            "task": task_name,
            "x_descriptor": l_name,
            "y_property": h_name,
            "n_valid_molecules": sample_n,
            "pearson_r": float(p_r),
            "pearson_ci95_low": float(ci_p[0]),
            "pearson_ci95_high": float(ci_p[1]),
            "spearman_rho": float(s_rho),
            "spearman_ci95_low": float(ci_s[0]),
            "spearman_ci95_high": float(ci_s[1]),
            "pearson_minus_spearman": float(p_r - s_rho),
        }
        correlation_audit.append(entry)

        print(
            f"[CORRELATION AUDIT] {l_name} vs {h_name} | N={sample_n}"
            f" | Pearson r={p_r:+.6f} [{ci_p[0]:+.6f}, {ci_p[1]:+.6f}]"
            f" | Spearman rho={s_rho:+.6f} [{ci_s[0]:+.6f}, {ci_s[1]:+.6f}]"
            f" | difference={p_r - s_rho:+.6f}"
        )

        if is_discrete:
            sns.regplot(x=x_data, y=y_data, scatter=True, fit_reg=True, y_jitter=0.35,
                        scatter_kws={'color': PLUM, 'alpha': 0.15, 's': 5, 'edgecolor': 'none'},
                        line_kws={'color': BRICK, 'linestyle': '--', 'linewidth': 2}, ax=ax_s)
            stat_text = (
                f"Pearson $r = {p_r:.4f}$ "
                f"[{ci_p[0]:.4f}, {ci_p[1]:.4f}]"
            )
        else:
            sns.kdeplot(x=x_data, y=y_data, fill=True, cmap=KDE_CMAP, alpha=0.6,
                        levels=10, thresh=0.05, ax=ax_s)
            ax_s.scatter(x_data, y_data, color=PLUM, s=5, alpha=0.15, edgecolor='none')
            m, b = np.polyfit(x_data, y_data, 1)
            ax_s.plot(x_data, m * x_data + b, color=BRICK, linewidth=2, linestyle='--')
            stat_text = f"Pearson $r = {p_r:.2f}$ [{ci_p[0]:.2f}-{ci_p[1]:.2f}]"

        ax_s.set_xlabel(l_name, fontsize=10, fontweight='bold', color=PLUM)
        ax_s.set_ylabel(h_name, fontsize=10, fontweight='bold', color=PLUM)
        ax_s.text(0.05, 0.95, stat_text, transform=ax_s.transAxes, fontsize=9, va='top',
                  color=PLUM,
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=SAGE))

    fig_ref.text(0.53, 0.95, "b | Associations with Additional RDKit Properties",
                 fontsize=14, fontweight='bold', ha='left', color=PLUM)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)

    # Unique filename prevents an old Spearman PNG from being mistaken for
    # the newly calculated Pearson result.
    ref_path = f"experiment_physics_{prefix}reference_25ensemble_PearsonAudit.png"
    plt.savefig(ref_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig_ref)

    audit_path = f"experiment_physics_{prefix}correlation_Pearson_vs_Spearman.csv"
    pd.DataFrame(correlation_audit).to_csv(
        audit_path, index=False, float_format="%.10f"
    )

    print(f"   New Pearson reference figure: {os.path.abspath(ref_path)}")
    print(f"   Pearson/Spearman exact value comparison: {os.path.abspath(audit_path)}")

    # ==========================================
    # Stage 2: Plot Unannotated Skeleton Figure (for Visio)
    # ==========================================
    save_dir = "visio_components_notext"
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nSaving unannotated pure components to directory: {save_dir}/")

    fig_a, ax_a = plt.subplots(figsize=(6, 5.5))
    sns.heatmap(corr_anc, annot=False, cmap=CONTRIBUTION_CMAP,
                vmin=0.0, vmax=1.0,
                linewidths=1.5, linecolor='white', square=True, ax=ax_a,
                cbar_kws={"shrink": 0.8, 'ticks': []})
    ax_a.set_xlabel('')
    ax_a.set_ylabel('')
    ax_a.set_xticklabels([])
    ax_a.set_yticklabels([])
    fig_a.tight_layout()

    path_a = os.path.join(save_dir, f"{prefix}panel_a_heatmap_notext_25ensemble.png")
    fig_a.savefig(path_a, dpi=400, bbox_inches='tight', transparent=True)
    plt.close(fig_a)

    for i, (l_idx, h_idx, _, _, is_discrete, file_suffix) in enumerate(experiments):
        fig_s, ax_s = plt.subplots(figsize=(5.2, 3.2))
        x_data, y_data = learned_matrix[:, l_idx], holdouts_matrix[:, h_idx]

        if is_discrete:
            sns.regplot(x=x_data, y=y_data, scatter=True, fit_reg=True, y_jitter=0.35,
                        scatter_kws={'color': PLUM, 'alpha': 0.15, 's': 3, 'edgecolor': 'none'},
                        line_kws={'color': BRICK, 'linestyle': '--', 'linewidth': 1.5}, ax=ax_s)
        else:
            sns.kdeplot(x=x_data, y=y_data, fill=True, cmap=KDE_CMAP, alpha=0.6,
                        levels=10, thresh=0.05, ax=ax_s)
            ax_s.scatter(x_data, y_data, color=PLUM, s=3, alpha=0.15, edgecolor='none')
            m, b = np.polyfit(x_data, y_data, 1)
            ax_s.plot(x_data, m * x_data + b, color=BRICK, linewidth=1.5, linestyle='--')

        ax_s.set_title('')
        ax_s.set_xlabel('')
        ax_s.set_ylabel('')
        ax_s.tick_params(labelbottom=False, labelleft=False)
        ax_s.spines['top'].set_visible(False)
        ax_s.spines['right'].set_visible(False)

        fig_s.tight_layout()
        path_s = os.path.join(save_dir, f"{prefix}panel_b_{file_suffix}_notext_25ensemble.png")
        fig_s.savefig(path_s, dpi=400, bbox_inches='tight', transparent=True)
        plt.close(fig_s)

    print("All full-scale figures based on the 25-model ensemble have been generated successfully.")


if __name__ == "__main__":
    generate_figure(ablation_mode=False, task_name='lipophilicity_astrazeneca')
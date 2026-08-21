# experiment_physics_anchor.py

import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.EState import EState
from torch.utils.data import DataLoader
import warnings

warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import MFEFADMETDataset, pad_collate_fn

# ==========================================
# Global aesthetic configuration for top-tier journals
# ==========================================
plt.style.use('default')
logging = open(os.devnull, 'w')
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['figure.dpi'] = 300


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
# 2. Rigorous statistical testing (Pearson + Spearman + Bootstrap)
# ==========================================
def rigorous_correlation(x, y, n_bootstraps=1000, seed=42):
    np.random.seed(seed)
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]
    if len(x) < 2: return 0, 0, (0, 0), (0, 0)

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


def load_trained_model(task_name, fold, device, ablation_mode=False):
    model_path = os.path.join(os.path.dirname(__file__), "result", task_name, f"best_fold{fold + 1}.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    # Fix: Explicitly specify map_location='cpu' to avoid device type errors
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('heads.')}

    env_emb = state_dict.get('environment_embeddings')
    if env_emb is None:
        raise KeyError("environment_embeddings not found in checkpoint")
    num_envs = env_emb.shape[0]
    hidden_dim = env_emb.shape[1]

    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=hidden_dim,
        num_layers=3,
        num_environments=num_envs,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)  # Move to target device

    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()
    return model


# Add after existing imports
from experiment_env_visualization import canonicalize_smiles
from tdc.benchmark_group import admet_group


def extract_real_data_pooled(task_name='lipophilicity_astrazeneca', fold=0, ablation_mode=False):
    device = torch.device('cpu')
    mode_str = "Ablation(No-Thermo)" if ablation_mode else "Full"
    print(f"Extracting {mode_str} model features (using fold {fold + 1})...")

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
# 3. Ultimate plotting: Reference figure with text + Component figures without text
# ==========================================
def generate_figure(ablation_mode=False):
    learned_matrix, anchors_matrix, holdouts_matrix = extract_real_data_pooled(
        task_name='lipophilicity_astrazeneca',
        fold=0,  # Use best_fold1.pt
        ablation_mode=ablation_mode
    )

    prefix = "ablation_" if ablation_mode else "strict_"

    col_model = ['Latent E\n(Excess Refraction-like)', 'Latent S\n(Polarity Proxy)',
                 'Latent A\n(Acidity-like)', 'Latent B\n(Basicity-like)', 'Latent V\n(Volume Proxy)']
    col_anchors = ['MolMR', 'TPSA', 'HBD', 'HBA', 'MW']

    df_anc = pd.DataFrame({**{m: learned_matrix[:, i] for i, m in enumerate(col_model)},
                           **{r: anchors_matrix[:, i] for i, r in enumerate(col_anchors)}})
    corr_anc = df_anc.corr(method='pearson').loc[col_model, col_anchors]

    experiments = [
        (4, 1, 'Latent V (Volume Proxy)', 'Labute ASA (Surface Area)', False, 'v_vs_labute'),
        (0, 0, 'Latent E (Refraction-like)', 'Num Rotatable Bonds (Flexibility)', True, 'e_vs_rotbonds'),
        (1, 2, 'Latent S (Polarity Proxy)', 'PEOE_VSA1 (Charge Dist.)', False, 's_vs_peoevsa1'),
        (2, 3, 'Latent A (Acidity-like)', 'Min EState Index (Electronic)', False, 'a_vs_minestate')
    ]

    # ==========================================
    # Stage 1: Plot the complete reference figure with text
    # ==========================================
    print(f"\nGenerating the complete reference figure with text...")
    fig_ref = plt.figure(figsize=(15, 6.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.3], wspace=0.3)

    # Plot Panel A
    ax_heat = fig_ref.add_subplot(gs[0])

    # Core operation: modify vmin, vmax and center
    # Make the color mapping range [-0.2, 1.0], and anchor the pure white (center) at 0.45
    # This ensures background colinearity noise becomes very faint, and diagonal principal components are dark red.
    sns.heatmap(corr_anc, annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=0.0, vmax=1.0, center=0.45,
                linewidths=1.5, linecolor='white', square=True, ax=ax_heat,
                cbar_kws={"shrink": 0.8, "label": "Pearson r"},
                annot_kws={"size": 11, "weight": "bold"})
    ax_heat.set_title("a | Internal Alignment (Sanity Check)", fontsize=14, fontweight='bold', pad=15, loc='left')

    # Plot Panel B
    gs_scatter = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], wspace=0.3, hspace=0.4)
    for i, (l_idx, h_idx, l_name, h_name, is_discrete, _) in enumerate(experiments):
        ax_s = fig_ref.add_subplot(gs_scatter[i // 2, i % 2])
        x_data, y_data = learned_matrix[:, l_idx], holdouts_matrix[:, h_idx]
        p_r, s_rho, ci_p, ci_s = rigorous_correlation(x_data, y_data)

        if is_discrete:
            sns.regplot(x=x_data, y=y_data, scatter=True, fit_reg=True, y_jitter=0.35,
                        scatter_kws={'color': '#333333', 'alpha': 0.15, 's': 5, 'edgecolor': 'none'},
                        line_kws={'color': '#D7191C', 'linestyle': '--', 'linewidth': 2}, ax=ax_s)
            stat_text = f"Spearman $\\rho = {s_rho:.2f}$ [{ci_s[0]:.2f}-{ci_s[1]:.2f}]"
        else:
            sns.kdeplot(x=x_data, y=y_data, fill=True, cmap="Blues", alpha=0.6, levels=10, thresh=0.05, ax=ax_s)
            ax_s.scatter(x_data, y_data, color='#333333', s=5, alpha=0.15, edgecolor='none')
            m, b = np.polyfit(x_data, y_data, 1)
            ax_s.plot(x_data, m * x_data + b, color='#D7191C', linewidth=2, linestyle='--')
            stat_text = f"Pearson $r = {p_r:.2f}$ [{ci_p[0]:.2f}-{ci_p[1]:.2f}]"

        ax_s.set_xlabel(l_name, fontsize=10, fontweight='bold')
        ax_s.set_ylabel(h_name, fontsize=10, fontweight='bold')
        ax_s.text(0.05, 0.95, stat_text, transform=ax_s.transAxes, fontsize=9, va='top',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#cccccc'))

    fig_ref.text(0.53, 0.95, "b | Generalization to Non-anchored Proxies", fontsize=14, fontweight='bold', ha='left')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    ref_path = f"experiment_physics_{prefix}reference.png"
    plt.savefig(ref_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig_ref)
    print(f"   Reference figure saved: {ref_path}")

    # ==========================================
    # Stage 2: Plot the skeleton figure without text (For Visio)
    # ==========================================
    save_dir = "visio_components_notext"
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nSaving the pure components without text to directory: {save_dir}/")

    # Skeleton Panel A: Heatmap
    fig_a, ax_a = plt.subplots(figsize=(6, 5.5))
    # If you need to write the numbers in the boxes yourself, set annot=False
    sns.heatmap(corr_anc, annot=False, cmap="RdBu_r", vmin=-1, vmax=1.0,
                linewidths=1.5, linecolor='white', square=True, ax=ax_a,
                cbar_kws={"shrink": 0.8, 'ticks': []})
    ax_a.set_xlabel('')
    ax_a.set_ylabel('')
    ax_a.set_xticklabels([])
    ax_a.set_yticklabels([])
    fig_a.tight_layout()
    path_a = os.path.join(save_dir, f"{prefix}panel_a_heatmap_notext.png")
    fig_a.savefig(path_a, dpi=400, bbox_inches='tight', transparent=True)
    plt.close(fig_a)

    # Skeleton Panel B: 4 scatter subplots
    for i, (l_idx, h_idx, _, _, is_discrete, file_suffix) in enumerate(experiments):

        # Fix 1: Change the canvas aspect ratio to a flat rectangle consistent with the large figure subplots (width 5.2, height 3.2)
        fig_s, ax_s = plt.subplots(figsize=(5.2, 3.2))

        x_data, y_data = learned_matrix[:, l_idx], holdouts_matrix[:, h_idx]

        if is_discrete:
            # Fix 2: Make the points smaller (s=3) and the lines thinner (linewidth=1.5) to perfectly fit the small canvas
            sns.regplot(x=x_data, y=y_data, scatter=True, fit_reg=True, y_jitter=0.35,
                        scatter_kws={'color': '#333333', 'alpha': 0.15, 's': 3, 'edgecolor': 'none'},
                        line_kws={'color': '#D7191C', 'linestyle': '--', 'linewidth': 1.5}, ax=ax_s)
        else:
            sns.kdeplot(x=x_data, y=y_data, fill=True, cmap="Blues", alpha=0.6, levels=10, thresh=0.05, ax=ax_s)
            # Fix 2: Similarly reduce point size and line width
            ax_s.scatter(x_data, y_data, color='#333333', s=3, alpha=0.15, edgecolor='none')
            m, b = np.polyfit(x_data, y_data, 1)
            ax_s.plot(x_data, m * x_data + b, color='#D7191C', linewidth=1.5, linestyle='--')

        ax_s.set_title('')
        ax_s.set_xlabel('')
        ax_s.set_ylabel('')
        ax_s.tick_params(labelbottom=False, labelleft=False)  # Erase numbers, keep small tick marks
        ax_s.spines['top'].set_visible(False)
        ax_s.spines['right'].set_visible(False)

        fig_s.tight_layout()
        path_s = os.path.join(save_dir, f"{prefix}panel_b_{file_suffix}_notext.png")
        # If you always see a black background when viewing the figure locally, you can change transparent=True to facecolor='white'
        # But for Visio layouts, transparent=True is highly recommended
        fig_s.savefig(path_s, dpi=400, bbox_inches='tight', transparent=True)
        plt.close(fig_s)

    print(f"Done! All figures (1 reference with text + 5 skeletons without text) have been generated.")


if __name__ == "__main__":
    generate_figure(ablation_mode=False)
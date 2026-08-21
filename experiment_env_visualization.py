import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from torch.utils.data import DataLoader
from rdkit import Chem
from tdc.benchmark_group import admet_group
import warnings

warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import MFEFADMETDataset, pad_collate_fn

# ==========================================
# Global aesthetic configuration
# ==========================================
plt.style.use('default')
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['font.size'] = 12

TITLE_FONTSIZE = 14
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10


def canonicalize_smiles(s):
    try:
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except:
        pass
    return str(s)


# Mapping from environment ID to name
ENV_NAMES = {
    cfg.ENV_WATER: 'Water',
    cfg.ENV_LIPO: 'Lipid',
    cfg.ENV_META: 'Metabolism',
    cfg.ENV_BLOOD: 'Blood',
    cfg.ENV_MEMB: 'Membrane',
    cfg.ENV_START: 'Start',
    cfg.ENV_TOX: 'Toxicity',
    cfg.ENV_BINDING: 'Binding',
}

# ==========================================
# Task configuration (three tasks, independent reference environments)
# ==========================================
TASKS_CONFIG = {
    'clearance_microsome_az': {
        'title': 'Clearance (Microsome)',
        'pos_label': 'High Clearance',
        'neg_label': 'Low Clearance',
        'ref_env': cfg.ENV_BLOOD,
        'radar_targets': [
            cfg.ENV_WATER, cfg.ENV_LIPO, cfg.ENV_META, cfg.ENV_BLOOD,
            cfg.ENV_MEMB, cfg.ENV_START, cfg.ENV_TOX, cfg.ENV_BINDING
        ],
        'violin_pairs': [
            (cfg.ENV_WATER, cfg.ENV_BLOOD),
            (cfg.ENV_WATER, cfg.ENV_LIPO),
            (cfg.ENV_BLOOD, cfg.ENV_META),
            (cfg.ENV_BLOOD, cfg.ENV_TOX),
            (cfg.ENV_BLOOD, cfg.ENV_BINDING),
            (cfg.ENV_BLOOD, cfg.ENV_LIPO),
            (cfg.ENV_META, cfg.ENV_WATER),
            (cfg.ENV_BINDING, cfg.ENV_WATER),
        ]
    },
    'lipophilicity_astrazeneca': {
        'title': 'Lipophilicity (logD)',
        'pos_label': 'High Lipophilicity',
        'neg_label': 'Low Lipophilicity',
        'ref_env': cfg.ENV_WATER,
        'radar_targets': [
            cfg.ENV_WATER, cfg.ENV_LIPO, cfg.ENV_META, cfg.ENV_BLOOD,
            cfg.ENV_MEMB, cfg.ENV_START, cfg.ENV_TOX, cfg.ENV_BINDING
        ],
        'violin_pairs': [
            (cfg.ENV_WATER, cfg.ENV_LIPO),
            (cfg.ENV_WATER, cfg.ENV_MEMB),
            (cfg.ENV_WATER, cfg.ENV_BLOOD),
            (cfg.ENV_WATER, cfg.ENV_BINDING),
            (cfg.ENV_LIPO, cfg.ENV_BLOOD),
            (cfg.ENV_LIPO, cfg.ENV_MEMB),
            (cfg.ENV_BLOOD, cfg.ENV_BINDING),
        ]
    },
    'herg': {
        'title': 'hERG (Cardiotoxicity)',
        'pos_label': 'Active',
        'neg_label': 'Inactive',
        'ref_env': cfg.ENV_BLOOD,
        'radar_targets': [
            cfg.ENV_WATER, cfg.ENV_LIPO, cfg.ENV_META, cfg.ENV_BLOOD,
            cfg.ENV_MEMB, cfg.ENV_START, cfg.ENV_TOX, cfg.ENV_BINDING
        ],
        'violin_pairs': [
            (cfg.ENV_BLOOD, cfg.ENV_TOX),
            (cfg.ENV_BLOOD, cfg.ENV_BINDING),
            (cfg.ENV_WATER, cfg.ENV_LIPO),
            (cfg.ENV_MEMB, cfg.ENV_BINDING),
            (cfg.ENV_LIPO, cfg.ENV_MEMB),
            (cfg.ENV_TOX, cfg.ENV_BINDING),
        ]
    },
}


def load_and_prepare_data_for_task(task_name, pos_label, neg_label):
    """Load test set and partition Cohort"""
    print(f"Building official test set for [{task_name}]...")
    group = admet_group(path='data/')
    benchmark = group.get(task_name)
    test_df_bench = benchmark['test']
    sm_col_bench = 'smiles' if 'smiles' in test_df_bench.columns else 'Drug'
    test_df_bench['canon_smiles'] = test_df_bench[sm_col_bench].apply(canonicalize_smiles)

    cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    master_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    master_df = master_data[0]
    total_envs = master_data[2]

    sm_col_m = 'smiles' if 'smiles' in master_df.columns else 'SMILES'
    master_df['canon_smiles'] = master_df[sm_col_m].apply(canonicalize_smiles)
    test_df = pd.merge(test_df_bench[['canon_smiles', 'Y']], master_df, on='canon_smiles', how='inner')

    unique_y = test_df['Y'].nunique()
    if unique_y <= 2:
        test_df['Cohort'] = test_df['Y'].apply(lambda x: pos_label if x == 1 else neg_label)
    else:
        q30 = test_df['Y'].quantile(0.30)
        q70 = test_df['Y'].quantile(0.70)

        def assign_cohort(val):
            if val >= q70:
                return pos_label
            if val <= q30:
                return neg_label
            return 'Neutral'

        test_df['Cohort'] = test_df['Y'].apply(assign_cohort)
    test_df = test_df[test_df['Cohort'] != 'Neutral'].reset_index(drop=True)
    return test_df, total_envs


def load_model_for_task(task_name, fold_idx=0):
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    possible_indices = [fold_idx]
    model_path = None
    for idx in possible_indices:
        path = os.path.join(os.path.dirname(__file__), "result", task_name, f"best_fold{idx + 1}.pt")
        if os.path.exists(path):
            model_path = path
            break
    if model_path is None:
        print(f"Model file for {task_name} not found")
        return None, None

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('heads.')}

    hidden_dim = None
    for k, v in clean_state_dict.items():
        if 'atom_encoder.weight' in k:
            hidden_dim = v.shape[0]
            break
    if hidden_dim is None:
        hidden_dim = cfg.DEFAULT_PARAMS['hidden_dim']

    import re
    num_layers = 0
    pattern = re.compile(r'convs\.(\d+)\.')
    for k in clean_state_dict.keys():
        match = pattern.search(k)
        if match:
            layer_idx = int(match.group(1))
            num_layers = max(num_layers, layer_idx + 1)
    if num_layers == 0:
        num_layers = 3

    if 'environment_embeddings' in clean_state_dict:
        num_envs = clean_state_dict['environment_embeddings'].shape[0]
    else:
        num_envs = 9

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
    return model, hidden_dim


def plot_radar(model, test_df, task_info, with_text=True, invert_negative=False):
    """Plot radar chart, supports negating negative values (used for lipophilicity tasks)"""
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    loader = DataLoader(MFEFADMETDataset(test_df, []), batch_size=64, collate_fn=pad_collate_fn, shuffle=False)
    ref_env = task_info['ref_env']
    target_envs = task_info['radar_targets']
    target_labels = [ENV_NAMES[e] for e in target_envs]

    # Only collect positive samples
    pos_energies = []
    pos_label = task_info['pos_label']

    with torch.no_grad():
        mol_idx = 0
        for batch in loader:
            inputs = batch[0] if len(batch) == 3 else batch[0]
            x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
            x2d = tuple(x.to(device) for x in inputs['gin_data'])
            fp_data = inputs.get('fp', None)
            if fp_data is not None:
                fp_data = fp_data.to(device)
            out = model(x3d, x2d, fp_data)
            tm = out['transfer_matrix']  # (B, N, N)

            # ----- Critical modification: Apply energy_scaler -----
            if hasattr(model, 'energy_scaler'):
                mol_scales = model.energy_scaler(out['mol_feat']).squeeze(-1)  # (B,)
                tm = tm * mol_scales.unsqueeze(-1).unsqueeze(-1)  # Broadcast to each environment pair

            batch_cohorts = test_df.iloc[mol_idx: mol_idx + tm.shape[0]]['Cohort'].values
            for i in range(tm.shape[0]):
                if batch_cohorts[i] == pos_label:
                    energies = [tm[i, ref_env, e].item() if e != ref_env else 0.0 for e in target_envs]
                    pos_energies.append(energies)
            mol_idx += tm.shape[0]

    if not pos_energies:
        print(f"Task {task_info['title']} did not get positive sample energy, skipping radar chart")
        return

    pos_mean = np.mean(pos_energies, axis=0)

    # For lipophilicity tasks: negate negative values (showing the magnitude of energy decrease), making water (itself) 0, and the most negative on the outer circle
    if invert_negative:
        pos_mean = -pos_mean  # Originally negative becomes positive, originally 0 remains 0
        print(f"  Negated negative values, new data range: [{pos_mean.min():.4f}, {pos_mean.max():.4f}]")

    min_val = min(pos_mean)
    max_val = max(pos_mean)

    # Add margins
    if min_val < 0:
        y_min = min_val - 0.1
    else:
        y_min = 0.0
    y_max = max_val + 0.1

    # Generate ticks (at least 5, including 0)
    if min_val < 0 and max_val > 0:
        y_ticks = np.linspace(y_min, y_max, 5)
    else:
        y_ticks = np.linspace(0, y_max, 5)

    N = len(target_labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.set_yticks(y_ticks)
    ax.yaxis.grid(True, linestyle='--', linewidth=1.2, alpha=0.7)
    if with_text:
        ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks], fontsize=TICK_FONTSIZE)
    else:
        ax.set_yticklabels([])

    # Zero baseline
    ax.plot(angles, [0] * len(angles), color='black', linewidth=1.8, linestyle='-')

    vals = np.concatenate([pos_mean, [pos_mean[0]]])
    ax.plot(angles, vals, linewidth=2.5, linestyle='-', color='#ca0020')
    ax.fill(angles, vals, color='#ca0020', alpha=0.2)

    ax.set_xticks(angles[:-1])
    if with_text:
        ax.set_xticklabels(target_labels, fontsize=12, fontweight='bold')
    else:
        ax.set_xticklabels([])

    ax.set_ylim(y_min, y_max)
    if with_text:
        if invert_negative:
            title_suffix = " (Energy decrease magnitude)"
        else:
            title_suffix = ""
        ax.set_title(f"{task_info['title']}\n{ENV_NAMES[ref_env]} -> environments{title_suffix}",
                     fontsize=TITLE_FONTSIZE, fontweight='bold', pad=20)
    else:
        ax.set_title("")

    for line in ax.get_yticklines():
        line.set_linewidth(1.5)
    for line in ax.get_xticklines():
        line.set_linewidth(1.5)

    plt.tight_layout()
    suffix = "" if with_text else "_notext"
    out_path = f"{task_info['title'].replace(' ', '_')}_radar{suffix}.png"
    plt.savefig(out_path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Radar chart saved: {out_path}")


def extract_multi_energy_diffs(model, test_df, task_info):
    """Extract energy differences for multiple environment pairs, energy_scaler applied"""
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    loader = DataLoader(MFEFADMETDataset(test_df, []), batch_size=64, collate_fn=pad_collate_fn, shuffle=False)
    env_pairs = task_info['violin_pairs']
    pair_names = [f"{ENV_NAMES[a]}->{ENV_NAMES[b]}" for a, b in env_pairs]
    records = []

    with torch.no_grad():
        mol_idx = 0
        for batch in loader:
            inputs = batch[0] if len(batch) == 3 else batch[0]
            x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
            x2d = tuple(x.to(device) for x in inputs['gin_data'])
            fp_data = inputs.get('fp', None)
            if fp_data is not None:
                fp_data = fp_data.to(device)
            out = model(x3d, x2d, fp_data)
            tm = out['transfer_matrix']  # (B, N, N)

            # ----- Critical modification: Apply energy_scaler -----
            if hasattr(model, 'energy_scaler'):
                mol_scales = model.energy_scaler(out['mol_feat']).squeeze(-1)  # (B,)
                tm = tm * mol_scales.unsqueeze(-1).unsqueeze(-1)

            batch_cohorts = test_df.iloc[mol_idx: mol_idx + tm.shape[0]]['Cohort'].values
            B = tm.shape[0]
            for i_pair, (a, b) in enumerate(env_pairs):
                energy_diffs = tm[:, a, b].cpu().numpy()
                for j in range(B):
                    records.append({
                        'Cohort': batch_cohorts[j],
                        'Pair': pair_names[i_pair],
                        'EnergyDiff': energy_diffs[j]
                    })
            mol_idx += B
    return pd.DataFrame(records)


def plot_split_violin(df, task_info, with_text=True):
    """Plot split violin chart, automatically adjust width to make violin full"""
    pos_label = task_info['pos_label']
    neg_label = task_info['neg_label']
    pair_order = [f"{ENV_NAMES[a]}->{ENV_NAMES[b]}" for a, b in task_info['violin_pairs']]
    n_pairs = len(pair_order)

    # Dynamically set figure width: roughly 1.0 inch per pair, minimum 10 inches
    fig_width = max(10, n_pairs * 1.0)
    fig_height = 6
    plt.figure(figsize=(fig_width, fig_height))

    # Use scale='width' to make each violin's width proportional to sample size, avoiding squeezing
    ax = sns.violinplot(data=df, x='Pair', y='EnergyDiff', hue='Cohort',
                        order=pair_order, hue_order=[pos_label, neg_label],
                        split=True, inner='quartile', scale='width', cut=0,
                        palette={pos_label: '#ca0020', neg_label: '#0571b0'},
                        linewidth=1.5, alpha=0.8)
    ax.axhline(0, color='black', linestyle='--', linewidth=1.5)

    if with_text:
        ax.set_title(f"{task_info['title']}\nEnergy differences", fontsize=TITLE_FONTSIZE, fontweight='bold')
        ax.set_ylabel(r"$\Delta E$", fontweight='bold', fontsize=LABEL_FONTSIZE)
        ax.set_xlabel("")
        # Rotate labels to avoid overlap
        plt.xticks(rotation=45, ha='right', fontsize=TICK_FONTSIZE)
        ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
        # Optional: do not add p-value annotations (keep concise)
    else:
        ax.set_title("")
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.get_legend().remove()

    plt.tight_layout()
    suffix = "" if with_text else "_notext"
    out_path = f"{task_info['title'].replace(' ', '_')}_violin{suffix}.png"
    plt.savefig(out_path, dpi=400, bbox_inches='tight')
    plt.close()
    print(f"Violin plot saved: {out_path}")


def generate_master_figure():
    for task_name, task_info in TASKS_CONFIG.items():
        print(f"\nAnalyzing task: {task_name}")
        model, _ = load_model_for_task(task_name, fold_idx=1)
        if model is None:
            continue

        test_df, _ = load_and_prepare_data_for_task(task_name, task_info['pos_label'], task_info['neg_label'])

        # Determine whether to negate negative values for radar chart (only lipophilicity tasks)
        invert_flag = (task_name == 'lipophilicity_astrazeneca')

        # Radar chart
        plot_radar(model, test_df, task_info, with_text=True, invert_negative=invert_flag)
        plot_radar(model, test_df, task_info, with_text=False, invert_negative=invert_flag)

        # Violin chart
        df = extract_multi_energy_diffs(model, test_df, task_info)
        plot_split_violin(df, task_info, with_text=True)
        plot_split_violin(df, task_info, with_text=False)


if __name__ == "__main__":
    generate_master_figure()
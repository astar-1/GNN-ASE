# experiment_bio.py (Four-figure version: scatter plot without text box + separate statistical plot)
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from tqdm import tqdm
from torch.utils.data import DataLoader
import warnings
from rdkit import Chem

warnings.filterwarnings('ignore')
import config as cfg
from model import MFEFModel
from data_processor import MFEFADMETDataset, pad_collate_fn, get_morgan_fingerprint

# ==========================================
# Plot beautification configuration
# ==========================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.2
sns.set_style("ticks")


def load_full_model(task_name, seed, fold, device, fp_dim=210):
    """Directly use the original hyperparameters from cfg to load the model, inferring global hidden_dim from checkpoint"""
    model_path = os.path.join(os.path.dirname(__file__), "result", task_name, f"best_fold{fold}.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Infer global hidden_dim and num_environments from environment embeddings
    global_hidden = state_dict['environment_embeddings'].shape[1]
    num_environments = state_dict['environment_embeddings'].shape[0]
    print(f"   [Auto-infer] global_hidden={global_hidden}, num_environments={num_environments}")

    # Get task order from task_log_vars (consistent with training)
    task_log_keys = [k for k in state_dict if k.startswith('task_log_vars.')]
    if task_log_keys:
        task_names = [k.split('.')[1] for k in task_log_keys]
    else:
        task_names = sorted(cfg.TASK_MAP.keys())
    print(f"   [Auto-infer] Task order: {task_names[:3]}... (Total {len(task_names)})")

    # Load original task types (from config or cache)
    cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    loaded_data = torch.load(cache_path, map_location='cpu', weights_only=False)
    task_types = loaded_data[3] if len(loaded_data) > 3 else cfg.TASK_TYPES

    # Build model - entirely dependent on existing task-specific hyperparameters in config.py (no dynamic modifications)
    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=global_hidden,
        num_layers=3,
        num_environments=num_environments,
        task_to_env_map=cfg.TASK_MAP,
        task_types=task_types,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
        dropout=0.5
    ).to(device)

    # Load weights, allowing some keys to be missing (e.g., unused task heads may have extra parameters)
    # Core fix: Clean up prediction heads in state_dict that are irrelevant to the current target task
    target_idx = task_names.index(task_name) if task_name in task_names else -1
    clean_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('heads.'):
            head_idx = int(k.split('.')[1])
            if head_idx != target_idx:
                continue  # Discard weights for other irrelevant tasks to avoid shape mismatch
        clean_state_dict[k] = v

    # Load cleaned weights
    missing, unexpected = model.load_state_dict(clean_state_dict, strict=False)

    # Verify if the key layers of the current task are successfully loaded
    target_idx = task_names.index(task_name) if task_name in task_names else -1
    if target_idx >= 0:
        last_linear_key = f"heads.{target_idx}.data_stream.{len(model.heads[target_idx].data_stream)-1}.weight"
        if last_linear_key in missing:
            raise RuntimeError(f"Key layer {last_linear_key} is missing, model loading failed")
    print(f"   Model loaded successfully (missing {len(missing)} keys, extra {len(unexpected)} keys)")
    model.eval()
    return model


def plot_scatter_no_stats(df, x_col, y_col, case_type, title, save_path):
    """Plot scatter diagram, without top right statistical text box"""
    fig, ax = plt.subplots(figsize=(6, 5))
    df = df.copy()
    df['Status'] = 'Normal'

    if case_type == 'A':
        viol_mask = (df[x_col] < -4.0) & (df[y_col] > 0.8)
        comp_mask = (df[x_col] < -4.0) & (df[y_col] < 0.5)
        rect_coords = (-8.5, 0.8, 4.5, 0.25)
        ax.set_xlim(-8.5, 1.0)
        ax.axvline(-4.0, color='k', linestyle='--', alpha=0.5, zorder=1)
        ax.axhline(0.8, color='k', linestyle=':', alpha=0.5, zorder=1)
    else:  # case_type == 'B'
        viol_mask = (df[x_col] < 0.3) & (df[y_col] > 0.7)
        comp_mask = (df[x_col] < 0.3) & (df[y_col] < 0.3)
        rect_coords = (-0.05, 0.7, 0.35, 0.35)
        ax.set_xlim(-0.05, 1.05)
        ax.axvline(0.3, color='k', linestyle='--', alpha=0.5, zorder=1)
        ax.axhline(0.7, color='k', linestyle=':', alpha=0.5, zorder=1)

    df.loc[viol_mask, 'Status'] = 'Violation (Unlikely)'
    df.loc[comp_mask, 'Status'] = 'Compliant'

    colors = {'Normal': '#7F7F7F', 'Violation (Unlikely)': '#d62728', 'Compliant': '#2ca02c'}
    sns.scatterplot(data=df, x=x_col, y=y_col, hue='Status', palette=colors,
                    alpha=0.8, s=35, edgecolor='none', ax=ax,
                    hue_order=['Normal', 'Compliant', 'Violation (Unlikely)'], zorder=3,
                    legend=False)  # Do not show legend

    rect = patches.Rectangle((rect_coords[0], rect_coords[1]), rect_coords[2], rect_coords[3],
                             linewidth=2.5, edgecolor='#d73027', facecolor='none', linestyle='--', zorder=5)
    ax.add_patch(rect)

    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, fontweight='bold', size=14, pad=12)
    ax.set_xlabel(x_col.replace('Pred_', '').capitalize(), fontweight='bold')
    ax.set_ylabel(y_col.replace('Pred_', '').upper(), fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=400)
    plt.close()
    print(f"   Scatter plot saved: {save_path}")


def save_stats_only(df, x_col, y_col, case_type, save_path):
    """Generate statistical info plot separately (only the text box in the top right)"""
    # Calculate statistics
    df = df.copy()
    if case_type == 'A':
        viol_mask = (df[x_col] < -4.0) & (df[y_col] > 0.8)
    else:  # case_type == 'B'
        viol_mask = (df[x_col] < 0.3) & (df[y_col] > 0.7)
    comp_mask = ...  # Not needed, but to keep variables consistent

    N = len(df)
    n_viol = viol_mask.sum()
    violation_rate = (n_viol / N) * 100
    c_viol_mean = df.loc[viol_mask, 'Confidence'].mean() if n_viol > 0 else 0.0

    stats_text = (
        f"$n_{{\\mathrm{{viol}}}}/N = {n_viol}/{N}\n"
        f"Violation rate = {violation_rate:.1f}%\n"
        f"$\\bar{{c}}_{{\\mathrm{{viol}}}} = {c_viol_mean:.2f}$"
    )

    # Create a figure containing only the text box
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=1.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.close()
    print(f"   Statistical plot saved: {save_path}")


def run_full_model_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(">>> Generating four images: scatter plots (without stats text) + separate stats text plots")

    # 1. Get test molecules
    from tdc.benchmark_group import admet_group
    group = admet_group(path='data/')
    caco = group.get('caco2_wang')
    full_caco = pd.concat([caco['train_val'], caco['test']])
    full_caco = full_caco.drop_duplicates(subset=['Drug']).reset_index(drop=True)
    test_df_tdc = full_caco.sample(n=min(1000, len(full_caco)), random_state=42).reset_index(drop=True)
    target_smiles = test_df_tdc['Drug'].tolist()

    def canonicalize(s):
        try:
            m = Chem.MolFromSmiles(str(s))
            if m:
                return Chem.MolToSmiles(m, isomericSmiles=True)
        except:
            pass
        return str(s)

    target_canon = set([canonicalize(s) for s in target_smiles])

    cache_path = os.path.join(os.path.dirname(__file__), "..", "admet_group", "cached_admet_22_with_fp.pt")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(__file__), "admet_group", "cached_admet_22_with_fp.pt")
    loaded = torch.load(cache_path, map_location='cpu', weights_only=False)
    master_df = loaded[0] if isinstance(loaded, tuple) else loaded

    # Ensure fingerprint column exists
    if 'fp' not in master_df.columns:
        print(">>> Fingerprint column missing in cache, generating 210-bit Morgan fingerprints...")
        sm_col = 'smiles' if 'smiles' in master_df.columns else ('SMILES' if 'SMILES' in master_df.columns else 'Drug')
        tqdm.pandas(desc="   Generate fingerprints")
        master_df['fp'] = master_df[sm_col].progress_apply(
            lambda s: get_morgan_fingerprint(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) else [0.0]*210
        )
    else:
        first_fp = master_df['fp'].iloc[0]
        if isinstance(first_fp, (list, np.ndarray)) and len(first_fp) != 210:
            print(f">>> Fingerprint dimension in cache is {len(first_fp)}, expected 210, regenerating...")
            sm_col = 'smiles' if 'smiles' in master_df.columns else ('SMILES' if 'SMILES' in master_df.columns else 'Drug')
            tqdm.pandas(desc="   Regenerate fingerprints")
            master_df['fp'] = master_df[sm_col].progress_apply(
                lambda s: get_morgan_fingerprint(Chem.MolFromSmiles(str(s))) if Chem.MolFromSmiles(str(s)) else [0.0]*210
            )

    sm_col = 'smiles' if 'smiles' in master_df.columns else ('SMILES' if 'SMILES' in master_df.columns else 'Drug')
    master_df['canon_smiles'] = master_df[sm_col].apply(canonicalize)
    test_df = master_df[master_df['canon_smiles'].isin(target_canon)].copy().reset_index(drop=True)
    print(f"   [Debug] Total of {len(test_df)} test molecules")

    sol_vals = master_df['solubility_aqsoldb'].dropna().values.astype(float)
    sol_mean = float(np.mean(sol_vals))
    sol_std = float(np.std(sol_vals))

    print("Loading models...")
    model_logs = load_full_model('solubility_aqsoldb', seed=0, fold=1, device=device)
    model_hia = load_full_model('hia_hou', seed=0, fold=1, device=device)
    model_bbb = load_full_model('bbb_martins', seed=0, fold=1, device=device)

    loader = DataLoader(MFEFADMETDataset(test_df, []), batch_size=64, collate_fn=pad_collate_fn, shuffle=False)

    all_p_logs = []
    all_p_hia = []
    all_p_bbb = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Inferencing")):
            inputs = batch[0]
            x3d = (inputs['painn_data'][0].to(device), inputs['painn_data'][1].to(device))
            x2d = tuple(x.to(device) for x in inputs['gin_data'])
            fp_data = inputs.get('fp', None)
            if fp_data is not None:
                fp_data = fp_data.to(device)

            out_logs = model_logs(x3d, x2d, fp_data)
            out_hia = model_hia(x3d, x2d, fp_data)
            out_bbb = model_bbb(x3d, x2d, fp_data)

            p_logs_raw = out_logs['preds']['solubility_aqsoldb'].cpu().numpy().flatten()
            p_logs_physical = p_logs_raw * sol_std + sol_mean

            p_hia = torch.sigmoid(out_hia['preds']['hia_hou']).cpu().numpy().flatten()
            p_bbb = torch.sigmoid(out_bbb['preds']['bbb_martins']).cpu().numpy().flatten()

            all_p_logs.extend(p_logs_physical)
            all_p_hia.extend(p_hia)
            all_p_bbb.extend(p_bbb)

    results_df = pd.DataFrame({
        'Pred_solubility_aqsoldb': all_p_logs,
        'Pred_hia_hou': all_p_hia,
        'Pred_bbb_martins': all_p_bbb
    })

    # === New code start ===
    pd.set_option('display.max_colwidth', None)  # Critical: Remove column width limit to show full SMILES
    pd.set_option('display.max_columns', None)  # Show all columns

    # 1. Bring SMILES and true labels into DataFrame
    results_df['SMILES'] = test_df['canon_smiles'][:len(all_p_logs)].values

    # If your test_df has true labels, add them as well
    if 'hia_hou' in test_df.columns and 'bbb_martins' in test_df.columns:
        results_df['True_hia_hou'] = test_df['hia_hou'][:len(all_p_logs)].values
        results_df['True_bbb_martins'] = test_df['bbb_martins'][:len(all_p_logs)].values

    # 2. Filter out the 7 violation molecules for Case B
    viol_mask_B = (results_df['Pred_hia_hou'] < 0.3) & (results_df['Pred_bbb_martins'] > 0.7)
    viol_mols = results_df[viol_mask_B]

    # 3. Print out
    print("\n" + "=" * 80)
    print("Found the 7 violation molecules for Case B (Full version)")
    if 'True_hia_hou' in viol_mols.columns:
        print(viol_mols[['SMILES', 'Pred_hia_hou', 'Pred_bbb_martins', 'True_hia_hou', 'True_bbb_martins']])
    else:
        print(viol_mols[['SMILES', 'Pred_hia_hou', 'Pred_bbb_martins']])
    print("=" * 80 + "\n")
    # === New code end ===

    results_df['Confidence'] = (np.abs(results_df['Pred_hia_hou'] - 0.5) * 2.0 +
                                np.abs(results_df['Pred_bbb_martins'] - 0.5) * 2.0) / 2.0

    # ===== Generate four plots =====
    # 1. Case A scatter plot (no stats text)
    plot_scatter_no_stats(results_df, 'Pred_solubility_aqsoldb', 'Pred_hia_hou', 'A',
                          "Ours: with Bio Constraints (Case A)", "experiment_bio_A_scatter.png")
    # 2. Case B scatter plot (no stats text)
    plot_scatter_no_stats(results_df, 'Pred_hia_hou', 'Pred_bbb_martins', 'B',
                          "Ours: with Bio Constraints (Case B)", "experiment_bio_B_scatter.png")
    # 3. Case A separate stats text box
    save_stats_only(results_df, 'Pred_solubility_aqsoldb', 'Pred_hia_hou', 'A', "experiment_bio_A_stats.png")
    # 4. Case B separate stats text box
    save_stats_only(results_df, 'Pred_hia_hou', 'Pred_bbb_martins', 'B', "experiment_bio_B_stats.png")

    print("\nFour images generated:")
    print("   - experiment_bio_A_scatter.png  (Solubility vs HIA, no stats text)")
    print("   - experiment_bio_B_scatter.png  (HIA vs BBB, no stats text)")
    print("   - experiment_bio_A_stats.png    (Case A stats text box)")
    print("   - experiment_bio_B_stats.png    (Case B stats text box)")


if __name__ == "__main__":
    run_full_model_experiment()
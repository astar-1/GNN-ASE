# cns_screen.py
# Core discovery module comparison: BBB-only vs. Multi-Core vs. Physics-Guided Multi-Core
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from rdkit import RDLogger
import warnings

try:
    from tdc.benchmark_group import admet_group
except ImportError:
    pass

# Suppress RDKit and general warnings
RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")
warnings.filterwarnings('ignore')

import config as cfg
from model import GNN_ASE
from data_processor import (
    get_3d_coordinates, get_atom_features, get_graph_structure,
    calculate_physical_anchors, get_morgan_fingerprint,
)

REG_STATS_CACHE = {}


def get_task_stats(task_name):
    if task_name in REG_STATS_CACHE:
        return REG_STATS_CACHE[task_name]
    try:
        group = admet_group(path='data/')
        benchmark = group.get(task_name)
        y = benchmark['train_val']['Y'].values
        mean, std = float(y.mean()), float(y.std())
        REG_STATS_CACHE[task_name] = {'mean': mean, 'std': std}
    except Exception:
        fallbacks = {
            'lipophilicity_astrazeneca': {'mean': 2.65, 'std': 1.25},
            'solubility_aqsoldb': {'mean': -2.88, 'std': 2.09}
        }
        REG_STATS_CACHE[task_name] = fallbacks.get(task_name, {'mean': 0.0, 'std': 1.0})
    return REG_STATS_CACHE[task_name]


class ScreeningDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            'id': row.get('id', str(idx)),
            'name': row.get('name', f"Molecule_{idx}"),
            'smiles': row['smiles'],
            'atom_features': torch.tensor(row['atom_features'], dtype=torch.float),
            'coordinates': torch.tensor(row['coordinates'], dtype=torch.float),
            'edge_index': torch.tensor(row['edge_index'], dtype=torch.long),
            'edge_attr': torch.tensor(row['edge_attr'], dtype=torch.float),
            'anchors': torch.tensor(row['anchors'], dtype=torch.float),
            'fp': torch.tensor(row['fp'], dtype=torch.float),
        }


def screening_collate_fn(batch):
    ids = [item['id'] for item in batch]
    names = [item['name'] for item in batch]
    smiles_list = [item['smiles'] for item in batch]

    max_atoms = max(item['atom_features'].shape[0] for item in batch)
    feat_dim = batch[0]['atom_features'].shape[1]
    batch_atom_pad, batch_coord_pad = [], []

    for item in batch:
        n = item['atom_features'].shape[0]
        f_pad, c_pad = torch.zeros(max_atoms, feat_dim), torch.zeros(max_atoms, 3)
        f_pad[:n] = item['atom_features']
        c_pad[:n] = item['coordinates']
        batch_atom_pad.append(f_pad)
        batch_coord_pad.append(c_pad)

    gin_x, gin_ei, gin_ea, gin_batch, current_offset = [], [], [], [], 0
    anchors_list, fp_list = [], []

    for i, item in enumerate(batch):
        gin_x.append(item['atom_features'])
        gin_ei.append(item['edge_index'] + current_offset)
        gin_ea.append(item['edge_attr'])
        gin_batch.append(torch.full((item['atom_features'].shape[0],), i, dtype=torch.long))
        current_offset += item['atom_features'].shape[0]
        anchors_list.append(item['anchors'])
        fp_list.append(item['fp'])

    painn_data = (torch.stack(batch_atom_pad), torch.stack(batch_coord_pad))
    gin_data = (
        torch.cat(gin_x, 0),
        torch.cat(gin_ei, 1) if gin_ei else torch.empty(2, 0, dtype=torch.long),
        torch.cat(gin_ea, 0) if gin_ea else torch.empty(0, 6, dtype=torch.float),
        torch.cat(gin_batch, 0)
    )

    return {
        'ids': ids,
        'names': names,
        'smiles': smiles_list,
        'painn_data': painn_data,
        'gin_data': gin_data,
        'anchors': torch.stack(anchors_list),
        'fp': torch.stack(fp_list)
    }


def load_or_prepare_data(csv_path, cache_path):
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)
    raise FileNotFoundError("Please use the main pipeline script to generate the data cache first.")


def min_max_scale(series, reverse=False):
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return pd.Series(1.0, index=series.index)
    scaled = (series - s_min) / (s_max - s_min)
    if reverse:
        scaled = 1.0 - scaled
    return np.clip(scaled, 0.01, 1.0)


def calculate_structural_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return {'MW': 0, 'LogP': 0, 'TPSA': 0, 'HBD': 0, 'HBA': 0}
    return {
        'MW': Descriptors.MolWt(mol),
        'LogP': Crippen.MolLogP(mol),
        'TPSA': Descriptors.TPSA(mol),
        'HBD': rdMolDescriptors.CalcNumLipinskiHBD(mol),
        'HBA': rdMolDescriptors.CalcNumLipinskiHBA(mol)
    }


def run_strategy_comparison(processed_df, model_weights_dict):
    device = cfg.TrainingConfig.DEVICE
    print(f"\nRunning CNS Discovery Strategy Comparison on {device}...")

    loader = DataLoader(ScreeningDataset(processed_df), batch_size=32, shuffle=False, collate_fn=screening_collate_fn)
    all_ids, all_names, all_smiles = [], [], []
    for batch in loader:
        all_ids.extend(batch['ids'])
        all_names.extend(batch['names'])
        all_smiles.extend(batch['smiles'])

    task_ensemble_preds, delta_e_fold_list, desc_fold_list = {}, [], []

    for task_name, weight_paths in model_weights_dict.items():
        n_models = len(weight_paths)
        print(f"\n[Task: {task_name}] Loading {n_models} weights ...")
        task_params = cfg.get_task_params(task_name)
        task_type = cfg.TASK_TYPES[task_name]

        model = GNN_ASE(
            num_atom_features=cfg.ModelConfig.IN_FEAT,
            hidden_dim=task_params.get('hidden_dim', 128),
            num_layers=task_params.get('num_layers', 3),
            num_environments=cfg.NUM_ENVIRONMENTS,
            task_to_env_map=cfg.TASK_MAP,
            task_types=cfg.TASK_TYPES,
            encoder_type=cfg.ModelConfig.ENCODER_TYPE
        ).to(device)
        model.eval()

        all_preds, all_delta_e, all_descs = [], [], []
        for weight_path in weight_paths:
            if not os.path.exists(weight_path):
                continue
            model.load_state_dict(
                torch.load(weight_path, map_location=device, weights_only=False).get('model_state_dict'), strict=True)
            batch_preds, batch_dE, batch_desc = [], [], []

            with torch.no_grad():
                for batch in tqdm(loader, desc="   Inference", leave=False):
                    painn = (batch['painn_data'][0].to(device), batch['painn_data'][1].to(device))
                    gin = tuple(x.to(device) for x in batch['gin_data'])
                    fp = batch['fp'].to(device)
                    out = model(painn, gin, fp)

                    batch_preds.extend(out['preds'][task_name].detach().cpu().view(-1).numpy())
                    if task_name == 'bbb_martins':
                        batch_dE.extend(out['transfer_matrix'][:, cfg.ENV_BLOOD, cfg.ENV_LIPO].detach().cpu().numpy())
                        batch_desc.append(out['static_descriptors'].detach().cpu().numpy())

            batch_preds = np.array(batch_preds)
            if task_type == 'regression':
                stats = get_task_stats(task_name)
                batch_preds = batch_preds * stats['std'] + stats['mean']
            all_preds.append(batch_preds)
            if task_name == 'bbb_martins':
                all_delta_e.append(np.array(batch_dE))
                all_descs.append(np.vstack(batch_desc))

        ensemble_mean = np.mean(np.vstack(all_preds).astype(np.float64), axis=0)
        if task_type == 'classification':
            task_ensemble_preds[task_name] = torch.sigmoid(torch.from_numpy(ensemble_mean)).numpy()
        else:
            task_ensemble_preds[task_name] = ensemble_mean

        if task_name == 'bbb_martins':
            mean_delta_e = np.mean(np.vstack(all_delta_e), axis=0)
            mean_static_desc = np.mean(np.stack(all_descs, axis=0), axis=0)

    res_df = pd.DataFrame({'ID': all_ids, 'Name': all_names, 'SMILES': all_smiles})
    res_df['Delta_E'] = mean_delta_e
    res_df['Abraham_E'] = mean_static_desc[:, 0]
    res_df['Abraham_S'] = mean_static_desc[:, 1]
    res_df['Abraham_A'] = mean_static_desc[:, 2]
    res_df['Abraham_B'] = mean_static_desc[:, 3]
    res_df['Abraham_V'] = mean_static_desc[:, 4]
    for task_name, preds in task_ensemble_preds.items():
        res_df[f'Pred_{task_name}'] = preds

    print("\nCalculating Structural Baseline Properties (MW, TPSA, etc.) for auxiliary check...")
    struct_props = [calculate_structural_properties(s) for s in all_smiles]
    for key in struct_props[0].keys():
        res_df[f'Struct_{key}'] = [p[key] for p in struct_props]

    S_bbb = np.clip(res_df['Pred_bbb_martins'], 0.01, 1.0)
    S_lipo = min_max_scale(res_df['Pred_lipophilicity_astrazeneca'])
    S_sol = min_max_scale(res_df['Pred_solubility_aqsoldb'])
    S_ase = min_max_scale(res_df['Delta_E'], reverse=True)

    res_df['Score_A_BBB_Only'] = S_bbb
    res_df['Score_B_MultiCore'] = (S_bbb * S_lipo * S_sol) ** (1 / 3)
    res_df['Score_C_PhysicsGuided'] = (S_bbb * S_lipo * S_sol * S_ase) ** (1 / 4)

    top_k = 50
    top50_A = res_df.sort_values(by='Score_A_BBB_Only', ascending=False).head(top_k)
    top50_B = res_df.sort_values(by='Score_B_MultiCore', ascending=False).head(top_k)
    top50_C = res_df.sort_values(by='Score_C_PhysicsGuided', ascending=False).head(top_k)

    top50_A.to_csv("top50_strategy_A.csv", index=False)
    top50_B.to_csv("top50_strategy_B.csv", index=False)
    top50_C.to_csv("top50_strategy_C.csv", index=False)
    res_df.to_csv("cns_strategy_comparison_full.csv", index=False)

    print("\n" + "=" * 80)
    print("Comparison Completed! Full dataset saved for Figure 6C.")
    print("=" * 80)


if __name__ == "__main__":
    INPUT_DATABASE = "./data/broad_screening_ready.csv"
    CACHE_FILE = "./data/broad_screening_cache.pt"
    BASE_DIR = "result_review"

    MODEL_WEIGHTS = {
        'bbb_martins': [os.path.join(BASE_DIR, 'bbb_martins', f'best_seed{seed}_fold{fold}.pt') for seed in range(1, 6)
                        for fold in range(1, 6)],
        'lipophilicity_astrazeneca': [
            os.path.join(BASE_DIR, 'lipophilicity_astrazeneca', f'best_seed{seed}_fold{fold}.pt') for seed in
            range(1, 6) for fold in range(1, 6)],
        'solubility_aqsoldb': [os.path.join(BASE_DIR, 'solubility_aqsoldb', f'best_seed{seed}_fold{fold}.pt') for seed
                               in range(1, 6) for fold in range(1, 6)],
    }

    processed = load_or_prepare_data(INPUT_DATABASE, CACHE_FILE)
    if len(processed) > 0:
        run_strategy_comparison(processed, MODEL_WEIGHTS)
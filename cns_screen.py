# cns_screen.py
# Virtual screening script for CNS based on MFEF framework (E3GNN + Physical Manifold)
# Supports simultaneous loading of task-specific weights (BBB and P-gp) with caching mechanism

import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from rdkit import Chem
from rdkit import RDLogger
import warnings

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

import config as cfg
from model import MFEFModel
from data_processor import (
    get_3d_coordinates,
    get_atom_features,
    get_graph_structure,
    calculate_physical_anchors,
    get_morgan_fingerprint,
)


# =============================================================================
# 1. Unlabeled Dataset and Collate Function (Supports Fingerprints)
# =============================================================================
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
    batch_atom_pad = []
    batch_coord_pad = []

    for item in batch:
        n = item['atom_features'].shape[0]
        f_pad = torch.zeros(max_atoms, feat_dim)
        f_pad[:n] = item['atom_features']
        batch_atom_pad.append(f_pad)

        c_pad = torch.zeros(max_atoms, 3)
        c_pad[:n] = item['coordinates']
        batch_coord_pad.append(c_pad)

    gin_x, gin_ei, gin_ea, gin_batch = [], [], [], []
    current_offset = 0
    anchors_list = []
    fp_list = []

    for i, item in enumerate(batch):
        gin_x.append(item['atom_features'])
        gin_ei.append(item['edge_index'] + current_offset)
        gin_ea.append(item['edge_attr'])
        gin_batch.append(torch.full((item['atom_features'].shape[0],), i, dtype=torch.long))
        current_offset += item['atom_features'].shape[0]
        anchors_list.append(item['anchors'])
        fp_list.append(item['fp'])

    painn_data = (torch.stack(batch_atom_pad), torch.stack(batch_coord_pad))
    gin_ei_cat = torch.cat(gin_ei, 1) if gin_ei else torch.empty(2, 0, dtype=torch.long)
    gin_ea_cat = torch.cat(gin_ea, 0) if gin_ea else torch.empty(0, 6, dtype=torch.float)
    gin_data = (torch.cat(gin_x, 0), gin_ei_cat, gin_ea_cat, torch.cat(gin_batch, 0))
    anchors_tensor = torch.stack(anchors_list)
    fp_tensor = torch.stack(fp_list)

    return {
        'ids': ids, 'names': names, 'smiles': smiles_list,
        'painn_data': painn_data, 'gin_data': gin_data,
        'anchors': anchors_tensor, 'fp': fp_tensor,
    }


# =============================================================================
# 2. Data Preprocessing (with Caching)
# =============================================================================
def prepare_screening_data(csv_path):
    """Read SMILES database, generate all required model features (no cache version, internal use)"""
    print(f"Processing database from {csv_path}...")
    df = pd.read_csv(csv_path)
    smiles_col = 'smiles' if 'smiles' in df.columns else 'SMILES'

    # Set drug name column
    if 'pert_iname' in df.columns:
        df['name'] = df['pert_iname']
    elif 'name' not in df.columns:
        df['name'] = df.index.astype(str)

    if 'id' not in df.columns:
        df['id'] = df.index.astype(str)

    valid_rows = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating molecular features"):
        smiles = str(row[smiles_col])
        try:
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                continue

            coordinates = get_3d_coordinates(mol)
            atom_features = np.array([get_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
            edge_index, edge_attr = get_graph_structure(mol)
            anchors = calculate_physical_anchors(mol)
            fp = get_morgan_fingerprint(mol)

            if atom_features.shape[0] == 0:
                continue

            new_row = row.to_dict()
            new_row['smiles'] = smiles
            new_row['atom_features'] = atom_features
            new_row['coordinates'] = coordinates
            new_row['edge_index'] = edge_index
            new_row['edge_attr'] = edge_attr
            new_row['anchors'] = anchors
            new_row['fp'] = fp
            valid_rows.append(new_row)
        except Exception:
            continue

    processed_df = pd.DataFrame(valid_rows)
    print(f"Successfully prepared {len(processed_df)} valid molecules.")
    return processed_df


def load_or_prepare_data(csv_path, cache_path):
    """Load from cache if exists, otherwise process and save"""
    if os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}...")
        cached = torch.load(cache_path, weights_only=False)
        if isinstance(cached, pd.DataFrame):
            return cached
        else:
            print("Cache format error, reprocessing...")

    print("Processing data from scratch...")
    df = prepare_screening_data(csv_path)
    print(f"Saving cache to {cache_path}...")
    torch.save(df, cache_path)
    return df


# =============================================================================
# 3. Core Screening Logic: Load multi-task weights separately, infer, and merge results
# =============================================================================
def run_virtual_screening(processed_df, model_weights_dict, output_csv="cns_discovery_results.csv"):
    device = cfg.TrainingConfig.DEVICE
    print(f"\n[2/3] Loading MFEF models on {device}...")

    # Number of environments must match training (TOTAL_ENVS = 9 in run_tdc_leaderboard.py)
    num_environments = 9

    first_task = list(model_weights_dict.keys())[0]
    task_params = cfg.get_task_params(first_task)
    hidden_dim = task_params.get('hidden_dim', 128)
    num_layers = 3

    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_environments=num_environments,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=0.0,
        encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    dataset = ScreeningDataset(processed_df)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=screening_collate_fn, num_workers=0)

    all_ids, all_names, all_smiles = [], [], []
    all_delta_e = None
    all_static_desc = None
    task_predictions = {task: [] for task in model_weights_dict}
    physicals_extracted = False

    for task_name, weight_path in model_weights_dict.items():
        print(f"   Loading {task_name} weights from {weight_path}")
        checkpoint = torch.load(weight_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        batch_predictions = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(loader, desc=f"Inference for {task_name}")):
                painn_data = (batch['painn_data'][0].to(device), batch['painn_data'][1].to(device))
                gin_data = tuple(x.to(device) for x in batch['gin_data'])
                fp_data = batch['fp'].to(device)

                out = model(painn_data, gin_data, fp_data)
                raw_logits = out['preds'][task_name].cpu()

                if cfg.TASK_TYPES[task_name] == 'classification':
                    prob = torch.sigmoid(raw_logits).numpy()
                else:
                    prob = raw_logits.numpy()
                batch_predictions.extend(prob)

                if not physicals_extracted:
                    if batch_idx == 0:
                        all_ids.extend(batch['ids'])
                        all_names.extend(batch['names'])
                        all_smiles.extend(batch['smiles'])

                    transfer_matrix = out['transfer_matrix'].cpu().numpy()
                    env_blood, env_lipo = cfg.ENV_BLOOD, cfg.ENV_LIPO
                    delta_e = transfer_matrix[:, env_blood, env_lipo]

                    if all_delta_e is None:
                        all_delta_e = delta_e
                    else:
                        all_delta_e = np.concatenate([all_delta_e, delta_e], axis=0)

                    static_desc = out['static_descriptors'].cpu().numpy()
                    if all_static_desc is None:
                        all_static_desc = static_desc
                    else:
                        all_static_desc = np.concatenate([all_static_desc, static_desc], axis=0)

        task_predictions[task_name] = np.array(batch_predictions)
        physicals_extracted = True

    # Build results DataFrame
    results = []
    for i in range(len(all_ids)):
        row = {
            'ID': all_ids[i], 'Name': all_names[i], 'SMILES': all_smiles[i],
            'Delta_E_Blood_to_Brain': all_delta_e[i],
            'Abraham_E': all_static_desc[i, 0], 'Abraham_S': all_static_desc[i, 1],
            'Abraham_A': all_static_desc[i, 2], 'Abraham_B': all_static_desc[i, 3],
            'Abraham_V': all_static_desc[i, 4],
        }
        for task_name, preds in task_predictions.items():
            if task_name == 'bbb_martins':
                row['Prob_BBB_Permeable'] = preds[i]
            elif task_name == 'pgp_broccatelli':
                row['Prob_Pgp_Substrate'] = preds[i]
            else:
                row[f'Pred_{task_name}'] = preds[i]
        results.append(row)

    res_df = pd.DataFrame(results)

    # CNS Candidate Screening
    required_cols = ['Prob_BBB_Permeable', 'Prob_Pgp_Substrate']
    if all(col in res_df.columns for col in required_cols):
        cns_candidates = res_df[
            (res_df['Prob_BBB_Permeable'] > 0.8) &
            (res_df['Prob_Pgp_Substrate'] < 0.2)
            ].sort_values(by='Delta_E_Blood_to_Brain', ascending=True)
    else:
        print("Warning: Required columns not found. Returning full results.")
        cns_candidates = res_df.sort_values(by='Delta_E_Blood_to_Brain', ascending=True)

    full_output = output_csv.replace('.csv', '_full.csv')
    res_df.to_csv(full_output, index=False)
    cns_candidates.to_csv(output_csv, index=False)

    print("\n" + "=" * 60)
    print("Screening Completed!")
    print(f"Total molecules evaluated: {len(res_df)}")
    print(f"Potential CNS candidates found: {len(cns_candidates)}")
    print(f"Full results saved to: {full_output}")
    print(f"CNS candidates saved to: {output_csv}")

    if len(cns_candidates) > 0:
        print("\nTop 5 CNS candidates (lowest Delta_E):")
        display_cols = ['Name', 'Prob_BBB_Permeable', 'Prob_Pgp_Substrate', 'Delta_E_Blood_to_Brain', 'Abraham_B']
        print(cns_candidates[display_cols].head(5).to_string(index=False))
    print("=" * 60)


# =============================================================================
# 4. Main Program Entry
# =============================================================================
if __name__ == "__main__":
    INPUT_DATABASE = "./data/broad_screening_ready.csv"
    CACHE_FILE = "./data/broad_screening_cache.pt"
    MODEL_WEIGHTS = {
        'bbb_martins': 'result/bbb_martins/best_fold1.pt',
        'pgp_broccatelli': 'result/pgp_broccatelli/best_fold1.pt',
    }
    OUTPUT_RESULTS = "cns_manifold_screening.csv"

    if not os.path.exists(INPUT_DATABASE):
        raise FileNotFoundError(f"Input database not found: {INPUT_DATABASE}")

    missing = [f for f in MODEL_WEIGHTS.values() if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"Missing model weight files: {missing}")

    processed = load_or_prepare_data(INPUT_DATABASE, CACHE_FILE)
    if len(processed) == 0:
        print("No valid molecules found. Exiting.")
        exit(1)

    run_virtual_screening(processed, MODEL_WEIGHTS, OUTPUT_RESULTS)

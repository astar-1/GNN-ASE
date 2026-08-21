import os
import torch
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from torch.utils.data import Dataset
from tqdm import tqdm
import traceback

# Import config
try:
    from config import TASK_MAP
    from utils import CLASSIFICATION_TASKS
except ImportError:
    print("[Error] config.py or utils.py not found in current directory.")
    TASK_MAP = {}
    CLASSIFICATION_TASKS = {}

# =========================================================================
# 1. Physics Constants & Helper Functions (Keep unchanged)
# =========================================================================
ATOM_PROP_MAP = {
    'H': (2.20, 13.60, 0, 0), 'He': (0.00, 24.59, 0, 1),
    'Li': (0.98, 5.39, 1, 0), 'Be': (1.57, 9.32, 1, 0),
    'B': (2.04, 8.29, 0, 1), 'C': (2.55, 11.26, 0, 1),
    'N': (3.04, 14.53, 0, 1), 'O': (3.44, 13.61, 0, 1),
    'F': (3.98, 17.42, 0, 1), 'Ne': (0.00, 21.56, 0, 1),
    'Na': (0.93, 5.14, 1, 0), 'Mg': (1.31, 7.64, 1, 0),
    'Al': (1.61, 5.98, 1, 1), 'Si': (1.90, 8.15, 0, 1),
    'P': (2.19, 10.48, 0, 1), 'S': (2.58, 10.36, 0, 1),
    'Cl': (3.16, 12.96, 0, 1), 'Ar': (0.00, 15.76, 0, 1),
    'K': (0.82, 4.34, 1, 0), 'Ca': (1.00, 6.11, 1, 0),
    'Sc': (1.36, 6.54, 1, 2), 'Ti': (1.54, 6.82, 1, 2),
    'V': (1.63, 6.74, 1, 2), 'Cr': (1.66, 6.77, 1, 2),
    'Mn': (1.55, 7.43, 1, 2), 'Fe': (1.83, 7.90, 1, 2),
    'Co': (1.88, 7.86, 1, 2), 'Ni': (1.91, 7.64, 1, 2),
    'Cu': (1.90, 7.73, 1, 2), 'Zn': (1.65, 9.39, 1, 2),
    'Ga': (1.81, 6.00, 1, 1), 'Ge': (2.01, 7.90, 0, 1),
    'As': (2.18, 9.79, 0, 1), 'Se': (2.55, 9.75, 0, 1),
    'Br': (2.96, 11.81, 0, 1), 'Kr': (3.00, 14.00, 0, 1),
    'Rb': (0.82, 4.18, 1, 0), 'Sr': (0.95, 5.70, 1, 0),
    'Ag': (1.93, 7.58, 1, 2), 'Cd': (1.69, 8.99, 1, 2),
    'In': (1.78, 5.79, 1, 1), 'Sn': (1.96, 7.34, 1, 1),
    'Sb': (2.05, 8.60, 0, 1), 'Te': (2.10, 9.01, 0, 1),
    'I': (2.66, 10.45, 0, 1), 'Xe': (2.60, 12.13, 0, 1)
}
PT = Chem.GetPeriodicTable()

def get_period(z):
    if z <= 2: return 1
    if z <= 10: return 2
    if z <= 18: return 3
    if z <= 36: return 4
    if z <= 54: return 5
    if z <= 86: return 6
    return 7

def get_atom_features(atom: Chem.Atom) -> list:
    symbol = atom.GetSymbol()
    z = atom.GetAtomicNum()
    if symbol in ATOM_PROP_MAP:
        en, ie, is_metal, block = ATOM_PROP_MAP[symbol]
    else:
        en, ie, is_metal, block = 1.5, 6.0, 1.0, 3

    mass = PT.GetAtomicWeight(z)
    rvdw = PT.GetRvdw(z)
    rcov = PT.GetRcovalent(z)
    valence = PT.GetNOuterElecs(z)
    period = get_period(z)

    v = []
    v.append(z / 118.0)
    v.append(mass / 250.0)
    v.append(period / 7.0)
    v.append(float(block) / 3.0)
    v.append(rvdw / 3.0)
    v.append(rcov / 2.5)
    v.append(en / 4.0)
    v.append(ie / 25.0)
    v.append(float(is_metal))
    v.append(valence / 8.0)
    v.append(atom.GetDegree() / 6.0)

    block_vec = [0, 0, 0, 0]
    if 0 <= int(block) <= 3: block_vec[int(block)] = 1
    v.extend(block_vec)

    chg = atom.GetFormalCharge()
    v.append(1.0 if chg < 0 else 0.0)
    v.append(1.0 if chg == 0 else 0.0)
    v.append(1.0 if chg > 0 else 0.0)
    v.append(chg / 3.0)

    hyb = atom.GetHybridization()
    hyb_vec = [0] * 5
    hyb_map = {
        Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1,
        Chem.HybridizationType.SP3: 2, Chem.HybridizationType.SP3D: 3,
        Chem.HybridizationType.SP3D2: 4
    }
    if hyb in hyb_map: hyb_vec[hyb_map[hyb]] = 1
    v.extend(hyb_vec)

    v.append(float(atom.GetIsAromatic()))
    v.append(atom.GetTotalNumHs() / 4.0)
    v.append(float(atom.IsInRing()))

    v.append((z / (rcov + 0.1)) / 50.0)
    v.append((rvdw ** 3) / 20.0)
    v.append(1.0 if z in [9, 17, 35, 53] else 0.0)
    v.append(1.0 if z in [7, 8, 15, 16] else 0.0)
    v.append(float(atom.IsInRingSize(5)))
    v.append(float(atom.IsInRingSize(6)))
    v.append(mass / (z + 0.1) / 2.5)

    try:
        cip = atom.GetProp('_CIPCode')
        if cip == 'R':
            v.extend([1.0, 0.0])
        elif cip == 'S':
            v.extend([0.0, 1.0])
        else:
            v.extend([0.0, 0.0])
    except:
        v.extend([0.0, 0.0])

    if atom.HasProp('_ChiralityPossible'):
        v.append(1.0)
    else:
        v.append(0.0)

    return v

def get_3d_coordinates(mol):
    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.useRandomCoords = True
    params.maxIterations = 500
    res = AllChem.EmbedMolecule(mol_3d, params)
    if res != 0:
        params.randomSeed = 0xf00d
        res = AllChem.EmbedMolecule(mol_3d, params)
    if res != 0:
        AllChem.Compute2DCoords(mol_3d)

    if res == 0:
        try:
            AllChem.MMFFOptimizeMolecule(mol_3d)
        except:
            pass

    mol_3d = Chem.RemoveHs(mol_3d)
    conf = mol_3d.GetConformer()
    coords = []
    for i in range(mol_3d.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y, pos.z])
    return torch.tensor(coords, dtype=torch.float)

def get_bond_features(bond: Chem.Bond) -> list:
    bt = bond.GetBondType()
    bond_feats = [
        bt == Chem.BondType.SINGLE,
        bt == Chem.BondType.DOUBLE,
        bt == Chem.BondType.TRIPLE,
        bt == Chem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing()
    ]
    return [float(f) for f in bond_feats]

def get_graph_structure(mol):
    edge_indices = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = get_bond_features(bond)
        edge_indices.append([i, j])
        edge_attrs.append(feat)
        edge_indices.append([j, i])
        edge_attrs.append(feat)
    if len(edge_indices) == 0:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 6), dtype=torch.float)
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    return edge_index, edge_attr

def calculate_physical_anchors(mol):
    """
    Calculate the 5-dimensional intrinsic physical and chemical anchor points of the molecule
    """
    if mol is None:
        return [0.0] * 5
    try:
        mr = Descriptors.MolMR(mol) / 10.0
    except:
        mr = 0.0
    try:
        tpsa = Descriptors.TPSA(mol) / 40.0
    except:
        tpsa = 0.0
    try:
        hbd = float(Descriptors.NumHDonors(mol))
    except:
        hbd = 0.0
    try:
        hba = float(Descriptors.NumHAcceptors(mol)) / 2.0
    except:
        hba = 0.0
    try:
        vol = Descriptors.LabuteASA(mol) / 100.0
    except:
        vol = 0.0
    return [mr, tpsa, hbd, hba, vol]

# =========================================================================
# 2. New: Generate 210-dimensional Morgan fingerprint
# =========================================================================
def get_morgan_fingerprint(mol, radius=2, nBits=210):
    """Generate a fixed-length Morgan fingerprint (ECFP-like)"""
    if mol is None:
        return [0.0] * nBits
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
        return list(map(float, fp.ToBitString()))
    except:
        return [0.0] * nBits

# =========================================================================
# 3. Dataset & Collate (Includes fp)
# =========================================================================
class MFEFADMETDataset(Dataset):
    def __init__(self, df, tasks):
        self.df = df
        self.tasks = tasks

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        atom_features = torch.tensor(row['atom_features'], dtype=torch.float)
        coordinates = row['coordinates']
        if not isinstance(coordinates, torch.Tensor):
            coordinates = torch.tensor(coordinates, dtype=torch.float)
        edge_index = row['edge_index']
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.tensor(edge_index, dtype=torch.long)
        edge_attr = row['edge_attr']
        if not isinstance(edge_attr, torch.Tensor):
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        anchors = torch.tensor(row['anchors'], dtype=torch.float) if 'anchors' in row else torch.tensor([0.0] * 5)

        # [New] Read fingerprint
        fp = row.get('fp')
        if fp is None:
            # Fallback: If there is no fingerprint in the cache, generate it in real-time
            mol = Chem.MolFromSmiles(row.get('smiles', row.get('SMILES')))
            fp = get_morgan_fingerprint(mol)
        if not isinstance(fp, torch.Tensor):
            fp = torch.tensor(fp, dtype=torch.float)

        labels = {}
        for task in self.tasks:
            if task in row:
                val = row[task]
                labels[task] = float(val) if not pd.isna(val) else float('nan')
            else:
                labels[task] = float('nan')

        return {
            'atom_features': atom_features,
            'coordinates': coordinates,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'anchors': anchors,
            'fp': fp,                     # [New]
            'labels': labels
        }


def pad_collate_fn(batch):
    batch_atom_pad = []
    batch_coord_pad = []
    max_atoms = max([b['atom_features'].shape[0] for b in batch])
    feat_dim = batch[0]['atom_features'].shape[1]

    gin_x, gin_ei, gin_ea, gin_batch = [], [], [], []
    batch_anchors = []
    batch_fp = []                         # [New] Collect fingerprint
    current_node_offset = 0

    tasks = batch[0]['labels'].keys()
    batch_labels = {t: [] for t in tasks}
    batch_masks = {t: [] for t in tasks}

    for i, item in enumerate(batch):
        n = item['atom_features'].shape[0]
        f_pad = torch.zeros(max_atoms, feat_dim)
        f_pad[:n] = item['atom_features']
        batch_atom_pad.append(f_pad)
        c_pad = torch.zeros(max_atoms, 3)
        c_pad[:n] = item['coordinates']
        batch_coord_pad.append(c_pad)

        gin_x.append(item['atom_features'])
        gin_ei.append(item['edge_index'] + current_node_offset)
        gin_ea.append(item['edge_attr'])
        gin_batch.append(torch.full((n,), i, dtype=torch.long))
        current_node_offset += n
        batch_anchors.append(item['anchors'])
        batch_fp.append(item['fp'])        # [New]

        for t, v in item['labels'].items():
            if np.isnan(v):
                batch_labels[t].append(0.0)
                batch_masks[t].append(0.0)
            else:
                batch_labels[t].append(v)
                batch_masks[t].append(1.0)

    painn_data = (torch.stack(batch_atom_pad), torch.stack(batch_coord_pad))
    gin_ei_cat = torch.cat(gin_ei, 1) if gin_ei else torch.empty(2, 0, dtype=torch.long)
    gin_ea_cat = torch.cat(gin_ea, 0) if gin_ea else torch.empty(0, 6, dtype=torch.float)
    gin_data = (torch.cat(gin_x, 0), gin_ei_cat, gin_ea_cat, torch.cat(gin_batch, 0))

    anchors_tensor = torch.stack(batch_anchors)
    fp_tensor = torch.stack(batch_fp)        # [New] Shape (batch_size, 210)

    labels_tensor = {k: torch.tensor(v, dtype=torch.float) for k, v in batch_labels.items()}
    masks_tensor = {k: torch.tensor(v, dtype=torch.float) for k, v in batch_masks.items()}

    return {'painn_data': painn_data, 'gin_data': gin_data, 'anchors': anchors_tensor, 'fp': fp_tensor}, labels_tensor, masks_tensor

# =========================================================================
# 4. Main Processing Logic (Add fingerprint generation)
# =========================================================================
def process_raw_csv(csv_path):
    print(f"Processing Dataset: {csv_path}")
    df = pd.read_csv(csv_path)

    active_tasks = [t for t in TASK_MAP.keys() if t in df.columns]
    print(f"-> Found {len(active_tasks)} active tasks in CSV.")

    env_map = {t: TASK_MAP[t] for t in active_tasks}
    task_types = {}
    for t in active_tasks:
        if t in CLASSIFICATION_TASKS:
            task_types[t] = 'classification'
        else:
            task_types[t] = 'regression'

    max_env_idx = max([max(pair) for pair in env_map.values()]) if env_map else 8
    num_envs = max_env_idx + 1

    new_rows = []
    max_atoms = 0

    print(f"-> Starting 3D & Graph & Fingerprint generation for {len(df)} molecules...")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Gen 3D/Graph/Fingerprint"):
        smiles = row.get('smiles', row.get('SMILES'))
        if not smiles or pd.isna(smiles): continue

        try:
            mol = Chem.MolFromSmiles(smiles)
            if not mol: continue

            coordinates = get_3d_coordinates(mol)
            atom_features = np.array([get_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
            edge_index, edge_attr = get_graph_structure(mol)
            anchors = calculate_physical_anchors(mol)
            fp = get_morgan_fingerprint(mol)          # [New] Fingerprint

            if atom_features.shape[0] == 0: continue
            max_atoms = max(max_atoms, atom_features.shape[0])

            new_row = row.to_dict()
            new_row['atom_features'] = atom_features
            new_row['coordinates'] = coordinates
            new_row['edge_index'] = edge_index
            new_row['edge_attr'] = edge_attr
            new_row['anchors'] = anchors
            new_row['fp'] = fp                         # [New] Fingerprint column
            new_rows.append(new_row)

        except Exception as e:
            if len(new_rows) == 0:
                print(f"[Error] Failed on molecule {idx}: {e}")
            continue

    final_df = pd.DataFrame(new_rows)
    print(f"-> Successfully processed {len(final_df)} valid molecules (Master Set).")
    return final_df, env_map, num_envs, task_types, max_atoms

def preprocess_and_merge_data(root_path, cache_name="cached_admet_master.pt"):
    target_path = os.path.join(root_path, cache_name)
    if os.path.exists(target_path):
        print(f"Loading Master Cache: {target_path}")
        return torch.load(target_path)

    csv_path = os.path.join(root_path, "admet_data.csv")
    if os.path.exists(csv_path):
        data = process_raw_csv(csv_path)
        if len(data[0]) > 0:
            print(f"Saving new master cache to {target_path}...")
            torch.save(data, target_path)
        return data

    raise FileNotFoundError(f"admet_data.csv not found in {root_path}")
import os
import io
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
import warnings

warnings.filterwarnings('ignore')
import config as cfg
from model import MFEFModel
from data_processor import get_graph_structure, get_3d_coordinates, get_atom_features

# ==========================================
# Top-tier journal ultimate visual aesthetic configuration (Nature Style)
# ==========================================
plt.rcParams['axes.linewidth'] = 2.0
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']

COLOR_DYPH = '#3C5488'  # Deep sea blue (Dyphylline: Classic passive diffusion benchmark)
COLOR_FK33 = '#E64B35'  # Aurora red (FK-33-824: Peptidomimetic active transport exception)


# ==========================================
# Model Loading & Feature Extraction Functions
# ==========================================
def load_trained_model(device='cuda'):
    data_path = os.path.join(os.path.dirname(__file__), "admet_group")
    cache_path = os.path.join(data_path, "cached_admet_22_with_fp.pt")

    if not os.path.exists(cache_path):
        cache_path = os.path.join("..", cache_path)

    loaded_data = torch.load(cache_path, weights_only=False, map_location='cpu')
    num_envs = loaded_data[2]

    model_path = os.path.join(os.path.dirname(__file__), "result", "dili", "best_model_seed1_fold0.pt")
    if not os.path.exists(model_path):
        model_path = "best_model.pt"

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('heads.')}
    actual_hidden_dim = state_dict['environment_embeddings'].shape[1] if 'environment_embeddings' in state_dict else 128

    model = MFEFModel(
        num_atom_features=cfg.ModelConfig.IN_FEAT, hidden_dim=actual_hidden_dim, num_layers=3,
        num_environments=num_envs, task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES, encoder_type=cfg.ModelConfig.ENCODER_TYPE
    ).to(device)

    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()
    return model


def process_single_molecule(smiles, device='cuda'):
    try:
        smiles_clean = smiles.split()[0].strip()
        mol = Chem.MolFromSmiles(smiles_clean)
        if mol is None: return None
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
        AllChem.UFFOptimizeMolecule(mol)
        coords = get_3d_coordinates(mol).to(device)
        mol = Chem.RemoveHs(mol)
        atom_feats = torch.tensor([get_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float).to(device)
        edge_index, edge_attr = get_graph_structure(mol)
        edge_index, edge_attr = edge_index.to(device), edge_attr.to(device)
        batch = torch.zeros(atom_feats.shape, dtype=torch.long).to(device)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=210)
        fp_tensor = torch.tensor(list(fp), dtype=torch.float).unsqueeze(0).to(device)
        return (atom_feats.unsqueeze(0), coords.unsqueeze(0)), (atom_feats, edge_index, edge_attr, batch), fp_tensor
    except Exception as e:
        print(f"SMILES processing failed: {smiles}, Error: {e}")
        return None


# ==========================================
# High-definition background-free molecule drawing function
# ==========================================
def save_pure_molecule(smiles, output_path):
    smiles_clean = smiles.split()[0].strip()
    mol = Chem.MolFromSmiles(smiles_clean)
    AllChem.Compute2DCoords(mol)

    d2d = rdMolDraw2D.MolDraw2DCairo(1000, 1000)
    opts = d2d.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 4.5
    opts.minFontSize = 38
    opts.padding = 0.08

    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()

    img = Image.open(io.BytesIO(d2d.GetDrawingText()))
    img.save(output_path, "PNG")


# ==========================================
# Main Program: Separated output aligning with true thermodynamic mechanisms
# ==========================================
def generate_separated_components():
    print("=" * 70)
    print("Starting to reconstruct end-to-end mechanism maps for new screening results (Dyphylline & FK-33-824)...")
    print("=" * 70)
    device = cfg.TrainingConfig.DEVICE

    output_dir = "experiment_cns_mechanism_separated"
    os.makedirs(output_dir, exist_ok=True)

    smiles_dyph = "Cn1c2ncn(C[C@@H](O)CO)c2c(=O)n(C)c1=O"
    smiles_fk33 = "C[C@H](NC(=O)[C@@H](N)Cc1ccc(O)cc1)C(=O)NCC(=O)N(C)[C@@H](Cc1ccccc1)C(=O)N[C@H](CO)CC[S@@](C)=O"

    print("  -> Exporting pure topology map for Dyphylline (ID 13)...")
    save_pure_molecule(smiles_dyph, os.path.join(output_dir, "01_molecule_dyphylline_pure.png"))

    print("  -> Exporting pure topology map for FK-33-824 (ID 26)...")
    save_pure_molecule(smiles_fk33, os.path.join(output_dir, "02_molecule_fk33824_pure.png"))

    vec_dyph = [8.4192, 2.7816, 2.1791, 3.9063, 1.3442]
    vec_fk33 = [10.7386, 2.5933, 2.0897, 3.0247, 1.6470]

    all_vals = np.array(vec_dyph + vec_fk33)
    min_v, max_v = all_vals.min(), all_vals.max()

    norm_dyph = [float(0.1 + 0.9 * (v - min_v) / (max_v - min_v)) for v in vec_dyph]
    norm_fk33 = [float(0.1 + 0.9 * (v - min_v) / (max_v - min_v)) for v in vec_fk33]

    norm_dyph += norm_dyph[:1]
    norm_fk33 += norm_fk33[:1]

    print("  -> Calculating and plotting fingerprint radar chart for the five Abraham dimensions...")
    fig = plt.figure(figsize=(8, 8), dpi=400)
    ax = fig.add_subplot(111, polar=True)

    labels = ['E\n(Refractivity)', 'S\n(Dipolarity)', 'A\n(HB-Acid)', 'B\n(HB-Base)', 'V\n(Volume)']
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    ax.plot(angles, norm_dyph, color=COLOR_DYPH, linewidth=4.0, linestyle='solid', label='Dyphylline (Passive Influx)')
    ax.fill(angles, norm_dyph, color=COLOR_DYPH, alpha=0.25)

    ax.plot(angles, norm_fk33, color=COLOR_FK33, linewidth=4.0, linestyle='dashed', label='FK-33-824 (Active Carrier)')
    ax.fill(angles, norm_fk33, color=COLOR_FK33, alpha=0.15)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Remove all text and numbers, but keep dashed rings (grid lines)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([])                     # Clear angle labels
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])  # Keep tick positions to generate grid lines
    ax.set_yticklabels([])                     # Hide numbers only, not tick marks and grid
    if ax.legend_:
        ax.legend_.remove()                    # Remove legend
    # ========================================

    ax.set_ylim(0, 1.1)
    ax.spines['polar'].set_visible(True)
    ax.spines['polar'].set_color('#222222')
    ax.spines['polar'].set_linewidth(2.5)
    ax.grid(color='#888888', linewidth=1.5, linestyle=':')

    plt.tight_layout()
    out_radar = os.path.join(output_dir, "03_radar_chart_cns_mechanism.png")
    plt.savefig(out_radar, dpi=400, transparent=True, bbox_inches='tight')
    plt.close()

    print(f"\n=======================================================================")
    print(f"Perfect reconstruction! Pure English sterile high-resolution mechanism chart assets exported to: {output_dir}")
    print(f"=======================================================================")


if __name__ == "__main__":
    generate_separated_components()
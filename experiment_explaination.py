# -*- coding: utf-8 -*-

import os
import io
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from sklearn.metrics import roc_auc_score
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from tdc.benchmark_group import admet_group
from tqdm import tqdm

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

import config as cfg
from model import GNN_ASE
from data_processor import get_graph_structure, get_3d_coordinates, get_atom_features


# ============================================================
# 0. Global Style & Color Configuration
# ============================================================
plt.style.use("default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.facecolor": "white",
})

METHODS = ["Random", "Grad×Input", "IG", "GNNExplainer", "Ours"]
METHOD_STYLE = {
    "Random":       {"color": "#7E8BA3", "marker": "o", "ls": "--"},
    "Grad×Input":   {"color": "#45B3D0", "marker": "s", "ls": "-."},
    "IG":           {"color": "#2C4875", "marker": "^", "ls": ":"},
    "GNNExplainer": {"color": "#0F9D7A", "marker": "v", "ls": "--"},
    "Ours":         {"color": "#D63B2F", "marker": "D", "ls": "-"},
}
REMOVAL_KS = [0, 10, 20, 30, 40]

# Standard Kazius et al. (2005) AMES mutagenic toxicophore SMARTS
KAZIUS_TOXICOPHORE_SMARTS = [
    ("aromatic_nitro_ionic", "c[N+](=O)[O-]"),
    ("aromatic_nitro_neutral", "cN(=O)=O"),
    ("aromatic_amine", "[NX3;H2,H1;!$(NC=O)]c"),
    ("aromatic_hydroxylamine", "c[NX3][OX2H]"),
    ("azo", "[#6][NX2]=[NX2][#6]"),
    ("nitroso", "[#7,#6][NX2]=O"),
    ("hydrazine", "[NX3][NX3]"),
    ("epoxide_aziridine", "[OX2,NX3]1[CX4][CX4]1"),
    ("aliphatic_halide", "[CX4][Cl,Br,I]"),
    ("sulfonate_ester", "[SX4](=O)(=O)(O[#6])[#6,O]"),
    ("michael_acceptor", "[CX3]=[CX3][CX3]=O"),
    ("quinone", "O=C1C=CC(=O)C=C1"),
    ("azide", "[NX2]=[NX2+]=[NX1-]"),
    ("aromatic_amide_nitrosable", "c[NX3;H1]C(=O)[#6]"),
    ("haloalkene", "[CX3]=[CX3][Cl,Br,I]"),
    ("acyl_halide", "[CX3](=O)[Cl,Br,I]"),
    ("thiocarbonyl", "[#6]=[SX1]"),
]
COMPILED_ALERTS = [
    (name, Chem.MolFromSmarts(smarts))
    for name, smarts in KAZIUS_TOXICOPHORE_SMARTS
    if Chem.MolFromSmarts(smarts) is not None
]

# Panel c representative molecules (AMES / DILI / BBB, 4 each)
CASE_MOLECULES = [
    ("AMES", "ames", [
        ("1-\nAcetamidoanthraquinone", "CC(=O)Nc1cccc2C(=O)c3ccccc3C(=O)c12"),
        ("1-Nitropyrene", "O=[N+]([O-])c1ccc2ccc3cccc4ccc1c2c34"),
        ("1,6-Dinitropyrene", "O=[N+]([O-])c1ccc2ccc3c([N+](=O)[O-])ccc4ccc1c2c34"),
        ("Sudan I", "Oc1ccc2ccccc2c1/N=N/c1ccccc1"),
    ]),
    ("DILI", "dili", [
        ("Cyproheptadine", "CN1CCC(=C2c3ccccc3C=Cc3ccccc32)CC1"),
        ("Cefalotin /\nCephalothin", "CC(=O)OCC1=C(C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3cccs3)[C@H]2SC1"),
        ("Loxapine", "CN1CCN(C2=Nc3ccccc3Oc3ccc(Cl)cc32)CC1"),
        ("Nifedipine", "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]"),
    ]),
    ("BBB", "bbb_martins", [
        ("Nitro-Tetrazepam\nAnalog", "CN1C(=O)CN=C(C2=CCCCC2)c2cc([N+](=O)[O-])ccc21"),
        ("Tetrazepam", "CN1C(=O)CN=C(C2=CCCCC2)c2cc(Cl)ccc21"),
        ("S-Adenosyl-L-\nhomocysteine", "N[C@@H](CCSC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O)C(=O)O"),
        ("Cladribine", "Nc1nc(Cl)nc2c1ncn2[C@H]1C[C@H](O)[C@@H](CO)O1"),
    ]),
]


# ============================================================
# 1. Model Loading & Molecule Preprocessing
# ============================================================
def load_mfef_model(task_name, device, seed=1, fold=1, save_dir="result_review"):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weight_path = os.path.join(base_dir, save_dir, task_name, f"best_seed{seed}_fold{fold}.pt")
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Model weight not found: {weight_path}")

    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    env_emb = state_dict.get("environment_embeddings")
    if env_emb is None:
        raise KeyError(f"Checkpoint missing environment_embeddings: {weight_path}")
    num_environments = env_emb.shape[0]
    global_hidden = env_emb.shape[1]

    task_params = cfg.get_task_params(task_name)
    model = GNN_ASE(
        num_atom_features=cfg.ModelConfig.IN_FEAT,
        hidden_dim=global_hidden,
        num_layers=3,
        num_environments=num_environments,
        task_to_env_map=cfg.TASK_MAP,
        task_types=cfg.TASK_TYPES,
        dropout=task_params.get("dropout", 0.5),
        encoder_type=cfg.ModelConfig.ENCODER_TYPE,
    ).to(device)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"   [{task_name} s{seed}f{fold}] missing={len(missing)}, unexpected={len(unexpected)}")

    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def process_smiles(smiles, device, seed=42):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() < 3:
        return None

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3() if hasattr(AllChem, "ETKDGv3") else AllChem.ETKDG()
    params.randomSeed = seed
    success = AllChem.EmbedMolecule(mol_h, params)
    if success == -1:
        AllChem.Compute2DCoords(mol_h)
    else:
        try:
            AllChem.UFFOptimizeMolecule(mol_h)
        except Exception:
            pass

    mol_exact = Chem.RemoveHs(mol_h)
    coords = torch.as_tensor(get_3d_coordinates(mol_exact), dtype=torch.float, device=device)
    atom_feats = torch.tensor(
        [get_atom_features(a) for a in mol_exact.GetAtoms()],
        dtype=torch.float,
        device=device,
    )
    edge_index, edge_attr = get_graph_structure(mol_exact)
    edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=device)
    edge_attr = torch.as_tensor(edge_attr, dtype=torch.float, device=device)
    batch = torch.zeros(atom_feats.shape[0], dtype=torch.long, device=device)

    fp = AllChem.GetMorganFingerprintAsBitVect(mol_exact, 2, nBits=210)
    fp_tensor = torch.tensor(list(fp), dtype=torch.float, device=device).unsqueeze(0)

    mol_draw = Chem.Mol(mol_exact)
    AllChem.Compute2DCoords(mol_draw)

    return {
        "atom_feats": atom_feats,           # [N, F]
        "coords_3d": coords.unsqueeze(0),   # [1, N, 3]
        "edge_index": edge_index,           # [2, E]
        "edge_attr": edge_attr,             # [E, D_e]
        "batch": batch,                     # [N]
        "fp": fp_tensor,                    # [1, 210]
        "mol_exact": mol_exact,
        "mol_draw": mol_draw,
        "num_atoms": int(atom_feats.shape[0]),
    }


def forward_model(model, mol_data, atom_feats_override=None, edge_index_override=None,
                  edge_attr_override=None, coords_override=None, batch_override=None):
    af = mol_data["atom_feats"] if atom_feats_override is None else atom_feats_override
    ei = mol_data["edge_index"] if edge_index_override is None else edge_index_override
    ea = mol_data["edge_attr"] if edge_attr_override is None else edge_attr_override
    co = mol_data["coords_3d"] if coords_override is None else coords_override
    bt = mol_data["batch"] if batch_override is None else batch_override
    return model(
        (af.unsqueeze(0), co),
        (af, ei, ea, bt),
        mol_data["fp"],
    )


def remove_atoms_subgraph(mol_data, atom_indices):
    """
    Synchronously delete specified atoms from the 2D graph and 3D point cloud,
    and reindex edge indices. Ensure painn_data node_mask aligns with gin_data
    node counts to avoid dimension mismatch in fused_node_padded[node_mask].
    """
    n = mol_data["num_atoms"]
    device = mol_data["atom_feats"].device
    remove_set = set(int(i) for i in atom_indices)
    keep_idx = [i for i in range(n) if i not in remove_set]
    if len(keep_idx) == 0:
        keep_idx = [0]

    keep_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
    af_new = mol_data["atom_feats"][keep_t]
    co_new = mol_data["coords_3d"][:, keep_t, :]
    bt_new = torch.zeros(len(keep_idx), dtype=torch.long, device=device)

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
    ei = mol_data["edge_index"]
    ea = mol_data["edge_attr"]
    if ei.numel() > 0:
        src = ei[0].detach().cpu().tolist()
        dst = ei[1].detach().cpu().tolist()
        new_src, new_dst, keep_e = [], [], []
        for e_idx, (u, v) in enumerate(zip(src, dst)):
            if u in old_to_new and v in old_to_new:
                new_src.append(old_to_new[u])
                new_dst.append(old_to_new[v])
                keep_e.append(e_idx)
        if keep_e:
            ei_new = torch.tensor([new_src, new_dst], dtype=torch.long, device=device)
            ea_new = ea[torch.tensor(keep_e, dtype=torch.long, device=device)]
        else:
            ei_new = torch.empty((2, 0), dtype=torch.long, device=device)
            ea_new = torch.empty((0, ea.shape[1]), dtype=ea.dtype, device=device)
    else:
        ei_new = ei
        ea_new = ea

    return af_new, co_new, ei_new, ea_new, bt_new


def get_toxicophore_atom_labels(mol):
    """Returns binary atom labels (1=in mutagenic alert substructure, 0=others)."""
    n = mol.GetNumAtoms()
    labels = np.zeros(n, dtype=int)
    for _, patt in COMPILED_ALERTS:
        for match in mol.GetSubstructMatches(patt):
            for idx in match:
                if 0 <= idx < n:
                    labels[idx] = 1
    return labels


# ============================================================
# 2. Five Strictly Independent Attribution Methods
# ============================================================
def attr_random(mol_data, rng):
    return rng.uniform(0.0, 1.0, size=mol_data["num_atoms"]).astype(np.float64)


def attr_grad_x_input(model, mol_data, task_name):
    model.zero_grad()
    af = mol_data["atom_feats"].clone().detach().requires_grad_(True)
    out = forward_model(model, mol_data, atom_feats_override=af)
    logit = out["preds"][task_name].flatten()[0]
    logit.backward()
    if af.grad is None:
        return np.zeros(mol_data["num_atoms"], dtype=np.float64)
    return (af.grad * af).sum(dim=-1).detach().cpu().numpy().astype(np.float64)


def attr_integrated_gradients(model, mol_data, task_name, steps=20):
    base_af = mol_data["atom_feats"].detach()
    grad_sum = torch.zeros_like(base_af)
    for alpha in np.linspace(1.0 / steps, 1.0, steps):
        model.zero_grad()
        af_scaled = (base_af * float(alpha)).clone().detach().requires_grad_(True)
        out = forward_model(model, mol_data, atom_feats_override=af_scaled)
        logit = out["preds"][task_name].flatten()[0]
        logit.backward()
        if af_scaled.grad is not None:
            grad_sum += af_scaled.grad.detach()
    return (grad_sum / steps * base_af).sum(dim=-1).detach().cpu().numpy().astype(np.float64)


def attr_gnn_explainer(model, mol_data, task_name, epochs=40, lr=0.1,
                       size_reg=0.05, ent_reg=0.02):
    device = mol_data["atom_feats"].device
    n = mol_data["num_atoms"]
    base_af = mol_data["atom_feats"].detach()
    with torch.no_grad():
        orig_logit = forward_model(model, mol_data)["preds"][task_name].flatten()[0].detach()

    mask_logits = torch.zeros((n, 1), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([mask_logits], lr=lr)
    eps = 1e-6

    for _ in range(epochs):
        optimizer.zero_grad()
        # Lower bound clamp prevents float32 underflow triggering node_mask trimming
        m = torch.sigmoid(mask_logits).clamp(min=1e-4, max=1.0 - 1e-4)
        pred = forward_model(model, mol_data, atom_feats_override=base_af * m)["preds"][task_name].flatten()[0]
        fid_loss = (pred - orig_logit) ** 2
        sparse_loss = m.mean()
        ent_loss = -(m * torch.log(m + eps) + (1.0 - m) * torch.log(1.0 - m + eps)).mean()
        loss = fid_loss + size_reg * sparse_loss + ent_reg * ent_loss
        loss.backward()
        optimizer.step()

    return torch.sigmoid(mask_logits).detach().cpu().numpy().reshape(-1).astype(np.float64)


_OURS_MODE_LOGGED = False


def attr_ours_abraham_physics(model, mol_data, task_name):
    """
    GNN-ASE native physics attribution (strictly independent):
      1) If model output contains native atom-level attribution, read directly.
      2) Else compute first-order chain counterfactual via Abraham bottleneck d = [E, S, A, B, V]:
           s_i = sum_{k=1..5} (dy_hat / dd_k) * (d_k(G) - d_k(G \\ {i}))
      3) If static_descriptors lacks gradient, safely fallback to transfer energy/prediction counterfactuals.
    """
    global _OURS_MODE_LOGGED
    n = mol_data["num_atoms"]

    model.zero_grad()
    af = mol_data["atom_feats"].clone().detach().requires_grad_(True)
    co = mol_data["coords_3d"].clone().detach().requires_grad_(True)
    out = forward_model(model, mol_data, atom_feats_override=af, coords_override=co)

    for native_key in ("atom_attributions", "physics_atom_scores", "node_physics_weights"):
        if native_key in out and out[native_key] is not None:
            if not _OURS_MODE_LOGGED:
                print(f"   [Ours] Using native atom-level output: out['{native_key}']")
                _OURS_MODE_LOGGED = True
            return out[native_key].detach().cpu().numpy().reshape(-1)[:n].astype(np.float64)

    has_static = ("static_descriptors" in out) and (out["static_descriptors"] is not None)
    w_phys, d_base = None, None

    if has_static and out["static_descriptors"].requires_grad:
        out["static_descriptors"].retain_grad()
        logit = out["preds"][task_name].flatten()[0]
        logit.backward()
        if out["static_descriptors"].grad is not None:
            w_phys = out["static_descriptors"].grad.detach().cpu().numpy().reshape(-1).astype(np.float64)
            d_base = out["static_descriptors"].detach().cpu().numpy().reshape(-1).astype(np.float64)

    if w_phys is not None and np.linalg.norm(w_phys) > 1e-12:
        if not _OURS_MODE_LOGGED:
            print("   [Ours] Using Abraham bottleneck chain counterfactual attribution: (d_y/d_ESABV) * delta_ESABV_i")
            _OURS_MODE_LOGGED = True
        scores = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            for i in range(n):
                af_m, co_m, ei_m, ea_m, bt_m = remove_atoms_subgraph(mol_data, [i])
                out_m = forward_model(
                    model, mol_data,
                    atom_feats_override=af_m,
                    coords_override=co_m,
                    edge_index_override=ei_m,
                    edge_attr_override=ea_m,
                    batch_override=bt_m,
                )
                d_pert = out_m["static_descriptors"].detach().cpu().numpy().reshape(-1).astype(np.float64)
                scores[i] = float(np.dot(w_phys, d_base - d_pert))
        return scores

    if not _OURS_MODE_LOGGED:
        print("   [Ours] static_descriptors gradient unavailable, fallback to transfer energy/prediction counterfactual")
        _OURS_MODE_LOGGED = True

    with torch.no_grad():
        base_out = forward_model(model, mol_data)
        base_logit = float(base_out["preds"][task_name].flatten()[0].item())
        has_tm = ("transfer_matrix" in base_out) and (task_name in cfg.TASK_MAP)
        if has_tm:
            env_pair = cfg.TASK_MAP[task_name]
            if isinstance(env_pair, (tuple, list)) and len(env_pair) == 2:
                e1, e2 = env_pair
                base_de = float(base_out["transfer_matrix"][0, e1, e2].item())
            else:
                has_tm = False

        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            af_m, co_m, ei_m, ea_m, bt_m = remove_atoms_subgraph(mol_data, [i])
            out_m = forward_model(
                model, mol_data,
                atom_feats_override=af_m,
                coords_override=co_m,
                edge_index_override=ei_m,
                edge_attr_override=ea_m,
                batch_override=bt_m,
            )
            pert_logit = float(out_m["preds"][task_name].flatten()[0].item())
            if has_tm:
                pert_de = float(out_m["transfer_matrix"][0, e1, e2].item())
                sign = 1.0 if (base_logit - pert_logit) >= 0 else -1.0
                scores[i] = sign * abs(base_de - pert_de)
            else:
                scores[i] = base_logit - pert_logit
    return scores


def compute_all_five_methods(model, mol_data, task_name, rng, ig_steps=20, exp_epochs=40):
    return {
        "Random": attr_random(mol_data, rng),
        "Grad×Input": attr_grad_x_input(model, mol_data, task_name),
        "IG": attr_integrated_gradients(model, mol_data, task_name, steps=ig_steps),
        "GNNExplainer": attr_gnn_explainer(model, mol_data, task_name, epochs=exp_epochs),
        "Ours": attr_ours_abraham_physics(model, mol_data, task_name),
    }


# ============================================================
# 3. Quantitative Evaluation
# ============================================================
def evaluate_quantitative_ames(models_by_seed, device, data_dir="data/",
                               max_mols=100, ig_steps=20, exp_epochs=40, seed=42):
    print("\n" + "=" * 72)
    print("Starting quantitative evaluation (AMES test set positives): Panel a (ROC-AUC) & Panel b (Prediction Drop)")
    print("=" * 72)

    group = admet_group(path=data_dir)
    test_df = group.get("ames")["test"]
    pos_df = test_df[test_df["Y"] == 1].reset_index(drop=True)

    prepared = []
    for idx, row in pos_df.iterrows():
        mol_data = process_smiles(row["Drug"], device, seed=seed)
        if mol_data is None:
            continue
        y_atom = get_toxicophore_atom_labels(mol_data["mol_exact"])
        if y_atom.sum() == 0 or y_atom.sum() == len(y_atom):
            continue
        mol_data["y_atom"] = y_atom
        mol_data["name"] = str(row.get("Drug_ID", f"AMES_{idx}"))
        prepared.append(mol_data)
        if max_mols is not None and len(prepared) >= max_mols:
            break

    if not prepared:
        raise RuntimeError("No AMES test molecules with toxicophore substructures found for ROC-AUC calculation!")
    print(f"   Filtered {len(prepared)} AMES positive test molecules with mutagenic alert substructures.")

    auc_records = []
    drop_records = []

    for s_id, model in models_by_seed.items():
        rng = np.random.default_rng(seed + int(s_id) * 100)
        per_method_aucs = {m: [] for m in METHODS}
        per_method_drops = {m: {k: [] for k in REMOVAL_KS} for m in METHODS}

        for mol_data in tqdm(prepared, desc=f"   [Seed {s_id}] Evaluating", leave=False):
            y_atom = mol_data["y_atom"]
            n = mol_data["num_atoms"]

            with torch.no_grad():
                orig_logit = forward_model(model, mol_data)["preds"]["ames"].flatten()[0]
                orig_prob = float(torch.sigmoid(orig_logit).item())

            att_dict = compute_all_five_methods(
                model, mol_data, "ames", rng, ig_steps=ig_steps, exp_epochs=exp_epochs
            )

            for m_name in METHODS:
                scores = att_dict[m_name]
                try:
                    per_method_aucs[m_name].append(float(roc_auc_score(y_atom, scores)))
                except Exception:
                    pass

                ranked_desc = np.argsort(scores)[::-1]
                for k in REMOVAL_KS:
                    if k == 0:
                        per_method_drops[m_name][k].append(0.0)
                        continue
                    n_remove = max(1, int(np.ceil(n * k / 100.0)))
                    # Retain at least 2 atoms to keep 3D pairwise distance stable
                    n_remove = min(n_remove, max(1, n - 2))
                    rm_idx = ranked_desc[:n_remove]
                    with torch.no_grad():
                        af_m, co_m, ei_m, ea_m, bt_m = remove_atoms_subgraph(mol_data, rm_idx)
                        pert_logit = forward_model(
                            model, mol_data,
                            atom_feats_override=af_m,
                            coords_override=co_m,
                            edge_index_override=ei_m,
                            edge_attr_override=ea_m,
                            batch_override=bt_m,
                        )["preds"]["ames"].flatten()[0]
                        pert_prob = float(torch.sigmoid(pert_logit).item())
                    per_method_drops[m_name][k].append(orig_prob - pert_prob)

        for m_name in METHODS:
            auc_records.append({
                "seed": s_id,
                "method": m_name,
                "roc_auc": float(np.mean(per_method_aucs[m_name])),
                "n_mols": len(per_method_aucs[m_name]),
            })
            for k in REMOVAL_KS:
                drop_records.append({
                    "seed": s_id,
                    "method": m_name,
                    "top_k_pct": k,
                    "prediction_drop": float(np.mean(per_method_drops[m_name][k])),
                })

    return pd.DataFrame(auc_records), pd.DataFrame(drop_records)


# ============================================================
# 4. Qualitative Case Rendering
# ============================================================
def get_top_percent_rank_normalized(scores, percent=0.25):
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    out = np.zeros(n, dtype=np.float64)
    pos_idx = np.where(scores > 1e-8)[0]
    if len(pos_idx) == 0:
        pos_idx = np.arange(n)
    k = max(1, min(len(pos_idx), int(np.ceil(n * percent))))
    order = pos_idx[np.argsort(scores[pos_idx])[-k:]]
    for rank_i, atom_i in enumerate(order):
        out[atom_i] = 1.0 if k == 1 else (0.30 + 0.70 * rank_i / (k - 1))
    return out


def render_molecule_heatmap(mol_draw, scores, cmap, width=520, height=340, top_pct=0.25):
    norm_w = get_top_percent_rank_normalized(scores, percent=top_pct)
    atom_colors, atom_radii = {}, {}
    for i, w in enumerate(norm_w):
        if w > 0:
            rgba = cmap(float(w))
            atom_colors[i] = (rgba[0], rgba[1], rgba[2], 0.85)
            atom_radii[i] = 0.45

    d2d = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = d2d.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.08
    d2d.DrawMolecule(
        mol_draw,
        highlightAtoms=list(atom_colors.keys()),
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
    )
    d2d.FinishDrawing()
    return Image.open(io.BytesIO(d2d.GetDrawingText()))


def build_panel_c_images(device, save_dir="result_review", seed=1, fold=1, exp_epochs=40):
    print("\n" + "=" * 72)
    print("Generating Panel c cross-task atom attribution grid (AMES / DILI / BBB: Ours vs GNNExplainer)")
    print("=" * 72)

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "toxic_orange", ["#FFF7BC", "#FEC44F", "#FE9929", "#EC7014"]
    )
    panel_c_data = []

    for display_task, task_key, mol_list in CASE_MOLECULES:
        print(f"   Loading {display_task} ({task_key}) weights...")
        model = load_mfef_model(task_key, device, seed=seed, fold=fold, save_dir=save_dir)
        task_entries = []
        for mol_title, smi in mol_list:
            mol_data = process_smiles(smi, device, seed=42)
            if mol_data is None:
                task_entries.append((mol_title, None, None))
                continue
            s_ours = attr_ours_abraham_physics(model, mol_data, task_key)
            s_gnne = attr_gnn_explainer(model, mol_data, task_key, epochs=exp_epochs)
            img_ours = render_molecule_heatmap(mol_data["mol_draw"], s_ours, cmap)
            img_gnne = render_molecule_heatmap(mol_data["mol_draw"], s_gnne, cmap)
            task_entries.append((mol_title, img_ours, img_gnne))
        panel_c_data.append((display_task, task_entries))
    return panel_c_data, cmap


# ============================================================
# 5. Complete Figure Generation
# ============================================================
def plot_complete_figure(auc_df, drop_df, panel_c_data, cmap_c, out_dir, with_text=True):
    fig = plt.figure(figsize=(11.5, 14.5), facecolor="white")

    # Top row spacing
    gs_top = gridspec.GridSpec(
        1, 2, left=0.11, right=0.79, top=0.94, bottom=0.73, wspace=0.35
    )
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])

    # ---------- Panel a: Faithfulness (ROC-AUC) ----------
    auc_summary = auc_df.groupby("method")["roc_auc"].agg(["mean", "std"]).reindex(METHODS)
    means = auc_summary["mean"].to_numpy(dtype=float)
    sds = auc_summary["std"].fillna(0.0).to_numpy(dtype=float)
    x = np.arange(len(METHODS))
    bar_colors = [METHOD_STYLE[m]["color"] for m in METHODS]

    ax_a.axhline(0.5, color="#888888", ls="--", lw=1.0, zorder=1)
    ax_a.grid(axis="y", ls="--", alpha=0.35, color="#B0B0B0", zorder=0)
    ax_a.bar(
        x, means, yerr=sds, capsize=3.5, width=0.68,
        color=bar_colors, edgecolor="#333333", linewidth=0.9,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"}, zorder=3,
    )
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xticks(x)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    if with_text:
        for xi, mv, sv in zip(x, means, sds):
            ax_a.text(xi, min(1.01, mv + sv + 0.025), f"{mv:.2f}",
                      ha="center", va="bottom", fontsize=9, fontweight="bold", color="#222222")
        ax_a.set_xticklabels(METHODS, rotation=38, ha="right", fontsize=10)
        ax_a.set_ylabel("Faithfulness (ROC-AUC)", fontsize=11, fontweight="semibold")
        fig.text(0.04, 0.96, "a", fontsize=14, fontweight="bold")
    else:
        ax_a.set_xticklabels([])
        ax_a.set_yticklabels([])

    # ---------- Panel b: Prediction Drop ----------
    drop_summary = drop_df.groupby(["method", "top_k_pct"])["prediction_drop"].mean().unstack("top_k_pct")
    ax_b.grid(True, ls="--", alpha=0.40, color="#B0B0B0", zorder=0)
    for m_name in METHODS:
        st = METHOD_STYLE[m_name]
        ys = [float(drop_summary.loc[m_name, k]) for k in REMOVAL_KS]
        ax_b.plot(
            REMOVAL_KS, ys,
            label=m_name, color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=1.8 if m_name == "Ours" else 1.4,
            markersize=6.0 if m_name == "Ours" else 5.2, zorder=4 if m_name == "Ours" else 3,
        )

    ax_b.set_xlim(-2, 42)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    if with_text:
        ax_b.set_xlabel("Top-k% Attributed Atoms Removed", fontsize=11, fontweight="semibold")
        ax_b.set_ylabel("Prediction Drop", fontsize=11, fontweight="semibold")
        ax_b.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1.02),
            frameon=False, fontsize=9.5, handlelength=1.4, labelspacing=0.35,
        )
        fig.text(0.45, 0.96, "b", fontsize=14, fontweight="bold")
    else:
        ax_b.set_xticklabels([])
        ax_b.set_yticklabels([])

    # ---------- Panel c Top Colorbar ----------
    ax_cb = fig.add_axes([0.62, 0.625, 0.31, 0.018])
    grad = np.linspace(1.0, 0.0, 256).reshape(1, -1)
    ax_cb.imshow(grad, aspect="auto", cmap=cmap_c)
    ax_cb.set_xticks([])
    ax_cb.set_yticks([])
    for s in ax_cb.spines.values():
        s.set_edgecolor("#CCCCCC")
        s.set_linewidth(0.7)
    if with_text:
        fig.text(0.04, 0.665, "c", fontsize=14, fontweight="bold")
        fig.text(0.612, 0.634, "Toxic\nContribution", ha="right", va="center",
                 fontsize=9.5, fontweight="bold")
        fig.text(0.62, 0.648, "High", ha="left", va="bottom", fontsize=9)
        fig.text(0.93, 0.648, "Low", ha="right", va="bottom", fontsize=9)

    # ---------- Panel c: 3 Tasks Block ----------
    block_tops = [0.612, 0.417, 0.222]
    block_height = 0.184
    left_margin = 0.06
    right_margin = 0.94

    for b_idx, (display_task, entries) in enumerate(panel_c_data):
        y_top = block_tops[b_idx]
        y_bot = y_top - block_height

        gs_blk = gridspec.GridSpec(
            3, 6,
            left=left_margin, right=right_margin,
            top=y_top, bottom=y_bot,
            width_ratios=[0.28, 0.34, 1.0, 1.0, 1.0, 1.0],
            height_ratios=[0.24, 1.0, 1.0],
            wspace=0.0, hspace=0.0,
        )

        ax_task = fig.add_subplot(gs_blk[:, 0])
        ax_task.set_xticks([])
        ax_task.set_yticks([])
        for s in ax_task.spines.values():
            s.set_edgecolor("#111111")
            s.set_linewidth(1.1)
        if with_text:
            ax_task.text(0.5, 0.5, display_task, rotation=90, ha="center", va="center",
                         fontsize=11, fontweight="bold")

        for r_i, r_label in [(0, ""), (1, "Ours"), (2, "GNN-\nExplainer")]:
            ax_rl = fig.add_subplot(gs_blk[r_i, 1])
            ax_rl.set_xticks([])
            ax_rl.set_yticks([])
            for s in ax_rl.spines.values():
                s.set_edgecolor("#111111")
                s.set_linewidth(0.9)
            if with_text and r_label:
                ax_rl.text(0.5, 0.5, r_label, rotation=90, ha="center", va="center",
                           fontsize=9.5, fontweight="semibold")

        for c_i in range(4):
            mol_title, img_ours, img_gnne = entries[c_i]
            ax_t = fig.add_subplot(gs_blk[0, c_i + 2])
            ax_t.set_xticks([])
            ax_t.set_yticks([])
            for s in ax_t.spines.values():
                s.set_edgecolor("#111111")
                s.set_linewidth(0.9)
            if with_text:
                ax_t.text(0.5, 0.5, mol_title, ha="center", va="center",
                          fontsize=9.2, fontweight="bold")

            for r_i, img in [(1, img_ours), (2, img_gnne)]:
                ax_m = fig.add_subplot(gs_blk[r_i, c_i + 2])
                ax_m.set_xticks([])
                ax_m.set_yticks([])
                for s in ax_m.spines.values():
                    s.set_edgecolor("#111111")
                    s.set_linewidth(0.9)
                if img is not None:
                    ax_m.imshow(img)
                    ax_m.set_aspect("equal")

    suffix = "" if with_text else "_NoText"
    for ext in ("png", "pdf"):
        out_path = Path(out_dir) / f"Figure_Explainability_Comparison{suffix}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   Saved: Figure_Explainability_Comparison{suffix}.png / .pdf")


# ============================================================
# 6. Main Entry Point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Independent Explainability Benchmark (GNN-ASE)")
    parser.add_argument("--data_dir", type=str, default="data/")
    parser.add_argument("--save_dir", type=str, default="result_review")
    parser.add_argument("--out_dir", type=str, default="explainability_benchmark_output")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                        help="Seeds for Panel a/b mean and error bars")
    parser.add_argument("--fold", type=int, default=1, help="Fold index to use")
    parser.add_argument("--max_mols", type=int, default=100,
                        help="Max AMES positive molecules for quantitative evaluation (0 for all)")
    parser.add_argument("--ig_steps", type=int, default=20)
    parser.add_argument("--exp_epochs", type=int, default=40)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(getattr(cfg.TrainingConfig, "DEVICE",
                                  "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Running Independent Explainability Benchmark on {device}")

    ames_models = {}
    for s in args.seeds:
        try:
            ames_models[s] = load_mfef_model("ames", device, seed=s, fold=args.fold, save_dir=args.save_dir)
        except FileNotFoundError as e:
            print(f"   Skipping seed={s}: {e}")
    if not ames_models:
        raise RuntimeError(f"No weights found in {args.save_dir}/ames/!")
    print(f"   Successfully loaded {len(ames_models)} AMES seed models: seeds={sorted(ames_models.keys())}")

    max_mols = None if args.max_mols <= 0 else args.max_mols
    auc_df, drop_df = evaluate_quantitative_ames(
        ames_models, device,
        data_dir=args.data_dir,
        max_mols=max_mols,
        ig_steps=args.ig_steps,
        exp_epochs=args.exp_epochs,
    )

    auc_df.to_csv(out_dir / "explainability_faithfulness_auc.csv", index=False)
    drop_df.to_csv(out_dir / "explainability_prediction_drop.csv", index=False)

    print("\n=== Panel a: Faithfulness (ROC-AUC) Summary ===")
    print(auc_df.groupby("method")["roc_auc"].agg(["mean", "std"]).reindex(METHODS).round(4))
    print("\n=== Panel b: Prediction Drop Summary ===")
    print(drop_df.groupby(["method", "top_k_pct"])["prediction_drop"].mean().unstack("top_k_pct").reindex(METHODS).round(4))

    panel_c_data, cmap_c = build_panel_c_images(
        device, save_dir=args.save_dir,
        seed=sorted(ames_models.keys())[0], fold=args.fold, exp_epochs=args.exp_epochs,
    )

    plot_complete_figure(auc_df, drop_df, panel_c_data, cmap_c, out_dir, with_text=True)
    plot_complete_figure(auc_df, drop_df, panel_c_data, cmap_c, out_dir, with_text=False)
    print(f"\nAll quantitative tables and 3-panel figures output to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

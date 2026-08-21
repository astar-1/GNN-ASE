# model.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from painn_encoder import PaiNNEncoder
except ImportError:
    PaiNNEncoder = None

try:
    from conv_layer import GnnNode
except ImportError:
    print("[Error] conv_layer.py not found. GIN will fail.")
    GnnNode = None

try:
    from config import CAUSAL_PATHS, get_task_params
except ImportError:
    CAUSAL_PATHS = []
    get_task_params = lambda x: {'head_depth': 2}

class GlobalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate_nn = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask=None):
        attn_logits = self.gate_nn(x)
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        attn_weights = F.softmax(attn_logits, dim=1)
        return (x * attn_weights).sum(dim=1)

class EnvironmentInteractionLayer(nn.Module):
    def __init__(self, hidden_dim, num_environments):
        super().__init__()
        self.env_interaction = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, env_embeddings):
        env_emb_batch = env_embeddings.unsqueeze(0)
        attn_out, _ = self.env_interaction(env_emb_batch, env_emb_batch, env_emb_batch)
        return self.norm(env_embeddings + attn_out.squeeze(0))

# ==================== Physics Engine Components ====================
class PropertySpecificCrossAttention(nn.Module):
    def __init__(self, hidden_dim, n_properties=5, dropout=0.1):
        super().__init__()
        self.n_properties = n_properties
        self.property_queries = nn.Parameter(torch.randn(n_properties, hidden_dim))
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5
        self.property_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.property_queries)
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)

    def forward(self, node_feats, mask=None):
        B, N, D = node_feats.shape
        if mask is None:
            mask = torch.ones(B, N, dtype=torch.bool, device=node_feats.device)
        keys = self.key_proj(node_feats)
        values = self.value_proj(node_feats)
        queries = self.property_queries.unsqueeze(0)  # (1, n_props, D)
        attn_scores = torch.matmul(queries, keys.transpose(1, 2)) * self.scale  # (B, n_props, N)
        attn_scores = attn_scores.masked_fill(~mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        agg = torch.matmul(attn_weights, values)  # (B, n_props, D)
        props = self.property_mlp(agg).squeeze(-1)  # (B, n_props)
        # The first descriptor E allows negative values, the remaining four use Softplus to ensure non-negativity
        props = torch.cat([props[:, 0:1], F.softplus(props[:, 1:])], dim=1)
        return props

class AbrahamTransferCoefficient(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        input_dim = hidden_dim + hidden_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6)
        )

    def forward(self, env_emb_i, env_emb_j):
        x = torch.cat([env_emb_i, env_emb_j], dim=-1)
        coeffs = self.net(x)
        return coeffs

class TransferEnergyMatrix(nn.Module):
    def __init__(self, hidden_dim, num_environments, dropout=0.1):
        super().__init__()
        self.num_envs = num_environments
        self.coefficient_net = AbrahamTransferCoefficient(hidden_dim, dropout)

    def forward(self, static_desc, env_embeddings):
        B = static_desc.shape[0]
        device = static_desc.device
        N = self.num_envs

        # Expand descriptor vector [1, desc1,...,desc5] to dimension 6
        desc_with_one = torch.cat([torch.ones_like(static_desc[:, :1]), static_desc], dim=-1)  # (B, 6)
        # Expand to (B, N, N, 6)
        desc_exp = desc_with_one.unsqueeze(1).unsqueeze(2).expand(-1, N, N, -1)

        # Calculate coefficient matrix between environment pairs (N, N, 6)
        env = env_embeddings  # (N, hidden_dim)
        env_i = env.unsqueeze(1).expand(-1, N, -1)  # (N, N, hidden_dim)
        env_j = env.unsqueeze(0).expand(N, -1, -1)  # (N, N, hidden_dim)
        env_i_flat = env_i.reshape(N * N, -1)
        env_j_flat = env_j.reshape(N * N, -1)
        coeffs = self.coefficient_net(env_i_flat, env_j_flat)  # (N*N, 6)
        coeffs = coeffs.reshape(N, N, 6).unsqueeze(0)  # (1, N, N, 6)
        coeffs = coeffs.expand(B, -1, -1, -1)  # (B, N, N, 6)

        # Calculate raw transfer energy (not anti-symmetrized)
        transfer_energy = (coeffs * desc_exp).sum(dim=-1)  # (B, N, N)
        # Force anti-symmetry: M_{i,j} = -M_{j,i}
        transfer_energy = 0.5 * (transfer_energy - transfer_energy.transpose(1, 2))
        # Set diagonal to zero
        diag_mask = torch.eye(N, device=device).bool()
        transfer_energy = transfer_energy.masked_fill(diag_mask.unsqueeze(0), 0.0)
        return transfer_energy

class AbrahamSolvationLayer(nn.Module):
    def __init__(self, hidden_dim, num_environments):
        super().__init__()
        # Use cross-attention to generate descriptors from fused node features (2D+3D)
        self.prop_attn = PropertySpecificCrossAttention(
            hidden_dim,
            n_properties=5,
            dropout=0.1
        )
        self.transfer_energy = TransferEnergyMatrix(hidden_dim, num_environments, dropout=0.1)

    def forward(self, global_feat, mol_context_feat, target_env_emb,
                fused_node_feats_padded, node_mask, env_embeddings):
        static_desc = self.prop_attn(fused_node_feats_padded, mask=node_mask)  # (B,5)
        transfer_matrix = self.transfer_energy(static_desc, env_embeddings)
        dummy_energy = torch.zeros(global_feat.shape[0], device=global_feat.device)
        return dummy_energy, static_desc, transfer_matrix

# ==================== Gated Prediction Head ====================
class GatedMFEFHybridHead(nn.Module):
    def __init__(self, feature_dim, desc_dim, env_dim, hidden_dim, dropout=0.5, head_depth=2):
        super().__init__()
        # Data stream (based only on global features)
        data_layers = []
        in_dim = feature_dim
        for _ in range(max(1, head_depth - 1)):
            data_layers.extend([
                nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                nn.SiLU(), nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        data_layers.append(nn.Linear(in_dim, 1))
        self.data_stream = nn.Sequential(*data_layers)

        # Gating network: input global features + descriptors + two environment embeddings
        gate_input_dim = feature_dim + desc_dim + env_dim + env_dim
        self.gate_net = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, global_feat, description, env_emb_a, env_emb_b, energy_diff):
        residual = self.data_stream(global_feat).squeeze(-1)
        gate_input = torch.cat([global_feat, description, env_emb_a, env_emb_b], dim=-1)
        alpha = self.gate_net(gate_input).squeeze(-1)
        pred = alpha * residual + (1 - alpha) * energy_diff
        return pred

# ==================== E3GNN Encoder ====================
class E3GNNLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.coord_mlp = nn.Sequential(nn.Linear(hidden_dim, 1, bias=False), nn.Tanh())
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, h, x, mask=None):
        B, N, D = h.shape
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        dist = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + 1e-8)

        raw_msg_input = torch.cat([
            h.unsqueeze(2).expand(-1, -1, N, -1),
            h.unsqueeze(1).expand(-1, N, -1, -1),
            dist
        ], dim=-1)
        msg = self.message_mlp(raw_msg_input)

        if mask is not None:
            valid_mask = mask.unsqueeze(1).unsqueeze(-1)
            msg = msg * valid_mask.float()
            num_valid = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
            agg_msg = msg.sum(dim=2) / num_valid
        else:
            agg_msg = msg.mean(dim=2)

        coord_weight = self.coord_mlp(msg)
        if mask is not None:
            coord_weight = coord_weight * valid_mask.float()
            update_vec = (diff * coord_weight).sum(dim=2) / num_valid
        else:
            update_vec = (diff * coord_weight).mean(dim=2)

        x_new = x + update_vec
        h_new = h + self.node_mlp(torch.cat([h, agg_msg], dim=-1))

        if mask is not None:
            h_new = h_new * mask.unsqueeze(-1).float()
            x_new = x_new * mask.unsqueeze(-1).float()
        return h_new, x_new

class MolecularEncoder_E3Equivariant(nn.Module):
    def __init__(self, num_atom_features, hidden_dim, num_layers=4):
        super().__init__()
        self.atom_embedding = nn.Linear(num_atom_features, hidden_dim)
        self.layers = nn.ModuleList([E3GNNLayer(hidden_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.pooling = GlobalAttentionPooling(hidden_dim)

    def forward(self, atom_features, coordinates, return_nodes=False):
        mask = (atom_features.abs().sum(dim=-1) > 1e-5)
        h = self.atom_embedding(atom_features) * mask.unsqueeze(-1).float()
        x = coordinates
        for layer in self.layers:
            h, x = layer(h, x, mask=mask)
        h = self.final_norm(h) * mask.unsqueeze(-1).float()
        graph_feat = self.pooling(h, mask=mask)
        if return_nodes:
            return graph_feat, h
        return graph_feat

# ==================== Main Model MFEFModel ====================
class MFEFModel(nn.Module):
    def __init__(self, num_atom_features, hidden_dim, num_layers, num_environments,
                 task_to_env_map, task_types, encoder_type='E3GNN', dropout=0.5):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        self.task_to_env_map = task_to_env_map
        self.task_names = sorted(list(task_to_env_map.keys()))
        self.num_envs = num_environments

        self.task_log_vars = nn.ParameterDict(
            {t: nn.Parameter(torch.ones(1) * -0.5) for t in self.task_names}
        )

        if encoder_type == 'PaiNN':
            if PaiNNEncoder is None:
                raise ImportError("PaiNNEncoder not available.")
            class PaiNNConfig:
                IN_FEAT = num_atom_features
                HIDDEN_DIM = hidden_dim
                NUM_LAYERS = num_layers
            self.encoder_3d = PaiNNEncoder(PaiNNConfig)
            self.pooling_3d = GlobalAttentionPooling(hidden_dim)
        elif encoder_type == 'E3GNN':
            self.encoder_3d = MolecularEncoder_E3Equivariant(num_atom_features, hidden_dim, num_layers)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.encoder_2d = GnnNode(num_layer=num_layers, emb_dim=hidden_dim, edge_dim=6,
                                  input_atom_dim=num_atom_features, drop_ratio=dropout)
        self.encoder_1d = nn.Sequential(
            nn.Linear(210, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(dropout * 0.5), nn.Linear(512, hidden_dim), nn.ReLU()
        )

        # 1D+2D fusion
        self.modal_weights = nn.Parameter(torch.ones(2))
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Dropout(0.4),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )

        self.environment_embeddings = nn.Parameter(torch.randn(num_environments, hidden_dim))
        self.env_interaction = EnvironmentInteractionLayer(hidden_dim, num_environments)
        self.external_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)

        # Physics engine (uses cross-attention to process fused node features)
        self.abraham_engine = AbrahamSolvationLayer(hidden_dim, num_environments)

        # Energy scaling network
        self.energy_scaler = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()
        )

        # Prediction heads
        self.heads = nn.ModuleList()
        self.head_map = {name: i for i, name in enumerate(self.task_names)}
        for task_name in self.task_names:
            task_cfg = get_task_params(task_name)
            self.heads.append(
                GatedMFEFHybridHead(
                    feature_dim=hidden_dim,
                    desc_dim=5,
                    env_dim=hidden_dim,
                    hidden_dim=task_cfg.get('hidden_dim', hidden_dim),
                    dropout=dropout,
                    head_depth=task_cfg.get('head_depth', 2)
                )
            )

    def forward(self, three_d_data, gin_data, fp_data=None):
        x_3d, coords_3d = three_d_data
        gin_x, gin_edge_index, gin_edge_attr, gin_batch = gin_data

        # 3D encoder (returns pooled graph features and node features)
        if self.encoder_type == 'PaiNN':
            node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)
            # PaiNN returns node features, but shapes need to be adjusted...
            # For simplicity, we use the unified logic below, actual adaptation may be needed
            # Since PaiNN might not implement return_nodes... we process safely here
            if isinstance(node_feats_3d, tuple):
                _, node_feats_3d = node_feats_3d
            # If PaiNN returns (B, D) we cannot get nodes, but ignore it here
        elif self.encoder_type == 'E3GNN':
            graph_feat_3d, node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)
        else:
            raise ValueError(f"Unsupported encoder type: {self.encoder_type}")

        # 2D encoder: inject 3D node features, returns global graph feature, fused node features, batch
        global_feat_2d, node_feats_2d, node_batch = self.encoder_2d(
            gin_x, gin_edge_index, gin_edge_attr, gin_batch, feat_3d=node_feats_3d
        )
        # node_feats_2d is flattened (total_nodes, H)
        # We need to pad it to (B, N_max, H) for cross-attention input
        B, N_max, _ = x_3d.shape  # N_max is the max number of atoms in the batch
        device = x_3d.device
        fused_node_padded = torch.zeros(B, N_max, self.hidden_dim, device=device)
        for b in range(B):
            mask_b = (node_batch == b)
            if mask_b.any():
                num_atoms = mask_b.sum().item()
                # The first num_atoms nodes belong to this batch, pad in order
                indices = torch.nonzero(mask_b, as_tuple=True)[0]  # Get indices of these nodes in node_feats_2d
                # Since the order matches node_batch, take these rows directly
                fused_node_padded[b, :num_atoms] = node_feats_2d[indices]
        # Node mask is consistent with 3D mask (since atom counts match)
        node_mask = (x_3d.abs().sum(dim=-1) > 1e-5)

        # 1D encoder
        if fp_data is not None:
            global_feat_1d = self.encoder_1d(fp_data)
        else:
            global_feat_1d = torch.zeros_like(global_feat_2d)

        # 2D + 1D fusion
        w = F.softmax(self.modal_weights, dim=0)
        global_feat = self.fusion_layer(
            torch.cat([global_feat_2d, global_feat_1d], dim=-1)
        ) + (w[0] * global_feat_2d + w[1] * global_feat_1d)

        # Environment interaction
        env_embs_updated = self.env_interaction(self.environment_embeddings)
        context, _ = self.external_attention(
            global_feat.unsqueeze(1),
            env_embs_updated.unsqueeze(0).expand(global_feat.shape[0], -1, -1),
            env_embs_updated.unsqueeze(0).expand(global_feat.shape[0], -1, -1)
        )
        mol_context_feat = global_feat + context.squeeze(1)

        # Physics engine (uses fused node features)
        dummy_energy, static_descriptors, transfer_matrix = self.abraham_engine(
            global_feat, mol_context_feat, None,
            fused_node_padded,   # Pass fused node features
            node_mask,
            self.environment_embeddings
        )

        # Energy scaling factors
        energy_scales = self.energy_scaler(mol_context_feat).squeeze(-1)  # (B,)

        # Prediction heads
        predictions = {}
        env_emb_batch = env_embs_updated.unsqueeze(0).expand(global_feat.shape[0], -1, -1)
        for task_name in self.task_names:
            env_a, env_b = self.task_to_env_map[task_name]
            energy_diff = transfer_matrix[:, env_a, env_b]
            energy_diff_scaled = energy_diff * energy_scales
            env_emb_a = env_emb_batch[:, env_a, :]
            env_emb_b = env_emb_batch[:, env_b, :]
            predictions[task_name] = self.heads[self.head_map[task_name]](
                mol_context_feat,
                static_descriptors,
                env_emb_a,
                env_emb_b,
                energy_diff_scaled
            )

        return {
            'preds': predictions,
            'mol_feat': mol_context_feat,
            'static_descriptors': static_descriptors,
            'transfer_matrix': transfer_matrix,
            'energies': None,
            'descriptors': {i: static_descriptors for i in range(self.num_envs)},
            'extras': {},
            'energy_scales': energy_scales,
        }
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
    from config import get_task_params
except ImportError:
    get_task_params = lambda x: {'head_depth': 2}


# ==================== Basic Components ====================
class GlobalAttentionPooling(nn.Module):
    """Global attention pooling layer."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate_nn = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask=None):
        attn_logits = self.gate_nn(x)
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), -1e4)
        attn_weights = F.softmax(attn_logits, dim=1)
        return (x * attn_weights).sum(dim=1)


class EnvironmentInteractionLayer(nn.Module):
    """Environment embedding self-attention interaction layer."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.env_interaction = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, env_embeddings):
        env_emb_batch = env_embeddings.unsqueeze(0)
        attn_out, _ = self.env_interaction(env_emb_batch, env_emb_batch, env_emb_batch)
        return self.norm(env_embeddings + attn_out.squeeze(0))


# ==================== Physics Engine Components ====================
class PropertySpecificCrossAttention(nn.Module):
    """Extracts Abraham solute descriptors from fused node features via cross-attention."""
    def __init__(self, hidden_dim, n_properties=5, dropout=0.1):
        super().__init__()
        self.n_properties = n_properties
        self.property_queries = nn.Parameter(torch.randn(n_properties, hidden_dim))
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5
        self.property_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.property_queries)
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)

    def forward(self, node_feats, mask=None):
        B, N, _ = node_feats.shape
        if mask is None:
            mask = torch.ones(B, N, dtype=torch.bool, device=node_feats.device)

        keys = self.key_proj(node_feats)
        values = self.value_proj(node_feats)
        queries = self.property_queries.unsqueeze(0)  # (1, n_props, D)

        attn_scores = torch.matmul(queries, keys.transpose(1, 2)) * self.scale  # (B, n_props, N)
        attn_scores = attn_scores.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = F.softmax(attn_scores, dim=-1)

        agg = torch.matmul(attn_weights, values)  # (B, n_props, D)
        props = self.property_mlp(agg).squeeze(-1)  # (B, n_props)

        # The first descriptor E allows negative values; the other four use Softplus to ensure non-negativity.
        return torch.cat([props[:, 0:1], F.softplus(props[:, 1:])], dim=1)


class AbrahamTransferCoefficient(nn.Module):
    """Computes the 6-dimensional Abraham transfer coefficients between environment pair (i, j)."""
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),
        )

    def forward(self, env_emb_i, env_emb_j):
        return self.net(torch.cat([env_emb_i, env_emb_j], dim=-1))


class TransferEnergyMatrix(nn.Module):
    """Computes the anti-symmetric phase-transfer free energy matrix."""
    def __init__(self, hidden_dim, num_environments, dropout=0.1):
        super().__init__()
        self.num_envs = num_environments
        self.coefficient_net = AbrahamTransferCoefficient(hidden_dim, dropout)

    def forward(self, static_desc, env_embeddings):
        N = self.num_envs

        # Extend with a constant term to form a 6D descriptor vector: [1, E, S, A, B, V] -> (B, 6)
        desc_with_one = torch.cat([torch.ones_like(static_desc[:, :1]), static_desc], dim=-1)

        # Compute environment pair coefficient matrix (N, N, 6)
        env_i = env_embeddings.unsqueeze(1).expand(-1, N, -1).reshape(N * N, -1)
        env_j = env_embeddings.unsqueeze(0).expand(N, -1, -1).reshape(N * N, -1)
        coeffs = self.coefficient_net(env_i, env_j).view(N, N, 6)

        # Apply anti-symmetrization directly on the (N, N, 6) dimension (diagonal becomes zero automatically),
        # and compute the inner product in a single einsum step.
        coeffs_antisym = 0.5 * (coeffs - coeffs.transpose(0, 1))
        return torch.einsum('bd,ijd->bij', desc_with_one, coeffs_antisym)


class AbrahamSolvationLayer(nn.Module):
    """Abraham solvation physics engine layer."""
    def __init__(self, hidden_dim, num_environments):
        super().__init__()
        self.prop_attn = PropertySpecificCrossAttention(
            hidden_dim, n_properties=5, dropout=0.1
        )
        self.transfer_energy = TransferEnergyMatrix(
            hidden_dim, num_environments, dropout=0.1
        )

    def forward(self, fused_node_feats_padded, node_mask, env_embeddings):
        static_desc = self.prop_attn(fused_node_feats_padded, mask=node_mask)
        transfer_matrix = self.transfer_energy(static_desc, env_embeddings)
        return static_desc, transfer_matrix


# ==================== Gated Prediction Head ====================
class GatedMFEFHybridHead(nn.Module):
    """Adaptive gated fusion prediction head combining data-driven and physics streams."""
    def __init__(self, feature_dim, hidden_dim, dropout=0.5, head_depth=2):
        super().__init__()
        data_layers = []
        in_dim = feature_dim
        for _ in range(max(1, head_depth - 1)):
            data_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        data_layers.append(nn.Linear(in_dim, 1))
        self.data_stream = nn.Sequential(*data_layers)

        self.energy_scale = nn.Parameter(torch.tensor(1.0))
        self.fusion_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, global_feat, energy_diff):
        data_pred = self.data_stream(global_feat).squeeze(-1)
        phys_pred = self.energy_scale * energy_diff
        w = torch.sigmoid(self.fusion_logit)
        return w * data_pred + (1.0 - w) * phys_pred


# ==================== E3GNN 3D Encoder ====================
class E3GNNLayer(nn.Module):
    """E(3) equivariant graph neural network layer."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 1, bias=False),
            nn.Tanh(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h, x, mask=None):
        _, _, D = h.shape
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        dist = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + 1e-8)

        # Split the first linear layer weights to perform node-level projection at (B, N, D)
        # before broadcasting and summing, avoiding construction of large (B, N, N, 2D+1) tensors.
        first_linear = self.message_mlp[0]
        w_src = first_linear.weight[:, :D]
        w_dst = first_linear.weight[:, D:2 * D]
        w_dist = first_linear.weight[:, 2 * D:]

        msg_first = (
            F.linear(h, w_src, first_linear.bias).unsqueeze(2)
            + F.linear(h, w_dst).unsqueeze(1)
            + F.linear(dist, w_dist)
        )
        msg = self.message_mlp[2](self.message_mlp[1](msg_first))

        if mask is not None:
            valid_mask = mask.unsqueeze(1).unsqueeze(-1).float()
            msg = msg * valid_mask
            num_valid = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
            agg_msg = msg.sum(dim=2) / num_valid
            coord_weight = self.coord_mlp(msg) * valid_mask
            update_vec = (diff * coord_weight).sum(dim=2) / num_valid
        else:
            agg_msg = msg.mean(dim=2)
            coord_weight = self.coord_mlp(msg)
            update_vec = (diff * coord_weight).mean(dim=2)

        x_new = x + update_vec
        h_new = h + self.node_mlp(torch.cat([h, agg_msg], dim=-1))

        if mask is not None:
            node_mask = mask.unsqueeze(-1).float()
            h_new = h_new * node_mask
            x_new = x_new * node_mask
        return h_new, x_new


class MolecularEncoder_E3Equivariant(nn.Module):
    """3D molecular equivariant encoder."""
    def __init__(self, num_atom_features, hidden_dim, num_layers=4):
        super().__init__()
        self.atom_embedding = nn.Linear(num_atom_features, hidden_dim)
        self.layers = nn.ModuleList([E3GNNLayer(hidden_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        # Retain the pooling attribute for backward compatibility with existing checkpoint weights.
        self.pooling = GlobalAttentionPooling(hidden_dim)

    def forward(self, atom_features, coordinates, return_nodes=False):
        mask = atom_features.abs().sum(dim=-1) > 1e-5
        mask_f = mask.unsqueeze(-1).float()

        h = self.atom_embedding(atom_features) * mask_f
        x = coordinates
        for layer in self.layers:
            h, x = layer(h, x, mask=mask)
        h = self.final_norm(h) * mask_f

        if return_nodes:
            return h
        return self.pooling(h, mask=mask)


class GNN_ASE(nn.Module):
    def __init__(
        self,
        num_atom_features,
        hidden_dim,
        num_layers,
        num_environments,
        task_to_env_map,
        task_types=None,
        encoder_type='E3GNN',
        dropout=0.5,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        self.task_to_env_map = task_to_env_map
        self.task_names = sorted(list(task_to_env_map.keys()))
        self.num_envs = num_environments

        self.task_log_vars = nn.ParameterDict(
            {t: nn.Parameter(torch.ones(1) * -0.5) for t in self.task_names}
        )

        # 3D Encoder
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
            self.encoder_3d = MolecularEncoder_E3Equivariant(
                num_atom_features, hidden_dim, num_layers
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # 2D and 1D Encoders
        self.encoder_2d = GnnNode(
            num_layer=num_layers,
            emb_dim=hidden_dim,
            edge_dim=6,
            input_atom_dim=num_atom_features,
            drop_ratio=dropout,
        )
        self.encoder_1d = nn.Sequential(
            nn.Linear(210, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, hidden_dim),
            nn.ReLU(),
        )

        # 1D + 2D modality fusion
        self.modal_weights = nn.Parameter(torch.ones(2))
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Environment representation and interaction
        self.environment_embeddings = nn.Parameter(torch.randn(num_environments, hidden_dim))
        self.env_interaction = EnvironmentInteractionLayer(hidden_dim)
        self.external_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, batch_first=True
        )

        # Physics engine and energy scaling
        self.abraham_engine = AbrahamSolvationLayer(hidden_dim, num_environments)
        self.energy_scaler = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

        # Multi-task prediction heads
        self.heads = nn.ModuleList()
        self.head_map = {name: i for i, name in enumerate(self.task_names)}
        for task_name in self.task_names:
            task_cfg = get_task_params(task_name)
            self.heads.append(
                GatedMFEFHybridHead(
                    feature_dim=hidden_dim,
                    hidden_dim=task_cfg.get('hidden_dim', hidden_dim),
                    dropout=dropout,
                    head_depth=task_cfg.get('head_depth', 2),
                )
            )

    def forward(self, three_d_data, gin_data, fp_data=None):
        x_3d, coords_3d = three_d_data
        gin_x, gin_edge_index, gin_edge_attr, gin_batch = gin_data

        # 1. Extract 3D node features
        node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)
        if isinstance(node_feats_3d, tuple):
            _, node_feats_3d = node_feats_3d

        # 2. Inject 3D node features into the 2D encoder, extracting global graph features and fused node features
        global_feat_2d, node_feats_2d, _ = self.encoder_2d(
            gin_x, gin_edge_index, gin_edge_attr, gin_batch, feat_3d=node_feats_3d
        )

        # Map 2D fused node features back to 3D padded format (B, N_max, D) via a single masked scatter
        B, N_max, _ = x_3d.shape
        node_mask = x_3d.abs().sum(dim=-1) > 1e-5
        fused_node_padded = torch.zeros(
            B, N_max, self.hidden_dim, device=x_3d.device, dtype=node_feats_2d.dtype
        )
        fused_node_padded[node_mask] = node_feats_2d

        # 3. Extract 1D features and fuse with 2D global features
        global_feat_1d = (
            self.encoder_1d(fp_data) if fp_data is not None else torch.zeros_like(global_feat_2d)
        )
        w = F.softmax(self.modal_weights, dim=0)
        global_feat = self.fusion_layer(
            torch.cat([global_feat_2d, global_feat_1d], dim=-1)
        ) + (w[0] * global_feat_2d + w[1] * global_feat_1d)

        # 4. Environment self-attention interaction and molecule-environment cross-attention
        env_embs_updated = self.env_interaction(self.environment_embeddings)
        env_embs_expanded = env_embs_updated.unsqueeze(0).expand(B, -1, -1)
        context, _ = self.external_attention(
            global_feat.unsqueeze(1), env_embs_expanded, env_embs_expanded
        )
        mol_context_feat = global_feat + context.squeeze(1)

        # 5. Physics engine computes solute descriptors and phase-transfer energy matrix
        static_descriptors, transfer_matrix = self.abraham_engine(
            fused_node_padded, node_mask, env_embs_updated
        )
        energy_scales = self.energy_scaler(mol_context_feat).squeeze(-1)

        # 6. Multi-task gated prediction heads
        predictions = {}
        for task_name in self.task_names:
            env_a, env_b = self.task_to_env_map[task_name]
            energy_diff_scaled = transfer_matrix[:, env_a, env_b] * energy_scales
            predictions[task_name] = self.heads[self.head_map[task_name]](
                mol_context_feat, energy_diff_scaled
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
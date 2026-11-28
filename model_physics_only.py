# model_physics_only.py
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


class GlobalAttentionPooling(nn.Module):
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
    def __init__(self, hidden_dim, num_environments):
        super().__init__()
        self.env_interaction = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, env_embeddings):
        env_emb_batch = env_embeddings.unsqueeze(0)
        attn_out, _ = self.env_interaction(env_emb_batch, env_emb_batch, env_emb_batch)
        return self.norm(env_embeddings + attn_out.squeeze(0))


# ==================== 物理引擎核心组件 ====================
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
        queries = self.property_queries.unsqueeze(0)
        attn_scores = torch.matmul(queries, keys.transpose(1, 2)) * self.scale
        attn_scores = attn_scores.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = F.softmax(attn_scores, dim=-1)
        agg = torch.matmul(attn_weights, values)
        props = self.property_mlp(agg).squeeze(-1)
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
        return self.net(x)


class TransferEnergyMatrix(nn.Module):
    def __init__(self, hidden_dim, num_environments, dropout=0.1):
        super().__init__()
        self.num_envs = num_environments
        self.coefficient_net = AbrahamTransferCoefficient(hidden_dim, dropout)

    def forward(self, static_desc, env_embeddings):
        B = static_desc.shape[0]
        device = static_desc.device
        N = self.num_envs
        desc_with_one = torch.cat([torch.ones_like(static_desc[:, :1]), static_desc], dim=-1)
        desc_exp = desc_with_one.unsqueeze(1).unsqueeze(2).expand(-1, N, N, -1)
        env = env_embeddings
        env_i = env.unsqueeze(1).expand(-1, N, -1).reshape(N * N, -1)
        env_j = env.unsqueeze(0).expand(N, -1, -1).reshape(N * N, -1)
        coeffs = self.coefficient_net(env_i, env_j).reshape(N, N, 6).unsqueeze(0).expand(B, -1, -1, -1)
        transfer_energy = (coeffs * desc_exp).sum(dim=-1)
        transfer_energy = 0.5 * (transfer_energy - transfer_energy.transpose(1, 2))
        diag_mask = torch.eye(N, device=device).bool()
        transfer_energy = transfer_energy.masked_fill(diag_mask.unsqueeze(0), 0.0)
        return transfer_energy


class AbrahamSolvationLayer(nn.Module):
    def __init__(self, hidden_dim, num_environments):
        super().__init__()
        self.prop_attn = PropertySpecificCrossAttention(hidden_dim, n_properties=5, dropout=0.1)
        self.transfer_energy = TransferEnergyMatrix(hidden_dim, num_environments, dropout=0.1)

    def forward(self, global_feat, mol_context_feat, target_env_emb,
                fused_node_feats_padded, node_mask, env_embeddings):
        static_desc = self.prop_attn(fused_node_feats_padded, mask=node_mask)
        transfer_matrix = self.transfer_energy(static_desc, env_embeddings)
        return static_desc, transfer_matrix


# ==================== E3GNN 编码器 (保持不变) ====================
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
            h.unsqueeze(1).expand(-1, N, -1, -1), dist
        ], dim=-1)
        msg = self.message_mlp(raw_msg_input)
        if mask is not None:
            valid_mask = mask.unsqueeze(1).unsqueeze(-1)
            msg = msg * valid_mask.float()
            num_valid = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
            agg_msg = msg.sum(dim=2) / num_valid
            coord_weight = self.coord_mlp(msg) * valid_mask.float()
            update_vec = (diff * coord_weight).sum(dim=2) / num_valid
        else:
            agg_msg = msg.mean(dim=2)
            coord_weight = self.coord_mlp(msg)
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


# ==================== 极简纯物理读出头 ====================
class PhysicsOnlyHead(nn.Module):
    """
    终极纯粹：仅仅接受 5 个描述符和 1 个能量差作为输入。
    彻底阻断任何高维数据图特征 (global_feat) 的泄露。
    """

    def __init__(self, desc_dim=5, hidden_dim=128, dropout=0.5):
        super().__init__()
        physics_in_dim = 1 + desc_dim  # 1(能量) + 5(描述符) = 6维
        self.physics_stream = nn.Sequential(
            nn.Linear(physics_in_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, description, raw_energy_diff):
        physics_feature = torch.cat([raw_energy_diff.unsqueeze(-1), description], dim=-1)
        return self.physics_stream(physics_feature).squeeze(-1)


# ==================== 纯物理驱动主模型 ====================
class PhysicsOnlyModel(nn.Module):
    """
    纯物理消融模型 (Physics-Only Baseline)
    - 享有：3D+2D+1D 多模态底座。
    - 享有：所有任务的 Physics Loss（锚点损失、循环一致性）。
    - 享有：辅助任务共同打磨的物理描述符。
    - 彻底移除：数据驱动流 (Data Stream MLP) 和自适应门控 (Gate)。
    """

    def __init__(self, num_atom_features, hidden_dim, num_layers, num_environments,
                 task_to_env_map, task_types, encoder_type='E3GNN', dropout=0.5, **kwargs):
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
            if PaiNNEncoder is None: raise ImportError("PaiNNEncoder not available.")

            class PaiNNConfig:
                IN_FEAT = num_atom_features;
                HIDDEN_DIM = hidden_dim;
                NUM_LAYERS = num_layers

            self.encoder_3d = PaiNNEncoder(PaiNNConfig)
            self.pooling_3d = GlobalAttentionPooling(hidden_dim)
        elif encoder_type == 'E3GNN':
            self.encoder_3d = MolecularEncoder_E3Equivariant(num_atom_features, hidden_dim, num_layers)

        self.encoder_2d = GnnNode(num_layer=num_layers, emb_dim=hidden_dim, edge_dim=6,
                                  input_atom_dim=num_atom_features, drop_ratio=dropout)

        self.encoder_1d = nn.Sequential(
            nn.Linear(210, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(dropout * 0.5), nn.Linear(512, hidden_dim), nn.ReLU()
        )

        self.modal_weights = nn.Parameter(torch.ones(2))
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Dropout(0.4),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )

        self.environment_embeddings = nn.Parameter(torch.randn(num_environments, hidden_dim))
        self.env_interaction = EnvironmentInteractionLayer(hidden_dim, num_environments)
        self.external_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)

        # 物理引擎
        self.abraham_engine = AbrahamSolvationLayer(hidden_dim, num_environments)

        # 🚨 预测头：彻底砍掉 MLP 和门控，只用极简的物理预测头
        self.heads = nn.ModuleList()
        self.head_map = {name: i for i, name in enumerate(self.task_names)}

        for task_name in self.task_names:
            task_cfg = get_task_params(task_name)
            self.heads.append(
                PhysicsOnlyHead(
                    desc_dim=5,
                    hidden_dim=task_cfg.get('hidden_dim', hidden_dim),
                    dropout=dropout
                )
            )

    def forward(self, three_d_data, gin_data, fp_data=None):
        x_3d, coords_3d = three_d_data
        gin_x, gin_edge_index, gin_edge_attr, gin_batch = gin_data

        if self.encoder_type == 'PaiNN':
            node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)
            if isinstance(node_feats_3d, tuple): _, node_feats_3d = node_feats_3d
        elif self.encoder_type == 'E3GNN':
            graph_feat_3d, node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)

        global_feat_2d, node_feats_2d, node_batch = self.encoder_2d(
            gin_x, gin_edge_index, gin_edge_attr, gin_batch, feat_3d=node_feats_3d
        )

        B, N_max, _ = x_3d.shape
        device = x_3d.device
        fused_node_padded = torch.zeros(B, N_max, self.hidden_dim, device=device)
        for b in range(B):
            mask_b = (node_batch == b)
            if mask_b.any():
                num_atoms = mask_b.sum().item()
                indices = torch.nonzero(mask_b, as_tuple=True)[0]
                fused_node_padded[b, :num_atoms] = node_feats_2d[indices]
        node_mask = (x_3d.abs().sum(dim=-1) > 1e-5)

        global_feat_1d = self.encoder_1d(fp_data) if fp_data is not None else torch.zeros_like(global_feat_2d)

        w = F.softmax(self.modal_weights, dim=0)
        global_feat = self.fusion_layer(
            torch.cat([global_feat_2d, global_feat_1d], dim=-1)
        ) + (w[0] * global_feat_2d + w[1] * global_feat_1d)

        env_embs_updated = self.env_interaction(self.environment_embeddings)
        context, _ = self.external_attention(
            global_feat.unsqueeze(1),
            env_embs_updated.unsqueeze(0).expand(global_feat.shape[0], -1, -1),
            env_embs_updated.unsqueeze(0).expand(global_feat.shape[0], -1, -1)
        )
        mol_context_feat = global_feat + context.squeeze(1)

        # 运行物理引擎计算矩阵和描述符
        static_descriptors, transfer_matrix = self.abraham_engine(
            global_feat, mol_context_feat, None,
            fused_node_padded, node_mask, self.environment_embeddings
        )

        predictions = {}
        for task_name in self.task_names:
            env_a, env_b = self.task_to_env_map[task_name]
            raw_energy_diff = transfer_matrix[:, env_a, env_b]

            # 🚨 预测：只传能量和 5 维描述符，绝对物理纯净！
            predictions[task_name] = self.heads[self.head_map[task_name]](
                description=static_descriptors,
                raw_energy_diff=raw_energy_diff
            )

        return {
            'preds': predictions,
            'mol_feat': mol_context_feat,
            'static_descriptors': static_descriptors,  # 必须返回，供 utils 算 Anchor Loss
            'transfer_matrix': transfer_matrix,  # 必须返回，供 utils 算物理循环守恒 Loss
            'energies': None,
            'descriptors': {i: static_descriptors for i in range(self.num_envs)},
            'extras': {},
            'energy_scales': None,
        }
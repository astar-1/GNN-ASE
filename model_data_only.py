# model_data_only.py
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


# ==================== 纯净版预测头 (Vanilla MLP) ====================
class VanillaMLPHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout=0.5, head_depth=2):
        super().__init__()
        layers = []
        curr_dim = in_dim
        for _ in range(max(1, head_depth - 1)):
            layers.extend([
                nn.Linear(curr_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout)
            ])
            curr_dim = hidden_dim
        layers.append(nn.Linear(curr_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ==================== 消融专用：纯数据驱动主模型 ====================
class DataOnlyModel(nn.Module):
    """
    纯数据驱动消融模型 (Data-Only Baseline)
    - 享有：与满血版完全相同的 3D+2D+1D 多模态底座。
    - 享有：辅助任务共同训练的多任务学习(MTL)特征红利。
    - 彻底移除：Abraham物理方程、描述符生成、环境能量计算。
    - 彻底绝缘：Physics Loss 无法通过此模型计算（强制返回 None）。
    """

    def __init__(self, num_atom_features, hidden_dim, num_layers, num_environments,
                 task_to_env_map, task_types, encoder_type='E3GNN', dropout=0.5, **kwargs):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        self.task_names = sorted(list(task_to_env_map.keys()))

        # 为了兼容 uncertainty 训练机制
        self.task_log_vars = nn.ParameterDict(
            {t: nn.Parameter(torch.ones(1) * -0.5) for t in self.task_names}
        )

        # 1. 编码器系统 (与满血版完全一致)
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

        # 2. 预测头系统：纯正的黑盒 MLP，没有任何物理门控
        self.heads = nn.ModuleList()
        self.head_map = {name: i for i, name in enumerate(self.task_names)}

        for task_name in self.task_names:
            task_cfg = get_task_params(task_name)
            self.heads.append(
                VanillaMLPHead(
                    in_dim=hidden_dim,
                    hidden_dim=task_cfg.get('hidden_dim', hidden_dim),
                    dropout=dropout,
                    head_depth=task_cfg.get('head_depth', 2)
                )
            )

    def forward(self, three_d_data, gin_data, fp_data=None):
        # 1. 提取图特征
        x_3d, coords_3d = three_d_data
        gin_x, gin_edge_index, gin_edge_attr, gin_batch = gin_data

        if self.encoder_type == 'PaiNN':
            node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)
            if isinstance(node_feats_3d, tuple):
                _, node_feats_3d = node_feats_3d
        elif self.encoder_type == 'E3GNN':
            graph_feat_3d, node_feats_3d = self.encoder_3d(x_3d, coords_3d, return_nodes=True)

        global_feat_2d, _, _ = self.encoder_2d(
            gin_x, gin_edge_index, gin_edge_attr, gin_batch, feat_3d=node_feats_3d
        )

        if fp_data is not None:
            global_feat_1d = self.encoder_1d(fp_data)
        else:
            global_feat_1d = torch.zeros_like(global_feat_2d)

        w = F.softmax(self.modal_weights, dim=0)
        global_feat = self.fusion_layer(
            torch.cat([global_feat_2d, global_feat_1d], dim=-1)
        ) + (w[0] * global_feat_2d + w[1] * global_feat_1d)

        # 2. 纯数据流预测 (直接输入图特征到 MLP，没有任何物理干预)
        predictions = {}
        for task_name in self.task_names:
            predictions[task_name] = self.heads[self.head_map[task_name]](global_feat)

        # 3. 返回兼容字典 (物理相关的变量全部设为 None，完美避开 utils.py 的物理 Loss 计算)
        return {
            'preds': predictions,
            'mol_feat': global_feat,
            'static_descriptors': None,  # 截断物理属性预测
            'transfer_matrix': None,  # 截断物理能量转移
            'energies': None,
            'descriptors': None,
            'extras': {},
            'energy_scales': None,
        }
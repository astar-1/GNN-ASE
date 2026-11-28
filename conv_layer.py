import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

nn_act = nn.ReLU()
F_act = F.relu


class GinConv(MessagePassing):
    def __init__(self, emb_dim, edge_dim):
        super(GinConv, self).__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn_act,
            nn.Linear(2 * emb_dim, emb_dim)
        )
        self.eps = nn.Parameter(torch.Tensor([0]))
        self.edge_encoder = nn.Linear(edge_dim, emb_dim)

    def forward(self, x, edge_index, edge_attr):
        edge_embedding = self.edge_encoder(edge_attr)
        out = self.mlp((1 + self.eps) * x + self.propagate(edge_index, x=x, edge_attr=edge_embedding))
        return out

    def message(self, x_j, edge_attr):
        return F_act(x_j + edge_attr)

    def update(self, aggr_out):
        return aggr_out


class GnnNode(nn.Module):
    def __init__(self, num_layer, emb_dim, edge_dim, input_atom_dim, drop_ratio=0.5, residual=True):
        super(GnnNode, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.residual = residual
        self.emb_dim = emb_dim

        self.atom_encoder = nn.Linear(input_atom_dim, emb_dim)

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.fusion_gates = nn.ModuleList()

        for _ in range(num_layer):
            self.convs.append(GinConv(emb_dim, edge_dim))
            self.batch_norms.append(nn.BatchNorm1d(emb_dim))
            self.fusion_gates.append(
                nn.Sequential(
                    nn.Linear(emb_dim * 2, emb_dim),
                    nn.Sigmoid()
                )
            )

    def forward(self, x, edge_index, edge_attr, batch, feat_3d=None):
        h = self.atom_encoder(x)
        h_list = [h]

        # 处理 feat_3d 的维度：如果3维，则转换为 flat 形式
        if feat_3d is not None:
            if feat_3d.dim() == 3:
                B, N_max, D = feat_3d.shape
                device = feat_3d.device
                # 计算每个节点在其batch内的位置索引
                indices = torch.zeros_like(batch, dtype=torch.long, device=device)
                for b in range(B):
                    mask = (batch == b)
                    if mask.any():
                        num = mask.sum().item()
                        indices[mask] = torch.arange(num, device=device)
                feat_3d_flat = feat_3d[batch, indices, :]  # (N, D)
            else:
                feat_3d_flat = feat_3d
        else:
            feat_3d_flat = None

        for layer in range(self.num_layer):
            h = self.convs[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)

            if feat_3d_flat is not None:
                gate_input = torch.cat([h, feat_3d_flat], dim=-1)
                gate_weight = self.fusion_gates[layer](gate_input)
                h = gate_weight * h + (1 - gate_weight) * feat_3d_flat

            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F_act(h), self.drop_ratio, training=self.training)

            if self.residual:
                h = h + h_list[layer]
            h_list.append(h)

        node_representation = h_list[-1]
        graph_representation = global_mean_pool(node_representation, batch)
        return graph_representation, node_representation, batch

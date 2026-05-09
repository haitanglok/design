# ============================================================
# 修改文件：src/models/gcn.py
# 修改前问题：仅 2 层 GCN，无残差，BatchNorm 在节点级图任务中
#            会因 batch 维度不稳定而损害收敛。
# 修改后：3 层 GCN + 残差投影 + LayerNorm + 可配 Dropout。
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 3, dropout: float = 0.4,
                 use_residual: bool = True, use_layernorm: bool = True):
        super().__init__()
        assert num_layers >= 2
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual
        self.use_layernorm = use_layernorm

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # 第一层 in_dim -> hidden_dim
        self.convs.append(GCNConv(in_dim, hidden_dim, add_self_loops=True, normalize=True))
        self.norms.append(nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity())

        # 中间层
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True))
            self.norms.append(nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity())

        # 最后一层 hidden -> hidden（用于 embedding）
        self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True))
        self.norms.append(nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity())

        # 输入投影（用于残差对齐）
        self.input_proj = nn.Linear(in_dim, hidden_dim) if use_residual else None

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x, edge_index, return_embedding: bool = False):
        h_in = self.input_proj(x) if self.use_residual else None

        h = x
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)

            # 残差：从第 1 层开始（输入需投影）
            if self.use_residual and i == 0 and h_in is not None:
                h_new = h_new + h_in
            elif self.use_residual and i > 0:
                h_new = h_new + h  # hidden 维度一致
            h = h_new

        embedding = h
        logits = self.classifier(embedding)

        if return_embedding:
            return logits, embedding
        return logits

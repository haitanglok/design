# ============================================================
# 修改文件：src/models/gat.py
# 修改前问题：单头 GAT、无残差，对洗钱"中心节点"的注意力不足。
# 修改后：多头注意力 + 残差 + ELU 激活 + LayerNorm。
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 3, heads: int = 8, heads_out: int = 1,
                 dropout: float = 0.4, use_residual: bool = True,
                 use_layernorm: bool = True):
        super().__init__()
        assert num_layers >= 2
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # 第一层
        self.convs.append(GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=True))
        self.norms.append(nn.LayerNorm(hidden_dim * heads) if use_layernorm else nn.Identity())
        prev_dim = hidden_dim * heads

        # 中间层
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(prev_dim, hidden_dim, heads=heads, dropout=dropout, concat=True))
            self.norms.append(nn.LayerNorm(hidden_dim * heads) if use_layernorm else nn.Identity())
            prev_dim = hidden_dim * heads

        # 最后一层（输出 embedding 维度 = hidden_dim * heads_out）
        self.convs.append(GATConv(prev_dim, hidden_dim, heads=heads_out,
                                  dropout=dropout, concat=False))
        out_emb_dim = hidden_dim
        self.norms.append(nn.LayerNorm(out_emb_dim) if use_layernorm else nn.Identity())

        self.input_proj = nn.Linear(in_dim, hidden_dim * heads) if use_residual else None
        self.bridge_proj = nn.Linear(hidden_dim * heads, out_emb_dim) if use_residual else None

        self.classifier = nn.Sequential(
            nn.Linear(out_emb_dim, out_emb_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(out_emb_dim, out_dim),
        )

    def forward(self, x, edge_index, return_embedding: bool = False):
        h = x
        h_proj_in = self.input_proj(x) if self.use_residual else None

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.elu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)

            if self.use_residual:
                if i == 0 and h_proj_in is not None:
                    h_new = h_new + h_proj_in
                elif 0 < i < self.num_layers - 1:
                    h_new = h_new + h
                elif i == self.num_layers - 1 and self.bridge_proj is not None:
                    h_new = h_new + self.bridge_proj(h)
            h = h_new

        embedding = h
        logits = self.classifier(embedding)

        if return_embedding:
            return logits, embedding
        return logits

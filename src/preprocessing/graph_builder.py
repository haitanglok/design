# ============================================================
# 修改文件：src/preprocessing/graph_builder.py
# 简化版：仅使用原始 166 维特征 + 度特征（可选）
# 移除所有可能导致 val 过拟合的"邻居标签"类特征
# ============================================================

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def _degree_feats(edge_index, n_nodes):
    src, dst = edge_index[0], edge_index[1]
    in_deg = torch.zeros(n_nodes); out_deg = torch.zeros(n_nodes)
    in_deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
    out_deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float))
    return torch.stack([torch.log1p(in_deg), torch.log1p(out_deg)], dim=-1)


def build_graph(features_path, classes_path, edges_path, cfg):
    feats = pd.read_csv(features_path, header=None)
    classes = pd.read_csv(classes_path)
    edges = pd.read_csv(edges_path)

    feats.columns = ["txId", "time_step"] + [f"f{i}" for i in range(feats.shape[1] - 2)]
    label_map = {"1": 1, "2": 0, "unknown": -1}
    classes["label"] = classes["class"].astype(str).map(label_map).fillna(-1).astype(int)

    df = feats.merge(classes[["txId", "label"]], on="txId", how="left")
    df["label"] = df["label"].fillna(-1).astype(int)
    txid_to_idx = {tid: i for i, tid in enumerate(df["txId"].values)}

    feature_cols = [f"f{i}" for i in range(feats.shape[1] - 2)]
    x_base = torch.tensor(df[feature_cols].values, dtype=torch.float)
    y = torch.tensor(df["label"].values, dtype=torch.long)
    time_step = torch.tensor(df["time_step"].values, dtype=torch.long)

    edges_mapped = edges.copy()
    edges_mapped["src"] = edges_mapped["txId1"].map(txid_to_idx)
    edges_mapped["dst"] = edges_mapped["txId2"].map(txid_to_idx)
    edges_mapped = edges_mapped.dropna(subset=["src", "dst"])
    ei = torch.tensor(edges_mapped[["src", "dst"]].values.T.astype(np.int64),
                      dtype=torch.long)
    ei_und = torch.unique(torch.cat([ei, ei.flip(0)], dim=1), dim=1)

    n_nodes = x_base.size(0)
    split_cfg = cfg["split"]
    labeled_mask = (y != -1)

    tr_lo, tr_hi = split_cfg["train_time_steps"]
    va_lo, va_hi = split_cfg["val_time_steps"]
    te_lo, te_hi = split_cfg["test_time_steps"]
    train_mask = labeled_mask & (time_step >= tr_lo) & (time_step <= tr_hi)
    val_mask   = labeled_mask & (time_step >= va_lo) & (time_step <= va_hi)
    test_mask  = labeled_mask & (time_step >= te_lo) & (time_step <= te_hi)

    # 仅可选添加度特征（不依赖标签）
    extra = []
    if cfg.get("preprocess", {}).get("use_degree_feat", True):
        extra.append(_degree_feats(ei_und, n_nodes))

    x = torch.cat([x_base] + extra, dim=-1) if extra else x_base

    # 特征标准化（重要！）
    if cfg.get("preprocess", {}).get("standardize", True):
        # 仅基于训练集统计量标准化，避免泄露
        x_train = x[train_mask]
        mu = x_train.mean(dim=0)
        std = x_train.std(dim=0).clamp(min=1e-6)
        x = (x - mu) / std

    data = Data(x=x, edge_index=ei_und, y=y)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data.time_step = time_step

    print("=" * 60)
    print(f"[GraphBuilder] 节点 {n_nodes} | 边 {ei_und.size(1)} | 特征维 {x.size(1)}")
    print(f"[GraphBuilder] Train {train_mask.sum()} | Val {val_mask.sum()} | "
          f"Test {test_mask.sum()}")
    print(f"[GraphBuilder] Train+ {(y[train_mask]==1).sum()} | "
          f"Val+ {(y[val_mask]==1).sum()} | Test+ {(y[test_mask]==1).sum()}")
    print("=" * 60)
    return data

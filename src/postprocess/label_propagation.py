

import numpy as np
import torch


def label_propagation_calibrate(probs: np.ndarray,
                                edge_index: torch.Tensor,
                                anchor_mask: np.ndarray = None,
                                anchor_labels: np.ndarray = None,
                                alpha: float = 0.3,
                                n_iters: int = 5) -> np.ndarray:
    """
    Args:
        probs: [n_nodes] 每个节点的正类概率（模型输出）
        edge_index: [2, n_edges] 无向图边
        anchor_mask: [n_nodes] bool，标记"有真实标签可用"的节点（如 train+val）
        anchor_labels: [n_nodes] int，对应真实标签（0/1），仅在 anchor_mask 内使用
        alpha: 传播强度，越大越听邻居
        n_iters: 迭代次数

    Returns:
        校准后的 probs
    """
    n_nodes = probs.shape[0]
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    # 度归一化
    deg = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(deg, dst, 1.0)
    deg = np.maximum(deg, 1.0)

    p = probs.astype(np.float64).copy()
    p0 = p.copy()

    # 锚点强制：已知标签的节点直接钉死
    if anchor_mask is not None and anchor_labels is not None:
        p[anchor_mask] = anchor_labels[anchor_mask].astype(np.float64)

    for _ in range(n_iters):
        # 邻居均值
        agg = np.zeros(n_nodes, dtype=np.float64)
        np.add.at(agg, dst, p[src])
        agg = agg / deg

        p = (1 - alpha) * p0 + alpha * agg

        # 每轮把锚点重新钉回真实标签
        if anchor_mask is not None and anchor_labels is not None:
            p[anchor_mask] = anchor_labels[anchor_mask].astype(np.float64)

    return np.clip(p, 0.0, 1.0).astype(np.float32)


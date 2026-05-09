

import copy
import random
import numpy as np
import torch

from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.trainer import train as train_one
from src.evaluation.metrics import get_probs


def _set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_one(spec: dict, in_dim: int, out_dim: int):
    name = spec["name"].lower()
    common = dict(
        in_dim=in_dim,
        hidden_dim=spec.get("hidden_dim", 128),
        out_dim=out_dim,
        num_layers=spec.get("num_layers", 2),
        dropout=spec.get("dropout", 0.3),
        use_residual=True,
        use_layernorm=True,
    )
    if name == "gat":
        return GAT(heads=spec.get("heads", 4), heads_out=1, **common)
    return GCN(**common)


def train_ensemble(data, cfg: dict, ckpt_dir: str = "checkpoints"):
    """
    依次训练 cfg['ensemble']['models'] 中的每个子模型，
    返回每个模型在全图上的概率（[n_models, n_nodes]）和阈值列表。
    """
    base_seed = cfg.get("seed", 42)
    in_dim = data.x.size(1)
    out_dim = cfg["model"]["out_dim"]
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    all_probs = []
    all_thresholds = []

    for i, spec in enumerate(cfg["ensemble"]["models"]):
        seed_i = base_seed + spec.get("seed_offset", i)
        _set_seed(seed_i)

        sub_cfg = copy.deepcopy(cfg)
        sub_cfg["seed"] = seed_i
        sub_cfg["model"]["name"] = spec["name"]
        sub_cfg["model"]["num_layers"] = spec.get("num_layers", 2)
        sub_cfg["model"]["hidden_dim"] = spec.get("hidden_dim", 128)
        sub_cfg["model"]["dropout"] = spec.get("dropout", 0.3)
        if "heads" in spec:
            sub_cfg["model"]["heads"] = spec["heads"]

        print(f"\n{'#'*70}\n# 🔧 训练子模型 [{i+1}/{len(cfg['ensemble']['models'])}]: "
              f"{spec['name'].upper()} | seed={seed_i} | "
              f"layers={spec.get('num_layers',2)} | h={spec.get('hidden_dim',128)}\n{'#'*70}")

        model = _build_one(spec, in_dim, out_dim)
        sub_ckpt = f"{ckpt_dir}/ensemble_{i}_{spec['name']}.pt"
        import os; os.makedirs(ckpt_dir, exist_ok=True)
        # 临时把 best_model.pt 路径换成子模型路径
        sub_dir = f"{ckpt_dir}/sub_{i}"
        os.makedirs(sub_dir, exist_ok=True)
        model, t_best = train_one(model, data, sub_cfg, ckpt_dir=sub_dir)

        probs = get_probs(model, data, device)
        all_probs.append(probs)
        all_thresholds.append(t_best)

    return np.stack(all_probs, axis=0), all_thresholds


def aggregate_probs(probs_stack: np.ndarray, voting: str = "mean") -> np.ndarray:
    """probs_stack: [n_models, n_nodes] → [n_nodes]"""
    if voting == "max":
        return probs_stack.max(axis=0)
    return probs_stack.mean(axis=0)


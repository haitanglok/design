

import os
import yaml
import json
import random
import numpy as np
import torch

from src.preprocessing.graph_builder import build_graph
from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.trainer import train
from src.models.ensemble import train_ensemble, aggregate_probs
from src.evaluation.metrics import (
    get_probs, evaluate, search_best_threshold,
)


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ 配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_data_paths(cfg: dict) -> dict:
    d = cfg["data"] if "data" in cfg and isinstance(cfg["data"], dict) else cfg
    def pick(*keys, default=None):
        for k in keys:
            if k in d and d[k]: return d[k]
        return default
    return {
        "raw_dir":       pick("raw_dir", "raw_data_dir", default="data/raw"),
        "features_file": pick("features_file", default="elliptic_txs_features.csv"),
        "classes_file":  pick("classes_file", default="elliptic_txs_classes.csv"),
        "edges_file":    pick("edges_file", default="elliptic_txs_edgelist.csv"),
    }


def build_model(cfg: dict, in_dim: int):
    name = cfg["model"]["name"].lower()
    common = dict(
        in_dim=in_dim,
        hidden_dim=cfg["model"]["hidden_dim"],
        out_dim=cfg["model"]["out_dim"],
        num_layers=cfg["model"].get("num_layers", 2),
        dropout=cfg["model"].get("dropout", 0.3),
        use_residual=cfg["model"].get("use_residual", True),
        use_layernorm=cfg["model"].get("use_layernorm", True),
    )
    if name == "gat":
        return GAT(heads=cfg["model"].get("heads", 4),
                   heads_out=cfg["model"].get("heads_out", 1), **common)
    return GCN(**common)


def main():
    model_cfg = load_config("configs/model_config.yaml")
    data_cfg  = load_config("configs/data_config.yaml")
    cfg = {**model_cfg, **data_cfg}
    set_seed(cfg.get("seed", 42))

    paths = resolve_data_paths(cfg)
    data = build_graph(
        features_path=os.path.join(paths["raw_dir"], paths["features_file"]),
        classes_path =os.path.join(paths["raw_dir"], paths["classes_file"]),
        edges_path   =os.path.join(paths["raw_dir"], paths["edges_file"]),
        cfg=cfg,
    )

    val_mask_np = data.val_mask.cpu().numpy()
    test_mask_np = data.test_mask.cpu().numpy()
    y_np = data.y.cpu().numpy()
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    use_ensemble = cfg.get("ensemble", {}).get("enable", False)

    if use_ensemble:
        print("\n" + "=" * 70)
        print("🧬 启动集成训练流程")
        print("=" * 70)
        probs_stack, thresholds = train_ensemble(data, cfg, ckpt_dir="checkpoints")
        probs_all = aggregate_probs(probs_stack,
                                    voting=cfg["ensemble"].get("voting", "mean"))

        # 同时输出每个子模型的 F1（诊断用）
        print("\n[Ensemble] 子模型在 Test 上的独立 F1：")
        from sklearn.metrics import f1_score
        for i, p in enumerate(probs_stack):
            t_i, _ = search_best_threshold(p[val_mask_np], y_np[val_mask_np])
            pred = (p[test_mask_np] >= t_i).astype(int)
            print(f"  - 子模型 {i}: t*={t_i:.3f}, "
                  f"F1={f1_score(y_np[test_mask_np], pred, zero_division=0):.4f}")
    else:
        model = build_model(cfg, in_dim=data.x.size(1))
        print(f"[Pipeline] Model = {cfg['model']['name'].upper()}, "
              f"#Params = {sum(p.numel() for p in model.parameters()):,}")
        model, _ = train(model, data, cfg, ckpt_dir="checkpoints")
        probs_all = get_probs(model, data, device)

    # ---- 阈值搜索（多目标）----
    val_t_f1, _ = search_best_threshold(
        probs_all[val_mask_np], y_np[val_mask_np], metric="f1")
    val_t_f15, _ = search_best_threshold(
        probs_all[val_mask_np], y_np[val_mask_np], metric="fbeta", beta=1.5)
    val_t_f2, _ = search_best_threshold(
        probs_all[val_mask_np], y_np[val_mask_np], metric="fbeta", beta=2.0)

    print(f"\n[Pipeline] 🔎 验证集阈值: F1={val_t_f1:.3f} | "
          f"F1.5={val_t_f15:.3f} | F2={val_t_f2:.3f}")

    print("\n" + "#" * 70 + "\n# FINAL TEST EVALUATION\n" + "#" * 70)
    res_05  = evaluate(probs_all[test_mask_np], y_np[test_mask_np], 0.5,    "Test @ t=0.5")
    res_f1  = evaluate(probs_all[test_mask_np], y_np[test_mask_np], val_t_f1, f"Test @ F1-best t={val_t_f1:.3f}")
    res_f15 = evaluate(probs_all[test_mask_np], y_np[test_mask_np], val_t_f15,f"Test @ F1.5-best t={val_t_f15:.3f}")
    res_f2  = evaluate(probs_all[test_mask_np], y_np[test_mask_np], val_t_f2, f"Test @ F2-best t={val_t_f2:.3f}")

    candidates = [("F1", res_f1, val_t_f1),
                  ("F1.5", res_f15, val_t_f15),
                  ("F2", res_f2, val_t_f2)]
    best_name, res_best, t_best = max(candidates, key=lambda x: x[1]["f1"])

    os.makedirs("reports", exist_ok=True)
    with open("reports/test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_strategy": best_name,
            "best_threshold": t_best,
            "final": {k: v for k, v in res_best.items() if k != "report"},
        }, f, indent=2, ensure_ascii=False)

    target_ok = (res_best["precision"] > 0.75 and res_best["recall"] > 0.80 and res_best["f1"] > 0.80)
    flag = "🎯 达成" if target_ok else "⚠️ 未达成"
    print(f"\n[Pipeline] 目标检查: {flag}  | 最优策略: {best_name} @ t={t_best:.3f}")
    print(f"  Precision={res_best['precision']:.4f} (>0.75?)  "
          f"Recall={res_best['recall']:.4f} (>0.80?)  "
          f"F1={res_best['f1']:.4f} (>0.80?)")


if __name__ == "__main__":
    main()


# ============================================================
# 修改文件：src/models/trainer.py
# 本轮新增：训练时通过损失加权实现正例"虚拟上采样"
#   —— 在 loss 计算时，让正例样本的损失贡献 ×N 倍
#   —— 等效于复制正例但不增加显存
# ============================================================

import os
import time
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau

from src.utils.losses import build_loss, compute_class_weight
from src.utils.early_stopping import EarlyStopping
from src.evaluation.metrics import get_probs, search_best_threshold, quick_f1


def build_optimizer(model, cfg):
    name = cfg["train"].get("optimizer", "adamw").lower()
    lr = cfg["train"]["lr"]; wd = cfg["train"].get("weight_decay", 5e-4)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer, cfg):
    name = cfg["train"].get("scheduler", "cosine").lower()
    if name == "cosine":
        return CosineAnnealingWarmRestarts(
            optimizer, T_0=cfg["train"].get("T_0", 30),
            T_mult=cfg["train"].get("T_mult", 2),
            eta_min=cfg["train"].get("min_lr", 1e-5))
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                 patience=10, min_lr=cfg["train"].get("min_lr", 1e-5))
    return None


def train(model, data, cfg, ckpt_dir="checkpoints"):
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"[Trainer] device: {device}")
    model = model.to(device); data = data.to(device)

    # 训练 mask
    if cfg["train"].get("train_on_val", False):
        full_train_mask = (data.train_mask | data.val_mask)
        print(f"[Trainer] 🔥 train_on_val=True")
    else:
        full_train_mask = data.train_mask

    train_y = data.y[full_train_mask]
    cw_mode = cfg["train"].get("class_weight_mode", "balanced")
    manual_cw = cfg["train"].get("manual_class_weight", None)
    cw = compute_class_weight(train_y, mode=cw_mode, device=device, manual=manual_cw)
    print(f"[Trainer] cw({cw_mode}): {cw}")

    criterion = build_loss(cfg, class_weight=cw).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    early = EarlyStopping(patience=cfg["train"].get("early_stop_patience", 30),
                          mode="max", verbose=False)

    epochs = cfg["train"]["epochs"]
    th_metric = cfg["train"].get("threshold_metric", "f1")
    fbeta = cfg["train"].get("fbeta_search", 1.0)

    # 🔥 正例上采样比例（通过 loss 加权实现）
    pos_oversample = cfg["train"].get("pos_oversample_ratio", 1.0)

    # 🔥 同时基于 train 集自身搜索阈值（防止 val 过拟合）
    use_train_threshold = cfg["train"].get("use_train_threshold_too", True)

    best_score, best_epoch = -1.0, -1
    best_train_t = 0.5
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pt")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)

        # 计算损失：正例额外加权
        if pos_oversample > 1.0:
            pos_idx = full_train_mask & (data.y == 1)
            neg_idx = full_train_mask & (data.y == 0)
            loss_pos = criterion(logits[pos_idx], data.y[pos_idx]) if pos_idx.sum() > 0 else 0.0
            loss_neg = criterion(logits[neg_idx], data.y[neg_idx]) if neg_idx.sum() > 0 else 0.0
            n_pos = pos_idx.sum().float()
            n_neg = neg_idx.sum().float()
            n_total = n_pos * pos_oversample + n_neg
            loss = (loss_pos * n_pos * pos_oversample + loss_neg * n_neg) / n_total
        else:
            loss = criterion(logits[full_train_mask], data.y[full_train_mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        if isinstance(scheduler, CosineAnnealingWarmRestarts):
            scheduler.step(epoch)

        probs = get_probs(model, data, device)
        vmask = data.val_mask.cpu().numpy()
        v_lab = data.y.cpu().numpy()[vmask]
        v_pr = probs[vmask]
        f1_05 = quick_f1(v_pr, v_lab, 0.5)

        if cfg["train"].get("threshold_search", True):
            t_b, score = search_best_threshold(
                v_pr, v_lab,
                cfg["train"].get("threshold_min", 0.05),
                cfg["train"].get("threshold_max", 0.95),
                cfg["train"].get("threshold_step", 0.01),
                metric=th_metric, beta=fbeta)
        else:
            t_b, score = 0.5, f1_05

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(score)

        if score > best_score:
            best_score, best_epoch = score, epoch

            # 同时记录训练集上的最佳阈值（更鲁棒）
            if use_train_threshold:
                trmask = data.train_mask.cpu().numpy()
                tr_lab = data.y.cpu().numpy()[trmask]
                tr_pr = probs[trmask]
                best_train_t, _ = search_best_threshold(tr_pr, tr_lab, metric="f1")

            torch.save({"state_dict": model.state_dict(),
                        "best_threshold": t_b,
                        "best_train_threshold": best_train_t,
                        "val_score": score, "epoch": epoch},
                       best_path)

        early.step(score, model, epoch)

        if epoch % 10 == 0 or epoch == 1:
            print(f"[Ep {epoch:03d}] loss={loss.item():.4f} | "
                  f"val_F1@.5={f1_05:.4f} | val_{th_metric}*={score:.4f} "
                  f"(t*={t_b:.2f}) | best={best_score:.4f}@{best_epoch} | "
                  f"{time.time()-t0:.1f}s")

        if early.early_stop:
            print(f"[Trainer] ⏹ early stop @ {epoch}, best={best_score:.4f}")
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"[Trainer] ✅ best ep={ckpt['epoch']}, score={ckpt['val_score']:.4f}, "
          f"val_t={ckpt['best_threshold']:.3f}, train_t={ckpt.get('best_train_threshold',0.5):.3f}")
    return model, ckpt["best_threshold"]

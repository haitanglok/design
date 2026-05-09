

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """支持 alpha 为标量或 tensor 的 Focal Loss。"""

    def __init__(self, alpha=0.75, gamma: float = 2.0,
                 reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        targets_onehot = F.one_hot(targets, num_classes=logits.size(-1)).float()

        if isinstance(self.alpha, torch.Tensor):
            # alpha 是 [n_classes] 张量
            alpha_factor = (targets_onehot *
                            self.alpha.to(logits.device).unsqueeze(0))
            alpha_factor = alpha_factor.sum(dim=-1, keepdim=True)
            alpha_factor = alpha_factor.expand_as(targets_onehot)
        else:
            alpha_factor = torch.where(
                targets_onehot == 1,
                torch.full_like(targets_onehot, float(self.alpha)),
                torch.full_like(targets_onehot, 1.0 - float(self.alpha)),
            )

        focal_weight = (1.0 - probs) ** self.gamma
        loss = -alpha_factor * focal_weight * log_probs * targets_onehot
        loss = loss.sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(cfg: dict, class_weight: torch.Tensor = None) -> nn.Module:
    loss_name = cfg["train"].get("loss", "ce").lower()

    if loss_name == "focal":
        # 如果配置了 class_weight，把它传入 alpha
        alpha = cfg["train"].get("focal_alpha", 0.75)
        if class_weight is not None and cfg["train"].get("focal_use_cw", False):
            alpha = class_weight
        return FocalLoss(
            alpha=alpha,
            gamma=cfg["train"].get("focal_gamma", 2.0),
        )
    elif loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weight)
    return nn.CrossEntropyLoss()


def compute_class_weight(labels: torch.Tensor, mode: str = "balanced",
                         device: str = "cpu",
                         manual: list = None) -> torch.Tensor:
    """
    mode: 'none' | 'balanced' | 'manual' | 'inverse'
    manual: 当 mode='manual' 时使用，e.g. [1.0, 9.0]
    """
    if mode == "none":
        return None

    labels = labels.cpu()
    n_classes = int(labels.max().item()) + 1

    if mode == "manual" and manual is not None:
        weight = torch.tensor(manual, dtype=torch.float)
    else:
        n_total = labels.numel()
        counts = torch.bincount(labels, minlength=n_classes).float()
        if mode == "balanced":
            weight = n_total / (n_classes * counts.clamp(min=1))
        else:  # inverse
            weight = 1.0 / counts.clamp(min=1)
            weight = weight / weight.sum() * n_classes

    return weight.to(device)


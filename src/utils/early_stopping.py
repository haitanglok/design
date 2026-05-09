# ============================================================
# 新增文件：src/utils/early_stopping.py
# 用途：监控验证集 F1，连续 patience 轮无提升则停止训练，
#       并保留 best 状态字典。
# ============================================================

import copy
import torch


class EarlyStopping:
    def __init__(self, patience: int = 30, mode: str = "max",
                 min_delta: float = 1e-4, verbose: bool = True):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.best_state = None
        self.best_epoch = -1
        self.early_stop = False

    def _is_better(self, current, best):
        if self.mode == "max":
            return current > best + self.min_delta
        return current < best - self.min_delta

    def step(self, score: float, model: torch.nn.Module, epoch: int):
        if self.best_score is None or self._is_better(score, self.best_score):
            self.best_score = score
            self.best_state = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f"  ✅ EarlyStopping: new best score={score:.4f} at epoch {epoch}")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def load_best(self, model: torch.nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
        return model

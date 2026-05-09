
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score,
)


@torch.no_grad()
def get_probs(model, data, device):
    model.eval()
    data = data.to(device)
    logits = model(data.x, data.edge_index)
    probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


def search_best_threshold(probs: np.ndarray, labels: np.ndarray,
                          t_min: float = 0.05, t_max: float = 0.95,
                          step: float = 0.01,
                          metric: str = "f1",
                          beta: float = 1.0) -> tuple:
    """
    在 (probs, labels) 上网格搜索最优阈值。
    metric: 'f1' | 'fbeta' | 'recall_at_p' （召回，前提 precision>=阈值）
    beta:   当 metric='fbeta' 时生效，>1 偏 Recall, <1 偏 Precision
    """
    best_t, best_score = 0.5, -1.0
    for t in np.arange(t_min, t_max + 1e-9, step):
        pred = (probs >= t).astype(int)
        if metric == "fbeta":
            score = fbeta_score(labels, pred, beta=beta, zero_division=0)
        elif metric == "recall_at_p":
            p = precision_score(labels, pred, zero_division=0)
            r = recall_score(labels, pred, zero_division=0)
            score = r if p >= 0.75 else -1.0
        else:
            score = f1_score(labels, pred, zero_division=0)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t, best_score


def evaluate(probs: np.ndarray, labels: np.ndarray,
             threshold: float = 0.5, prefix: str = "Test") -> dict:
    pred = (probs >= threshold).astype(int)

    cm = confusion_matrix(labels, pred, labels=[0, 1])
    prec = precision_score(labels, pred, zero_division=0)
    rec = recall_score(labels, pred, zero_division=0)
    f1 = f1_score(labels, pred, zero_division=0)
    f2 = fbeta_score(labels, pred, beta=2.0, zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        auc, pr_auc = float("nan"), float("nan")

    report = classification_report(
        labels, pred, target_names=["Licit (0)", "Illicit (1)"],
        digits=4, zero_division=0,
    )

    print("\n" + "=" * 70)
    print(f"📊 {prefix} Evaluation @ threshold = {threshold:.3f}")
    print("=" * 70)
    print("Confusion Matrix (rows = true, cols = pred):")
    print(f"                Pred 0      Pred 1")
    print(f"  True 0     {cm[0,0]:>8d}    {cm[0,1]:>8d}")
    print(f"  True 1     {cm[1,0]:>8d}    {cm[1,1]:>8d}")
    print("-" * 70)
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  F2-Score  : {f2:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  PR-AUC    : {pr_auc:.4f}")
    print("-" * 70)
    print("Classification Report:")
    print(report)
    print("=" * 70 + "\n")

    return {
        "threshold": threshold,
        "confusion_matrix": cm.tolist(),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "f2": f2,
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "report": report,
    }


def quick_f1(probs, labels, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    return f1_score(labels, pred, zero_division=0)


# ============================================================
# 兼容层
# ============================================================
class ModelEvaluator:
    def __init__(self, model, data, device=None):
        self.model = model
        self.data = data
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._probs_cache = None

    def _ensure_probs(self):
        if self._probs_cache is None:
            self._probs_cache = get_probs(self.model, self.data, self.device)
        return self._probs_cache

    def predict_proba(self):
        return self._ensure_probs()

    def search_threshold(self, mask=None, **kw):
        probs = self._ensure_probs()
        if mask is None:
            mask = self.data.val_mask
        m = mask.cpu().numpy()
        return search_best_threshold(probs[m], self.data.y.cpu().numpy()[m], **kw)

    def evaluate(self, mask=None, threshold=0.5, prefix="Test"):
        probs = self._ensure_probs()
        if mask is None:
            mask = self.data.test_mask
        m = mask.cpu().numpy()
        return evaluate(probs[m], self.data.y.cpu().numpy()[m],
                        threshold=threshold, prefix=prefix)

    def run(self):
        return self.evaluate()


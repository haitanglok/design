# ============================================================
# 修改文件：src/evaluation/__init__.py
# 修改前问题：导入了已不存在的 ModelEvaluator，
#            导致 import src.evaluation 整个包就崩溃。
# 修改后：导出新的函数式 API，并保留 ModelEvaluator 兼容别名。
# ============================================================

from .metrics import (
    get_probs,
    search_best_threshold,
    evaluate,
    quick_f1,
    ModelEvaluator,   # 兼容旧调用
)

__all__ = [
    "get_probs",
    "search_best_threshold",
    "evaluate",
    "quick_f1",
    "ModelEvaluator",
]

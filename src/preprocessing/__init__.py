"""数据预处理模块：清洗 → 特征工程 → 图构建。"""
# ============================================================
# 修改文件：src/preprocessing/__init__.py
# 修改前问题：引用了已不存在的 GraphBuilder 类，
#            导致 import src.preprocessing 即崩溃。
# 修改后：导出新的 build_graph 函数，并保留 GraphBuilder
#        别名作为向后兼容入口。
# ============================================================

from .graph_builder import build_graph

# 向后兼容：旧代码可能用 `from src.preprocessing import GraphBuilder`
GraphBuilder = build_graph

__all__ = ["build_graph", "GraphBuilder"]

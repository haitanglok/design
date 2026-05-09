"""GNN 模型模块：GCN、GAT 实现与训练器。"""
# ============================================================
# 修改文件：src/models/__init__.py
# 修改前问题：可能引用旧的 GCNModel / GATModel / Trainer 等
#            已被重命名的符号。
# 修改后：明确导出 GCN / GAT / train，避免未来再爆 ImportError。
# ============================================================

from .gcn import GCN
from .gat import GAT
from .trainer import train

# 向后兼容别名
GCNModel = GCN
GATModel = GAT
Trainer = train

__all__ = ["GCN", "GAT", "train", "GCNModel", "GATModel", "Trainer"]

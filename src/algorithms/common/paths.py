"""仓库根目录、协议文件目录与默认输出路径的集中定义。

所有训练器与批处理流水线统一从本模块导入默认路径，避免路径散落或运行时篡改全局变量。
"""

from __future__ import annotations

from pathlib import Path

# 仓库根目录（src/algorithms/common/paths.py 向上 3 级）
ROOT = Path(__file__).resolve().parents[3]
# 论文冻结 YAML 协议目录
PROTOCOLS = ROOT / "protocols"
# 独立调试默认输出目录（与 formal 隔离，不会覆盖冻结结果）
DEFAULT_DEBUG_ROOT = ROOT / "local_runs" / "debug"
# 正式实验结果目录
DEFAULT_FORMAL_ROOT = ROOT / "local_runs" / "formal"
# 论文插图默认输出目录
DEFAULT_FIGURES_ROOT = ROOT / "local_runs" / "figures"


def protocol_path(filename: str) -> Path:
    """返回 ``protocols/`` 目录下指定 YAML 协议文件的完整路径。"""

    return PROTOCOLS / filename

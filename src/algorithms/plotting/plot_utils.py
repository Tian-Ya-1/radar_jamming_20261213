"""论文结果图与训练过程图共用的 Matplotlib 样式、文件读取与导出工具。"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

# 强制采用无头 Agg 后端，确保在无图形界面服务器或批处理脚本中均可稳定出图
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from algorithms.common.reporting import file_sha256, read_csv_rows, read_json

DEFAULT_DPI = 300


def configure_matplotlib(*, dpi: int = DEFAULT_DPI) -> None:
    """统一配置论文插图的字体字号、网格透明度与白底保存分辨率。"""

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": dpi,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def read_plot_csv(path: Path) -> list[dict[str, str]]:
    """以 ``utf-8-sig`` 编码读取实验结果 CSV（兼容带 BOM 的表格文件）。"""

    return read_csv_rows(path, encoding="utf-8-sig")


def read_plot_json(path: Path) -> dict[str, object]:
    """读取实验 manifest / 迭代审计 JSON 文件。"""

    return read_json(path)


def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    dpi: int = DEFAULT_DPI,
    log_tag: str = "PLOTS",
) -> list[Path]:
    """导出高分辨率 PNG 论文插图并关闭画布释放内存。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[{log_tag}] wrote {png}", flush=True)
    return [png]


def psro_iteration_number(path: Path) -> int:
    """从 PSRO 迭代记录文件名 ``iteration_<N>.json`` 中解析整数轮次编号。"""

    match = re.search(r"iteration_(\d+)\.json$", path.name)
    if match is None:
        raise ValueError(f"unexpected PSRO iteration filename: {path}")
    return int(match.group(1))


__all__ = [
    "DEFAULT_DPI",
    "configure_matplotlib",
    "file_sha256",
    "psro_iteration_number",
    "read_plot_csv",
    "read_plot_json",
    "save_figure",
]

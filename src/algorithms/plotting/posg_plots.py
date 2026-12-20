"""1v1 不完全信息一般和博弈（POSG）实验结果绘图脚本。

默认从 ``local_runs/formal/posg_game/`` 读取 ``asymmetric_lstm`` 与 ``mlp`` 两组结果
（以及可选的 ``head_to_head.json``），生成 3 张高清对比图到 ``local_runs/figures/``：
1. ``posg_bimatrix_heatmaps.png``：非对称 LSTM 最终双支付矩阵 (M_J, M_R) 与社会福利 W 热力图；
2. ``posg_psro_trajectory.png``：非对称 LSTM 与无记忆 MLP 的 PSRO 收益/社会福利演化对比；
3. ``posg_mlp_vs_lstm_comparison.png``：1000 回合独立审计、外部遗憾与跨家族正面互打对比。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.common.reporting import write_json


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _plot_bimatrix_heatmaps(
    run_dir: Path, out_path: Path, *, dpi: int
) -> Path:
    manifest = _load_json(run_dir / "manifest.json")
    rows = _load_csv_rows(run_dir / "bimatrix_crossplay.csv")
    j_ids: list[str] = list(manifest["final_population"]["jammer"])
    r_ids: list[str] = list(manifest["final_population"]["radar"])

    m_j = np.zeros((len(j_ids), len(r_ids)), dtype=np.float64)
    m_r = np.zeros((len(j_ids), len(r_ids)), dtype=np.float64)
    m_w = np.zeros((len(j_ids), len(r_ids)), dtype=np.float64)
    j_idx = {k: i for i, k in enumerate(j_ids)}
    r_idx = {k: j for j, k in enumerate(r_ids)}
    for row in rows:
        i = j_idx[row["jammer_id"]]
        j = r_idx[row["radar_id"]]
        m_j[i, j] = float(row["jammer_return"])
        m_r[i, j] = float(row["radar_return"])
        m_w[i, j] = float(row["social_welfare"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    panels = [
        (axes[0], m_j, "蓝方（干扰机）收益矩阵 $M_J$", "RdBu_r"),
        (axes[1], m_r, "红方（雷达）收益矩阵 $M_R$", "RdBu_r"),
        (axes[2], m_w, "社会总福利 $W = M_J + M_R$", "YlGnBu"),
    ]
    for ax, mat, title, cmap in panels:
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(r_ids)))
        ax.set_xticklabels(r_ids, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(j_ids)))
        ax.set_yticklabels(j_ids, fontsize=8)
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        mid = 0.5 * (vmin + vmax)
        span = max(vmax - vmin, 1e-6)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if abs(val - mid) > 0.35 * span else "black"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("POSG 不完全信息双边底牌博弈：Asymmetric-LSTM 双支付矩阵与社会福利", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[POSG_PLOTS] wrote {out_path}")
    return out_path


def _plot_psro_trajectory(
    lstm_dir: Path, mlp_dir: Path | None, out_path: Path, *, dpi: int
) -> Path:
    lstm_hist = _load_csv_rows(lstm_dir / "psro_history.csv")
    mlp_hist = _load_csv_rows(mlp_dir / "psro_history.csv") if (mlp_dir and (mlp_dir / "psro_history.csv").is_file()) else None

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)

    # 左图：双方均衡收益演化
    iters_l = [int(r["iteration"]) for r in lstm_hist]
    axes[0].plot(iters_l, [float(r["jammer_value"]) for r in lstm_hist], "-o", label="LSTM 蓝方 $J$", color="#1f77b4")
    axes[0].plot(iters_l, [float(r["radar_value"]) for r in lstm_hist], "-s", label="LSTM 红方 $R$", color="#d62728")
    if mlp_hist is not None:
        iters_m = [int(r["iteration"]) for r in mlp_hist]
        axes[0].plot(iters_m, [float(r["jammer_value"]) for r in mlp_hist], "--o", alpha=0.75, label="MLP 蓝方 $J$", color="#6baed6")
        axes[0].plot(iters_m, [float(r["radar_value"]) for r in mlp_hist], "--s", alpha=0.75, label="MLP 红方 $R$", color="#fb6a4a")
    axes[0].set_title("CCE-LP 受限博弈期望收益演化", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("PSRO 迭代轮次")
    axes[0].set_ylabel("期望回报")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    # 右图：社会总福利演化
    axes[1].plot(iters_l, [float(r["social_welfare"]) for r in lstm_hist], "-D", label="Asymmetric-LSTM $W=J+R$", color="#2ca02c")
    if mlp_hist is not None:
        axes[1].plot(iters_m, [float(r["social_welfare"]) for r in mlp_hist], "--^", alpha=0.8, label="无记忆 MLP $W=J+R$", color="#ff7f0e")
    axes[1].set_title("社会总福利 $W = J + R$ 演化对比", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("PSRO 迭代轮次")
    axes[1].set_ylabel("社会总福利")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=9)

    fig.suptitle("POSG 不完全信息 CCE-LP PSRO 演化轨迹", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[POSG_PLOTS] wrote {out_path}")
    return out_path


def _plot_comparison(
    lstm_dir: Path,
    mlp_dir: Path | None,
    h2h_path: Path | None,
    out_path: Path,
    *,
    dpi: int,
) -> Path:
    lstm_audit = _load_json(lstm_dir / "regret_audit.json")
    mlp_audit = _load_json(mlp_dir / "regret_audit.json") if (mlp_dir and (mlp_dir / "regret_audit.json").is_file()) else None
    h2h = _load_json(h2h_path) if (h2h_path and h2h_path.is_file()) else None

    n_cols = 3 if h2h is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5.4 * n_cols, 4.6), constrained_layout=True)

    # 1. 独立审计核心指标对比
    ax0 = axes[0]
    labels = ["蓝方收益 J", "红方收益 R", "社会福利 W"]
    x = np.arange(len(labels))
    l_meta = lstm_audit["meta_vs_meta"]
    l_vals = [l_meta["jammer_return"], l_meta["radar_return"], l_meta["social_welfare"]]
    width = 0.34
    if mlp_audit is not None:
        m_meta = mlp_audit["meta_vs_meta"]
        m_vals = [m_meta["jammer_return"], m_meta["radar_return"], m_meta["social_welfare"]]
        ax0.bar(x - width / 2, l_vals, width, label="Asymmetric-LSTM", color="#1f77b4")
        ax0.bar(x + width / 2, m_vals, width, label="无记忆 MLP", color="#ff7f0e")
    else:
        ax0.bar(x, l_vals, width, label="Asymmetric-LSTM", color="#1f77b4")
    ax0.axhline(0.0, color="black", linewidth=0.8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_title("独立审计收益与社会福利", fontsize=11, fontweight="bold")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.5)

    # 2. 外部遗憾对比
    ax1 = axes[1]
    reg_labels = ["蓝方外部遗憾", "红方外部遗憾", "总外部遗憾"]
    xr = np.arange(len(reg_labels))
    l_regs = [
        lstm_audit["external_regret_jammer"],
        lstm_audit["external_regret_radar"],
        lstm_audit["external_regret_total"],
    ]
    if mlp_audit is not None:
        m_regs = [
            mlp_audit["external_regret_jammer"],
            mlp_audit["external_regret_radar"],
            mlp_audit["external_regret_total"],
        ]
        ax1.bar(xr - width / 2, l_regs, width, label="Asymmetric-LSTM", color="#2ca02c")
        ax1.bar(xr + width / 2, m_regs, width, label="无记忆 MLP", color="#d62728")
        max_r = max(max(l_regs), max(m_regs))
    else:
        ax1.bar(xr, l_regs, width, label="Asymmetric-LSTM", color="#2ca02c")
        max_r = max(l_regs)
    ax1.set_ylim(0.0, max(0.05, max_r * 1.25))
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels)
    ax1.set_title("外部探针遗憾审计（越低越收敛）", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    # 3. 跨家族正面互打（可选）
    if h2h is not None:
        ax2 = axes[2]
        pairs = ["LSTM vs LSTM", "LSTM_J vs MLP_R", "MLP_J vs LSTM_R", "MLP vs MLP"]
        keys = ["lstm_vs_lstm", "lstm_vs_mlp", "mlp_vs_lstm", "mlp_vs_mlp"]
        xp = np.arange(len(pairs))
        j_scores = [float(h2h[k]["jammer_return"]) for k in keys]
        r_scores = [float(h2h[k]["radar_return"]) for k in keys]
        ax2.bar(xp - width / 2, j_scores, width, label="蓝方收益 J", color="#1f77b4")
        ax2.bar(xp + width / 2, r_scores, width, label="红方收益 R", color="#d62728")
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.set_xticks(xp)
        ax2.set_xticklabels(pairs, rotation=20, ha="right", fontsize=8.5)
        ax2.set_title("跨家族 1000 回合正面硬刚", fontsize=11, fontweight="bold")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.5)

    fig.suptitle("POSG 不完全信息博弈：Asymmetric-LSTM vs 无记忆 MLP 综合对比", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[POSG_PLOTS] wrote {out_path}")
    return out_path


def generate_posg_plots(
    *,
    lstm_dir: Path,
    mlp_dir: Path | None = None,
    head_to_head_path: Path | None = None,
    output_dir: Path = Path("local_runs/figures"),
    dpi: int = 200,
) -> dict[str, object]:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = [
        str(_plot_bimatrix_heatmaps(lstm_dir, output_dir / "posg_bimatrix_heatmaps.png", dpi=dpi)),
        str(_plot_psro_trajectory(lstm_dir, mlp_dir, output_dir / "posg_psro_trajectory.png", dpi=dpi)),
        str(
            _plot_comparison(
                lstm_dir,
                mlp_dir,
                head_to_head_path,
                output_dir / "posg_mlp_vs_lstm_comparison.png",
                dpi=dpi,
            )
        ),
    ]
    manifest = {
        "lstm_dir": str(lstm_dir),
        "mlp_dir": str(mlp_dir) if mlp_dir else None,
        "head_to_head_path": str(head_to_head_path) if head_to_head_path else None,
        "generated_files": generated,
    }
    write_json(output_dir / "posg_plot_manifest.json", manifest)
    print(f"[POSG_PLOTS] generated {len(generated)} figures -> {output_dir}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成 POSG 不完全信息一般和博弈对比图")
    parser.add_argument(
        "--lstm-dir",
        type=Path,
        default=Path("local_runs/formal/posg_game/asymmetric_lstm"),
    )
    parser.add_argument(
        "--mlp-dir",
        type=Path,
        default=Path("local_runs/formal/posg_game/mlp"),
    )
    parser.add_argument(
        "--head-to-head",
        type=Path,
        default=Path("local_runs/formal/posg_game/head_to_head.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("local_runs/figures"))
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    mlp_dir = args.mlp_dir if args.mlp_dir and args.mlp_dir.is_dir() else None
    h2h = args.head_to_head if args.head_to_head and args.head_to_head.is_file() else None
    generate_posg_plots(
        lstm_dir=args.lstm_dir,
        mlp_dir=mlp_dir,
        head_to_head_path=h2h,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

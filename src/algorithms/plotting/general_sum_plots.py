"""1v1 一般和（非零和）雷达干扰博弈研究图表生成器（α-Rank vs CCE-LP vs Regret Matching）。

VS Code 直接运行（默认读取 ``local_runs/formal/general_sum_game/alpha_rank`` -> 输出至 ``local_runs/figures``）：
    python src/algorithms/plotting/general_sum_plots.py

生成 4 张 300-DPI 插图：
1. ``general_sum_bimatrix_heatmaps.png``：蓝方 ``M_J`` 与红方 ``M_R`` 双支付矩阵并排热力图；
2. ``general_sum_solver_weights_comparison.png``：同一最终双矩阵下 α-Rank / CCE-LP / Regret Matching 边际权重与社会福利对比；
3. ``general_sum_psro_trajectory.png``：各轮蓝方回报、红方回报、社会福利与红方 LPI 节能率演化曲线；
4. ``general_sum_regret_audit.png``：矩阵内部遗憾 vs 独立外部探针遗憾审计对比图。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from algorithms.plotting.plot_utils import (
    DEFAULT_DPI,
    configure_matplotlib,
    file_sha256,
    read_plot_json,
    save_figure,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
INPUT_DIR = Path("local_runs/formal/general_sum_game/alpha_rank")
OUTPUT_DIR = Path("local_runs/figures")
DPI = DEFAULT_DPI
# ==============================================================================


def _plot_bimatrix(
    manifest: dict[str, object], output_dir: Path, *, dpi: int
) -> list[Path]:
    bm = dict(manifest["final_bimatrix"])  # type: ignore[arg-type]
    j_ids = [str(x) for x in bm["jammer_ids"]]
    r_ids = [str(x) for x in bm["radar_ids"]]
    mj = np.asarray(bm["payoff_jammer"], dtype=np.float64)
    mr = np.asarray(bm["payoff_radar"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for ax, mat, title, cmap in (
        (ax1, mj, "Jammer Payoff Matrix M_J", "coolwarm"),
        (ax2, mr, "Radar Payoff Matrix M_R (with LPI Cost)", "coolwarm"),
    ):
        lim = max(float(np.max(np.abs(mat))), 0.2)
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_title(title)
        ax.set_xlabel("Radar Policy")
        ax.set_ylabel("Jammer Policy")
        ax.set_xticks(np.arange(len(r_ids)))
        ax.set_xticklabels(r_ids, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(j_ids)))
        ax.set_yticklabels(j_ids, fontsize=8)
        if len(j_ids) * len(r_ids) <= 180:
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("General-Sum Bimatrix Empirical Payoffs (M_J + M_R != 0)", fontsize=12)
    return save_figure(
        fig, output_dir, "general_sum_bimatrix_heatmaps", dpi=dpi, log_tag="GS_PLOTS"
    )


def _plot_solver_comparison(
    comp: dict[str, object], output_dir: Path, *, dpi: int
) -> list[Path]:
    j_ids = [str(x) for x in comp["jammer_ids"]]  # type: ignore[arg-type]
    r_ids = [str(x) for x in comp["radar_ids"]]  # type: ignore[arg-type]
    solvers = dict(comp["solvers"])  # type: ignore[arg-type]
    order = ("alpha_rank", "cce_lp", "cce_rm")
    labels = {"alpha_rank": "α-Rank", "cce_lp": "CCE-LP", "cce_rm": "Regret Matching"}
    colors = {"alpha_rank": "#1f77b4", "cce_lp": "#2ca02c", "cce_rm": "#ff7f0e"}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.4))
    w = 0.26

    # 1. Jammer marginal weights
    xj = np.arange(len(j_ids))
    for k, s in enumerate(order):
        meta = dict(solvers[s]["jammer_meta"])
        vals = [float(meta[jid]) for jid in j_ids]
        ax1.bar(xj + (k - 1) * w, vals, w, color=colors[s], label=labels[s])
    ax1.set_title("Jammer Marginal Weights")
    ax1.set_xticks(xj)
    ax1.set_xticklabels(j_ids, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Probability")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # 2. Radar marginal weights
    xr = np.arange(len(r_ids))
    for k, s in enumerate(order):
        meta = dict(solvers[s]["radar_meta"])
        vals = [float(meta[rid]) for rid in r_ids]
        ax2.bar(xr + (k - 1) * w, vals, w, color=colors[s], label=labels[s])
    ax2.set_title("Radar Marginal Weights")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_ids, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Probability")
    ax2.grid(axis="y", alpha=0.25)

    # 3. Expected payoffs & social welfare
    xs = np.arange(len(order))
    j_vals = [float(solvers[s]["row_value"]) for s in order]
    r_vals = [float(solvers[s]["column_value"]) for s in order]
    w_vals = [float(solvers[s]["social_welfare"]) for s in order]
    ax3.bar(xs - w, j_vals, w, color="#1f77b4", label="Jammer E[R_J]")
    ax3.bar(xs, r_vals, w, color="#d62728", label="Radar E[R_R]")
    ax3.bar(xs + w, w_vals, w, color="#9467bd", label="Social Welfare")
    ax3.axhline(0.0, color="#666666", linewidth=0.8)
    ax3.set_title("Equilibrium Payoffs & Social Welfare")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([labels[s] for s in order])
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8)

    return save_figure(
        fig,
        output_dir,
        "general_sum_solver_weights_comparison",
        dpi=dpi,
        log_tag="GS_PLOTS",
    )


def _plot_trajectory(
    manifest: dict[str, object], output_dir: Path, *, dpi: int
) -> list[Path]:
    traj = list(manifest["trajectory"])  # type: ignore[arg-type]
    iters = [int(t["iteration"]) for t in traj]
    rv = [float(t["row_value"]) for t in traj]
    cv = [float(t["column_value"]) for t in traj]
    sw = [float(t["social_welfare"]) for t in traj]
    lpi = [100.0 * float(t["expected_radar_normal_lpi_rate"]) for t in traj]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.plot(iters, rv, marker="o", label="Jammer Value", color="#1f77b4")
    ax1.plot(iters, cv, marker="s", label="Radar Value", color="#d62728")
    ax1.plot(iters, sw, marker="^", linestyle="--", label="Social Welfare", color="#9467bd")
    ax1.axhline(0.0, color="#888888", linewidth=0.8)
    ax1.set_title(f"General-Sum PSRO Value Trajectory ({manifest['meta_solver']})")
    ax1.set_xlabel("PSRO Iteration")
    ax1.set_ylabel("Expected Return")
    ax1.set_xticks(iters)
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(iters, lpi, marker="o", color="#2ca02c", linewidth=2.0)
    ax2.set_title("Radar NORMAL (LPI Energy-Saving) Rate")
    ax2.set_xlabel("PSRO Iteration")
    ax2.set_ylabel("NORMAL Action Share (%)")
    ax2.set_xticks(iters)
    ax2.grid(alpha=0.25)

    return save_figure(
        fig, output_dir, "general_sum_psro_trajectory", dpi=dpi, log_tag="GS_PLOTS"
    )


def _plot_regret_audit(
    manifest: dict[str, object],
    audit: dict[str, object],
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    sol = dict(manifest["final_solution"])  # type: ignore[arg-type]
    labels = ["In-Matrix Regret", "External Probe Audit"]
    j_reg = [
        float(sol["row_external_regret"]),
        float(audit["external_regret_jammer"]),
    ]
    r_reg = [
        float(sol["column_external_regret"]),
        float(audit["external_regret_radar"]),
    ]
    t_reg = [
        float(sol["total_external_regret"]),
        float(audit["external_regret_total"]),
    ]

    x = np.arange(len(labels))
    w = 0.24
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(x - w, j_reg, w, color="#1f77b4", label="Jammer Regret")
    ax.bar(x, r_reg, w, color="#ff7f0e", label="Radar Regret")
    ax.bar(x + w, t_reg, w, color="#2ca02c", label="Total External Regret")
    y_top = max(max(t_reg) if t_reg else 0.0, 0.05) * 1.25
    for i, val in enumerate(t_reg):
        ax.text(
            x[i] + w,
            val + 0.02 * y_top,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0.0, y_top)
    ax.set_title(f"General-Sum External Regret Audit ({manifest['meta_solver']})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("External Regret")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    return save_figure(
        fig, output_dir, "general_sum_regret_audit", dpi=dpi, log_tag="GS_PLOTS"
    )


def generate_general_sum_plots(
    *,
    input_dir: Path,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
) -> dict[str, object]:
    """根据一般和 PSRO 产物目录生成全套 4 张 300-DPI 插图与溯源清单。"""

    configure_matplotlib()
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = input_dir / "manifest.json"
    comp_path = input_dir / "solver_comparison.json"
    audit_path = input_dir / "regret_audit.json"

    manifest = read_plot_json(manifest_path)
    comp = read_plot_json(comp_path)
    audit = read_plot_json(audit_path)

    generated: list[str] = []
    generated.extend(str(p) for p in _plot_bimatrix(manifest, output_dir, dpi=dpi))
    generated.extend(str(p) for p in _plot_solver_comparison(comp, output_dir, dpi=dpi))
    generated.extend(str(p) for p in _plot_trajectory(manifest, output_dir, dpi=dpi))
    generated.extend(
        str(p) for p in _plot_regret_audit(manifest, audit, output_dir, dpi=dpi)
    )

    out_manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "dpi": int(dpi),
        "generated_files": generated,
        "source_sha256": {
            "manifest": file_sha256(manifest_path),
            "solver_comparison": file_sha256(comp_path),
            "regret_audit": file_sha256(audit_path),
        },
    }
    (output_dir / "general_sum_figures_manifest.json").write_text(
        json.dumps(out_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[GS_PLOTS] generated {len(generated)} figures -> {output_dir}", flush=True)
    return out_manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 1v1 一般和雷达博弈出版级插图")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="一般和 PSRO 输出目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="插图输出目录")
    parser.add_argument("--dpi", type=int, default=DPI, help="PNG 分辨率")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    generate_general_sum_plots(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

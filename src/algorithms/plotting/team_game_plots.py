"""2v2 组网雷达团队零和博弈（双侧 CTDE MAPPO-PSRO）研究结果图表生成器（只读冻结结果）。

VS Code 直接运行（默认读取 ``local_runs/formal`` -> 输出至 ``local_runs/figures``）：
    python src/algorithms/plotting/team_game_plots.py

生成 8 张 300-DPI 出版级插图：
1. ``team_selfplay_crossplay_heatmap.png``：Phase-2 2v2 交替自博弈交叉对战收益热力图；
2. ``team_selfplay_checkpoint_selection.png``：Phase-2 2v2 交替自博弈各阶段最优检查点与验证回报；
3. ``team_psro_restricted_game_value.png``：2v2 MAPPO-PSRO 受限博弈价值与双边支撑集规模演化；
4. ``team_psro_br_checkpoint_selection.png``：2v2 PSRO 各轮蓝方/红方 MAPPO 最佳响应选型步数与收益；
5. ``team_psro_final_crossplay_heatmap.png``：最终冻结策略种群交叉对战热力图；
6. ``team_psro_closure_progression.png``：各轮可利用度演化与 100k 步最终独立闭合审计对比图；
7. ``team_cooperation_tactics_analysis.png``：2v2 纳什均衡下蓝方集火/分兵/异构战术与红方组网 ECCM 协同分析；
8. ``team_vs_dual_single_comparison.png``：1v1 (`PPO-PSRO`)、2v1 (`MAPPO-PSRO`) 与 2v2 (`Team MAPPO-PSRO`) 跨架构终审对比图。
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
    psro_iteration_number,
    read_plot_csv,
    read_plot_json,
    save_figure,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
INPUT_ROOT = Path("local_runs/formal")   # 冻结实验结果输入根目录
OUTPUT_DIR = Path("local_runs/figures")  # 论文插图输出目录
DPI = DEFAULT_DPI                        # 导出 PNG 分辨率（默认 300）
SKIP_MISSING = False                     # True：跳过缺少的源目录；False：缺少源文件时报错
# ==============================================================================

PATTERN_ORDER = (
    "GENERIC_SUPPRESSION",
    "GENERIC_DECEPTION",
    "GENERIC_COMPOSITE",
    "NO_JAM",
)
PATTERN_SHORT_LABELS = {
    "GENERIC_SUPPRESSION": "Suppression",
    "GENERIC_DECEPTION": "Deception",
    "GENERIC_COMPOSITE": "Composite",
    "NO_JAM": "No-Jam",
}


def _plot_crossplay_heatmap(
    csv_path: Path,
    output_dir: Path,
    *,
    stem: str,
    title: str,
    dpi: int,
) -> list[Path]:
    """根据交叉对战 CSV 绘制 2v2 干扰机团队-组网雷达团队平均回报热力图。"""

    rows = read_plot_csv(csv_path)
    jammer_ids = list(dict.fromkeys(row["jammer"] for row in rows))
    radar_ids = list(dict.fromkeys(row["radar"] for row in rows))
    payoffs = {
        (row["jammer"], row["radar"]): float(row["jammer_mean_return"])
        for row in rows
    }
    matrix = np.full((len(jammer_ids), len(radar_ids)), np.nan, dtype=np.float64)
    for i, jammer_id in enumerate(jammer_ids):
        for j, radar_id in enumerate(radar_ids):
            if (jammer_id, radar_id) in payoffs:
                matrix[i, j] = payoffs[(jammer_id, radar_id)]

    limit = max(float(np.nanmax(np.abs(matrix))), 0.2)
    fig_w = max(6.8, 0.52 * len(radar_ids) + 2.4)
    fig_h = max(4.4, 0.42 * len(jammer_ids) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set_title(title)
    ax.set_xlabel("Networked Radar Team Policy (MAPPO)")
    ax.set_ylabel("Jammer Team Policy (MAPPO)")
    ax.set_xticks(np.arange(len(radar_ids)))
    ax.set_xticklabels(radar_ids, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(jammer_ids)))
    ax.set_yticklabels(jammer_ids)
    if len(jammer_ids) * len(radar_ids) <= 320:
        fontsize = 6.5 if len(jammer_ids) * len(radar_ids) > 150 else 7.5
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=fontsize)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Jammer Team Mean Return")
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="TEAM_PLOTS")


def _plot_selfplay_selection(
    manifest_path: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 Phase-2 2v2 交替自博弈各阶段验证选型曲线与入选检查点。"""

    manifest = read_plot_json(manifest_path)
    stages = list(manifest.get("stages", []))  # type: ignore[arg-type]
    n_stages = max(len(stages), 1)
    ncols = min(3, n_stages)
    nrows = int(np.ceil(n_stages / float(ncols)))

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.2 * nrows), squeeze=False
    )
    for idx, stage in enumerate(stages):
        ax = axes[idx // ncols][idx % ncols]
        history = list(stage.get("selection_history", []))
        steps = [int(item["step"]) / 1000.0 for item in history]
        returns = [float(item["own_mean_return"]) for item in history]
        sel_step = int(stage["selected_step"]) / 1000.0
        sel_ret = float(stage["selected_own_return"])
        color = "#1f77b4" if stage["role"] == "jammer" else "#d62728"

        ax.plot(steps, returns, marker="o", linewidth=1.8, color=color)
        ax.scatter([sel_step], [sel_ret], s=75, color="#ff7f0e", zorder=5, label=f"Best @ {sel_step:g}k")
        ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.8)
        ax.set_title(f"{stage['policy_id']} vs {stage['opponent_id']} ({stage['role']})")
        ax.set_xlabel("Training Steps (k)")
        ax.set_ylabel("Learner Own Return")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for idx in range(len(stages), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("2v2 Team Self-Play Checkpoint Selection", fontsize=12)
    return save_figure(
        fig, output_dir, "team_selfplay_checkpoint_selection", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def _iteration_exploitability(payload: dict[str, object]) -> float:
    pre_solution = dict(payload["pre_solution"])  # type: ignore[arg-type]
    pre_value = float(pre_solution["value"])
    post_payoff = dict(payload["post_payoff"])  # type: ignore[arg-type]
    matrix = np.asarray(post_payoff["matrix"], dtype=np.float64)
    radar_ids_pre = [str(item) for item in post_payoff["radar_ids"][:-1]]
    jammer_ids_pre = [str(item) for item in post_payoff["jammer_ids"][:-1]]
    pre_radar = np.asarray(
        [float(dict(pre_solution["radar_meta"])[rid]) for rid in radar_ids_pre],
        dtype=np.float64,
    )
    pre_jammer = np.asarray(
        [float(dict(pre_solution["jammer_meta"])[jid]) for jid in jammer_ids_pre],
        dtype=np.float64,
    )
    jammer_br_payoff = float(matrix[-1, :-1] @ pre_radar)
    radar_br_payoff = float(pre_jammer @ matrix[:-1, -1])
    eps_j = max(0.0, jammer_br_payoff - pre_value)
    eps_r = max(0.0, pre_value - radar_br_payoff)
    return float(eps_j + eps_r)


def _plot_psro_value_and_support(
    psro_dir: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 2v2 MAPPO-PSRO 受限博弈价值与双边支撑集规模演化双子图。"""

    iter_files = sorted(
        (psro_dir / "iterations").glob("iteration_*.json"),
        key=psro_iteration_number,
    )
    iters: list[int] = []
    values: list[float] = []
    j_supports: list[int] = []
    r_supports: list[int] = []

    for path in iter_files:
        payload = read_plot_json(path)
        it = int(payload["iteration"])
        post_sol = dict(payload["post_solution"])  # type: ignore[arg-type]
        j_meta = dict(post_sol["jammer_meta"])  # type: ignore[arg-type]
        r_meta = dict(post_sol["radar_meta"])  # type: ignore[arg-type]
        iters.append(it)
        values.append(float(post_sol["value"]))
        j_supports.append(sum(1 for w in j_meta.values() if float(w) > 1e-6))
        r_supports.append(sum(1 for w in r_meta.values() if float(w) > 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax1.plot(iters, values, marker="o", linewidth=2.0, color="#1f77b4")
    ax1.set_title("2v2 Restricted Nash Game Value")
    ax1.set_xlabel("PSRO Iteration")
    ax1.set_ylabel("Restricted Game Value v*")
    ax1.set_xticks(iters)
    ax1.grid(alpha=0.25)

    ax2.plot(iters, j_supports, marker="s", linewidth=2.0, color="#2ca02c", label="Jammer Team Support")
    ax2.plot(iters, r_supports, marker="^", linewidth=2.0, color="#d62728", label="Radar Team Support")
    ax2.set_title("2v2 Restricted Nash Support Size")
    ax2.set_xlabel("PSRO Iteration")
    ax2.set_ylabel("Active Policies in Support")
    ax2.set_xticks(iters)
    ax2.grid(alpha=0.25)
    ax2.legend()

    return save_figure(
        fig, output_dir, "team_psro_restricted_game_value", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def _plot_psro_br_selection(
    psro_dir: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 2v2 PSRO 各轮蓝方/红方 MAPPO 最佳响应的选中步数与最优验证回报。"""

    iter_files = sorted(
        (psro_dir / "iterations").glob("iteration_*.json"),
        key=psro_iteration_number,
    )
    iters: list[int] = []
    j_steps: list[float] = []
    r_steps: list[float] = []
    j_rets: list[float] = []
    r_rets: list[float] = []

    for path in iter_files:
        payload = read_plot_json(path)
        iters.append(int(payload["iteration"]))
        j_br = dict(payload["jammer_br"])  # type: ignore[arg-type]
        r_br = dict(payload["radar_br"])  # type: ignore[arg-type]
        j_steps.append(int(j_br["selected_step"]) / 1000.0)
        r_steps.append(int(r_br["selected_step"]) / 1000.0)
        j_rets.append(float(j_br["selected_own_return"]))
        r_rets.append(float(r_br["selected_own_return"]))

    x = np.arange(len(iters))
    width = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.bar(x - width / 2, j_steps, width, color="#1f77b4", label="Jammer Team BR")
    ax1.bar(x + width / 2, r_steps, width, color="#d62728", label="Radar Team BR")
    ax1.set_title("Selected Checkpoint Step per Iteration")
    ax1.set_xlabel("PSRO Iteration")
    ax1.set_ylabel("Selected Step (k)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(i) for i in iters])
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    ax2.plot(iters, j_rets, marker="o", linewidth=2.0, color="#1f77b4", label="Jammer BR Own Return")
    ax2.plot(iters, r_rets, marker="s", linewidth=2.0, color="#d62728", label="Radar BR Own Return")
    ax2.set_title("Best-Response Validation Own Return")
    ax2.set_xlabel("PSRO Iteration")
    ax2.set_ylabel("Validation Own Return")
    ax2.set_xticks(iters)
    ax2.grid(alpha=0.25)
    ax2.legend()

    return save_figure(
        fig, output_dir, "team_psro_br_checkpoint_selection", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def _plot_closure_progression(
    psro_dir: Path,
    audit_path: Path | None,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 2v2 PSRO 各轮可利用度演化与开发探针 / 最终独立闭环审计对比图。"""

    iter_files = sorted(
        (psro_dir / "iterations").glob("iteration_*.json"),
        key=psro_iteration_number,
    )
    iters = [int(read_plot_json(p)["iteration"]) for p in iter_files]
    iter_eps = [_iteration_exploitability(read_plot_json(p)) for p in iter_files]

    dev_payload = read_plot_json(psro_dir / "exploitability.json")
    labels = ["Dev Probe (75k)"]
    eps_j_vals = [float(dev_payload["epsilon_jammer"])]
    eps_r_vals = [float(dev_payload["epsilon_radar"])]
    eps_t_vals = [float(dev_payload["epsilon_total"])]

    if audit_path is not None and audit_path.is_file():
        audit = read_plot_json(audit_path)
        labels.append("Final Audit (100k)")
        eps_j_vals.append(float(audit["epsilon_jammer"]))
        eps_r_vals.append(float(audit["epsilon_radar"]))
        eps_t_vals.append(float(audit["epsilon_total"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(iters, iter_eps, marker="o", linewidth=2.0, color="#9467bd", label="Per-Iter Approx ε_total")
    ax1.axhline(0.20, color="#d62728", linestyle="--", linewidth=1.2, label="Closure Threshold (0.20)")
    ax1.set_title("2v2 PSRO Exploitability Progression")
    ax1.set_xlabel("PSRO Iteration")
    ax1.set_ylabel("Approx. Exploitability")
    ax1.set_xticks(iters)
    ax1.grid(alpha=0.25)
    ax1.legend()

    x = np.arange(len(labels))
    w = 0.24
    ax2.bar(x - w, eps_j_vals, w, color="#1f77b4", label="ε_jammer")
    ax2.bar(x, eps_r_vals, w, color="#ff7f0e", label="ε_radar")
    ax2.bar(x + w, eps_t_vals, w, color="#2ca02c", label="ε_total")
    ax2.axhline(0.15, color="#888888", linestyle=":", linewidth=1.1, label="Side Limit (0.15)")
    ax2.axhline(0.20, color="#d62728", linestyle="--", linewidth=1.1, label="Total Limit (0.20)")
    for i, val in enumerate(eps_t_vals):
        ax2.text(x[i] + w, val + 0.005, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title("Independent External Probe Closure Audit")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Exploitability Estimate")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    return save_figure(
        fig, output_dir, "team_psro_closure_progression", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def _plot_team_tactics(
    summary: dict[str, object],
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 2v2 纳什均衡下蓝方战术分工、红方组网 ECCM 协同与联合干扰样式热力图。"""

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 1. 蓝方 5 类战术协同占比
    j_labels = ["Focus\nHetero", "Focus\nHomo", "Split\nTarget", "Single\nActive", "Both\nNo-Jam"]
    j_vals = [
        100.0 * float(summary["focus_hetero_rate"]),
        100.0 * float(summary["focus_homo_rate"]),
        100.0 * float(summary["split_target_rate"]),
        100.0 * float(summary["single_active_rate"]),
        100.0 * float(summary["both_no_jam_rate"]),
    ]
    j_colors = ["#1f77b4", "#aec7e8", "#2ca02c", "#ff7f0e", "#c7c7c7"]
    bars1 = ax1.bar(j_labels, j_vals, color=j_colors)
    for bar, val in zip(bars1, j_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_title("Jammer Team Tactical Breakdown")
    ax1.set_ylabel("Step Share (%)")
    ax1.grid(axis="y", alpha=0.25)

    # 2. 红方组网 4 类 ECCM 协同占比 + 数据链引导注释
    r_labels = ["Hetero\nECCM", "Homo\nECCM", "Partial\nNormal", "Both\nNormal"]
    r_vals = [
        100.0 * float(summary["radar_hetero_eccm_rate"]),
        100.0 * float(summary["radar_homo_eccm_rate"]),
        100.0 * float(summary["radar_partial_normal_rate"]),
        100.0 * float(summary["radar_both_normal_rate"]),
    ]
    r_colors = ["#d62728", "#ff9896", "#9467bd", "#c7c7c7"]
    bars2 = ax2.bar(r_labels, r_vals, color=r_colors)
    for bar, val in zip(bars2, r_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    cue_val = float(summary.get("mean_cue_strength", 0.0))
    ax2.set_title(f"Networked Radar ECCM (Mean Cue={cue_val:.4f})")
    ax2.set_ylabel("Step Share (%)")
    ax2.grid(axis="y", alpha=0.25)

    # 3. 蓝方联合干扰样式 4×4 热力图
    pair_freqs = dict(summary.get("jammer_pattern_pair_frequencies", {}))  # type: ignore[arg-type]
    mat = np.zeros((len(PATTERN_ORDER), len(PATTERN_ORDER)), dtype=np.float64)
    for i, p1 in enumerate(PATTERN_ORDER):
        for j, p2 in enumerate(PATTERN_ORDER):
            mat[i, j] = 100.0 * float(pair_freqs.get(f"{p1}|{p2}", 0.0))
    im = ax3.imshow(mat, cmap="YlGnBu")
    short = [PATTERN_SHORT_LABELS[p] for p in PATTERN_ORDER]
    ax3.set_xticks(np.arange(len(short)))
    ax3.set_xticklabels(short, rotation=30, ha="right")
    ax3.set_yticks(np.arange(len(short)))
    ax3.set_yticklabels(short)
    ax3.set_xlabel("Jammer 2 Pattern")
    ax3.set_ylabel("Jammer 1 Pattern")
    ax3.set_title("Joint Jamming Pattern Pair (%)")
    vmax = float(np.max(mat)) if mat.size else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if vmax > 0 and val > 0.55 * vmax else "black"
            ax3.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color=text_color)
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    return save_figure(
        fig, output_dir, "team_cooperation_tactics_analysis", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def _plot_cross_architecture_comparison(
    *,
    input_root: Path,
    team_audit_path: Path | None,
    team_coop_path: Path | None,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """绘制 1v1 / 2v1 / 2v2 三代对抗博弈架构的核心终审指标横向对比图。"""

    entries: list[tuple[str, float, float, float, float, float]] = []

    single_path = input_root / "single_radar_game" / "final_closure_audit" / "final_closure_audit.json"
    if single_path.is_file():
        d = read_plot_json(single_path)
        nm = dict(d.get("nash_mixture_audit", d.get("audit_meta_vs_meta", d)))  # type: ignore[arg-type]
        entries.append(
            (
                "1v1\nPPO",
                float(nm.get("jammer_mean_return", d.get("restricted_game_value", 0.0))),
                100.0 * float(nm.get("success_rate", 0.0)),
                float(nm.get("mean_episode_length", 0.0)),
                float(nm.get("mean_resource_used", 0.0)),
                float(d.get("epsilon_total", 0.0)),
            )
        )

    dual_path = input_root / "dual_radar_game" / "final_closure_audit" / "final_closure_audit.json"
    if dual_path.is_file():
        d = read_plot_json(dual_path)
        nm = dict(d["nash_mixture_audit"])  # type: ignore[arg-type]
        entries.append(
            (
                "2v1\nMAPPO",
                float(nm["jammer_mean_return"]),
                100.0 * float(nm["success_rate"]),
                float(nm["mean_episode_length"]),
                float(nm["mean_resource_used"]),
                float(d["epsilon_total"]),
            )
        )

    if team_audit_path is not None and team_audit_path.is_file():
        d = read_plot_json(team_audit_path)
        nm = dict(d["nash_mixture_audit"])  # type: ignore[arg-type]
        entries.append(
            (
                "2v2\nTeam",
                float(nm["jammer_mean_return"]),
                100.0 * float(nm["success_rate"]),
                float(nm["mean_episode_length"]),
                float(nm["mean_resource_used"]),
                float(d["epsilon_total"]),
            )
        )
    elif team_coop_path is not None and team_coop_path.is_file():
        d = read_plot_json(team_coop_path)
        nm = dict(d["nash_mixture_summary"])  # type: ignore[arg-type]
        entries.append(
            (
                "2v2\nTeam",
                float(nm["jammer_mean_return"]),
                100.0 * float(nm["success_rate"]),
                float(nm["mean_episode_length"]),
                float(nm["mean_resource_used"]),
                0.0,
            )
        )

    labels = [e[0] for e in entries]
    metric_specs = (
        ("Nash Return", [e[1] for e in entries], "#1f77b4", "{:.3f}"),
        ("Success Rate (%)", [e[2] for e in entries], "#2ca02c", "{:.1f}%"),
        ("Mean Steps", [e[3] for e in entries], "#ff7f0e", "{:.1f}"),
        ("Total Resource", [e[4] for e in entries], "#9467bd", "{:.3f}"),
        ("Audit ε_total", [e[5] for e in entries], "#d62728", "{:.4f}"),
    )

    fig, axes = plt.subplots(1, len(metric_specs), figsize=(16.0, 4.0))
    for ax, (title, vals, color, fmt) in zip(axes, metric_specs):
        bars = ax.bar(labels, vals, color=color, width=0.58)
        for bar, val in zip(bars, vals):
            va = "bottom" if val >= 0 else "top"
            offset = 0.02 * (abs(max(vals) - min(vals)) or 1.0)
            y_pos = val + offset if val >= 0 else val - offset
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                fmt.format(val),
                ha="center",
                va=va,
                fontsize=8.5,
            )
        ax.axhline(0.0, color="#666666", linewidth=0.7)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if min(vals) < 0:
            ax.set_ylim(min(vals) * 1.2, max(max(vals), 0.1) * 1.25)
        else:
            ax.set_ylim(0.0, max(max(vals), 0.01) * 1.18)

    fig.suptitle("Cross-Architecture Zero-Sum Game Comparison (1v1 vs 2v1 vs 2v2)", fontsize=12)
    return save_figure(
        fig, output_dir, "team_vs_dual_single_comparison", dpi=dpi, log_tag="TEAM_PLOTS"
    )


def generate_team_game_plots(
    *,
    input_root: Path,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
    skip_missing: bool = False,
) -> dict[str, object]:
    """根据冻结的 2v2 博弈产物目录生成全套 8 张 300-DPI 出版级插图与溯源清单。"""

    configure_matplotlib()
    input_root = input_root.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    team_root = input_root / "team_radar_game"
    selfplay_dir = team_root / "team_selfplay"
    psro_dir = team_root / "team_psro"
    audit_path = team_root / "final_closure_audit" / "final_closure_audit.json"

    generated: list[str] = []
    sources: dict[str, str] = {}

    def _record_source(key: str, path: Path) -> bool:
        if path.is_file():
            sources[key] = file_sha256(path)
            return True
        if not skip_missing:
            raise FileNotFoundError(f"missing required 2v2 plot source: {path}")
        return False

    # 1 & 2: Phase-2 Self-Play
    sp_csv = selfplay_dir / "crossplay_matrix.csv"
    if _record_source("team_selfplay_crossplay_csv", sp_csv):
        generated.extend(
            str(p)
            for p in _plot_crossplay_heatmap(
                sp_csv,
                output_dir,
                stem="team_selfplay_crossplay_heatmap",
                title="2v2 Team Self-Play Crossplay (Jammer Team Return)",
                dpi=dpi,
            )
        )
    sp_manifest = selfplay_dir / "manifest.json"
    if _record_source("team_selfplay_manifest", sp_manifest):
        generated.extend(
            str(p) for p in _plot_selfplay_selection(sp_manifest, output_dir, dpi=dpi)
        )

    # 3, 4, 5, 6: Phase-3 MAPPO-PSRO + Audit
    psro_manifest = psro_dir / "manifest.json"
    if _record_source("team_psro_manifest", psro_manifest):
        generated.extend(
            str(p) for p in _plot_psro_value_and_support(psro_dir, output_dir, dpi=dpi)
        )
        generated.extend(
            str(p) for p in _plot_psro_br_selection(psro_dir, output_dir, dpi=dpi)
        )
        final_csv = psro_dir / "final_crossplay_matrix.csv"
        if _record_source("team_psro_final_crossplay_csv", final_csv):
            generated.extend(
                str(p)
                for p in _plot_crossplay_heatmap(
                    final_csv,
                    output_dir,
                    stem="team_psro_final_crossplay_heatmap",
                    title="2v2 Team MAPPO-PSRO Final Crossplay Matrix",
                    dpi=dpi,
                )
            )
        audit_arg = audit_path if audit_path.is_file() else None
        if audit_arg is not None:
            sources["team_final_audit"] = file_sha256(audit_arg)
        generated.extend(
            str(p)
            for p in _plot_closure_progression(psro_dir, audit_arg, output_dir, dpi=dpi)
        )

        # 7: 2v2 双边战术协同分析（优先读取最终 1000 回合审计，否则回退开发集协同统计）
        coop_path = psro_dir / "team_cooperation_analysis.json"
        if audit_arg is not None:
            summary_for_tactics = dict(read_plot_json(audit_arg)["nash_mixture_audit"])  # type: ignore[arg-type]
        elif _record_source("team_cooperation_analysis", coop_path):
            summary_for_tactics = dict(read_plot_json(coop_path)["nash_mixture_summary"])  # type: ignore[arg-type]
        else:
            summary_for_tactics = None

        if summary_for_tactics is not None:
            generated.extend(
                str(p)
                for p in _plot_team_tactics(summary_for_tactics, output_dir, dpi=dpi)
            )

        # 8: 跨场景对比（1v1 / 2v1 / 2v2）
        generated.extend(
            str(p)
            for p in _plot_cross_architecture_comparison(
                input_root=input_root,
                team_audit_path=audit_arg,
                team_coop_path=coop_path if coop_path.is_file() else None,
                output_dir=output_dir,
                dpi=dpi,
            )
        )

    manifest = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "dpi": int(dpi),
        "generated_files": generated,
        "source_sha256": sources,
    }
    manifest_file = output_dir / "team_figures_manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[TEAM_PLOTS] generated {len(generated)} figures -> {output_dir}", flush=True)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 2v2 组网雷达团队对抗博弈出版级插图")
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT, help="实验结果根目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="插图输出目录")
    parser.add_argument("--dpi", type=int, default=DPI, help="导出 PNG 分辨率")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        default=SKIP_MISSING,
        help="缺少部分源目录时跳过而非报错",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    generate_team_game_plots(
        input_root=args.input_root,
        output_dir=args.output_dir,
        dpi=args.dpi,
        skip_missing=bool(args.skip_missing),
    )


if __name__ == "__main__":
    main()

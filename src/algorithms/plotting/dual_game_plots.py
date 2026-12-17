"""2v1 双干扰机协同对抗自适应雷达（MAPPO-PSRO）研究结果图表生成器（只读冻结结果）。

VS Code 直接运行（默认读取 ``local_runs/formal`` -> 输出至 ``local_runs/figures``）：
    python src/algorithms/plotting/dual_game_plots.py

生成 8 张 300-DPI 出版级插图：
1. ``dual_selfplay_crossplay_heatmap.png``：Phase-2 2v1 交替自博弈交叉对战收益热力图；
2. ``dual_selfplay_checkpoint_selection.png``：Phase-2 2v1 交替自博弈各阶段最优 checkpoint 选中步数与验证收益；
3. ``dual_psro_restricted_game_value.png``：受限纳什博弈价值与可利用度演化双子图（含可选续训分界）；
4. ``dual_psro_br_checkpoint_selection.png``：2v1 PSRO 各轮干扰机/雷达近似最优响应（BR）checkpoint 选中步数与收益；
5. ``dual_psro_final_crossplay_heatmap.png``：最终冻结策略种群 1000 回合交叉对战热力图；
6. ``dual_psro_closure_progression.png``：100k 步独立闭合审计对比图；
7. ``dual_cooperation_pattern_analysis.png``：2v1 纳什均衡下双机联合干扰样式热力图与协同分工柱状图；
8. ``dual_vs_single_game_comparison.png``：等总预算下 1v1 PPO-PSRO 与 2v1 MAPPO-PSRO 纳什均衡性能对比图。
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
    """根据交叉对战 CSV 绘制 2v1 干扰机团队-雷达平均回报热力图。"""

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
    ax.set_xlabel("Radar policy")
    ax.set_ylabel("Jammer team policy (MAPPO)")
    ax.set_xticks(np.arange(len(radar_ids)))
    ax.set_xticklabels(radar_ids, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(jammer_ids)))
    ax.set_yticklabels(jammer_ids)
    if len(jammer_ids) * len(radar_ids) <= 320:
        fontsize = 6.5 if len(jammer_ids) * len(radar_ids) > 150 else 7.5
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=fontsize,
                    )
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Jammer team mean return")
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="DUAL_PLOTS")


def _iteration_exploitability(payload: dict[str, object]) -> float:
    """从单轮 iteration_<N>.json 中提取该轮新训练双侧 BR 对前一轮均衡的近似可利用度。"""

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


def _plot_psro_trajectory(
    *,
    psro_dir: Path,
    cont_dir: Path | None,
    cont_v2_dir: Path | None,
    psro_audit_path: Path | None,
    cont_audit_path: Path | None,
    cont_v2_audit_path: Path | None,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """绘制 2v1 MAPPO-PSRO 全流程（1~8 轮 -> Phase-3.1 -> Phase-3.2）博弈值与可利用度演化。"""

    stage_dirs = [psro_dir]
    if cont_dir is not None and cont_dir.is_dir():
        stage_dirs.append(cont_dir)
    if cont_v2_dir is not None and cont_v2_dir.is_dir():
        stage_dirs.append(cont_v2_dir)

    iterations: list[int] = []
    values: list[float] = []
    eps_iters: list[int] = []
    eps_totals: list[float] = []

    psro_last_iter = 0
    for stage_idx, stage_dir in enumerate(stage_dirs):
        paths = sorted(stage_dir.glob("iteration_*.json"), key=psro_iteration_number)
        for idx, path in enumerate(paths):
            payload = read_plot_json(path)
            iteration = int(payload["iteration"])
            if stage_idx == 0:
                psro_last_iter = max(psro_last_iter, iteration)
            pre_value = float(dict(payload["pre_solution"])["value"])  # type: ignore[arg-type]
            post_value = float(dict(payload["post_solution"])["value"])  # type: ignore[arg-type]
            if stage_idx == 0 and idx == 0:
                iterations.append(0)
                values.append(pre_value)
            iterations.append(iteration)
            values.append(post_value)
            eps_iters.append(iteration - 1)
            eps_totals.append(_iteration_exploitability(payload))

    dev_exploit_path = psro_dir / "exploitability.json"
    if dev_exploit_path.is_file() and psro_last_iter > 0:
        dev_payload = read_plot_json(dev_exploit_path)
        if psro_last_iter not in eps_iters:
            eps_iters.append(psro_last_iter)
            eps_totals.append(float(dev_payload["epsilon_total"]))

    sorted_eps = sorted(zip(eps_iters, eps_totals), key=lambda pair: pair[0])
    eps_iters = [pair[0] for pair in sorted_eps]
    eps_totals = [pair[1] for pair in sorted_eps]

    fig, (ax_val, ax_eps) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    tick_labels = ["0\n(Init)" if item == 0 else str(item) for item in iterations]

    # 左图：(a) 受限博弈纳什值演化（含可选续训分界）
    ax_val.plot(iterations, values, marker="o", linewidth=2.0, color="tab:blue")
    def _stage_tag(stage_dir: Path, promoted_label: str) -> str:
        manifest_path = stage_dir / "manifest.json"
        if not manifest_path.is_file():
            return promoted_label
        manifest = read_plot_json(manifest_path)
        steps = int(dict(manifest.get("runtime", {})).get("total_steps", 0))
        eps = int(manifest.get("meta_game_episode_count", 0))
        step_text = f"{steps // 1000}k" if steps >= 1000 else str(steps)
        if eps >= 1000:
            return f"{promoted_label}\n({step_text}, {eps // 1000}k-ep)"
        if eps > 0:
            return f"{promoted_label}\n({step_text}, {eps}-ep)"
        return f"{promoted_label}\n({step_text})"

    has_cont = cont_dir is not None and cont_dir.is_dir()
    has_cont_v2 = cont_v2_dir is not None and cont_v2_dir.is_dir()
    if max(iterations) >= 9 and has_cont:
        ax_val.axvline(8.5, color="gray", linestyle=":", linewidth=1.2)
        ax_val.text(
            8.58,
            min(values),
            _stage_tag(cont_dir, "+J_EXT1"),  # type: ignore[arg-type]
            fontsize=7.5,
            color="dimgray",
            va="bottom",
        )
    if max(iterations) >= 11 and has_cont_v2:
        ax_val.axvline(10.5, color="gray", linestyle=":", linewidth=1.2)
        ax_val.text(
            10.58,
            min(values),
            _stage_tag(cont_v2_dir, "+J_EXT2"),  # type: ignore[arg-type]
            fontsize=7.5,
            color="dimgray",
            va="bottom",
        )

    ax_val.set_xticks(iterations)
    ax_val.set_xticklabels(tick_labels)
    val_min, val_max = min(values), max(values)
    val_pad = max((val_max - val_min) * 0.30, 0.03)
    ax_val.set_ylim(val_min - val_pad, val_max + val_pad)
    ax_val.set_title("(a) 2v1 Restricted-game Nash value")
    ax_val.set_xlabel("PSRO iteration")
    ax_val.set_ylabel("Restricted-game value")
    for idx, (x, y) in enumerate(zip(iterations, values, strict=True)):
        if idx == 0:
            place_below = values[1] >= y if len(values) > 1 else False
        elif idx == len(values) - 1:
            place_below = values[idx - 1] >= y
        else:
            place_below = (y < values[idx - 1] and y <= values[idx + 1]) or (
                y <= values[idx - 1] and y < values[idx + 1]
            )
        ax_val.annotate(
            f"{y:.3f}",
            (x, y),
            xytext=(0, -12 if place_below else 7),
            textcoords="offset points",
            ha="center",
            va="top" if place_below else "bottom",
            fontsize=7.5,
        )

    # 右图：(b) 近似可利用度曲线 + 100k 独立闭合审计点
    ax_eps.plot(
        eps_iters,
        eps_totals,
        marker="o",
        linewidth=1.8,
        color="tab:blue",
        label="In-loop BR approx. exploitability",
    )
    threshold = 0.20
    audit_points: list[tuple[int, float, bool, str]] = []
    for iter_x, path, tag in (
        (psro_last_iter or max(iterations), psro_audit_path, "PSRO audit"),
        (10, cont_audit_path, "Phase-3.1 audit"),
        (12, cont_v2_audit_path, "Phase-3.2 audit"),
    ):
        if path is not None and path.is_file():
            payload = read_plot_json(path)
            threshold = float(dict(payload["closure_thresholds"])["total_max"])  # type: ignore[arg-type]
            audit_points.append(
                (
                    iter_x,
                    float(payload["epsilon_total"]),
                    bool(payload["closure_passed"]),
                    tag,
                )
            )

    ax_eps.axhline(
        threshold,
        color="tab:orange",
        linestyle="--",
        linewidth=1.6,
        label=f"Acceptance threshold ({threshold:.2f})",
    )
    if max(iterations) >= 9 and has_cont:
        ax_eps.axvline(8.5, color="gray", linestyle=":", linewidth=1.2)
    if max(iterations) >= 11 and has_cont_v2:
        ax_eps.axvline(10.5, color="gray", linestyle=":", linewidth=1.2)

    plotted_fail = False
    plotted_pass = False
    for iter_x, eps_val, passed, _tag in audit_points:
        color = "tab:green" if passed else "tab:red"
        label = None
        if passed and not plotted_pass:
            label = "100k closure audit (PASS)"
            plotted_pass = True
        elif not passed and not plotted_fail:
            label = "100k closure audit (FAIL)"
            plotted_fail = True
        ax_eps.scatter(
            [iter_x],
            [eps_val],
            marker="D",
            s=56,
            color=color,
            zorder=6,
            label=label,
        )
        offset_x = -8 if iter_x == max(iterations) else 6
        ha = "right" if iter_x == max(iterations) else "left"
        ax_eps.annotate(
            f"{eps_val:.3f}",
            (iter_x, eps_val),
            xytext=(offset_x, 6 if not passed else -10),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8,
            fontweight="bold",
            color="darkgreen" if passed else "darkred",
        )

    all_eps = [*eps_totals, threshold, *(pt[1] for pt in audit_points)]
    ax_eps.set_xticks(iterations)
    ax_eps.set_xticklabels(tick_labels)
    ax_eps.set_ylim(-0.04, max(all_eps) * 1.18)
    ax_eps.set_title("(b) Approximate exploitability & closure audits")
    ax_eps.set_xlabel("PSRO iteration")
    ax_eps.set_ylabel("Approximate exploitability $\\varepsilon$")
    ax_eps.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

    return save_figure(
        fig,
        output_dir,
        "dual_psro_restricted_game_value",
        dpi=dpi,
        log_tag="DUAL_PLOTS",
    )


def _stage_budget_label(prefix: str, stage_dir: Path | None) -> str:
    if stage_dir is None or not (stage_dir / "manifest.json").is_file():
        return prefix
    manifest = read_plot_json(stage_dir / "manifest.json")
    steps = int(dict(manifest.get("runtime", {})).get("total_steps", 0))
    eps = int(manifest.get("meta_game_episode_count", 0))
    step_text = f"{steps // 1000}k BR" if steps >= 1000 else f"{steps} BR"
    if eps > 0:
        eps_text = f"{eps // 1000}k-ep" if eps >= 1000 else f"{eps}-ep"
        return f"{prefix}\n({step_text}, {eps_text})"
    return f"{prefix}\n({step_text})"


def _plot_closure_progression(
    *,
    psro_dir: Path | None,
    cont_dir: Path | None,
    cont_v2_dir: Path | None,
    psro_audit_path: Path,
    cont_audit_path: Path | None,
    cont_v2_audit_path: Path | None,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """对比主 PSRO 与可选续训阶段的 100k 独立闭合审计双侧及总可利用度。"""

    n_rounds = (
        len(list(psro_dir.glob("iteration_*.json")))
        if psro_dir is not None and psro_dir.is_dir()
        else 8
    )
    psro_prefix = f"{n_rounds}-round PSRO" if n_rounds > 0 else "PSRO"
    stages: list[tuple[str, dict[str, object]]] = [
        (_stage_budget_label(psro_prefix, psro_dir), read_plot_json(psro_audit_path))
    ]
    if cont_audit_path is not None and cont_audit_path.is_file():
        stages.append(
            (_stage_budget_label("Phase-3.1 (+J_EXT1)", cont_dir), read_plot_json(cont_audit_path))
        )
    if cont_v2_audit_path is not None and cont_v2_audit_path.is_file():
        stages.append(
            (_stage_budget_label("Phase-3.2 (+J_EXT2)", cont_v2_dir), read_plot_json(cont_v2_audit_path))
        )

    labels = [item[0] for item in stages]
    eps_j = np.asarray([float(item[1]["epsilon_jammer"]) for item in stages])
    eps_r = np.asarray([float(item[1]["epsilon_radar"]) for item in stages])
    eps_t = np.asarray([float(item[1]["epsilon_total"]) for item in stages])
    thresholds = dict(stages[-1][1]["closure_thresholds"])  # type: ignore[arg-type]
    side_max = float(thresholds["side_max"])
    total_max = float(thresholds["total_max"])

    x = np.arange(len(stages))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    b1 = ax.bar(x - width, eps_j, width, label=r"Jammer team $\varepsilon_J$")
    b2 = ax.bar(x, eps_r, width, label=r"Radar $\varepsilon_R$")
    b3 = ax.bar(x + width, eps_t, width, label=r"Total $\varepsilon_{\mathrm{total}}$")

    ax.axhline(
        side_max,
        color="tab:purple",
        linestyle=":",
        linewidth=1.5,
        label=f"Side threshold ({side_max:.2f})",
    )
    ax.axhline(
        total_max,
        color="tab:red",
        linestyle="--",
        linewidth=1.6,
        label=f"Total threshold ({total_max:.2f})",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.004,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx, (_label, payload) in enumerate(stages):
        passed = bool(payload["closure_passed"])
        ax.text(
            idx,
            max(eps_t[idx], eps_j[idx]) + 0.024,
            "PASS" if passed else "FAIL",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="darkgreen" if passed else "darkred",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Exploitability $\\varepsilon$ (100k probe, 1000 episodes)")
    ax.set_title("2v1 MAPPO-PSRO fresh closure audit progression")
    ax.set_ylim(0.0, max(float(np.max(eps_t)), total_max) * 1.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)
    return save_figure(
        fig, output_dir, "dual_psro_closure_progression", dpi=dpi, log_tag="DUAL_PLOTS"
    )


def _plot_cooperation_patterns(
    audit_path: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制终版 2v1 纳什均衡下双机联合干扰模式热力图与协同分工统计。"""

    payload = read_plot_json(audit_path)
    summary_raw = payload.get("nash_mixture_audit") or payload["nash_mixture_summary"]
    summary = dict(summary_raw)  # type: ignore[arg-type]
    pair_freqs = {
        str(k): float(v)
        for k, v in dict(summary["pattern_pair_frequencies"]).items()  # type: ignore[arg-type]
    }

    grid = np.zeros((len(PATTERN_ORDER), len(PATTERN_ORDER)), dtype=np.float64)
    for i, p1 in enumerate(PATTERN_ORDER):
        for j, p2 in enumerate(PATTERN_ORDER):
            grid[i, j] = 100.0 * pair_freqs.get(f"{p1}|{p2}", 0.0)

    # 左图只突出“至少一方积极干扰”的 15 个非 (No-Jam, No-Jam) 联合单元，避免 74.8% 把配色压扁
    masked_grid = grid.copy()
    masked_grid[3, 3] = np.nan

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    short_labels = [PATTERN_SHORT_LABELS[p] for p in PATTERN_ORDER]
    cmap = plt.cm.YlGnBu.with_extremes(bad="#f0f0f0")
    vmax = max(float(np.nanmax(masked_grid)), 5.0)
    im = ax_map.imshow(masked_grid, cmap=cmap, vmin=0.0, vmax=vmax)
    ax_map.set_xticks(np.arange(4))
    ax_map.set_xticklabels(short_labels, rotation=20, ha="right")
    ax_map.set_yticks(np.arange(4))
    ax_map.set_yticklabels(short_labels)
    ax_map.set_xlabel("Jammer 2 pattern")
    ax_map.set_ylabel("Jammer 1 pattern")
    ax_map.set_title("(a) Active joint-pattern frequencies (%)")

    for i in range(4):
        for j in range(4):
            val = grid[i, j]
            if i == 3 and j == 3:
                ax_map.text(
                    j,
                    i,
                    f"{val:.1f}%\n(Idle)",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="dimgray",
                )
            else:
                text_color = "white" if val > 0.55 * vmax else "black"
                ax_map.text(
                    j,
                    i,
                    f"{val:.2f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )
    cbar = fig.colorbar(im, ax=ax_map)
    cbar.set_label("Step share (%)")

    # 右图：协同机制汇总 + 雷达 ECCM 分布
    hetero = 100.0 * float(summary["heterogeneous_active_rate"])
    homo = 100.0 * float(summary["homogeneous_active_rate"])
    single = 100.0 * float(summary["single_active_rate"])
    radar_freq = dict(summary["radar_action_frequencies"])  # type: ignore[arg-type]
    anti_dec = 100.0 * float(radar_freq.get("ANTI_DECEPTION", 0.0))
    anti_comp = 100.0 * float(radar_freq.get("ANTI_COMPOSITE", 0.0))
    anti_sup = 100.0 * float(radar_freq.get("ANTI_SUPPRESSION", 0.0))

    bar_labels = [
        "Heterogeneous\n(both active)",
        "Homogeneous\n(overlap)",
        "Single-active\n(staggered)",
        "Radar\nAnti-Decep.",
        "Radar\nAnti-Comp.",
        "Radar\nAnti-Supp.",
    ]
    bar_vals = [hetero, homo, single, anti_dec, anti_comp, anti_sup]
    bar_colors = [
        "tab:green",
        "tab:red",
        "tab:blue",
        "tab:orange",
        "tab:orange",
        "tab:orange",
    ]
    x = np.arange(len(bar_labels))
    bars = ax_bar.bar(x, bar_vals, color=bar_colors, alpha=0.88)
    ax_bar.axvline(2.5, color="gray", linestyle=":", linewidth=1.2)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=8.5)
    ax_bar.set_ylabel("Step share (%)")
    ax_bar.set_ylim(0.0, max(bar_vals) * 1.22)
    ax_bar.set_title("(b) Emergent division of labor vs. radar ECCM")
    for bar, val in zip(bars, bar_vals, strict=True):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    return save_figure(
        fig,
        output_dir,
        "dual_cooperation_pattern_analysis",
        dpi=dpi,
        log_tag="DUAL_PLOTS",
    )


def _plot_1v1_vs_2v1_comparison(
    *,
    single_audit_path: Path,
    dual_audit_path: Path,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """对比等总初始资源（[0.78, 1.0]）下 1v1 PPO-PSRO 与 2v1 MAPPO-PSRO 最终审计表现。"""

    single = read_plot_json(single_audit_path)
    dual = read_plot_json(dual_audit_path)
    s_meta = dict(single["audit_meta_vs_meta"])  # type: ignore[arg-type]
    d_meta = dict(dual["nash_mixture_audit"])  # type: ignore[arg-type]

    metrics = [
        ("Nash mean return", float(s_meta["jammer_mean_return"]), float(d_meta["jammer_mean_return"])),
        ("Success rate", float(s_meta["success_rate"]), float(d_meta["success_rate"])),
        ("Mean episode length", float(s_meta["mean_episode_length"]), float(d_meta["mean_episode_length"])),
        ("Mean resource used", float(s_meta["mean_resource_used"]), float(d_meta["mean_resource_used"])),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.8))
    for ax, (title, s_val, d_val) in zip(axes, metrics, strict=True):
        bars = ax.bar(
            ["1v1\nPPO-PSRO", "2v1\nMAPPO-PSRO"],
            [s_val, d_val],
            color=["tab:gray", "tab:blue"],
            width=0.55,
        )
        ax.set_title(title, fontsize=10)
        upper = max(s_val, d_val) * 1.24
        ax.set_ylim(0.0, upper)
        fmt = "{:.3f}" if max(s_val, d_val) < 2.0 else "{:.2f}"
        for bar, val in zip(bars, (s_val, d_val), strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02 * upper,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    fig.suptitle(
        "Equal total budget ([0.78, 1.0]): 1v1 PPO-PSRO vs. 2v1 MAPPO-PSRO (1000 audit episodes)",
        fontsize=11,
        y=1.03,
    )
    return save_figure(
        fig,
        output_dir,
        "dual_vs_single_game_comparison",
        dpi=dpi,
        log_tag="DUAL_PLOTS",
    )


def _plot_dual_selfplay_checkpoint_selection(
    manifest_path: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制 2v1 交替自博弈各阶段（J1..R3）最优 checkpoint 的选中步数及验证自身收益。"""

    payload = read_plot_json(manifest_path)
    stages = list(payload["stages"])  # type: ignore[arg-type]
    labels: list[str] = []
    steps: list[float] = []
    own_returns: list[float] = []
    for raw in stages:
        record = dict(raw)  # type: ignore[arg-type]
        labels.append(str(record["policy_id"]))
        step_val = record.get("selected_step", record.get("global_step", 0))
        steps.append(float(step_val))
        own_returns.append(float(record["validation_own_mean_return"]))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = list(range(len(labels)))
    ax.plot(x, steps, marker="o", linewidth=1.6, color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    upper = max(max(steps, default=1.0) * 1.18, 1.0)
    ax.set_ylim(0.0, upper)
    ax.set_title("2v1 Self-Play selected checkpoints")
    ax.set_xlabel("Newly trained policy")
    ax.set_ylabel("Selected environment step")
    for idx, (step, own_return) in enumerate(zip(steps, own_returns, strict=True)):
        ax.text(idx, step, f"  V={own_return:.3f}", va="bottom", fontsize=8)
    return save_figure(
        fig,
        output_dir,
        "dual_selfplay_checkpoint_selection",
        dpi=dpi,
        log_tag="DUAL_PLOTS",
    )


def _plot_dual_psro_br_checkpoint_selection(
    *,
    psro_dir: Path,
    cont_dir: Path | None,
    cont_v2_dir: Path | None,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """绘制 2v1 PSRO 各轮干扰机/雷达近似最优响应（BR）被选中 checkpoint 的步数与收益。"""

    stage_dirs = [psro_dir]
    if cont_dir is not None and cont_dir.is_dir():
        stage_dirs.append(cont_dir)
    if cont_v2_dir is not None and cont_v2_dir.is_dir():
        stage_dirs.append(cont_v2_dir)

    iterations: list[int] = []
    jammer_steps: list[float] = []
    radar_steps: list[float] = []
    jammer_returns: list[float] = []
    radar_returns: list[float] = []
    for stage_dir in stage_dirs:
        paths = sorted(stage_dir.glob("iteration_*.json"), key=psro_iteration_number)
        for path in paths:
            payload = read_plot_json(path)
            jammer = dict(payload["jammer_br_metadata"])  # type: ignore[arg-type]
            radar = dict(payload["radar_br_metadata"])  # type: ignore[arg-type]
            iterations.append(int(payload["iteration"]))
            jammer_steps.append(float(jammer["global_step"]))
            radar_steps.append(float(radar["global_step"]))
            jammer_returns.append(float(jammer["validation_own_mean_return"]))
            radar_returns.append(float(radar["validation_own_mean_return"]))

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    ax.plot(iterations, jammer_steps, marker="o", linewidth=1.6, label="Jammer team BR")
    ax.plot(iterations, radar_steps, marker="s", linewidth=1.6, label="Radar BR")
    ax.set_xticks(iterations)
    upper = max(max(jammer_steps + radar_steps, default=1.0) * 1.23, 1.0)
    ax.set_ylim(0.0, upper)
    ax.set_title("2v1 MAPPO-PSRO approximate-BR checkpoint selection")
    ax.set_xlabel("PSRO iteration")
    ax.set_ylabel("Selected environment step")
    for iteration, step, own_return in zip(
        iterations, jammer_steps, jammer_returns, strict=True
    ):
        ax.text(
            iteration, step, f" J:{own_return:.2f}", va="bottom", ha="left", fontsize=7
        )
    for iteration, step, own_return in zip(
        iterations, radar_steps, radar_returns, strict=True
    ):
        ax.text(
            iteration, step, f" R:{own_return:.2f}", va="top", ha="right", fontsize=7
        )
    ax.legend(frameon=False)
    return save_figure(
        fig,
        output_dir,
        "dual_psro_br_checkpoint_selection",
        dpi=dpi,
        log_tag="DUAL_PLOTS",
    )


def _write_manifest(
    *,
    input_root: Path,
    output_dir: Path,
    generated: list[Path],
    sources: list[Path],
) -> None:
    payload = {
        "generator": "algorithms.plotting.dual_game_plots",
        "input_root": str(input_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "generated_files": [str(path.resolve()) for path in generated],
        "source_files": {
            str(path.resolve()): {
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(set(sources), key=lambda value: str(value))
        },
    }
    path = output_dir / "dual_figures_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[DUAL_PLOTS] wrote {path}", flush=True)


def generate_all(
    *,
    input_root: Path,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
    skip_missing: bool = False,
) -> list[Path]:
    """批量生成全部 2v1 协同博弈研究结果图表。"""

    configure_matplotlib(dpi=dpi)
    dual_dir = input_root / "dual_radar_game"
    if (dual_dir / "dual_selfplay").is_dir():
        phase2_dir = dual_dir / "dual_selfplay"
    else:
        phase2_dir = dual_dir / "phase3_source" / "phase2_source"

    if (dual_dir / "dual_psro").is_dir():
        psro_dir = dual_dir / "dual_psro"
    else:
        psro_dir = dual_dir / "phase3_source" / "psro"

    psro_audit = dual_dir / "final_closure_audit" / "final_closure_audit.json"
    raw_cont_dir = dual_dir / "continuation"
    raw_cont_audit = dual_dir / "continuation_closure_audit" / "final_closure_audit.json"
    raw_cont_v2_dir = dual_dir / "continuation_v2"
    raw_cont_v2_audit = (
        dual_dir / "continuation_v2_closure_audit" / "final_closure_audit.json"
    )

    def _matches_psro_root(manifest_dir: Path, expected_parent: Path) -> bool:
        manifest_path = manifest_dir / "manifest.json"
        if not manifest_path.is_file():
            return False
        src = str(read_plot_json(manifest_path).get("psro_source_root", ""))
        if not src:
            return True
        src_norm = src.replace("\\", "/").rstrip("/")
        return src_norm.endswith(expected_parent.name)

    cont_valid = _matches_psro_root(raw_cont_dir, psro_dir)
    cont_dir = raw_cont_dir if cont_valid else (dual_dir / "__missing_continuation__")
    cont_audit = raw_cont_audit if cont_valid else (dual_dir / "__missing_cont_audit__.json")
    cont_v2_valid = cont_valid and _matches_psro_root(raw_cont_v2_dir, raw_cont_dir)
    cont_v2_dir = raw_cont_v2_dir if cont_v2_valid else (dual_dir / "__missing_continuation_v2__")
    cont_v2_audit = raw_cont_v2_audit if cont_v2_valid else (dual_dir / "__missing_cont_v2_audit__.json")

    single_audit = (
        input_root / "single_radar_game" / "final_closure_audit" / "final_closure_audit.json"
    )

    generated: list[Path] = []
    used_sources: list[Path] = []

    def _run_if_ready(required: Sequence[Path], fn) -> None:
        missing = [p for p in required if not p.is_file()]
        if missing:
            if not skip_missing:
                raise FileNotFoundError(missing[0])
            print(f"[DUAL_PLOTS] skip missing source: {missing[0]}", flush=True)
            return
        used_sources.extend(required)
        generated.extend(fn())

    latest_psro_dir = next(
        (d for d in (cont_v2_dir, cont_dir, psro_dir) if (d / "full_game_val_crossplay.csv").is_file()),
        psro_dir,
    )
    latest_audit = next(
        (p for p in (cont_v2_audit, cont_audit, psro_audit) if p.is_file()),
        psro_audit,
    )

    # 1. Phase-2 2v1 自博弈交叉对战热力图 & checkpoint 选中图
    phase2_csv = phase2_dir / "game_val_crossplay.csv"
    _run_if_ready(
        [phase2_csv],
        lambda: _plot_crossplay_heatmap(
            phase2_csv,
            output_dir,
            stem="dual_selfplay_crossplay_heatmap",
            title="2v1 Self-Play cross-play payoff matrix (1000 episodes)",
            dpi=dpi,
        ),
    )
    phase2_manifest = phase2_dir / "manifest.json"
    _run_if_ready(
        [phase2_manifest],
        lambda: _plot_dual_selfplay_checkpoint_selection(
            phase2_manifest,
            output_dir,
            dpi=dpi,
        ),
    )

    # 2. 受限博弈值与可利用度演化曲线 & BR checkpoint 选中图
    _run_if_ready(
        [psro_dir / "iteration_1.json", latest_audit],
        lambda: _plot_psro_trajectory(
            psro_dir=psro_dir,
            cont_dir=cont_dir,
            cont_v2_dir=cont_v2_dir,
            psro_audit_path=psro_audit,
            cont_audit_path=cont_audit,
            cont_v2_audit_path=cont_v2_audit,
            output_dir=output_dir,
            dpi=dpi,
        ),
    )
    _run_if_ready(
        [psro_dir / "iteration_1.json"],
        lambda: _plot_dual_psro_br_checkpoint_selection(
            psro_dir=psro_dir,
            cont_dir=cont_dir,
            cont_v2_dir=cont_v2_dir,
            output_dir=output_dir,
            dpi=dpi,
        ),
    )

    # 3. 终版全策略池交叉对战热力图
    final_crossplay_csv = latest_psro_dir / "full_game_val_crossplay.csv"
    _run_if_ready(
        [final_crossplay_csv],
        lambda: _plot_crossplay_heatmap(
            final_crossplay_csv,
            output_dir,
            stem="dual_psro_final_crossplay_heatmap",
            title="2v1 MAPPO-PSRO final population cross-play matrix (1000 episodes)",
            dpi=dpi,
        ),
    )

    # 4. 100k 闭合审计对比柱状图
    _run_if_ready(
        [psro_audit],
        lambda: _plot_closure_progression(
            psro_dir=psro_dir,
            cont_dir=cont_dir,
            cont_v2_dir=cont_v2_dir,
            psro_audit_path=psro_audit,
            cont_audit_path=cont_audit,
            cont_v2_audit_path=cont_v2_audit,
            output_dir=output_dir,
            dpi=dpi,
        ),
    )

    # 5. 2v1 纳什均衡协同模式与分工涌现图
    _run_if_ready(
        [latest_audit],
        lambda: _plot_cooperation_patterns(
            latest_audit, output_dir, dpi=dpi
        ),
    )

    # 6. 1v1 vs 2v1 等预算对比图
    _run_if_ready(
        [single_audit, latest_audit],
        lambda: _plot_1v1_vs_2v1_comparison(
            single_audit_path=single_audit,
            dual_audit_path=latest_audit,
            output_dir=output_dir,
            dpi=dpi,
        ),
    )

    _write_manifest(
        input_root=input_root,
        output_dir=output_dir,
        generated=generated,
        sources=used_sources,
    )
    return generated


def main(argv: Sequence[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口。"""

    parser = argparse.ArgumentParser(
        description="2v1 MAPPO-PSRO 实验结果图表生成器。"
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--skip-missing", action="store_true", default=SKIP_MISSING)
    args = parser.parse_args(argv)
    generate_all(
        input_root=args.input_root,
        output_dir=args.output_dir,
        dpi=args.dpi,
        skip_missing=args.skip_missing,
    )


if __name__ == "__main__":
    main()

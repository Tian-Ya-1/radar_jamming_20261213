"""论文正式实验结果的出版级图表生成器（只读冻结结果，不重新训练）。

VS Code 直接运行（默认读取 ``local_runs/formal`` -> 输出至 ``local_runs/figures``）：
    python src/algorithms/plotting/result_plots.py

涵盖论文第4~7章全部核心结果图：
- 第4章（MDP）：基础深度 RL / 混合动作 PPO 验证曲线与最终回报柱状图、时间感知 Q-learning 曲线；
- 第5章（POMDP）：基础深度 RL / 混合动作 PPO 验证曲线与最终回报柱状图；
- 第6章（双干扰机 MARL）：QMIX 与 MAPPO 验证曲线、最终回报与任务成功率对比；
- 第7章（单雷达零和博弈）：Self-Play 与 8 轮 PSRO 交叉对战热力图、受限博弈值演化与最终闭合审计柱状图。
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
OUTPUT_DIR = Path("local_runs/figures")  # 生成论文结果图的输出目录
DPI = DEFAULT_DPI                        # 导出 PNG 分辨率（默认 300）
SKIP_MISSING = False                     # True：跳过尚未生成的章节或结果文件；False：缺少文件立即报错
# ==============================================================================

# 论文第4/5章按研究问题分组的算法集合（将基础离散算法与混合动作算法拆图展示以保证清晰度）
BASE_DEEP_POLICIES = ("DQN", "PPO", "LSTM_PPO")
HYBRID_POLICIES = ("PPO", "HYBRID_PPO", "HIERARCHICAL_HYBRID_PPO")
MDP_BASE_POLICIES = ("TABULAR_Q", "DQN", "PPO", "LSTM_PPO")

# 算法内部代号到论文图例展示名称的映射
POLICY_LABELS = {
    "TABULAR_Q": "Q-learning",
    "DQN": "DQN",
    "PPO": "PPO",
    "LSTM_PPO": "LSTM-PPO",
    "HYBRID_PPO": "Flat Hybrid-PPO",
    "HIERARCHICAL_HYBRID_PPO": "Hierarchical Hybrid-PPO",
    "DUAL_QMIX": "QMIX",
    "DUAL_MAPPO": "MAPPO",
}


def _label(value: str) -> str:
    """将策略代码名转换为论文图表图例标签。"""

    return POLICY_LABELS.get(value, value)


def _validation_x_key(rows: list[dict[str, str]]) -> str:
    """自动识别验证曲线 CSV 的横轴列名（``step`` / ``episode`` / ``global_step``）。"""

    if not rows:
        raise ValueError("validation file is empty")
    for key in ("step", "episode", "global_step"):
        if key in rows[0]:
            return key
    raise ValueError("validation CSV requires one of: step, episode, global_step")


def _selected_position(
    manifest_path: Path | None, algorithm: str, x_key: str
) -> float | None:
    """从 manifest.json 中查询算法被选中（验证集最优）checkpoint 的横轴步数/回合数。"""

    if manifest_path is None:
        return None
    payload = read_plot_json(manifest_path)
    selected = payload.get("selected")
    if not isinstance(selected, dict):
        return None

    # 兼容多算法套件格式（selected[algorithm]）与单算法格式（selected["algorithm"] == ...）
    algorithm_record = selected.get(algorithm)
    if isinstance(algorithm_record, dict):
        for key in (x_key, "step", "episode", "global_step"):
            value = algorithm_record.get(key)
            if value is not None:
                return float(value)

    if selected.get("algorithm") == algorithm:
        for key in (x_key, "episode", "step", "global_step"):
            value = selected.get(key)
            if value is not None:
                return float(value)
    return None


def _plot_validation_curve(
    csv_path: Path,
    output_dir: Path,
    *,
    stem: str,
    policies: Sequence[str] | None,
    manifest_path: Path | None,
    dpi: int,
) -> list[Path]:
    """绘制单算法或多算法验证集平均回报演化曲线，并用星号标出被选中的最优 checkpoint。"""

    rows = read_plot_csv(csv_path)
    x_key = _validation_x_key(rows)
    algorithm_key = "algorithm" if "algorithm" in rows[0] else None

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        algorithm = row[algorithm_key] if algorithm_key else stem
        if policies is not None and algorithm not in policies:
            continue
        groups.setdefault(algorithm, []).append(row)
    if not groups:
        raise ValueError(f"no requested validation policies in {csv_path}")

    order = list(policies) if policies is not None else list(groups)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    has_selected_marker = False
    for algorithm in order:
        records = groups.get(algorithm)
        if not records:
            continue
        records = sorted(records, key=lambda item: float(item[x_key]))
        xs = [float(item[x_key]) for item in records]
        ys = [float(item["validation_mean_return"]) for item in records]
        ax.plot(
            xs, ys, marker="o", linewidth=1.6, markersize=3.8, label=_label(algorithm)
        )

        # 若 manifest 记录了最优选中点，在曲线对应位置叠加星标
        selected_x = _selected_position(manifest_path, algorithm, x_key)
        if selected_x is not None:
            selected_record = min(
                records, key=lambda item: abs(float(item[x_key]) - selected_x)
            )
            if abs(float(selected_record[x_key]) - selected_x) < 1.0e-6:
                ax.scatter(
                    [selected_x],
                    [float(selected_record["validation_mean_return"])],
                    marker="*",
                    s=95,
                    zorder=5,
                )
                has_selected_marker = True

    ax.axhline(0.0, linewidth=0.8)
    ax.set_xlabel(
        {
            "step": "Training step",
            "episode": "Training episode",
            "global_step": "Environment step",
        }[x_key]
    )
    ax.set_ylabel("Validation mean return")
    if has_selected_marker:
        ax.scatter([], [], marker="*", s=95, label="Selected checkpoint")
    if len(groups) > 1 or has_selected_marker:
        ax.legend(frameon=False, ncol=2)
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="PLOTS")


def _summary_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    """读取 ``final_algorithm_summary.csv`` 并按策略名称建立索引字典。"""

    return {row["policy"]: row for row in read_plot_csv(csv_path)}


def _plot_final_return_rows(
    rows_by_policy: dict[str, dict[str, str]],
    output_dir: Path,
    *,
    policies: Sequence[str],
    stem: str,
    dpi: int,
) -> list[Path]:
    """绘制最终留出测试集（Final-C）上各策略平均回报的水平柱状对比图。"""

    rows = [rows_by_policy[policy] for policy in policies if policy in rows_by_policy]
    if not rows:
        raise ValueError(f"no requested final-policy rows for {stem}")
    labels = [_label(row["policy"]) for row in rows]
    means = np.asarray(
        [float(row["return_mean"]) for row in rows], dtype=np.float64
    )
    y = np.arange(len(rows))
    fig_height = max(3.4, 0.55 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(7.2, fig_height))
    ax.barh(y, means)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0.0, linewidth=0.8)
    ax.set_xlabel("Final mean return")
    for index, value in enumerate(means):
        ax.text(value, index, f"  {value:.3f}", va="center", fontsize=9)
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="PLOTS")


def _plot_mdp_final_return(
    mdp_summary: Path,
    time_q_summary: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制第4章 MDP 最终平均回报图（采用独立 50k 时间感知 Q-learning 结果替换旧 15k 表格 Q）。"""

    rows = _summary_rows(mdp_summary)
    time_q_rows = _summary_rows(time_q_summary)
    if "TABULAR_Q" not in time_q_rows:
        raise ValueError(f"time-Q summary lacks TABULAR_Q: {time_q_summary}")
    rows["TABULAR_Q"] = time_q_rows["TABULAR_Q"]
    return _plot_final_return_rows(
        rows,
        output_dir,
        policies=MDP_BASE_POLICIES,
        stem="mdp_final_return",
        dpi=dpi,
    )


def _plot_dual_validation(
    qmix_path: Path,
    mappo_path: Path,
    output_dir: Path,
    *,
    dpi: int,
) -> list[Path]:
    """绘制第6章双干扰机 QMIX 与 MAPPO 验证集平均回报对比曲线。"""

    qmix = read_plot_csv(qmix_path)
    mappo = read_plot_csv(mappo_path)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name, rows in (("QMIX", qmix), ("MAPPO", mappo)):
        rows = sorted(rows, key=lambda row: float(row["global_step"]))
        ax.plot(
            [float(row["global_step"]) for row in rows],
            [float(row["validation_mean_return"]) for row in rows],
            marker="o",
            linewidth=1.7,
            markersize=4,
            label=name,
        )
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title("Dual-jammer validation return")
    ax.set_xlabel("Environment step")
    ax.set_ylabel("Validation mean return")
    ax.legend(frameon=False)
    return save_figure(
        fig, output_dir, "dual_qmix_mappo_validation_return", dpi=dpi, log_tag="PLOTS"
    )


def _plot_dual_final_metric(
    qmix_summary: Path,
    mappo_summary: Path,
    output_dir: Path,
    *,
    metric: str,
    stem: str,
    title: str,
    ylabel: str,
    as_percent: bool,
    dpi: int,
) -> list[Path]:
    """绘制第6章 QMIX 与 MAPPO 在 Final-C 测试集上的单项指标（回报或成功率）柱状图。"""

    qmix = read_plot_csv(qmix_summary)[0]
    mappo = read_plot_csv(mappo_summary)[0]
    values = np.asarray(
        [float(qmix[metric]), float(mappo[metric])], dtype=np.float64
    )
    if as_percent:
        values *= 100.0
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    bars = ax.bar(["QMIX", "MAPPO"], values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if as_percent:
        ax.set_ylim(0.0, 100.0)
    for bar, value in zip(bars, values, strict=True):
        text = f"{value:.1f}%" if as_percent else f"{value:.3f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            text,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="PLOTS")


def _ordered_unique(values: Sequence[str]) -> list[str]:
    """按首次出现顺序去重，保留策略演化先后排列。"""

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _plot_crossplay_heatmap(
    csv_path: Path,
    output_dir: Path,
    *,
    stem: str,
    title: str,
    dpi: int,
) -> list[Path]:
    """绘制第7章干扰机种群 × 雷达种群交叉对战平均收益矩阵热力图（对称红蓝色阶）。"""

    rows = read_plot_csv(csv_path)
    jammer_ids = _ordered_unique([str(row["jammer"]) for row in rows])
    radar_ids = _ordered_unique([str(row["radar"]) for row in rows])
    jammer_index = {policy_id: index for index, policy_id in enumerate(jammer_ids)}
    radar_index = {policy_id: index for index, policy_id in enumerate(radar_ids)}
    matrix = np.full((len(jammer_ids), len(radar_ids)), np.nan, dtype=np.float64)
    for row in rows:
        matrix[jammer_index[str(row["jammer"])]][
            radar_index[str(row["radar"])]
        ] = float(row["jammer_mean_return"])

    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0:
        raise ValueError(f"cross-play matrix is empty: {csv_path}")
    limit = max(float(np.max(np.abs(finite))), 1.0e-6)
    width = max(6.5, 0.62 * len(radar_ids) + 2.8)
    height = max(4.0, 0.48 * len(jammer_ids) + 2.4)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set_title(title)
    ax.set_xlabel("Radar policy")
    ax.set_ylabel("Jammer policy")
    ax.set_xticks(np.arange(len(radar_ids)))
    ax.set_xticklabels(radar_ids, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(jammer_ids)))
    ax.set_yticklabels(jammer_ids)
    if len(jammer_ids) * len(radar_ids) <= 150:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value):
                    ax.text(
                        j, i, f"{value:.2f}", ha="center", va="center", fontsize=7
                    )
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Jammer mean return")
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="PLOTS")


def _plot_psro_game_value(
    psro_dir: Path,
    output_dir: Path,
    *,
    final_closure_path: Path | None = None,
    dpi: int,
) -> list[Path]:
    """绘制第7章 PSRO 各轮扩充后的受限博弈纳什值与近似可利用度双子图。"""

    paths = sorted(psro_dir.glob("iteration_*.json"), key=psro_iteration_number)
    if not paths:
        raise FileNotFoundError(f"no PSRO iteration JSON files in {psro_dir}")

    iterations: list[int] = []
    values: list[float] = []
    eps_iters: list[int] = []
    eps_totals: list[float] = []

    for index, path in enumerate(paths):
        payload = read_plot_json(path)
        iteration = int(payload["iteration"])
        pre_solution = dict(payload["pre_solution"])
        post_solution = dict(payload["post_solution"])
        pre_value = float(pre_solution["value"])
        if index == 0:
            iterations.append(0)
            values.append(pre_value)
        iterations.append(iteration)
        values.append(float(post_solution["value"]))

        # 由第 k 轮新训出的双侧最佳响应估算第 k-1 轮末受限纳什均衡的近似可利用度
        post_payoff = dict(payload["post_payoff"])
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
        epsilon_jammer = max(0.0, jammer_br_payoff - pre_value)
        epsilon_radar = max(0.0, pre_value - radar_br_payoff)
        eps_iters.append(iteration - 1)
        eps_totals.append(float(epsilon_jammer + epsilon_radar))

    last_iteration = iterations[-1]
    exploit_path = psro_dir / "exploitability.json"
    if exploit_path.is_file():
        exploit_payload = read_plot_json(exploit_path)
        eps_iters.append(last_iteration)
        eps_totals.append(float(exploit_payload["epsilon_total"]))

    fig, (ax_val, ax_eps) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    tick_labels = ["0\n(Init)" if item == 0 else str(item) for item in iterations]

    # 左图：(a) 受限博弈纳什价值演化（含自博弈初始池 0 点）
    ax_val.plot(iterations, values, marker="o", linewidth=2.0, color="tab:blue")
    ax_val.set_xticks(iterations)
    ax_val.set_xticklabels(tick_labels)
    val_min, val_max = min(values), max(values)
    val_pad = max((val_max - val_min) * 0.28, 0.04)
    ax_val.set_ylim(val_min - val_pad, val_max + val_pad)
    ax_val.set_title("(a) Restricted-game Nash value")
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
            fontsize=8,
        )

    # 右图：(b) 各轮近似外部可利用度趋势与最终闭环审计对比
    ax_eps.plot(
        eps_iters,
        eps_totals,
        marker="o",
        linewidth=2.0,
        color="tab:blue",
        label="Approx. exploitability (30k BR)",
    )
    threshold = 0.20
    audit_total: float | None = None
    audit_probe_label = "Final closure audit"
    if final_closure_path is not None and final_closure_path.is_file():
        closure_payload = read_plot_json(final_closure_path)
        threshold = float(dict(closure_payload["closure_target"])["epsilon_total_max"])
        audit_total = float(closure_payload["epsilon_total"])
        probe_steps = int(
            dict(closure_payload.get("probe_runtime", {})).get("total_steps", 30_000)
        )
        audit_probe_label = (
            f"Final closure audit ({probe_steps // 1000}k probe)"
            if probe_steps >= 1000
            else f"Final closure audit ({probe_steps} probe)"
        )
    ax_eps.axhline(
        threshold,
        color="tab:orange",
        linestyle="--",
        linewidth=1.6,
        label=f"Acceptance threshold ({threshold:.2f})",
    )
    if audit_total is not None:
        ax_eps.scatter(
            [last_iteration],
            [audit_total],
            marker="D",
            s=52,
            color="tab:green",
            zorder=5,
            label=audit_probe_label,
        )
        probe_steps_short = (
            f"{probe_steps // 1000}k" if probe_steps >= 1000 else str(probe_steps)
        )
        ax_eps.annotate(
            f"{audit_total:.3f} ({probe_steps_short})",
            (last_iteration, audit_total),
            xytext=(-9, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="darkgreen",
        )

    eps_max = max([*eps_totals, threshold])
    ax_eps.set_xticks(iterations)
    ax_eps.set_xticklabels(tick_labels)
    ax_eps.set_ylim(-0.045, eps_max * 1.14)
    ax_eps.set_title("(b) Approximate exploitability across iterations")
    ax_eps.set_xlabel("PSRO iteration")
    ax_eps.set_ylabel("Approximate exploitability $\\varepsilon$")
    ax_eps.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)
    for idx, (x, y) in enumerate(zip(eps_iters, eps_totals, strict=True)):
        if idx == 0:
            place_below = eps_totals[1] >= y if len(eps_totals) > 1 else False
        elif idx == len(eps_totals) - 1:
            place_below = False  # 避免与右下角 Final closure audit 菱形标签重叠
        else:
            place_below = (y < eps_totals[idx - 1] and y <= eps_totals[idx + 1]) or (
                y <= eps_totals[idx - 1] and y < eps_totals[idx + 1]
            )
        ax_eps.annotate(
            f"{y:.3f}",
            (x, y),
            xytext=(0, -12 if place_below else 7),
            textcoords="offset points",
            ha="center",
            va="top" if place_below else "bottom",
            fontsize=8,
        )

    return save_figure(
        fig, output_dir, "psro_restricted_game_value", dpi=dpi, log_tag="PLOTS"
    )


def _plot_final_closure(
    json_path: Path, output_dir: Path, *, dpi: int
) -> list[Path]:
    """绘制第7章最终新鲜外部探针闭合审计（干扰机/雷达/总可利用度 ε 与闭合阈值）柱状图。"""

    payload = read_plot_json(json_path)
    epsilon_jammer = float(payload["epsilon_jammer"])
    epsilon_radar = float(payload["epsilon_radar"])
    epsilon_total = float(payload["epsilon_total"])
    closure_target = dict(payload["closure_target"])
    side_threshold = float(closure_target["side_epsilon_max"])
    total_threshold = float(closure_target["epsilon_total_max"])
    labels = ["Jammer", "Radar", "Total"]
    values = np.asarray(
        [epsilon_jammer, epsilon_radar, epsilon_total], dtype=np.float64
    )
    thresholds = np.asarray(
        [side_threshold, side_threshold, total_threshold], dtype=np.float64
    )
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.3, 4.5))
    bars = ax.bar(x, values)
    ax.scatter(
        x,
        thresholds,
        marker="_",
        s=900,
        linewidths=2.2,
        label="Acceptance threshold",
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Exploitability epsilon")
    episodes = int(payload["final_audit_episodes"])
    closure = bool(payload["closure_target_met"])
    ax.set_title(f"Final fresh closure audit ({episodes} episodes)")
    upper = max(
        float(np.max(thresholds)) * 1.25, float(np.max(values)) * 1.25, 0.25
    )
    ax.set_ylim(0.0, upper)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.legend(frameon=False)
    ax.text(
        0.98,
        0.95,
        f"Closure: {'PASS' if closure else 'FAIL'}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
    )
    return save_figure(
        fig, output_dir, "psro_final_closure_audit", dpi=dpi, log_tag="PLOTS"
    )


def _write_manifest(
    *,
    input_root: Path,
    output_dir: Path,
    generated: list[Path],
    sources: list[Path],
) -> None:
    """写出图表溯源清单 ``figures_manifest.json``，记录全部源文件 SHA-256 哈希。"""

    payload = {
        "generator": "algorithms.plots",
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
    path = output_dir / "figures_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[PLOTS] wrote {path}", flush=True)


def _run_plot_task(
    required_paths: Sequence[Path],
    task,
    *,
    skip_missing: bool,
    used_sources: list[Path],
    missing_label: Path | None = None,
) -> list[Path]:
    """校验单张图所需源文件；开启 ``skip_missing`` 时缺少文件则打印提示并跳过。"""

    missing = [path for path in required_paths if not path.is_file()]
    if not required_paths:
        missing = [missing_label] if missing_label is not None else []
    if missing:
        if not skip_missing:
            raise FileNotFoundError(missing[0])
        print(f"[PLOTS] skip missing source: {missing[0]}", flush=True)
        return []
    used_sources.extend(required_paths)
    return task()


def generate_all(
    *,
    input_root: Path,
    output_dir: Path,
    dpi: int,
    skip_missing: bool = False,
) -> None:
    """批量生成论文第4~7章结果图；开启 ``skip_missing`` 时自动跳过尚未跑完的章节。"""

    configure_matplotlib(dpi=dpi)
    mdp_dir = input_root / "mdp"
    pomdp_dir = input_root / "pomdp"
    time_q_dir = input_root / "time_q"
    qmix_dir = input_root / "qmix"
    mappo_dir = input_root / "mappo"
    game_dir = input_root / "single_radar_game"
    phase2_dir = game_dir / "phase3_source" / "phase2_source"
    psro_dir = game_dir / "phase3_source" / "psro"
    final_audit_dir = game_dir / "final_closure_audit"
    if not (final_audit_dir / "final_closure_audit.json").is_file():
        legacy_audit_dir = game_dir / "final_closure_audit_v0_2"
        if (legacy_audit_dir / "final_closure_audit.json").is_file():
            final_audit_dir = legacy_audit_dir

    mdp_validation = mdp_dir / "validation_curve.csv"
    mdp_summary = mdp_dir / "final_algorithm_summary.csv"
    mdp_manifest = mdp_dir / "manifest.json"
    pomdp_validation = pomdp_dir / "validation_curve.csv"
    pomdp_summary = pomdp_dir / "final_algorithm_summary.csv"
    pomdp_manifest = pomdp_dir / "manifest.json"
    time_q_validation = time_q_dir / "validation_curve.csv"
    time_q_summary = time_q_dir / "final_algorithm_summary.csv"
    time_q_manifest = time_q_dir / "manifest.json"
    qmix_validation = qmix_dir / "validation_curve.csv"
    qmix_summary = qmix_dir / "final_algorithm_summary.csv"
    mappo_validation = mappo_dir / "validation_curve.csv"
    mappo_summary = mappo_dir / "final_algorithm_summary.csv"
    selfplay_crossplay = phase2_dir / "game_val_crossplay.csv"
    psro_crossplay = psro_dir / "full_game_val_crossplay.csv"
    final_closure = final_audit_dir / "final_closure_audit.json"
    iteration_paths = sorted(
        psro_dir.glob("iteration_*.json"), key=psro_iteration_number
    )

    # 1. 严格模式下预先检查全部冻结输入文件是否存在，避免出图到一半报错
    if not skip_missing:
        sources = [
            mdp_validation,
            mdp_summary,
            mdp_manifest,
            pomdp_validation,
            pomdp_summary,
            pomdp_manifest,
            time_q_validation,
            time_q_summary,
            time_q_manifest,
            qmix_validation,
            qmix_summary,
            mappo_validation,
            mappo_summary,
            selfplay_crossplay,
            psro_crossplay,
            final_closure,
            *iteration_paths,
        ]
        for path in sources:
            if not path.is_file():
                raise FileNotFoundError(path)

    generated: list[Path] = []
    used_sources: list[Path] = []

    # 2. 第4章 MDP：基础深度 RL 与混合动作 PPO 分组出图
    generated += _run_plot_task(
        (mdp_validation, mdp_manifest),
        lambda: _plot_validation_curve(
            mdp_validation,
            output_dir,
            stem="mdp_validation_return",
            policies=BASE_DEEP_POLICIES,
            manifest_path=mdp_manifest,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (mdp_validation, mdp_manifest),
        lambda: _plot_validation_curve(
            mdp_validation,
            output_dir,
            stem="mdp_hybrid_validation_return",
            policies=HYBRID_POLICIES,
            manifest_path=mdp_manifest,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (mdp_summary, time_q_summary),
        lambda: _plot_mdp_final_return(
            mdp_summary, time_q_summary, output_dir, dpi=dpi
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (mdp_summary,),
        lambda: _plot_final_return_rows(
            _summary_rows(mdp_summary),
            output_dir,
            policies=HYBRID_POLICIES,
            stem="mdp_hybrid_final_return",
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )

    # 3. 第5章 POMDP：基础深度 RL 与混合动作 PPO 分组出图
    generated += _run_plot_task(
        (pomdp_validation, pomdp_manifest),
        lambda: _plot_validation_curve(
            pomdp_validation,
            output_dir,
            stem="pomdp_validation_return",
            policies=BASE_DEEP_POLICIES,
            manifest_path=pomdp_manifest,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (pomdp_validation, pomdp_manifest),
        lambda: _plot_validation_curve(
            pomdp_validation,
            output_dir,
            stem="pomdp_hybrid_validation_return",
            policies=HYBRID_POLICIES,
            manifest_path=pomdp_manifest,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (pomdp_summary,),
        lambda: _plot_final_return_rows(
            _summary_rows(pomdp_summary),
            output_dir,
            policies=BASE_DEEP_POLICIES,
            stem="pomdp_final_return",
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (pomdp_summary,),
        lambda: _plot_final_return_rows(
            _summary_rows(pomdp_summary),
            output_dir,
            policies=HYBRID_POLICIES,
            stem="pomdp_hybrid_final_return",
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )

    # 4. 第4章补充（时间感知 Q-learning）与第6章双干扰机 MARL（QMIX vs MAPPO）
    generated += _run_plot_task(
        (time_q_validation, time_q_manifest),
        lambda: _plot_validation_curve(
            time_q_validation,
            output_dir,
            stem="time_q_validation_return",
            policies=None,
            manifest_path=time_q_manifest,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (qmix_validation, mappo_validation),
        lambda: _plot_dual_validation(
            qmix_validation, mappo_validation, output_dir, dpi=dpi
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (qmix_summary, mappo_summary),
        lambda: _plot_dual_final_metric(
            qmix_summary,
            mappo_summary,
            output_dir,
            metric="return_mean",
            stem="dual_qmix_mappo_final_return",
            title="QMIX vs MAPPO final mean return",
            ylabel="Mean return",
            as_percent=False,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (qmix_summary, mappo_summary),
        lambda: _plot_dual_final_metric(
            qmix_summary,
            mappo_summary,
            output_dir,
            metric="success_rate",
            stem="dual_qmix_mappo_final_success",
            title="QMIX vs MAPPO final success rate",
            ylabel="Success rate",
            as_percent=True,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )

    # 5. 第7章单雷达零和博弈（Self-Play、8 轮 PSRO 与最终闭合审计）
    generated += _run_plot_task(
        (selfplay_crossplay,),
        lambda: _plot_crossplay_heatmap(
            selfplay_crossplay,
            output_dir,
            stem="selfplay_crossplay_heatmap",
            title="Self-play cross-play payoff matrix",
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        iteration_paths,
        lambda: _plot_psro_game_value(
            psro_dir,
            output_dir,
            final_closure_path=final_closure,
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
        missing_label=psro_dir / "iteration_*.json",
    )
    generated += _run_plot_task(
        (psro_crossplay,),
        lambda: _plot_crossplay_heatmap(
            psro_crossplay,
            output_dir,
            stem="psro_final_crossplay_heatmap",
            title="Eight-round PSRO cross-play payoff matrix",
            dpi=dpi,
        ),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )
    generated += _run_plot_task(
        (final_closure,),
        lambda: _plot_final_closure(final_closure, output_dir, dpi=dpi),
        skip_missing=skip_missing,
        used_sources=used_sources,
    )

    if not generated:
        raise FileNotFoundError(f"no plottable result files found under {input_root}")

    # 6. 写出图表溯源清单
    _write_manifest(
        input_root=input_root,
        output_dir=output_dir,
        generated=generated,
        sources=used_sources,
    )
    print(f"[PLOTS] complete figures={len(generated) // 2}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口：按顶部配置或传入参数批量生成论文结果主图。"""

    parser = argparse.ArgumentParser(
        description="从冻结实验结果目录只读生成论文核心结果图表。"
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        default=SKIP_MISSING,
        help="若某章节实验结果文件尚未生成则跳过，而不是中断报错。",
    )
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    generate_all(
        input_root=args.input_root,
        output_dir=args.output,
        dpi=args.dpi,
        skip_missing=args.skip_missing,
    )


if __name__ == "__main__":
    main()

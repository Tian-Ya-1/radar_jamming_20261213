"""论文全算法训练损失（Loss）可视化脚本（只读冻结日志，不重新训练）。

同时支持两类论文/诊断插图（均导出高分辨率 PNG）：
1. **单算法分图（13 张）**：
   - 第 4 章 MDP 与第 5 章 POMDP：DQN（Smooth-L1 Loss + Mean |TD Error|）、
     PPO / LSTM-PPO / Flat Hybrid-PPO（Policy Loss + Value Loss + Entropy + Approx KL）、
     Hierarchical Hybrid-PPO（总览 + Gate/Type/Intensity 三头策略损失、策略熵与 Approx KL 分解）；
   - 第 4 章时间感知表格 Q-learning：Time-Q（Mean |TD Error| + 贪心策略变化率）；
   - 第 6 章双干扰机 MARL：QMIX（区间平均 Smooth-L1 Loss + Mean |TD Error|）、
     MAPPO（Policy Loss + Value Loss + Entropy + Approx KL）。
2. **同场景多算法对比图（9 张）**：
   - MDP / POMDP 各自输出：PPO 家族 ``Policy Loss`` 与 ``Value Loss`` 并排对比图、
     PPO 家族 ``Policy Entropy`` 收敛对比图、PPO 家族 ``Approx KL`` 对比图、
     全部 5 个深度算法总 ``Loss`` 同场景对比图；
   - 第 6 章双干扰机输出：QMIX 与 MAPPO 优化损失与价值/TD 误差并排对比图。

VS Code 直接运行（默认读取 ``local_runs/formal`` -> 输出至 ``local_runs/figures/loss``）：
    python src/algorithms/plotting/loss_plots.py
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import deque
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

from algorithms.plotting.plot_utils import (
    DEFAULT_DPI,
    configure_matplotlib,
    save_figure,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
INPUT_ROOT = Path("local_runs/formal")        # 冻结训练日志输入根目录
OUTPUT_DIR = Path("local_runs/figures/loss")  # 生成损失曲线图的输出目录
PLOT_SCOPE = "all"                            # "all"（全部）| "individual"（仅单算法分图）| "comparison"（仅同场景对比图）
DPI = DEFAULT_DPI                             # 导出 PNG 分辨率（默认 300）
PPO_SMOOTH_WINDOW = 5                         # 对比图中 PPO 家族损失的滑动平均窗口（设为 1 则不平滑）
DQN_SMOOTH_WINDOW = 500                       # DQN 逐环境步损失的滑动平均窗口（短日志自动缩容）
TIME_Q_SMOOTH_WINDOW = 500                    # Time-Q 逐回合 Mean |TD error| 的滑动平均窗口
SKIP_MISSING = False                          # True：跳过尚未生成的日志文件；False：缺少文件立即报错
# ==============================================================================

# 日志文件名后缀到图例展示名称的映射
LABELS = {
    "dqn": "DQN",
    "ppo": "PPO",
    "lstm_ppo": "LSTM-PPO",
    "hybrid_ppo": "Flat Hybrid-PPO",
    "hierarchical_hybrid_ppo": "Hierarchical Hybrid-PPO",
}

# 场景内部标识到论文标题前缀的映射
SCENARIO_TITLES = {
    "mdp": "MDP",
    "pomdp": "POMDP",
}

# 单干扰机深度 RL 算法顺序（含 DQN 与全部 PPO 家族算法）
PPO_FAMILY_ALGORITHMS = (
    "ppo",
    "lstm_ppo",
    "hybrid_ppo",
    "hierarchical_hybrid_ppo",
)
ALL_DEEP_ALGORITHMS = ("dqn", *PPO_FAMILY_ALGORITHMS)

# DQN 曲线导出至矢量 PDF 时的最大采样点数（兼顾曲线平滑度与 PDF 体积）
MAX_DQN_PLOT_POINTS = 1000


def _moving_average(values: Sequence[float], window: int) -> list[float]:
    """对序列执行前缀自适应滑动平均（窗口不超过当前长度，兼容极短烟雾日志）。"""

    if window <= 1 or len(values) <= 1:
        return list(values)
    result: list[float] = []
    queue: deque[float] = deque()
    running = 0.0
    for value in values:
        queue.append(value)
        running += value
        if len(queue) > window:
            running -= queue.popleft()
        result.append(running / len(queue))
    return result


def _downsample_series(
    xs: Sequence[float],
    series: dict[str, list[float]],
    *,
    max_points: int = MAX_DQN_PLOT_POINTS,
) -> tuple[list[float], dict[str, list[float]]]:
    """当高密度步级曲线点数超过上限时等距抽样，始终保留首尾点以减小 PDF 文件体积。"""

    total = len(xs)
    if total <= max_points or max_points < 2:
        return list(xs), {key: list(vals) for key, vals in series.items()}
    stride = max(1, (total - 1) // (max_points - 1))
    indices = list(range(0, total, stride))
    if indices[-1] != total - 1:
        indices.append(total - 1)
    sampled_x = [xs[idx] for idx in indices]
    sampled_series = {
        key: [vals[idx] for idx in indices] for key, vals in series.items()
    }
    return sampled_x, sampled_series


def load_loss_columns(
    path: Path,
    *,
    x_candidates: tuple[str, ...],
    y_columns: Sequence[str],
    record_type: str | None = None,
    skip_leading_zero_col: str | None = None,
) -> tuple[list[float], dict[str, list[float]]]:
    """从训练或验证 CSV 中流式提取横轴步数与指定损失列，自动过滤非有限值与预热零值。"""

    if not path.is_file():
        raise FileNotFoundError(path)
    xs: list[float] = []
    ys: dict[str, list[float]] = {col: [] for col in y_columns}
    started = skip_leading_zero_col is None

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        x_key = next((key for key in x_candidates if key in fields), None)
        missing = [col for col in y_columns if col not in fields]
        if x_key is None or missing:
            raise ValueError(
                f"不支持的损失日志表头 {path}：缺少横轴或字段 {missing}"
            )
        for row in reader:
            if record_type is not None and row.get("record_type") != record_type:
                continue
            try:
                x_val = float(row[x_key])
                row_vals = {col: float(row[col]) for col in y_columns}
            except (TypeError, ValueError):
                continue
            if not math.isfinite(x_val) or not all(
                math.isfinite(val) for val in row_vals.values()
            ):
                continue
            # 跳过 DQN 经验池预热阶段（step < learning_starts）尚未执行优化时的 0 损失行
            if not started:
                assert skip_leading_zero_col is not None
                if row_vals[skip_leading_zero_col] == 0.0:
                    continue
                started = True
            xs.append(x_val)
            for col, val in row_vals.items():
                ys[col].append(val)

    if not xs:
        raise ValueError(f"日志中未找到可绘制的损失数据行：{path}")
    return xs, ys


def _load_dqn_smoothed_loss(
    path: Path,
    *,
    window: int,
    max_points: int = MAX_DQN_PLOT_POINTS,
) -> tuple[list[float], dict[str, list[float]], int]:
    """流式读取 DQN 步级日志（自动跳过预热零值），计算滑动平均并抽样返回。"""

    xs, raw = load_loss_columns(
        path,
        x_candidates=("step", "global_step"),
        y_columns=("loss", "td_abs_mean"),
        record_type="step",
        skip_leading_zero_col="loss",
    )
    eff_window = min(window, len(xs)) if window > 1 else 1
    smoothed = {
        key: _moving_average(vals, eff_window) for key, vals in raw.items()
    }
    sampled_xs, sampled_data = _downsample_series(
        xs, smoothed, max_points=max_points
    )
    return sampled_xs, sampled_data, eff_window


def _plot_dqn_individual(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    dqn_window: int,
    dpi: int,
) -> list[Path]:
    """绘制单场景 DQN 的 Smooth-L1 Loss 与 Mean |TD Error| 双子图。"""

    path = input_root / scenario / "training_logs" / "training_log_dqn.csv"
    xs, data, eff_win = _load_dqn_smoothed_loss(path, window=dqn_window)
    tag = SCENARIO_TITLES[scenario]

    fig, (ax_loss, ax_td) = plt.subplots(2, 1, figsize=(7.4, 5.8), sharex=True)
    ax_loss.plot(xs, data["loss"], linewidth=1.5, color="#1f77b4", label="Smooth-L1 loss")
    ax_loss.set_title(f"{tag} DQN training loss (MA window={eff_win} steps)")
    ax_loss.set_ylabel("Smooth-L1 loss")
    ax_loss.legend(frameon=False, loc="upper right")

    ax_td.plot(
        xs,
        data["td_abs_mean"],
        linewidth=1.5,
        color="#d62728",
        label="Mean |TD error|",
    )
    ax_td.set_xlabel("Environment step")
    ax_td.set_ylabel("Mean |TD error|")
    ax_td.legend(frameon=False, loc="upper right")
    return save_figure(
        fig, output_dir, f"{scenario}_dqn_loss", dpi=dpi, log_tag="LOSS-PLOTS"
    )


def _plot_ppo_triptych(
    *,
    path: Path,
    x_candidates: tuple[str, ...],
    record_type: str | None,
    title: str,
    stem: str,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """绘制标准 PPO/MAPPO 三子图：策略与价值损失 + 策略熵 + Approx KL。"""

    xs, data = load_loss_columns(
        path,
        x_candidates=x_candidates,
        y_columns=("policy_loss", "value_loss", "entropy", "approx_kl"),
        record_type=record_type,
    )
    fig, (ax_loss, ax_ent, ax_kl) = plt.subplots(3, 1, figsize=(7.4, 7.6), sharex=True)
    ax_loss.plot(xs, data["policy_loss"], linewidth=1.5, label="Policy loss")
    ax_loss.plot(xs, data["value_loss"], linewidth=1.5, label="Value loss")
    ax_loss.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_loss.set_title(title)
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(frameon=False, ncol=2)

    ax_ent.plot(xs, data["entropy"], linewidth=1.6, color="#2ca02c", label="Policy entropy")
    ax_ent.set_ylabel("Entropy")
    ax_ent.legend(frameon=False, loc="upper right")

    ax_kl.plot(xs, data["approx_kl"], linewidth=1.6, color="#9467bd", label="Approx KL")
    ax_kl.axhline(0.0, linewidth=0.8, color="black", alpha=0.35)
    ax_kl.set_ylim(bottom=0.0)
    ax_kl.set_xlabel("Environment step")
    ax_kl.set_ylabel("Approx KL")
    ax_kl.legend(frameon=False, loc="upper right")
    return save_figure(fig, output_dir, stem, dpi=dpi, log_tag="LOSS-PLOTS")


def _plot_ppo_individual(
    input_root: Path, output_dir: Path, *, scenario: str, algorithm: str, dpi: int
) -> list[Path]:
    """绘制单个 PPO 类算法（PPO / LSTM-PPO / Flat Hybrid-PPO）三子图。"""

    return _plot_ppo_triptych(
        path=input_root / scenario / "training_logs" / f"training_log_{algorithm}.csv",
        x_candidates=("step", "global_step"),
        record_type="update",
        title=f"{SCENARIO_TITLES[scenario]} {LABELS[algorithm]} training loss, entropy & approx KL",
        stem=f"{scenario}_{algorithm}_loss",
        output_dir=output_dir,
        dpi=dpi,
    )


def _plot_hierarchical_ppo_individual(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    dpi: int,
) -> list[Path]:
    """绘制 Hierarchical Hybrid-PPO 四子图：总览损失 + 三头策略损失 + 三头策略熵 + 三头 Approx KL。"""

    path = input_root / scenario / "training_logs" / "training_log_hierarchical_hybrid_ppo.csv"
    xs, data = load_loss_columns(
        path,
        x_candidates=("step", "global_step"),
        y_columns=(
            "policy_loss",
            "value_loss",
            "gate_policy_loss",
            "type_policy_loss",
            "intensity_policy_loss",
            "gate_entropy",
            "type_entropy",
            "intensity_entropy",
            "gate_approx_kl",
            "type_approx_kl",
            "intensity_approx_kl",
        ),
        record_type="update",
    )
    tag = SCENARIO_TITLES[scenario]

    fig, (ax_main, ax_heads, ax_ent, ax_kl) = plt.subplots(4, 1, figsize=(7.6, 9.6), sharex=True)
    ax_main.plot(xs, data["policy_loss"], linewidth=1.4, label="Policy loss (sum)")
    ax_main.plot(xs, data["value_loss"], linewidth=1.5, label="Value loss")
    ax_main.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_main.set_title(f"{tag} Hierarchical Hybrid-PPO training loss")
    ax_main.set_ylabel("Loss")
    ax_main.legend(frameon=False, ncol=2)

    ax_heads.plot(xs, data["gate_policy_loss"], linewidth=1.3, label="Gate policy loss")
    ax_heads.plot(xs, data["type_policy_loss"], linewidth=1.3, label="Type policy loss")
    ax_heads.plot(xs, data["intensity_policy_loss"], linewidth=1.3, label="Intensity policy loss")
    ax_heads.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_heads.set_title(f"{tag} Hierarchical Hybrid-PPO decomposed policy losses")
    ax_heads.set_ylabel("Head policy loss")
    ax_heads.legend(frameon=False, ncol=3)

    ax_ent.plot(xs, data["gate_entropy"], linewidth=1.4, label="Gate entropy")
    ax_ent.plot(xs, data["type_entropy"], linewidth=1.4, label="Type entropy")
    ax_ent.plot(xs, data["intensity_entropy"], linewidth=1.4, label="Intensity entropy")
    ax_ent.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_ent.set_title(f"{tag} Hierarchical Hybrid-PPO decomposed policy entropies")
    ax_ent.set_ylabel("Entropy")
    ax_ent.legend(frameon=False, ncol=3)

    ax_kl.plot(xs, data["gate_approx_kl"], linewidth=1.4, label="Gate approx KL")
    ax_kl.plot(xs, data["type_approx_kl"], linewidth=1.4, label="Type approx KL")
    ax_kl.plot(xs, data["intensity_approx_kl"], linewidth=1.4, label="Intensity approx KL")
    ax_kl.axhline(0.0, linewidth=0.8, color="black", alpha=0.35)
    ax_kl.set_ylim(bottom=0.0)
    ax_kl.set_title(f"{tag} Hierarchical Hybrid-PPO decomposed approx KL")
    ax_kl.set_xlabel("Environment step")
    ax_kl.set_ylabel("Approx KL")
    ax_kl.legend(frameon=False, ncol=3)
    return save_figure(fig, output_dir, f"{scenario}_hierarchical_hybrid_ppo_loss", dpi=dpi, log_tag="LOSS-PLOTS")


def _plot_qmix_individual(input_root: Path, output_dir: Path, *, dpi: int) -> list[Path]:
    """绘制第 6 章双干扰机 QMIX 各验证区间平均 Smooth-L1 Loss 与 Mean |TD Error|。"""

    path = input_root / "qmix" / "validation_curve.csv"
    xs, data = load_loss_columns(
        path,
        x_candidates=("global_step", "step"),
        y_columns=("loss_mean_since_validation", "td_abs_mean_since_validation"),
    )
    fig, (ax_loss, ax_td) = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True)
    ax_loss.plot(
        xs, data["loss_mean_since_validation"], marker="o", linewidth=1.6, markersize=4.2,
        color="#1f77b4", label="Smooth-L1 loss (interval mean)",
    )
    ax_loss.set_title("Dual-Jammer QMIX training loss")
    ax_loss.set_ylabel("Smooth-L1 loss")
    ax_loss.legend(frameon=False, loc="upper right")

    ax_td.plot(
        xs, data["td_abs_mean_since_validation"], marker="s", linewidth=1.6, markersize=4.2,
        color="#d62728", label="Mean |TD error| (interval mean)",
    )
    ax_td.set_xlabel("Environment step")
    ax_td.set_ylabel("Mean |TD error|")
    ax_td.legend(frameon=False, loc="upper right")
    return save_figure(fig, output_dir, "qmix_loss", dpi=dpi, log_tag="LOSS-PLOTS")


def _plot_mappo_individual(input_root: Path, output_dir: Path, *, dpi: int) -> list[Path]:
    """绘制第 6 章双干扰机 MAPPO 三子图。"""

    return _plot_ppo_triptych(
        path=input_root / "mappo" / "training_update_log.csv",
        x_candidates=("global_step", "step"),
        record_type=None,
        title="Dual-Jammer MAPPO training loss, entropy & approx KL",
        stem="mappo_loss",
        output_dir=output_dir,
        dpi=dpi,
    )


def _plot_time_q_individual(
    input_root: Path,
    output_dir: Path,
    *,
    time_q_window: int = TIME_Q_SMOOTH_WINDOW,
    dpi: int,
) -> list[Path]:
    """绘制第 4 章时间感知表格 Q-learning 的 Mean |TD Error| 与贪心策略变化率双子图。"""

    ep_path = input_root / "time_q" / "training_episode_log.csv"
    ep_xs, ep_data = load_loss_columns(
        ep_path,
        x_candidates=("episode", "global_step", "step"),
        y_columns=("td_abs_mean",),
    )
    eff_win = min(time_q_window, len(ep_xs)) if time_q_window > 1 else 1
    smoothed_td = _moving_average(ep_data["td_abs_mean"], eff_win)
    plot_xs, plot_series = _downsample_series(
        ep_xs, {"td_abs_mean": smoothed_td}, max_points=MAX_DQN_PLOT_POINTS
    )

    val_path = input_root / "time_q" / "validation_curve.csv"
    val_td_xs: list[float] = []
    val_td_ys: list[float] = []
    chg_xs: list[float] = []
    chg_ys: list[float] = []
    if val_path.is_file():
        val_td_xs, val_td_data = load_loss_columns(
            val_path,
            x_candidates=("episode", "step"),
            y_columns=("td_abs_mean_last_interval",),
        )
        val_td_ys = val_td_data["td_abs_mean_last_interval"]
        try:
            chg_xs, chg_data = load_loss_columns(
                val_path,
                x_candidates=("episode", "step"),
                y_columns=("greedy_policy_change_rate",),
            )
            chg_ys = chg_data["greedy_policy_change_rate"]
        except ValueError:
            # 极短烟雾运行仅有 1 个验证点时，change_rate 全为 NaN，跳过下子图或留空
            chg_xs, chg_ys = [], []

    fig, (ax_td, ax_chg) = plt.subplots(2, 1, figsize=(7.4, 5.8), sharex=True)
    ax_td.plot(
        plot_xs,
        plot_series["td_abs_mean"],
        linewidth=1.6,
        color="#d62728",
        label=f"Episode mean |TD error| (MA={eff_win})",
    )
    if val_td_xs:
        ax_td.plot(
            val_td_xs,
            val_td_ys,
            marker="o",
            markersize=4.2,
            linewidth=1.1,
            linestyle="--",
            color="#1f77b4",
            label="Interval mean |TD error|",
        )
    ax_td.set_title("Time-aware Q-learning Mean |TD error| & policy stability")
    ax_td.set_ylabel("Mean |TD error|")
    ax_td.legend(frameon=False, loc="upper right")

    if chg_xs:
        ax_chg.plot(
            chg_xs,
            chg_ys,
            marker="s",
            markersize=4.5,
            linewidth=1.5,
            color="#ff7f0e",
            label="Greedy policy change rate",
        )
        ax_chg.set_ylim(0.0, max(1.0, max(chg_ys) * 1.1))
    else:
        ax_chg.text(
            0.5,
            0.5,
            "Insufficient validation checkpoints for change rate",
            transform=ax_chg.transAxes,
            ha="center",
            va="center",
        )
    ax_chg.set_xlabel("Training episode")
    ax_chg.set_ylabel("Policy change rate")
    ax_chg.legend(frameon=False, loc="upper right")
    return save_figure(
        fig, output_dir, "time_q_td_error", dpi=dpi, log_tag="LOSS-PLOTS"
    )


def _plot_smoothed_line(
    ax: plt.Axes,
    xs: Sequence[float],
    values: Sequence[float],
    *,
    window: int,
    label: str,
    raw_alpha: float = 0.20,
) -> None:
    """绘制滑动平均主曲线，并在 ``window > 1`` 时叠加浅色原始曲线。"""

    smoothed = _moving_average(values, window)
    (line,) = ax.plot(xs, smoothed, linewidth=1.6, label=label)
    if window > 1 and len(xs) > 1:
        ax.plot(xs, values, linewidth=0.7, alpha=raw_alpha, color=line.get_color())


def _plot_scenario_ppo_comparison(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    ppo_window: int,
    dpi: int,
) -> list[Path]:
    """绘制同场景（MDP 或 POMDP）PPO 家族 4 算法 Policy Loss 与 Value Loss 并排对比图。"""

    tag = SCENARIO_TITLES[scenario]
    loaded: list[tuple[str, list[float], dict[str, list[float]]]] = []
    for algorithm in PPO_FAMILY_ALGORITHMS:
        path = input_root / scenario / "training_logs" / f"training_log_{algorithm}.csv"
        xs, data = load_loss_columns(
            path,
            x_candidates=("step", "global_step"),
            y_columns=("policy_loss", "value_loss"),
            record_type="update",
        )
        loaded.append((algorithm, xs, data))

    fig, (ax_policy, ax_value) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharex=True)
    for algorithm, xs, data in loaded:
        _plot_smoothed_line(ax_policy, xs, data["policy_loss"], window=ppo_window, label=LABELS[algorithm])
        _plot_smoothed_line(ax_value, xs, data["value_loss"], window=ppo_window, label=LABELS[algorithm])

    smooth_note = f" (MA={ppo_window})" if ppo_window > 1 else ""
    ax_policy.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_policy.set_title(f"{tag} PPO-family policy loss{smooth_note}")
    ax_policy.set_xlabel("Environment step")
    ax_policy.set_ylabel("Policy loss")
    ax_policy.legend(frameon=False)

    ax_value.set_title(f"{tag} PPO-family value loss{smooth_note}")
    ax_value.set_xlabel("Environment step")
    ax_value.set_ylabel("Value loss")
    ax_value.legend(frameon=False)
    return save_figure(
        fig, output_dir, f"{scenario}_ppo_policy_value_loss_comparison", dpi=dpi, log_tag="LOSS-PLOTS"
    )


def _plot_scenario_total_loss_comparison(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    ppo_window: int,
    dqn_window: int,
    dpi: int,
) -> list[Path]:
    """绘制同场景（MDP 或 POMDP）全部 5 个深度 RL 算法总损失曲线对比图。"""

    tag = SCENARIO_TITLES[scenario]
    dqn_path = input_root / scenario / "training_logs" / "training_log_dqn.csv"
    dqn_xs, dqn_data, _ = _load_dqn_smoothed_loss(dqn_path, window=dqn_window)
    ppo_loaded = [
        (
            alg,
            *load_loss_columns(
                input_root / scenario / "training_logs" / f"training_log_{alg}.csv",
                x_candidates=("step", "global_step"),
                y_columns=("loss",),
                record_type="update",
            ),
        )
        for alg in PPO_FAMILY_ALGORITHMS
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(dqn_xs, dqn_data["loss"], linewidth=1.6, label="DQN (Smooth-L1)")
    for algorithm, xs, data in ppo_loaded:
        _plot_smoothed_line(
            ax, xs, data["loss"], window=ppo_window, label=LABELS[algorithm], raw_alpha=0.18
        )

    ax.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax.set_title(f"{tag} all deep-RL algorithms total training loss")
    ax.set_xlabel("Environment step")
    ax.set_ylabel("Total training loss")
    ax.legend(frameon=False, ncol=2)
    return save_figure(fig, output_dir, f"{scenario}_total_loss_comparison", dpi=dpi, log_tag="LOSS-PLOTS")


def _plot_scenario_ppo_scalar_comparison(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    metric: str,
    title_suffix: str,
    ylabel: str,
    stem_suffix: str,
    ppo_window: int,
    dpi: int,
    clamp_zero: bool = False,
) -> list[Path]:
    """绘制同场景 PPO 家族 4 算法单指标（如 Entropy / Approx KL）对比图。"""

    tag = SCENARIO_TITLES[scenario]
    loaded: list[tuple[str, list[float], list[float]]] = []
    for algorithm in PPO_FAMILY_ALGORITHMS:
        path = input_root / scenario / "training_logs" / f"training_log_{algorithm}.csv"
        if algorithm == "hierarchical_hybrid_ppo":
            cols = (f"gate_{metric}", f"type_{metric}", f"intensity_{metric}")
            xs, data = load_loss_columns(
                path, x_candidates=("step", "global_step"), y_columns=cols, record_type="update"
            )
            values = [g + t + i for g, t, i in zip(data[cols[0]], data[cols[1]], data[cols[2]], strict=True)]
        else:
            xs, data = load_loss_columns(
                path, x_candidates=("step", "global_step"), y_columns=(metric,), record_type="update"
            )
            values = data[metric]
        loaded.append((algorithm, xs, values))

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for algorithm, xs, values in loaded:
        label = "Hierarchical Hybrid-PPO (sum)" if algorithm == "hierarchical_hybrid_ppo" else LABELS[algorithm]
        _plot_smoothed_line(ax, xs, values, window=ppo_window, label=label)

    smooth_note = f" (MA={ppo_window})" if ppo_window > 1 else ""
    ax.axhline(0.0, linewidth=0.8, color="black", alpha=0.4 if clamp_zero else 0.5)
    if clamp_zero:
        ax.set_ylim(bottom=0.0)
    ax.set_title(f"{tag} {title_suffix}{smooth_note}")
    ax.set_xlabel("Environment step")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    return save_figure(fig, output_dir, f"{scenario}_{stem_suffix}", dpi=dpi, log_tag="LOSS-PLOTS")


def _plot_scenario_ppo_entropy_comparison(
    input_root: Path, output_dir: Path, *, scenario: str, ppo_window: int, dpi: int
) -> list[Path]:
    """绘制同场景（MDP 或 POMDP）PPO 家族 4 算法策略熵收敛对比图。"""

    return _plot_scenario_ppo_scalar_comparison(
        input_root,
        output_dir,
        scenario=scenario,
        metric="entropy",
        title_suffix="PPO-family policy entropy convergence",
        ylabel="Policy entropy",
        stem_suffix="ppo_entropy_comparison",
        ppo_window=ppo_window,
        dpi=dpi,
    )


def _plot_scenario_ppo_approx_kl_comparison(
    input_root: Path, output_dir: Path, *, scenario: str, ppo_window: int, dpi: int
) -> list[Path]:
    """绘制同场景（MDP 或 POMDP）PPO 家族 4 算法近似 KL 散度对比图。"""

    return _plot_scenario_ppo_scalar_comparison(
        input_root,
        output_dir,
        scenario=scenario,
        metric="approx_kl",
        title_suffix="PPO-family approximate KL divergence",
        ylabel="Approx KL",
        stem_suffix="ppo_approx_kl_comparison",
        ppo_window=ppo_window,
        dpi=dpi,
        clamp_zero=True,
    )


def _plot_dual_loss_comparison(
    input_root: Path,
    output_dir: Path,
    *,
    ppo_window: int,
    dpi: int,
) -> list[Path]:
    """绘制第 6 章双干扰机 QMIX 与 MAPPO 同场景优化损失并排对比图。"""

    qmix_path = input_root / "qmix" / "validation_curve.csv"
    mappo_path = input_root / "mappo" / "training_update_log.csv"
    qmix_xs, qmix_data = load_loss_columns(
        qmix_path,
        x_candidates=("global_step", "step"),
        y_columns=("loss_mean_since_validation", "td_abs_mean_since_validation"),
    )
    mappo_xs, mappo_data = load_loss_columns(
        mappo_path,
        x_candidates=("global_step", "step"),
        y_columns=("loss", "policy_loss", "value_loss"),
    )

    mappo_total = _moving_average(mappo_data["loss"], ppo_window)
    mappo_value = _moving_average(mappo_data["value_loss"], ppo_window)
    mappo_policy = _moving_average(mappo_data["policy_loss"], ppo_window)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharex=True)
    ax_left.plot(
        qmix_xs,
        qmix_data["loss_mean_since_validation"],
        marker="o",
        linewidth=1.6,
        markersize=4.0,
        label="QMIX Smooth-L1 loss",
    )
    ax_left.plot(
        mappo_xs, mappo_total, linewidth=1.6, label="MAPPO total loss"
    )
    ax_left.plot(
        mappo_xs,
        mappo_policy,
        linewidth=1.3,
        linestyle="--",
        label="MAPPO policy loss",
    )
    ax_left.axhline(0.0, linewidth=0.8, color="black", alpha=0.5)
    ax_left.set_title("Dual-Jammer QMIX vs MAPPO optimization loss")
    ax_left.set_xlabel("Environment step")
    ax_left.set_ylabel("Loss")
    ax_left.legend(frameon=False)

    ax_right.plot(
        qmix_xs,
        qmix_data["td_abs_mean_since_validation"],
        marker="s",
        linewidth=1.6,
        markersize=4.0,
        label="QMIX mean |TD error|",
    )
    ax_right.plot(
        mappo_xs, mappo_value, linewidth=1.6, label="MAPPO value loss"
    )
    ax_right.set_title("Dual-Jammer critic / TD error comparison")
    ax_right.set_xlabel("Environment step")
    ax_right.set_ylabel("Value loss / Mean |TD error|")
    ax_right.legend(frameon=False)
    return save_figure(
        fig,
        output_dir,
        "dual_qmix_mappo_loss_comparison",
        dpi=dpi,
        log_tag="LOSS-PLOTS",
    )


def _run_plot_task(
    task,
    *,
    skip_missing: bool,
) -> list[Path]:
    """执行单个出图任务；开启 ``skip_missing`` 时若日志文件缺失则打印提示并跳过。"""

    try:
        return task()
    except FileNotFoundError as exc:
        if not skip_missing:
            raise
        print(f"[LOSS-PLOTS] skip missing log: {exc}", flush=True)
        return []


def generate_individual_loss_plots(
    input_root: Path,
    output_dir: Path,
    *,
    dqn_window: int = DQN_SMOOTH_WINDOW,
    time_q_window: int = TIME_Q_SMOOTH_WINDOW,
    dpi: int = DEFAULT_DPI,
    skip_missing: bool = False,
) -> list[Path]:
    """批量生成第 4~6 章全部 13 张单算法损失与 TD 误差分图（每张输出 PNG）。"""

    generated: list[Path] = []
    for scenario in ("mdp", "pomdp"):
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_dqn_individual(
                    input_root,
                    output_dir,
                    scenario=sc,
                    dqn_window=dqn_window,
                    dpi=dpi,
                ),
                skip_missing=skip_missing,
            )
        )
        for algorithm in ("ppo", "lstm_ppo", "hybrid_ppo"):
            generated.extend(
                _run_plot_task(
                    lambda sc=scenario, alg=algorithm: _plot_ppo_individual(
                        input_root,
                        output_dir,
                        scenario=sc,
                        algorithm=alg,
                        dpi=dpi,
                    ),
                    skip_missing=skip_missing,
                )
            )
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_hierarchical_ppo_individual(
                    input_root, output_dir, scenario=sc, dpi=dpi
                ),
                skip_missing=skip_missing,
            )
        )

    generated.extend(
        _run_plot_task(
            lambda: _plot_time_q_individual(
                input_root, output_dir, time_q_window=time_q_window, dpi=dpi
            ),
            skip_missing=skip_missing,
        )
    )
    generated.extend(
        _run_plot_task(
            lambda: _plot_qmix_individual(input_root, output_dir, dpi=dpi),
            skip_missing=skip_missing,
        )
    )
    generated.extend(
        _run_plot_task(
            lambda: _plot_mappo_individual(input_root, output_dir, dpi=dpi),
            skip_missing=skip_missing,
        )
    )
    return generated


def generate_comparison_loss_plots(
    input_root: Path,
    output_dir: Path,
    *,
    ppo_window: int = PPO_SMOOTH_WINDOW,
    dqn_window: int = DQN_SMOOTH_WINDOW,
    dpi: int = DEFAULT_DPI,
    skip_missing: bool = False,
) -> list[Path]:
    """批量生成第 4~6 章全部 9 张同场景多算法损失、策略熵与 Approx KL 对比图（每张输出 PNG）。"""

    generated: list[Path] = []
    for scenario in ("mdp", "pomdp"):
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_scenario_ppo_comparison(
                    input_root,
                    output_dir,
                    scenario=sc,
                    ppo_window=ppo_window,
                    dpi=dpi,
                ),
                skip_missing=skip_missing,
            )
        )
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_scenario_ppo_entropy_comparison(
                    input_root,
                    output_dir,
                    scenario=sc,
                    ppo_window=ppo_window,
                    dpi=dpi,
                ),
                skip_missing=skip_missing,
            )
        )
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_scenario_ppo_approx_kl_comparison(
                    input_root,
                    output_dir,
                    scenario=sc,
                    ppo_window=ppo_window,
                    dpi=dpi,
                ),
                skip_missing=skip_missing,
            )
        )
        generated.extend(
            _run_plot_task(
                lambda sc=scenario: _plot_scenario_total_loss_comparison(
                    input_root,
                    output_dir,
                    scenario=sc,
                    ppo_window=ppo_window,
                    dqn_window=dqn_window,
                    dpi=dpi,
                ),
                skip_missing=skip_missing,
            )
        )

    generated.extend(
        _run_plot_task(
            lambda: _plot_dual_loss_comparison(
                input_root, output_dir, ppo_window=ppo_window, dpi=dpi
            ),
            skip_missing=skip_missing,
        )
    )
    return generated


def generate_all(
    input_root: Path,
    output_dir: Path,
    *,
    scope: str = PLOT_SCOPE,
    ppo_window: int = PPO_SMOOTH_WINDOW,
    dqn_window: int = DQN_SMOOTH_WINDOW,
    time_q_window: int = TIME_Q_SMOOTH_WINDOW,
    dpi: int = DEFAULT_DPI,
    skip_missing: bool = False,
) -> list[Path]:
    """按指定范围（``all`` / ``individual`` / ``comparison``）生成全套训练损失图。"""

    if scope not in {"all", "individual", "comparison"}:
        raise ValueError(
            f"不支持的绘图范围 scope={scope!r}，可选：'all' | 'individual' | 'comparison'"
        )
    configure_matplotlib(dpi=dpi)
    generated: list[Path] = []
    if scope in {"all", "individual"}:
        generated.extend(
            generate_individual_loss_plots(
                input_root,
                output_dir,
                dqn_window=dqn_window,
                time_q_window=time_q_window,
                dpi=dpi,
                skip_missing=skip_missing,
            )
        )
    if scope in {"all", "comparison"}:
        generated.extend(
            generate_comparison_loss_plots(
                input_root,
                output_dir,
                ppo_window=ppo_window,
                dqn_window=dqn_window,
                dpi=dpi,
                skip_missing=skip_missing,
            )
        )
    print(
        f"[LOSS-PLOTS] complete scope={scope} figures={len(generated) // 2}",
        flush=True,
    )
    return generated


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口：生成单算法损失分图与同场景多算法损失对比图。"""

    parser = argparse.ArgumentParser(
        description="从冻结训练日志只读生成论文各算法训练损失分图与同场景多算法对比图。"
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--scope",
        choices=("all", "individual", "comparison"),
        default=PLOT_SCOPE,
        help="绘图范围：all（全部）、individual（仅单算法分图）、comparison（仅同场景对比图）。",
    )
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument(
        "--ppo-smooth-window",
        type=int,
        default=PPO_SMOOTH_WINDOW,
        help="同场景对比图中 PPO 家族损失的滑动平均窗口（1 表示不平滑）。",
    )
    parser.add_argument(
        "--dqn-smooth-window",
        type=int,
        default=DQN_SMOOTH_WINDOW,
        help="DQN 逐环境步损失的滑动平均窗口。",
    )
    parser.add_argument(
        "--time-q-smooth-window",
        type=int,
        default=TIME_Q_SMOOTH_WINDOW,
        help="Time-Q 逐回合 Mean |TD error| 的滑动平均窗口。",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        default=SKIP_MISSING,
        help="若某场景或算法日志尚未生成则跳过，而不是中断报错。",
    )
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if (
        args.ppo_smooth_window <= 0
        or args.dqn_smooth_window <= 0
        or args.time_q_smooth_window <= 0
    ):
        parser.error("smooth window must be positive")
    generate_all(
        args.input_root,
        args.output,
        scope=args.scope,
        ppo_window=args.ppo_smooth_window,
        dqn_window=args.dqn_smooth_window,
        time_q_window=args.time_q_smooth_window,
        dpi=args.dpi,
        skip_missing=args.skip_missing,
    )


if __name__ == "__main__":
    main()

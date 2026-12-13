"""论文训练过程曲线与博弈 Checkpoint 选中步数可视化脚本（只读冻结日志）。

VS Code 直接运行（默认读取 ``local_runs/formal`` -> 输出至 ``local_runs/figures``）：
    python src/algorithms/plotting/training_plots.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import deque
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

from algorithms.plotting.plot_utils import (
    DEFAULT_DPI,
    configure_matplotlib,
    psro_iteration_number,
    read_plot_json,
    save_figure,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
INPUT_ROOT = Path("local_runs/formal")   # 冻结训练日志输入根目录
OUTPUT_DIR = Path("local_runs/figures")  # 生成训练过程图的输出目录
DPI = DEFAULT_DPI                        # 导出 PNG 分辨率（默认 300）
GAME_SELECTION_ONLY = False              # True：仅补画第 7 章两张博弈检查点选择汇总图
# ==============================================================================

# 训练日志文件名后缀到图例名称的映射
LABELS = {
    "dqn": "DQN",
    "ppo": "PPO",
    "lstm_ppo": "LSTM-PPO",
    "hybrid_ppo": "Flat Hybrid-PPO",
    "hierarchical_hybrid_ppo": "Hierarchical Hybrid-PPO",
}


def _moving_average_stream(
    path: Path,
    *,
    x_candidates: tuple[str, ...],
    y_candidates: tuple[str, ...],
    window: int,
    record_type: str | None = None,
) -> tuple[list[float], list[float]]:
    """以流式滑动窗口计算训练回报移动平均，避免一次加载超大 CSV 导致内存暴涨。"""

    if not path.is_file():
        raise FileNotFoundError(path)
    xs: list[float] = []
    ys: list[float] = []
    queue: deque[float] = deque()
    running = 0.0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        x_key = next((key for key in x_candidates if key in fields), None)
        y_key = next((key for key in y_candidates if key in fields), None)
        if x_key is None or y_key is None:
            raise ValueError(f"unsupported training log schema: {path}")
        for row in reader:
            if record_type is not None and row.get("record_type") != record_type:
                continue
            try:
                x = float(row[x_key])
                y = float(row[y_key])
            except (TypeError, ValueError):
                continue
            queue.append(y)
            running += y
            if len(queue) > window:
                running -= queue.popleft()
            if len(queue) == window:
                xs.append(x)
                ys.append(running / window)
    if not xs:
        raise ValueError(f"no plottable rows in {path}")
    return xs, ys


def _plot_group(
    input_root: Path,
    output_dir: Path,
    *,
    scenario: str,
    algorithms: tuple[str, ...],
    stem: str,
    title: str,
    window: int,
    dpi: int,
) -> None:
    """绘制第4/5章同组单干扰机算法的训练回报移动平均曲线。"""

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name in algorithms:
        path = input_root / scenario / "training_logs" / f"training_log_{name}.csv"
        xs, ys = _moving_average_stream(
            path,
            x_candidates=("step", "global_step", "episode"),
            y_candidates=("return", "episode_return"),
            window=window,
            record_type="episode",
        )
        ax.plot(xs, ys, linewidth=1.5, label=LABELS[name])
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Environment step")
    ax.set_ylabel(f"Training return ({window}-episode moving average)")
    ax.legend(frameon=False)
    save_figure(fig, output_dir, stem, dpi=dpi, log_tag="TRAIN-PLOTS")


def _plot_time_q(input_root: Path, output_dir: Path, dpi: int) -> None:
    """绘制第4章 50k 回合时间感知表格 Q-learning 的训练回报曲线（500 回合滑动平均）。"""

    path = input_root / "time_q" / "training_episode_log.csv"
    xs, ys = _moving_average_stream(
        path,
        x_candidates=("episode", "global_step", "step"),
        y_candidates=("return", "episode_return"),
        window=500,
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, ys, linewidth=1.5)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title("Time-aware Q-learning training return")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Training return (500-episode moving average)")
    save_figure(
        fig, output_dir, "time_q_training_return", dpi=dpi, log_tag="TRAIN-PLOTS"
    )


def _plot_qmix(input_root: Path, output_dir: Path, dpi: int) -> None:
    """绘制第6章双干扰机 QMIX 的训练回报曲线（100 回合滑动平均）。"""

    path = input_root / "qmix" / "training_episode_log.csv"
    xs, ys = _moving_average_stream(
        path,
        x_candidates=("global_step", "step", "episode"),
        y_candidates=("episode_return", "return"),
        window=100,
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, ys, linewidth=1.5)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title("QMIX training return")
    ax.set_xlabel("Environment step")
    ax.set_ylabel("Training return (100-episode moving average)")
    save_figure(
        fig, output_dir, "qmix_training_return", dpi=dpi, log_tag="TRAIN-PLOTS"
    )


def _plot_mappo_optimization(
    input_root: Path, output_dir: Path, dpi: int
) -> None:
    """绘制第6章双干扰机 MAPPO 训练过程中的策略损失与中心化价值损失曲线。"""

    path = input_root / "mappo" / "training_update_log.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    steps: list[float] = []
    policy_loss: list[float] = []
    value_loss: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            steps.append(float(row["global_step"]))
            policy_loss.append(float(row["policy_loss"]))
            value_loss.append(float(row["value_loss"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(steps, policy_loss, linewidth=1.4, label="Policy loss")
    ax.plot(steps, value_loss, linewidth=1.4, label="Value loss")
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title("MAPPO optimization diagnostics")
    ax.set_xlabel("Environment step")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False)
    save_figure(
        fig, output_dir, "mappo_training_optimization", dpi=dpi, log_tag="TRAIN-PLOTS"
    )


def _plot_selfplay_checkpoint_selection(
    input_root: Path, output_dir: Path, dpi: int
) -> None:
    """绘制第7章交替自博弈各阶段（J1..R3）最优 checkpoint 的选中步数及验证自身收益。"""

    path = (
        input_root
        / "single_radar_game"
        / "phase3_source"
        / "phase2_source"
        / "manifest.json"
    )
    payload = read_plot_json(path)
    stage_metadata = list(payload["stage_metadata"])
    labels: list[str] = []
    steps: list[float] = []
    own_returns: list[float] = []
    for raw in stage_metadata:
        record = dict(raw)
        generation = int(record["generation"])
        role = str(record["role"])
        policy_id = f"J{generation}" if role == "jammer" else f"R{generation}"
        labels.append(policy_id)
        steps.append(float(record["global_step"]))
        own_returns.append(float(record["validation_own_mean_return"]))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = list(range(len(labels)))
    ax.plot(x, steps, marker="o", linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, max(steps) * 1.18)
    ax.set_title("Self-Play selected checkpoints")
    ax.set_xlabel("Newly trained policy")
    ax.set_ylabel("Selected environment step")
    for index, (step, own_return) in enumerate(zip(steps, own_returns, strict=True)):
        ax.text(index, step, f"  V={own_return:.3f}", va="bottom", fontsize=8)
    save_figure(
        fig,
        output_dir,
        "selfplay_checkpoint_selection",
        dpi=dpi,
        log_tag="TRAIN-PLOTS",
    )


def _plot_psro_br_checkpoint_selection(
    input_root: Path, output_dir: Path, dpi: int
) -> None:
    """绘制第7章 PSRO 各轮干扰机/雷达近似最优响应（BR）被选中 checkpoint 的步数与收益。"""

    psro_dir = input_root / "single_radar_game" / "phase3_source" / "psro"
    paths = sorted(psro_dir.glob("iteration_*.json"), key=psro_iteration_number)
    if not paths:
        raise FileNotFoundError(f"no PSRO iteration JSON files in {psro_dir}")

    iterations: list[int] = []
    jammer_steps: list[float] = []
    radar_steps: list[float] = []
    jammer_returns: list[float] = []
    radar_returns: list[float] = []
    for path in paths:
        payload = read_plot_json(path)
        jammer = dict(payload["jammer_br_metadata"])
        radar = dict(payload["radar_br_metadata"])
        iterations.append(int(payload["iteration"]))
        jammer_steps.append(float(jammer["global_step"]))
        radar_steps.append(float(radar["global_step"]))
        jammer_returns.append(float(jammer["validation_own_mean_return"]))
        radar_returns.append(float(radar["validation_own_mean_return"]))

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.plot(iterations, jammer_steps, marker="o", linewidth=1.5, label="Jammer BR")
    ax.plot(iterations, radar_steps, marker="s", linewidth=1.5, label="Radar BR")
    ax.set_xticks(iterations)
    ax.set_ylim(0.0, max(jammer_steps + radar_steps) * 1.23)
    ax.set_title("PSRO approximate-BR checkpoint selection")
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
    save_figure(
        fig,
        output_dir,
        "psro_br_checkpoint_selection",
        dpi=dpi,
        log_tag="TRAIN-PLOTS",
    )


def generate_game_selection(
    input_root: Path, output_dir: Path, dpi: int
) -> None:
    """仅生成第7章 Self-Play 与 PSRO 的 2 张 checkpoint 选择汇总图。"""

    configure_matplotlib(dpi=dpi)
    _plot_selfplay_checkpoint_selection(input_root, output_dir, dpi)
    _plot_psro_br_checkpoint_selection(input_root, output_dir, dpi)
    print("[TRAIN-PLOTS] complete selection_figures=2", flush=True)


def generate_all(input_root: Path, output_dir: Path, dpi: int) -> None:
    """批量生成第4~7章全部 9 组训练过程与优化诊断图。"""

    configure_matplotlib(dpi=dpi)
    _plot_group(
        input_root,
        output_dir,
        scenario="mdp",
        algorithms=("dqn", "ppo", "lstm_ppo"),
        stem="mdp_deep_training_return",
        title="MDP deep-RL training return",
        window=100,
        dpi=dpi,
    )
    _plot_group(
        input_root,
        output_dir,
        scenario="mdp",
        algorithms=("hybrid_ppo", "hierarchical_hybrid_ppo"),
        stem="mdp_hybrid_training_return",
        title="MDP mixed-action PPO training return",
        window=100,
        dpi=dpi,
    )
    _plot_group(
        input_root,
        output_dir,
        scenario="pomdp",
        algorithms=("dqn", "ppo", "lstm_ppo"),
        stem="pomdp_deep_training_return",
        title="POMDP deep-RL training return",
        window=100,
        dpi=dpi,
    )
    _plot_group(
        input_root,
        output_dir,
        scenario="pomdp",
        algorithms=("hybrid_ppo", "hierarchical_hybrid_ppo"),
        stem="pomdp_hybrid_training_return",
        title="POMDP mixed-action PPO training return",
        window=100,
        dpi=dpi,
    )
    _plot_time_q(input_root, output_dir, dpi)
    _plot_qmix(input_root, output_dir, dpi)
    _plot_mappo_optimization(input_root, output_dir, dpi)
    _plot_selfplay_checkpoint_selection(input_root, output_dir, dpi)
    _plot_psro_br_checkpoint_selection(input_root, output_dir, dpi)
    print("[TRAIN-PLOTS] complete figures=9", flush=True)


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口：生成全部训练过程图，或仅补画第 7 章博弈选择图。"""

    parser = argparse.ArgumentParser(
        description="从冻结训练日志与博弈清单只读生成论文训练过程曲线图。"
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument(
        "--game-selection-only",
        action="store_true",
        default=GAME_SELECTION_ONLY,
        help="仅生成第 7 章 Self-Play 与 PSRO 检查点选择汇总图。",
    )
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if args.game_selection_only:
        generate_game_selection(args.input_root, args.output, args.dpi)
    else:
        generate_all(args.input_root, args.output, args.dpi)


if __name__ == "__main__":
    main()

"""独立表格 Q-Learning 训练器，同时支持 MDP（``thesis_mdp``）与 POMDP（``thesis_main``）场景。

在 VS Code 中无参直接运行（自动启用快速 MDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/tabular_q_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/tabular_q_trainer.py --scenario pomdp --smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持直接以脚本形式运行，将项目 src/ 目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from algorithms.agents.tabular_q import TabularQAgent, linear_epsilon as tabular_epsilon
from algorithms.common.callbacks import (
    ValidationCallback,
    ValidationEvent,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.config import ExperimentConfig
from algorithms.common.formal_config import load_formal_experiment
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_csv
from algorithms.common.seeding import (
    EnvironmentSeedStream,
    SEED_NAMESPACES,
    child_rng,
    partition_seeds,
    seed_everything,
)
from algorithms.trainers.single_eval import (
    evaluate_policy,
    make_single_env,
    summarize_evaluations,
    tabular_policy,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/）| "formal"（完整预算 -> local_runs/standalone/）
SCENARIO = "mdp"    # "mdp"（第 4 章）| "pomdp"（第 5 章）
# ==============================================================================


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / SCENARIO`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="tabular_q_trainer.py")
    if mode == "smoke":
        return (
            "--scenario",
            SCENARIO,
            "--smoke",
            "--output",
            str(DEFAULT_DEBUG_ROOT / f"tabular_q_{SCENARIO}"),
        )
    return (
        "--scenario",
        SCENARIO,
        "--output",
        f"local_runs/standalone/tabular_q_{SCENARIO}",
    )


def _run_episode(
    env,
    base_env,
    agent: TabularQAgent,
    *,
    env_seed: int,
    epsilon: float,
) -> tuple[float, int, float]:
    """执行单个表格 Q-Learning 训练回合，返回 ``(回合总回报, 回合步长, 平均绝对 TD 误差)``。"""

    observation, _ = env.reset(seed=env_seed)
    total_return = 0.0
    td_abs_sum = 0.0
    length = 0

    for length in range(1, base_env.config.max_steps + 1):
        action = agent.select_action(observation, epsilon)
        next_observation, reward, terminated, truncated, _info = env.step(action)
        done = bool(terminated or truncated)
        td_error = agent.update(observation, action, reward, next_observation, done)
        total_return += float(reward)
        td_abs_sum += abs(td_error)
        observation = next_observation
        if done:
            break

    return total_return, length, td_abs_sum / max(length, 1)


def train_tabular_q(
    experiment: ExperimentConfig,
    *,
    train_episodes: int | None = None,
    epsilon_decay_episodes: int | None = None,
) -> tuple[TabularQAgent, list[dict[str, object]]]:
    """在 ``thesis_mdp`` 或 ``thesis_main`` 场景中训练单机表格 Q-Learning 智能体。

    参数：
        experiment: 冻结的实验配置对象（含算法种子、训练分区与表格 Q 超参数）。
        train_episodes: 可选的训练回合数覆盖值（默认取 ``experiment.tabular_q.train_episodes``）。
        epsilon_decay_episodes: 可选的探索率线性衰减回合数覆盖值。

    返回：
        ``(训练完成的 TabularQAgent, 每回合训练日志字典列表)``。
    """

    # 第 1 步：固定全局随机种子，并校验训练回合预算不超过训练种子分区容量
    seed_everything(experiment.algorithm_seed)
    episodes = (
        experiment.tabular_q.train_episodes
        if train_episodes is None
        else int(train_episodes)
    )
    decay = (
        experiment.tabular_q.epsilon_decay_episodes
        if epsilon_decay_episodes is None
        else int(epsilon_decay_episodes)
    )
    if episodes < 1 or episodes > experiment.partitions["training"].size:
        raise ValueError("TABULAR_Q episode budget exceeds training seed block")

    # 第 2 步：构建结构化观测环境（flat=False 以便直接按字段离散化）、智能体与训练种子流
    base_env, env = make_single_env(experiment.scenario, debug_truth=False, flat=False)
    agent = TabularQAgent(
        n_actions=env.action_space.n,
        config=experiment.tabular_q,
        rng=child_rng(experiment.algorithm_seed, SEED_NAMESPACES["tabular_action"]),
    )
    seeds = EnvironmentSeedStream(experiment.partitions["training"])
    logs: list[dict[str, object]] = []

    # 第 3 步：逐回合交互并按线性衰减 epsilon 更新 Q 表
    for episode in range(episodes):
        env_seed = seeds.next()
        epsilon = tabular_epsilon(
            episode,
            start=experiment.tabular_q.epsilon_start,
            end=experiment.tabular_q.epsilon_end,
            decay_steps=decay,
        )
        total_return, length, td_abs_mean = _run_episode(
            env, base_env, agent, env_seed=env_seed, epsilon=epsilon
        )
        logs.append(
            {
                "algorithm": "TABULAR_Q",
                "record_type": "episode",
                "step": episode + 1,
                "episode": episode + 1,
                "environment_seed": env_seed,
                "return": total_return,
                "episode_length": length,
                "epsilon": epsilon,
                "loss": 0.0,
                "td_abs_mean": td_abs_mean,
                "validation_mean_return": 0.0,
                "validation_success_rate": 0.0,
            }
        )

    env.close()
    return agent, logs


def validate_tabular_q(
    agent: TabularQAgent,
    experiment: ExperimentConfig,
    *,
    budget: int,
    count: int,
    total_budget: int | None = None,
    on_validation: ValidationCallback | None = None,
) -> dict[str, object]:
    """在固定验证集分区上评估单个表格 Q-Learning 预算快照（保持协议冻结的 ``policy_index``）。"""

    # MDP 与 POMDP 使用不同的冻结策略索引偏移（700 / 600），保证验证随机流完全一致
    offset = 700 if experiment.scenario == "thesis_mdp" else 600
    rows = evaluate_policy(
        tabular_policy(agent),
        scenario=experiment.scenario,
        episode_seeds=partition_seeds(experiment, "validation", count=count),
        policy_index=offset + budget // 1000,
    )
    mean_return = sum(float(row["return"]) for row in rows) / len(rows)
    success_rate = sum(float(row["success"]) for row in rows) / len(rows)

    if on_validation is not None:
        family = "MDP" if experiment.scenario == "thesis_mdp" else "POMDP"
        on_validation(
            ValidationEvent(
                family=family,
                algorithm="TABULAR_Q",
                step=budget,
                total_steps=budget if total_budget is None else int(total_budget),
                mean_return=mean_return,
                success_rate=success_rate,
            )
        )
    return {
        "algorithm": "TABULAR_Q",
        "step": budget,
        "validation_mean_return": mean_return,
        "validation_success_rate": success_rate,
    }


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / SCENARIO`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name=Path(__file__).name,
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="单机表格 Q-Learning 独立训练器（支持 MDP / POMDP）。"
    )
    parser.add_argument("--scenario", choices=("mdp", "pomdp"), default="mdp")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(effective_argv)

    from algorithms.common.budgets import (
        SINGLE_DEEP_VALIDATION_EPISODES,
        TABULAR_Q_BUDGET_STEPS,
    )

    _, experiment = load_formal_experiment(args.scenario, smoke=args.smoke)
    out_dir = args.output or (DEFAULT_DEBUG_ROOT / f"tabular_q_{args.scenario}")
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = (4, 8, 16) if args.smoke else TABULAR_Q_BUDGET_STEPS
    validation_count = 2 if args.smoke else SINGLE_DEEP_VALIDATION_EPISODES
    agent = None
    logs: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []

    # 按预算阶梯从头训练并记录验证曲线（保持与正式套件完全一致的训练方式）
    for budget in budgets:
        agent, logs = train_tabular_q(
            experiment,
            train_episodes=budget,
            epsilon_decay_episodes=experiment.tabular_q.epsilon_decay_episodes,
        )
        val_rows.append(
            validate_tabular_q(
                agent,
                experiment,
                budget=budget,
                count=validation_count,
                total_budget=budgets[-1],
                on_validation=print_validation_progress,
            )
        )

    assert agent is not None
    ckpt_path = out_dir / f"tabular_q_{args.scenario}_final.npz"
    agent.save(ckpt_path)
    write_csv(out_dir / "training_log.csv", logs)
    write_csv(out_dir / "validation_curve.csv", val_rows)

    eval_seeds = partition_seeds(experiment, "validation", count=validation_count)
    eval_rows = evaluate_policy(
        tabular_policy(agent),
        scenario=experiment.scenario,
        episode_seeds=eval_seeds,
        policy_index=0,
    )
    summary = summarize_evaluations(eval_rows, scenario=experiment.scenario)
    write_csv(out_dir / "summary.csv", summary)
    print(f"[TABULAR_Q] saved checkpoint={ckpt_path} summary={summary[0]}", flush=True)


if __name__ == "__main__":
    main()

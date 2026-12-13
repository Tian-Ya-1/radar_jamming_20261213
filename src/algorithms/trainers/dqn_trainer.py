"""独立 DQN（深度 Q 网络）训练器，同时支持 MDP（``thesis_mdp``）与 POMDP（``thesis_main``）场景。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 MDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/dqn_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/dqn_trainer.py --scenario pomdp --smoke --device cuda
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

# 支持直接以脚本形式运行，将项目 src/ 目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.dqn import DQNAgent, linear_epsilon as dqn_epsilon
from algorithms.agents.replay_buffer import ReplayBuffer
from algorithms.common.callbacks import (
    ValidationCallback,
    ValidationEvent,
    interval_log_means,
)
from algorithms.common.config import DQNConfig, ExperimentConfig
from algorithms.common.seeding import (
    EnvironmentSeedStream,
    SEED_NAMESPACES,
    child_rng,
    partition_seeds,
    seed_everything,
)
from algorithms.trainers.on_policy_common import run_single_trainer_cli
from algorithms.trainers.single_eval import (
    better_checkpoint,
    dqn_policy,
    evaluate_policy,
    make_single_env,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/）| "formal"（完整 150k 步 -> local_runs/standalone/）
SCENARIO = "mdp"    # "mdp"（第 4 章）| "pomdp"（第 5 章）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量建议改为 "cuda"）
# ==============================================================================


@dataclass(frozen=True)
class DQNSmokeOverrides:
    """用于快速烟雾测试（smoke test）的短时域超参数覆盖配置。"""

    total_steps: int  # 总环境交互步数
    learning_starts: int  # 开始梯度更新前的预热步数
    batch_size: int  # 每次优化采样的小批量大小
    replay_capacity: int  # 经验回放缓冲区容量
    target_sync_interval: int  # 目标 Q 网络硬同步间隔（环境步）
    evaluation_interval: int  # 定期验证评估间隔（环境步）
    validation_episodes: int  # 每次验证评估的回合数
    epsilon_decay_steps: int  # epsilon 线性衰减步数


def _resolve_runtime_config(
    experiment: ExperimentConfig,
    smoke: DQNSmokeOverrides | None,
) -> DQNConfig:
    """校验可选的 smoke 覆盖参数并返回实际生效的 ``DQNConfig``。"""

    config = experiment.dqn
    if smoke is None:
        return config
    positive_fields = (
        smoke.total_steps,
        smoke.learning_starts,
        smoke.batch_size,
        smoke.replay_capacity,
        smoke.target_sync_interval,
        smoke.evaluation_interval,
        smoke.validation_episodes,
        smoke.epsilon_decay_steps,
    )
    if min(positive_fields) <= 0:
        raise ValueError("all DQN smoke overrides must be positive")
    if smoke.validation_episodes > experiment.partitions["validation"].size:
        raise ValueError("smoke validation count exceeds validation partition")
    return replace(
        config,
        total_steps=smoke.total_steps,
        learning_starts=smoke.learning_starts,
        batch_size=smoke.batch_size,
        replay_capacity=smoke.replay_capacity,
        target_sync_interval=smoke.target_sync_interval,
        evaluation_interval=smoke.evaluation_interval,
        validation_episodes=smoke.validation_episodes,
        epsilon_decay_steps=smoke.epsilon_decay_steps,
    )


def _validate_dqn(
    agent: DQNAgent,
    experiment: ExperimentConfig,
    count: int,
) -> tuple[float, float]:
    """在固定验证集种子分区上评估 DQN 贪心策略，返回 ``(平均回报, 成功率)``。"""

    # MDP 与 POMDP 分别使用冻结的策略索引 390 / 90
    policy_index = 390 if experiment.scenario == "thesis_mdp" else 90
    rows = evaluate_policy(
        dqn_policy(agent),
        scenario=experiment.scenario,
        episode_seeds=partition_seeds(experiment, "validation", count=count),
        policy_index=policy_index,
    )
    return (
        float(np.mean([float(row["return"]) for row in rows])),
        float(np.mean([float(row["success"]) for row in rows])),
    )


def _dqn_log_row(
    *,
    record_type: str,
    step: int,
    episode: int,
    env_seed: int,
    episode_return: float,
    episode_length: int,
    epsilon: float,
    loss: float,
    td_abs_mean: float,
    validation_mean_return: float = 0.0,
    validation_success_rate: float = 0.0,
) -> dict[str, object]:
    """构造标准化的 DQN 训练/回合/验证 CSV 日志行。"""

    return {
        "algorithm": "DQN",
        "record_type": record_type,
        "step": step,
        "episode": episode,
        "environment_seed": env_seed,
        "return": episode_return,
        "episode_length": episode_length,
        "epsilon": epsilon,
        "loss": loss,
        "td_abs_mean": td_abs_mean,
        "validation_mean_return": validation_mean_return,
        "validation_success_rate": validation_success_rate,
    }


def _maybe_optimize_and_sync(
    agent: DQNAgent,
    replay: ReplayBuffer,
    runtime: DQNConfig,
    global_step: int,
) -> tuple[float, float]:
    """在满足预热与训练频率条件时执行经验回放梯度更新，并周期性硬同步目标 Q 网络。"""

    loss = 0.0
    td_abs_mean = 0.0
    can_update = (
        global_step >= runtime.learning_starts
        and len(replay) >= runtime.batch_size
        and global_step % runtime.train_frequency == 0
    )
    if can_update:
        for _ in range(runtime.gradient_steps):
            loss, td_abs_mean = agent.optimize(replay.sample(runtime.batch_size))
    if global_step % runtime.target_sync_interval == 0:
        agent.sync_target()
    return loss, td_abs_mean


def _maybe_validate_and_save(
    agent: DQNAgent,
    experiment: ExperimentConfig,
    runtime: DQNConfig,
    *,
    global_step: int,
    episode: int,
    env_seed: int,
    episode_return: float,
    episode_length: int,
    epsilon: float,
    loss: float,
    td_abs_mean: float,
    best: tuple[float, float, int] | None,
    destination: Path,
    logs: list[dict[str, object]],
    on_validation: ValidationCallback | None,
) -> tuple[float, float, int] | None:
    """在预定验证节点执行验证集评估、回调汇报进度，并在性能刷新时保存最优检查点。"""

    should_validate = (
        global_step % runtime.evaluation_interval == 0
        or global_step == runtime.total_steps
    )
    if not should_validate:
        return best

    mean_return, success_rate = _validate_dqn(
        agent, experiment, runtime.validation_episodes
    )
    if on_validation is not None:
        family = "MDP" if experiment.scenario == "thesis_mdp" else "POMDP"
        on_validation(
            ValidationEvent(
                family=family,
                algorithm="DQN",
                step=global_step,
                total_steps=runtime.total_steps,
                mean_return=mean_return,
                success_rate=success_rate,
                train_metrics=interval_log_means(
                    logs,
                    record_type="step",
                    keys=("loss", "td_abs_mean"),
                    skip_zero_key="loss",
                ),
            )
        )
    logs.append(
        _dqn_log_row(
            record_type="validation",
            step=global_step,
            episode=episode,
            env_seed=env_seed,
            episode_return=episode_return,
            episode_length=episode_length,
            epsilon=epsilon,
            loss=loss,
            td_abs_mean=td_abs_mean,
            validation_mean_return=mean_return,
            validation_success_rate=success_rate,
        )
    )
    candidate = (mean_return, success_rate, global_step)
    if better_checkpoint(candidate, best):
        best = candidate
        agent.save_checkpoint(
            destination,
            global_step=global_step,
            experiment=experiment,
            validation_mean_return=mean_return,
            validation_success_rate=success_rate,
        )
    return best


def train_dqn(
    experiment: ExperimentConfig,
    *,
    checkpoint_path: str | Path,
    device: torch.device,
    smoke: DQNSmokeOverrides | None = None,
    on_validation: ValidationCallback | None = None,
) -> tuple[DQNAgent, list[dict[str, object]], Path, Mapping[str, object]]:
    """在冻结种子流下训练单机标准 DQN（支持 ``thesis_mdp`` 与 ``thesis_main``）。

    返回：
        ``(重新加载的验证最优 DQNAgent, 完整训练日志列表, 检查点路径, 检查点元数据)``。
    """

    # 第 1 步：固定全局随机种子并解析运行时配置
    seed_everything(experiment.algorithm_seed)
    config = experiment.dqn
    runtime = _resolve_runtime_config(experiment, smoke)

    # 第 2 步：构建扁平向量环境（flat=True）、Q 网络智能体、经验回放池与独立随机流
    base_env, env = make_single_env(experiment.scenario, debug_truth=False, flat=True)
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(env.action_space.n)
    agent = DQNAgent(observation_dim, action_dim, config, device)
    replay = ReplayBuffer(
        runtime.replay_capacity,
        observation_dim,
        child_rng(experiment.algorithm_seed, SEED_NAMESPACES["replay"]),
    )
    action_rng = child_rng(experiment.algorithm_seed, SEED_NAMESPACES["dqn_action"])
    seeds = EnvironmentSeedStream(experiment.partitions["training"])

    # 第 3 步：主循环 —— 步进环境交互、经验回放梯度优化、目标同步与周期性验证选模
    env_seed = seeds.next()
    observation, _ = env.reset(seed=env_seed)
    episode = 1
    episode_return = 0.0
    logs: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    destination = Path(checkpoint_path)

    for global_step in range(1, runtime.total_steps + 1):
        epsilon = dqn_epsilon(
            global_step - 1,
            start=config.epsilon_start,
            end=config.epsilon_end,
            decay_steps=runtime.epsilon_decay_steps,
        )
        action = agent.select_action(np.asarray(observation), epsilon, action_rng)
        next_observation, reward, terminated, truncated, _info = env.step(action)
        done = bool(terminated or truncated)
        replay.add(observation, action, reward, next_observation, done)
        episode_return += float(reward)

        loss, td_abs_mean = _maybe_optimize_and_sync(agent, replay, runtime, global_step)
        ep_len = int(base_env.state.step_index if base_env.state is not None else 0)

        logs.append(
            _dqn_log_row(
                record_type="step",
                step=global_step,
                episode=episode,
                env_seed=env_seed,
                episode_return=episode_return,
                episode_length=ep_len,
                epsilon=epsilon,
                loss=loss,
                td_abs_mean=td_abs_mean,
            )
        )
        if done:
            logs.append(
                _dqn_log_row(
                    record_type="episode",
                    step=global_step,
                    episode=episode,
                    env_seed=env_seed,
                    episode_return=episode_return,
                    episode_length=ep_len,
                    epsilon=epsilon,
                    loss=loss,
                    td_abs_mean=td_abs_mean,
                )
            )

        best = _maybe_validate_and_save(
            agent,
            experiment,
            runtime,
            global_step=global_step,
            episode=episode,
            env_seed=env_seed,
            episode_return=episode_return,
            episode_length=ep_len,
            epsilon=epsilon,
            loss=loss,
            td_abs_mean=td_abs_mean,
            best=best,
            destination=destination,
            logs=logs,
            on_validation=on_validation,
        )

        observation = next_observation
        if done and global_step < runtime.total_steps:
            episode += 1
            env_seed = seeds.next()
            observation, _ = env.reset(seed=env_seed)
            episode_return = 0.0

    # 第 4 步：从磁盘重新加载验证最优检查点，确保调用方拿到的始终是最佳而非末期权重
    env.close()
    loaded, metadata = DQNAgent.load_checkpoint(
        destination,
        observation_dim=observation_dim,
        action_dim=action_dim,
        config=config,
        experiment=experiment,
        device=device,
    )
    return loaded, logs, destination, metadata


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / SCENARIO / DEVICE`` 运行。"""

    from algorithms.trainers.on_policy_common import run_single_trainer_cli

    run_single_trainer_cli(
        argv,
        script_name=Path(__file__).name,
        description="单机 DQN 独立训练器（支持 MDP / POMDP）。",
        algorithm_tag="DQN",
        run_key="dqn",
        run_mode=RUN_MODE,
        default_scenario=SCENARIO,
        default_device=DEVICE,
        checkpoint_prefix="dqn",
        load_config_fn=lambda _is_smoke: None,
        train_fn=lambda exp, _cfg, **kw: train_dqn(exp, **kw),
        eval_fn=lambda ag, sc, seeds, pid: evaluate_policy(
            dqn_policy(ag), scenario=sc, episode_seeds=seeds, policy_index=pid
        ),
        eval_policy_index=1,
    )


if __name__ == "__main__":
    main()

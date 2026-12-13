"""独立离散 PPO（近端策略优化）训练器，同时支持 MDP（``thesis_mdp``）与 POMDP（``thesis_main``）场景。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 MDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/ppo_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/ppo_trainer.py --scenario pomdp --smoke --device cuda
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

# 支持直接以脚本形式运行，将项目 src/ 目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.ppo import (
    PPOAgent,
    PPOConfig,
    RolloutBatch,
    compute_gae,
    load_ppo_config,
)
from algorithms.common.callbacks import ValidationCallback
from algorithms.common.config import ExperimentConfig
from algorithms.common.seeding import (
    EnvironmentSeedStream,
    child_rng,
    partition_seeds,
    seed_everything,
)
from algorithms.trainers.on_policy_common import (
    OnPolicySmokeOverrides,
    RolloutCursor,
    apply_on_policy_budget,
    build_ppo_log_row,
    maybe_validate_and_save_ppo,
    next_rollout_end,
    resolve_on_policy_smoke_config,
    run_single_trainer_cli,
)
from algorithms.trainers.single_eval import evaluate_policy, make_single_env, ppo_policy

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/）| "formal"（完整 150k 步 -> local_runs/standalone/）
SCENARIO = "mdp"    # "mdp"（第 4 章）| "pomdp"（第 5 章）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量建议改为 "cuda"）
# ==============================================================================

# 冻结的 PPO 子随机数命名空间（与 DQN/TabularQ 隔离）
PPO_ACTION_NAMESPACE = 60
PPO_MINIBATCH_NAMESPACE = 70
PPOSmokeOverrides = OnPolicySmokeOverrides


def load_runtime_ppo_config(*, smoke: bool = False) -> PPOConfig:
    """从 ``protocols/ppo.yaml`` 加载离散 PPO 协议配置，并按 ``budgets.py`` 应用正式或 smoke 预算。"""

    return apply_on_policy_budget(load_ppo_config(), smoke=smoke)


def _validate_ppo(
    agent: PPOAgent, experiment: ExperimentConfig, count: int
) -> tuple[float, float, dict[str, float]]:
    """在固定验证集种子分区上评估确定性 PPO 策略。"""

    policy_index = 391 if experiment.scenario == "thesis_mdp" else 91
    rows = evaluate_policy(
        ppo_policy(agent),
        scenario=experiment.scenario,
        episode_seeds=partition_seeds(experiment, "validation", count=count),
        policy_index=policy_index,
    )
    return (
        float(np.mean([float(r["return"]) for r in rows])),
        float(np.mean([float(r["success"]) for r in rows])),
        {},
    )


def _collect_rollout(
    env,
    base_env,
    agent: PPOAgent,
    runtime: PPOConfig,
    cursor: RolloutCursor,
    seeds: EnvironmentSeedStream,
    action_rng: np.random.Generator,
    logs: list[dict[str, object]],
) -> tuple[RolloutBatch, int]:
    """采集一段同策略轨迹并计算 GAE 优势与目标回报。"""

    rollout_end = next_rollout_end(
        cursor.global_step,
        rollout_steps=runtime.rollout_steps,
        evaluation_interval=runtime.evaluation_interval,
        total_steps=runtime.total_steps,
    )
    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []
    rollout_first_seed = cursor.env_seed

    while cursor.global_step < rollout_end:
        action, log_prob, value = agent.act(
            np.asarray(cursor.observation), action_rng, deterministic=False
        )
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)

        observations.append(np.asarray(cursor.observation, dtype=np.float32).copy())
        actions.append(action)
        rewards.append(float(reward))
        dones.append(float(done))
        log_probs.append(log_prob)
        values.append(value)

        cursor.global_step += 1
        cursor.episode_return += float(reward)
        cursor.observation = next_obs

        if done:
            ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
            logs.append(
                build_ppo_log_row(
                    algorithm="PPO",
                    record_type="episode",
                    step=cursor.global_step,
                    episode=cursor.episode,
                    env_seed=cursor.env_seed,
                    episode_return=cursor.episode_return,
                    episode_length=ep_len,
                )
            )
            if cursor.global_step < runtime.total_steps:
                cursor.episode += 1
                cursor.env_seed = seeds.next()
                cursor.observation, _ = env.reset(seed=cursor.env_seed)
                cursor.episode_return = 0.0

    next_value = 0.0 if bool(dones[-1]) else agent.value(np.asarray(cursor.observation))
    advantages, returns = compute_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=runtime.gamma,
        gae_lambda=runtime.gae_lambda,
    )
    batch = RolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )
    return batch, rollout_first_seed


def train_ppo(
    experiment: ExperimentConfig,
    ppo_config: PPOConfig,
    *,
    checkpoint_path: str | Path,
    device: torch.device,
    smoke: PPOSmokeOverrides | None = None,
    on_validation: ValidationCallback | None = None,
) -> tuple[PPOAgent, list[dict[str, object]], Path, Mapping[str, object]]:
    """在冻结种子流下训练单机离散裁剪 PPO（支持 ``thesis_mdp`` 与 ``thesis_main``）。"""

    seed_everything(experiment.algorithm_seed)
    runtime = resolve_on_policy_smoke_config(experiment, ppo_config, smoke, label="PPO")

    base_env, env = make_single_env(experiment.scenario, debug_truth=False, flat=True)
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(env.action_space.n)
    agent = PPOAgent(observation_dim, action_dim, runtime, device)

    action_rng = child_rng(experiment.algorithm_seed, PPO_ACTION_NAMESPACE)
    minibatch_rng = child_rng(experiment.algorithm_seed, PPO_MINIBATCH_NAMESPACE)
    seeds = EnvironmentSeedStream(experiment.partitions["training"])
    first_seed = seeds.next()
    first_obs, _ = env.reset(seed=first_seed)
    cursor = RolloutCursor(observation=first_obs, env_seed=first_seed)

    logs: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    destination = Path(checkpoint_path)

    while cursor.global_step < runtime.total_steps:
        batch, rollout_first_seed = _collect_rollout(
            env, base_env, agent, runtime, cursor, seeds, action_rng, logs
        )
        agent.anneal_learning_rate(cursor.global_step / max(runtime.total_steps, 1))
        metrics = agent.update(batch, minibatch_rng)
        ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
        logs.append(
            build_ppo_log_row(
                algorithm="PPO",
                record_type="update",
                step=cursor.global_step,
                episode=cursor.episode,
                env_seed=rollout_first_seed,
                episode_return=cursor.episode_return,
                episode_length=ep_len,
                metrics=metrics,
            )
        )
        best = maybe_validate_and_save_ppo(
            algorithm="PPO",
            agent=agent,
            experiment=experiment,
            runtime=runtime,
            cursor=cursor,
            episode_length=ep_len,
            metrics=metrics,
            best=best,
            destination=destination,
            logs=logs,
            on_validation=on_validation,
            evaluate_fn=lambda: _validate_ppo(agent, experiment, runtime.validation_episodes),
        )

    env.close()
    loaded, selected_metadata = PPOAgent.load_checkpoint(
        destination,
        observation_dim=observation_dim,
        action_dim=action_dim,
        config=runtime,
        algorithm_seed=experiment.algorithm_seed,
        experiment_config_sha256=experiment.source_sha256,
        frozen_environment_commit=experiment.frozen_environment_commit,
        device=device,
    )
    return loaded, logs, destination, selected_metadata


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / SCENARIO / DEVICE`` 运行。"""

    run_single_trainer_cli(
        argv,
        script_name=Path(__file__).name,
        description="单机离散 PPO 独立训练器（支持 MDP / POMDP）。",
        algorithm_tag="PPO",
        run_key="ppo",
        run_mode=RUN_MODE,
        default_scenario=SCENARIO,
        default_device=DEVICE,
        checkpoint_prefix="ppo",
        load_config_fn=lambda is_smoke: load_runtime_ppo_config(smoke=is_smoke),
        train_fn=train_ppo,
        eval_fn=lambda ag, sc, seeds, pid: evaluate_policy(
            ppo_policy(ag), scenario=sc, episode_seeds=seeds, policy_index=pid
        ),
        eval_policy_index=2,
    )


if __name__ == "__main__":
    main()

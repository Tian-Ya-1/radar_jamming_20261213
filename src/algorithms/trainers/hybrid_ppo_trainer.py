"""独立扁平混合动作 PPO（Flat Hybrid-PPO）训练器，同时支持 MDP（``thesis_mdp``）与 POMDP（``thesis_main``）。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 MDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/hybrid_ppo_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/hybrid_ppo_trainer.py --scenario pomdp --smoke --device cuda
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

# 支持直接以脚本形式运行，将项目 src/ 目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, HybridActionWrapper, RadarJammingEnv

from algorithms.agents.hybrid_ppo import (
    HybridPPOAgent,
    HybridPPOConfig,
    HybridRolloutBatch,
    load_hybrid_ppo_config,
)
from algorithms.agents.ppo import compute_gae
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
    evaluate_hybrid_episodes,
    maybe_validate_and_save_ppo,
    next_rollout_end,
    resolve_on_policy_smoke_config,
    run_single_trainer_cli,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/）| "formal"（完整 150k 步 -> local_runs/standalone/）
SCENARIO = "mdp"    # "mdp"（第 4 章）| "pomdp"（第 5 章）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量建议改为 "cuda"）
# ==============================================================================

POMDP_HYBRID_ACTION_NAMESPACE = 80
POMDP_HYBRID_MINIBATCH_NAMESPACE = 90
MDP_HYBRID_ACTION_NAMESPACE = 280
MDP_HYBRID_MINIBATCH_NAMESPACE = 290
HybridPPOSmokeOverrides = OnPolicySmokeOverrides


def _scenario_namespaces(scenario: str) -> tuple[int, int, int]:
    """返回指定场景冻结的 ``(动作命名空间, 小批量命名空间, 验证策略索引)``。"""

    if scenario == "thesis_mdp":
        return MDP_HYBRID_ACTION_NAMESPACE, MDP_HYBRID_MINIBATCH_NAMESPACE, 293
    if scenario == "thesis_main":
        return POMDP_HYBRID_ACTION_NAMESPACE, POMDP_HYBRID_MINIBATCH_NAMESPACE, 193
    raise ValueError(f"Hybrid-PPO does not support scenario: {scenario!r}")


def make_hybrid_env(
    scenario: str, *, debug_truth: bool, flat: bool
) -> tuple[RadarJammingEnv, HybridActionWrapper, HybridActionWrapper | FlatObservationWrapper]:
    """构建并返回 ``(基础环境, 混合动作包装器, 策略观测环境)`` 三元组。"""

    _scenario_namespaces(scenario)
    base_env = RadarJammingEnv(scenario, debug_truth=debug_truth)
    hybrid_env = HybridActionWrapper(base_env)
    policy_env: HybridActionWrapper | FlatObservationWrapper = (
        FlatObservationWrapper(hybrid_env) if flat else hybrid_env
    )
    return base_env, hybrid_env, policy_env


def load_runtime_hybrid_config(*, smoke: bool = False) -> HybridPPOConfig:
    """从 ``protocols/hybrid_ppo.yaml`` 加载扁平混合动作 PPO 配置并应用预算。"""

    return apply_on_policy_budget(load_hybrid_ppo_config(), smoke=smoke)


def evaluate_hybrid_ppo(
    agent: HybridPPOAgent,
    *,
    scenario: str,
    episode_seeds: Sequence[int],
    policy_index: int = 0,
) -> list[dict[str, object]]:
    """真值安全地评估固定扁平 Hybrid-PPO 策略，记录模式计数与平均激活强度。"""

    return evaluate_hybrid_episodes(
        policy_name="HYBRID_PPO",
        scenario=scenario,
        episode_seeds=episode_seeds,
        policy_index=policy_index,
        select_action_fn=lambda obs, rng: agent.act(obs, rng, deterministic=True)[:2],
        zero_failure_on_mdp=True,
    )


def _collect_hybrid_rollout(
    env,
    hybrid_env: HybridActionWrapper,
    base_env: RadarJammingEnv,
    agent: HybridPPOAgent,
    runtime: HybridPPOConfig,
    cursor: RolloutCursor,
    seeds: EnvironmentSeedStream,
    action_rng: np.random.Generator,
    logs: list[dict[str, object]],
) -> tuple[HybridRolloutBatch, int]:
    """采集一段混合动作同策略轨迹并计算 GAE 优势与目标回报。"""

    rollout_end = next_rollout_end(
        cursor.global_step,
        rollout_steps=runtime.rollout_steps,
        evaluation_interval=runtime.evaluation_interval,
        total_steps=runtime.total_steps,
    )
    observations: list[np.ndarray] = []
    patterns: list[int] = []
    intensities: list[float] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []
    rollout_first_seed = cursor.env_seed

    while cursor.global_step < rollout_end:
        pattern, intensity, log_prob, value = agent.act(
            np.asarray(cursor.observation), action_rng, deterministic=False
        )
        hybrid_action = {
            "pattern": pattern,
            "intensity": np.asarray([intensity], dtype=np.float32),
        }
        if not hybrid_env.action_space.contains(hybrid_action):
            raise ValueError("Hybrid-PPO sampled action outside hybrid action space")
        next_obs, reward, terminated, truncated, _ = env.step(hybrid_action)
        done = bool(terminated or truncated)

        observations.append(np.asarray(cursor.observation, dtype=np.float32).copy())
        patterns.append(pattern)
        intensities.append(intensity)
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
                    algorithm="HYBRID_PPO",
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
    batch = HybridRolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        patterns=np.asarray(patterns, dtype=np.int64),
        intensities=np.asarray(intensities, dtype=np.float32),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )
    return batch, rollout_first_seed


def train_hybrid_ppo(
    experiment: ExperimentConfig,
    hybrid_config: HybridPPOConfig,
    *,
    checkpoint_path: str | Path,
    device: torch.device,
    smoke: HybridPPOSmokeOverrides | None = None,
    on_validation: ValidationCallback | None = None,
) -> tuple[HybridPPOAgent, list[dict[str, object]], Path, Mapping[str, object]]:
    """在冻结种子流下训练扁平混合动作 PPO（支持 ``thesis_mdp`` 与 ``thesis_main``）。"""

    action_ns, minibatch_ns, val_policy_index = _scenario_namespaces(experiment.scenario)
    seed_everything(experiment.algorithm_seed)
    runtime = resolve_on_policy_smoke_config(experiment, hybrid_config, smoke, label="Hybrid-PPO")

    base_env, hybrid_env, env = make_hybrid_env(
        experiment.scenario, debug_truth=False, flat=True
    )
    observation_dim = int(np.prod(env.observation_space.shape))
    if experiment.scenario == "thesis_mdp" and observation_dim != 7:
        raise ValueError(f"MDP Hybrid-PPO observation dimension must be 7, got {observation_dim}")
    pattern_dim = int(base_env.config.n_patterns)
    agent = HybridPPOAgent(observation_dim, pattern_dim, runtime, device)

    action_rng = child_rng(experiment.algorithm_seed, action_ns)
    minibatch_rng = child_rng(experiment.algorithm_seed, minibatch_ns)
    seeds = EnvironmentSeedStream(experiment.partitions["training"])
    first_seed = seeds.next()
    first_obs, _ = env.reset(seed=first_seed)
    cursor = RolloutCursor(observation=first_obs, env_seed=first_seed)

    logs: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    destination = Path(checkpoint_path)

    def _validate() -> tuple[float, float, dict[str, float]]:
        rows = evaluate_hybrid_ppo(
            agent,
            scenario=experiment.scenario,
            episode_seeds=partition_seeds(experiment, "validation", count=runtime.validation_episodes),
            policy_index=val_policy_index,
        )
        return (
            float(np.mean([float(r["return"]) for r in rows])),
            float(np.mean([float(r["success"]) for r in rows])),
            {},
        )

    while cursor.global_step < runtime.total_steps:
        batch, rollout_first_seed = _collect_hybrid_rollout(
            env, hybrid_env, base_env, agent, runtime, cursor, seeds, action_rng, logs
        )
        agent.anneal_learning_rate(cursor.global_step / max(runtime.total_steps, 1))
        metrics = agent.update(batch, minibatch_rng)
        ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
        logs.append(
            build_ppo_log_row(
                algorithm="HYBRID_PPO",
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
            algorithm="HYBRID_PPO",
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
            evaluate_fn=_validate,
        )

    env.close()
    if best is None or not destination.exists():
        raise RuntimeError("Hybrid-PPO training produced no selected checkpoint")
    selected_agent, selected = HybridPPOAgent.load_checkpoint(
        destination,
        observation_dim=observation_dim,
        pattern_dim=pattern_dim,
        config=runtime,
        algorithm_seed=experiment.algorithm_seed,
        experiment_config_sha256=experiment.source_sha256,
        frozen_environment_commit=experiment.frozen_environment_commit,
        device=device,
    )
    return selected_agent, logs, destination, selected


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / SCENARIO / DEVICE`` 运行。"""

    run_single_trainer_cli(
        argv,
        script_name=Path(__file__).name,
        description="单机扁平混合动作 Hybrid-PPO 独立训练器（支持 MDP / POMDP）。",
        algorithm_tag="HYBRID_PPO",
        run_key="hybrid_ppo",
        run_mode=RUN_MODE,
        default_scenario=SCENARIO,
        default_device=DEVICE,
        checkpoint_prefix="hybrid_ppo",
        load_config_fn=lambda is_smoke: load_runtime_hybrid_config(smoke=is_smoke),
        train_fn=train_hybrid_ppo,
        eval_fn=lambda ag, sc, seeds, pid: evaluate_hybrid_ppo(
            ag, scenario=sc, episode_seeds=seeds, policy_index=pid
        ),
        eval_policy_index=4,
    )


if __name__ == "__main__":
    main()

"""独立分层混合动作 PPO（Hierarchical Hybrid-PPO）训练器，支持 MDP 与 POMDP 场景。

分层决策结构（第 5 章核心创新方法）：
- 第 1 层（门控头 ``gate``）：决定当前步是否实施干扰（0=静默节能，1=实施干扰）；
- 第 2 层（样式头 ``type``）：仅当 ``gate=1`` 时生效，选择具体有效干扰样式（0-indexed）；
- 第 3 层（强度头 ``intensity``）：仅当 ``gate=1`` 时生效，输出连续干扰强度 ``[0, 1]``。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 MDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/hierarchical_ppo_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/hierarchical_ppo_trainer.py --scenario pomdp --smoke --device cuda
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

from algorithms.agents.hierarchical_hybrid_ppo import (
    HierarchicalHybridPPOAgent,
    HierarchicalHybridPPOConfig,
    HierarchicalHybridRolloutBatch,
    _METRIC_KEYS,
    load_hierarchical_hybrid_ppo_config,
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
from algorithms.trainers.hybrid_ppo_trainer import make_hybrid_env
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

POMDP_HIER_ACTION_NAMESPACE = 380
POMDP_HIER_MINIBATCH_NAMESPACE = 390
MDP_HIER_ACTION_NAMESPACE = 480
MDP_HIER_MINIBATCH_NAMESPACE = 490
HierarchicalHybridPPOSmokeOverrides = OnPolicySmokeOverrides


def _scenario_namespaces(scenario: str) -> tuple[int, int, int]:
    """返回指定场景冻结的 ``(动作命名空间, 小批量命名空间, 验证策略索引)``。"""

    if scenario == "thesis_mdp":
        return MDP_HIER_ACTION_NAMESPACE, MDP_HIER_MINIBATCH_NAMESPACE, 493
    if scenario == "thesis_main":
        return POMDP_HIER_ACTION_NAMESPACE, POMDP_HIER_MINIBATCH_NAMESPACE, 393
    raise ValueError(
        f"Hierarchical Hybrid-PPO supports thesis_main and thesis_mdp only, got {scenario!r}"
    )


def load_runtime_hierarchical_config(*, smoke: bool = False) -> HierarchicalHybridPPOConfig:
    """从 ``protocols/hierarchical_ppo.yaml`` 加载分层混合动作 PPO 配置并应用预算。"""

    return apply_on_policy_budget(load_hierarchical_hybrid_ppo_config(), smoke=smoke)


def evaluate_hierarchical_hybrid_ppo(
    agent: HierarchicalHybridPPOAgent,
    *,
    scenario: str,
    episode_seeds: Sequence[int],
    policy_index: int = 0,
) -> list[dict[str, object]]:
    """真值安全地评估固定分层策略，额外统计干扰占比与平均激活强度。"""

    _scenario_namespaces(scenario)
    return evaluate_hybrid_episodes(
        policy_name="HIERARCHICAL_HYBRID_PPO",
        scenario=scenario,
        episode_seeds=episode_seeds,
        policy_index=policy_index,
        select_action_fn=lambda obs, rng: agent.act(obs, rng, deterministic=True)[:2],
        include_jam_fractions=True,
    )


def _collect_hierarchical_rollout(
    *,
    agent: HierarchicalHybridPPOAgent,
    base_env,
    hybrid_env,
    env,
    cursor: RolloutCursor,
    seeds: EnvironmentSeedStream,
    action_rng: np.random.Generator,
    runtime: HierarchicalHybridPPOConfig,
    logs: list[dict[str, object]],
) -> tuple[HierarchicalHybridRolloutBatch, int]:
    """采集一段分层混合动作同策略轨迹并计算 GAE 优势与目标回报。"""

    rollout_end = next_rollout_end(
        cursor.global_step,
        rollout_steps=runtime.rollout_steps,
        evaluation_interval=runtime.evaluation_interval,
        total_steps=runtime.total_steps,
    )
    observations: list[np.ndarray] = []
    gates: list[int] = []
    types: list[int] = []
    intensities: list[float] = []
    rewards: list[float] = []
    dones: list[float] = []
    gate_log_probs: list[float] = []
    type_log_probs: list[float] = []
    intensity_log_probs: list[float] = []
    values: list[float] = []
    rollout_first_seed = cursor.env_seed

    while cursor.global_step < rollout_end:
        pattern, intensity, gate_lp, type_lp, intensity_lp, value = agent.act(
            np.asarray(cursor.observation), action_rng, deterministic=False
        )
        hybrid_action = {
            "pattern": pattern,
            "intensity": np.asarray([intensity], dtype=np.float32),
        }
        if not hybrid_env.action_space.contains(hybrid_action):
            raise ValueError("Hierarchical Hybrid-PPO sampled action outside hybrid action space")
        next_obs, reward, terminated, truncated, _ = env.step(hybrid_action)
        done = bool(terminated or truncated)

        gate = int(pattern > 0)
        active_type = int(pattern - 1) if gate else 0
        observations.append(np.asarray(cursor.observation, dtype=np.float32).copy())
        gates.append(gate)
        types.append(active_type)
        intensities.append(intensity)
        rewards.append(float(reward))
        dones.append(float(done))
        gate_log_probs.append(gate_lp)
        type_log_probs.append(type_lp)
        intensity_log_probs.append(intensity_lp)
        values.append(value)

        cursor.global_step += 1
        cursor.episode_steps += 1
        cursor.episode_jam_count += gate
        cursor.episode_return += float(reward)
        cursor.observation = next_obs

        if done:
            length = int(base_env.state.step_index if base_env.state is not None else 0)
            logs.append(
                build_ppo_log_row(
                    algorithm="HIERARCHICAL_HYBRID_PPO",
                    record_type="episode",
                    step=cursor.global_step,
                    episode=cursor.episode,
                    env_seed=cursor.env_seed,
                    episode_return=cursor.episode_return,
                    episode_length=length,
                    metric_keys=_METRIC_KEYS,
                    extra_fields={
                        "episode_jam_fraction": cursor.episode_jam_count / max(cursor.episode_steps, 1),
                        "validation_jam_fraction": 0.0,
                        "validation_mean_active_intensity": 0.0,
                    },
                )
            )
            if cursor.global_step < runtime.total_steps:
                cursor.episode += 1
                cursor.env_seed = seeds.next()
                cursor.observation, _ = env.reset(seed=cursor.env_seed)
                cursor.episode_return = 0.0
                cursor.episode_steps = 0
                cursor.episode_jam_count = 0

    next_value = 0.0 if bool(dones[-1]) else agent.value(np.asarray(cursor.observation))
    advantages, returns = compute_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=runtime.gamma,
        gae_lambda=runtime.gae_lambda,
    )
    batch = HierarchicalHybridRolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        gates=np.asarray(gates, dtype=np.int64),
        types=np.asarray(types, dtype=np.int64),
        intensities=np.asarray(intensities, dtype=np.float32),
        gate_log_probs=np.asarray(gate_log_probs, dtype=np.float32),
        type_log_probs=np.asarray(type_log_probs, dtype=np.float32),
        intensity_log_probs=np.asarray(intensity_log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )
    return batch, rollout_first_seed


def train_hierarchical_hybrid_ppo(
    experiment: ExperimentConfig,
    hierarchical_config: HierarchicalHybridPPOConfig,
    *,
    checkpoint_path: str | Path,
    device: torch.device,
    smoke: HierarchicalHybridPPOSmokeOverrides | None = None,
    on_validation: ValidationCallback | None = None,
) -> tuple[
    HierarchicalHybridPPOAgent,
    list[dict[str, object]],
    Path,
    Mapping[str, object],
]:
    """仅使用训练/验证种子分区端到端训练分层混合动作 PPO。"""

    action_ns, minibatch_ns, val_policy_index = _scenario_namespaces(experiment.scenario)
    seed_everything(experiment.algorithm_seed)
    runtime = resolve_on_policy_smoke_config(
        experiment, hierarchical_config, smoke, label="Hierarchical Hybrid-PPO"
    )

    base_env, hybrid_env, env = make_hybrid_env(
        experiment.scenario, debug_truth=False, flat=True
    )
    seeds = EnvironmentSeedStream(experiment.partitions["training"])
    first_seed = seeds.next()
    first_obs, _ = env.reset(seed=first_seed)
    observation_dim = int(np.asarray(first_obs).size)
    if observation_dim != 7:
        raise ValueError(
            f"Hierarchical Hybrid-PPO compact observation dimension must be 7, got {observation_dim}"
        )
    pattern_dim = int(base_env.config.n_patterns)
    agent = HierarchicalHybridPPOAgent(observation_dim, pattern_dim, runtime, device)

    action_rng = child_rng(experiment.algorithm_seed, action_ns)
    minibatch_rng = child_rng(experiment.algorithm_seed, minibatch_ns)
    cursor = RolloutCursor(observation=first_obs, env_seed=first_seed)
    logs: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    destination = Path(checkpoint_path)

    def _validate() -> tuple[float, float, dict[str, float]]:
        rows = evaluate_hierarchical_hybrid_ppo(
            agent,
            scenario=experiment.scenario,
            episode_seeds=partition_seeds(experiment, "validation", count=runtime.validation_episodes),
            policy_index=val_policy_index,
        )
        return (
            float(np.mean([float(r["return"]) for r in rows])),
            float(np.mean([float(r["success"]) for r in rows])),
            {
                "validation_jam_fraction": float(np.mean([float(r["jam_fraction"]) for r in rows])),
                "validation_mean_active_intensity": float(
                    np.mean([float(r["mean_active_intensity"]) for r in rows])
                ),
            },
        )

    while cursor.global_step < runtime.total_steps:
        batch, rollout_first_seed = _collect_hierarchical_rollout(
            agent=agent,
            base_env=base_env,
            hybrid_env=hybrid_env,
            env=env,
            cursor=cursor,
            seeds=seeds,
            action_rng=action_rng,
            runtime=runtime,
            logs=logs,
        )
        agent.anneal_learning_rate(cursor.global_step / max(runtime.total_steps, 1))
        metrics = agent.update(batch, minibatch_rng)
        ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
        jam_frac = cursor.episode_jam_count / max(cursor.episode_steps, 1)
        logs.append(
            build_ppo_log_row(
                algorithm="HIERARCHICAL_HYBRID_PPO",
                record_type="update",
                step=cursor.global_step,
                episode=cursor.episode,
                env_seed=rollout_first_seed,
                episode_return=cursor.episode_return,
                episode_length=ep_len,
                metrics=metrics,
                metric_keys=_METRIC_KEYS,
                extra_fields={
                    "episode_jam_fraction": jam_frac,
                    "validation_jam_fraction": 0.0,
                    "validation_mean_active_intensity": 0.0,
                },
            )
        )
        best = maybe_validate_and_save_ppo(
            algorithm="HIERARCHICAL_HYBRID_PPO",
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
            metric_keys=_METRIC_KEYS,
            progress_keys=("loss", "policy_loss", "value_loss"),
            extra_log_fields={"episode_jam_fraction": jam_frac},
            checkpoint_extra_keys=("validation_jam_fraction",),
        )

    env.close()
    if best is None or not destination.exists():
        raise RuntimeError("Hierarchical Hybrid-PPO training produced no selected checkpoint")

    selected_agent, selected = HierarchicalHybridPPOAgent.load_checkpoint(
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
        description="单机分层混合动作 Hierarchical Hybrid-PPO 独立训练器（支持 MDP / POMDP）。",
        algorithm_tag="HIERARCHICAL_HYBRID_PPO",
        run_key="hierarchical_ppo",
        run_mode=RUN_MODE,
        default_scenario=SCENARIO,
        default_device=DEVICE,
        checkpoint_prefix="hierarchical_hybrid_ppo",
        load_config_fn=lambda is_smoke: load_runtime_hierarchical_config(smoke=is_smoke),
        train_fn=train_hierarchical_hybrid_ppo,
        eval_fn=lambda ag, sc, seeds, pid: evaluate_hierarchical_hybrid_ppo(
            ag, scenario=sc, episode_seeds=seeds, policy_index=pid
        ),
        eval_policy_index=5,
    )


if __name__ == "__main__":
    main()

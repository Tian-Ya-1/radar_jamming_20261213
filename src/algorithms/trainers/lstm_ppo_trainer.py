"""独立循环网络 LSTM-PPO 训练器，同时支持 MDP（``thesis_mdp``）与 POMDP（``thesis_main``）场景。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 POMDP ``--smoke`` 调试模式）：
    python src/algorithms/trainers/lstm_ppo_trainer.py
自定义命令行运行示例：
    python src/algorithms/trainers/lstm_ppo_trainer.py --scenario mdp --smoke --device cuda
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

from algorithms.agents.lstm_ppo import (
    LSTMPPOAgent,
    LSTMPPOConfig,
    RecurrentRolloutBatch,
    load_lstm_ppo_config,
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
    maybe_validate_and_save_ppo,
    next_rollout_end,
    resolve_on_policy_smoke_config,
    run_single_trainer_cli,
)
from algorithms.trainers.single_eval import (
    EvaluationPolicy,
    evaluate_policy,
    make_single_env,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"   # "smoke"（快速调试 -> local_runs/debug/）| "formal"（完整 150k 步 -> local_runs/standalone/）
SCENARIO = "pomdp"   # "pomdp"（第 5 章，LSTM 核心场景）| "mdp"（第 4 章）
DEVICE = "cpu"       # "cpu" | "cuda"（正式全量建议改为 "cuda"）
# ==============================================================================

# 冻结的按场景区分的子随机数命名空间（防止 MDP / POMDP 随机流重叠）
POMDP_LSTM_ACTION_NAMESPACE = 160
POMDP_LSTM_MINIBATCH_NAMESPACE = 170
MDP_LSTM_ACTION_NAMESPACE = 260
MDP_LSTM_MINIBATCH_NAMESPACE = 270
LSTMPPOSmokeOverrides = OnPolicySmokeOverrides


def _scenario_namespaces(scenario: str) -> tuple[int, int, int]:
    """返回指定场景冻结的 ``(动作命名空间, 小批量命名空间, 验证策略索引)``。"""

    if scenario == "thesis_mdp":
        return MDP_LSTM_ACTION_NAMESPACE, MDP_LSTM_MINIBATCH_NAMESPACE, 292
    if scenario == "thesis_main":
        return POMDP_LSTM_ACTION_NAMESPACE, POMDP_LSTM_MINIBATCH_NAMESPACE, 192
    raise ValueError(f"LSTM-PPO does not support scenario: {scenario!r}")


def load_runtime_lstm_config(*, smoke: bool = False) -> LSTMPPOConfig:
    """从 ``protocols/lstm_ppo.yaml`` 加载 LSTM-PPO 配置，并按 ``budgets.py`` 应用正式或 smoke 预算。"""

    return apply_on_policy_budget(load_lstm_ppo_config(), smoke=smoke)


def evaluate_lstm_ppo(
    agent: LSTMPPOAgent,
    *,
    scenario: str,
    episode_seeds: Sequence[int],
    policy_index: int | None = None,
) -> list[dict[str, object]]:
    """真值安全的循环策略确定性评估：每回合重置 LSTM 隐状态，且真值仅在动作执行后记账。"""

    _, _, default_policy_index = _scenario_namespaces(scenario)
    resolved_index = default_policy_index if policy_index is None else int(policy_index)
    state_holder = [agent.initial_state()]

    def reset_state() -> None:
        state_holder[0] = agent.initial_state()

    def select(observation, action_names, rng: np.random.Generator) -> int:
        del action_names
        action, _log_prob, _value, next_state = agent.act(
            np.asarray(observation), state_holder[0], rng, deterministic=True
        )
        state_holder[0] = next_state
        return action

    return evaluate_policy(
        EvaluationPolicy("LSTM_PPO", select, flat_observation=True, on_episode_start=reset_state),
        scenario=scenario,
        episode_seeds=episode_seeds,
        policy_index=resolved_index,
    )


def _collect_recurrent_rollout(
    env,
    base_env,
    agent: LSTMPPOAgent,
    runtime: LSTMPPOConfig,
    cursor: RolloutCursor,
    seeds: EnvironmentSeedStream,
    action_rng: np.random.Generator,
    logs: list[dict[str, object]],
) -> tuple[RecurrentRolloutBatch, int, bool]:
    """采集一段连续循环轨迹，记录每步前置 LSTM 隐状态与回合起始标记并计算 GAE。"""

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
    episode_starts: list[bool] = []
    hidden_states: list[np.ndarray] = []
    cell_states: list[np.ndarray] = []
    rollout_first_seed = cursor.env_seed

    while cursor.global_step < rollout_end:
        hidden_np, cell_np = agent.state_to_numpy(cursor.state)
        action, log_prob, value, next_state = agent.act(
            np.asarray(cursor.observation), cursor.state, action_rng, deterministic=False
        )
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        current_obs = np.asarray(cursor.observation, dtype=np.float32).copy()

        observations.append(current_obs)
        actions.append(action)
        rewards.append(float(reward))
        dones.append(float(done))
        log_probs.append(log_prob)
        values.append(value)
        episode_starts.append(bool(cursor.episode_start))
        hidden_states.append(hidden_np[0, 0].copy())
        cell_states.append(cell_np[0, 0].copy())
        cursor.episode_history.append(current_obs)

        cursor.global_step += 1
        cursor.episode_return += float(reward)
        cursor.observation = next_obs
        cursor.state = next_state
        cursor.episode_start = False

        if done:
            ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
            logs.append(
                build_ppo_log_row(
                    algorithm="LSTM_PPO",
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
                cursor.state = agent.initial_state()
                cursor.episode_start = True
                cursor.episode_history = []
                cursor.episode_return = 0.0

    last_done = bool(dones[-1])
    next_value = 0.0 if last_done else agent.value(np.asarray(cursor.observation), cursor.state)
    advantages, returns = compute_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=runtime.gamma,
        gae_lambda=runtime.gae_lambda,
    )
    batch = RecurrentRolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
        episode_starts=np.asarray(episode_starts, dtype=np.bool_),
        hidden_states=np.asarray(hidden_states, dtype=np.float32),
        cell_states=np.asarray(cell_states, dtype=np.float32),
    )
    return batch, rollout_first_seed, last_done


def train_lstm_ppo(
    experiment: ExperimentConfig,
    lstm_config: LSTMPPOConfig,
    *,
    checkpoint_path: str | Path,
    device: torch.device,
    smoke: LSTMPPOSmokeOverrides | None = None,
    on_validation: ValidationCallback | None = None,
) -> tuple[LSTMPPOAgent, list[dict[str, object]], Path, Mapping[str, object]]:
    """在冻结种子流下按连续子序列训练循环 LSTM-PPO（支持 ``thesis_mdp`` 与 ``thesis_main``）。"""

    action_ns, minibatch_ns, val_policy_index = _scenario_namespaces(experiment.scenario)
    seed_everything(experiment.algorithm_seed)
    runtime = resolve_on_policy_smoke_config(experiment, lstm_config, smoke, label="LSTM-PPO")

    base_env, env = make_single_env(experiment.scenario, debug_truth=False, flat=True)
    observation_dim = int(np.prod(env.observation_space.shape))
    if experiment.scenario == "thesis_mdp" and observation_dim != 7:
        raise ValueError(f"simplified thesis_mdp observation must be 7-D, got {observation_dim}")
    action_dim = int(env.action_space.n)
    agent = LSTMPPOAgent(observation_dim, action_dim, runtime, device)

    action_rng = child_rng(experiment.algorithm_seed, action_ns)
    minibatch_rng = child_rng(experiment.algorithm_seed, minibatch_ns)
    seeds = EnvironmentSeedStream(experiment.partitions["training"])
    first_seed = seeds.next()
    first_obs, _ = env.reset(seed=first_seed)
    cursor = RolloutCursor(observation=first_obs, state=agent.initial_state(), env_seed=first_seed)

    logs: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    destination = Path(checkpoint_path)

    def _validate() -> tuple[float, float, dict[str, float]]:
        rows = evaluate_lstm_ppo(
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
        batch, rollout_first_seed, last_done = _collect_recurrent_rollout(
            env, base_env, agent, runtime, cursor, seeds, action_rng, logs
        )
        agent.anneal_learning_rate(cursor.global_step / max(runtime.total_steps, 1))
        metrics = agent.update(batch, minibatch_rng)

        # 用更新后的参数重放当前未结束回合历史，避免陈旧隐状态污染下一段采样
        if not last_done and cursor.episode_history:
            cursor.state = agent.state_from_history(cursor.episode_history)

        ep_len = int(base_env.state.step_index if base_env.state is not None else 0)
        logs.append(
            build_ppo_log_row(
                algorithm="LSTM_PPO",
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
            algorithm="LSTM_PPO",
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
    loaded, selected_metadata = LSTMPPOAgent.load_checkpoint(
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
        description="单机循环 LSTM-PPO 独立训练器（支持 MDP / POMDP）。",
        algorithm_tag="LSTM_PPO",
        run_key="lstm_ppo",
        run_mode=RUN_MODE,
        default_scenario=SCENARIO,
        default_device=DEVICE,
        checkpoint_prefix="lstm_ppo",
        load_config_fn=lambda is_smoke: load_runtime_lstm_config(smoke=is_smoke),
        train_fn=train_lstm_ppo,
        eval_fn=lambda ag, sc, seeds, pid: evaluate_lstm_ppo(
            ag, scenario=sc, episode_seeds=seeds, policy_index=pid
        ),
        eval_policy_index=3,
    )


if __name__ == "__main__":
    main()

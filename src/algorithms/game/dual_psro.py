"""拓展研究：2v1 双干扰机协同对抗自适应雷达的 MAPPO-PSRO（Phase-3 核心算法）。

算法流程：
1. 从 2v1 Phase-2 交替自博弈产出的冻结策略集合（``J1..J3``, ``R0..R3``）出发初始化种群；
2. 每轮迭代增量补全经验支付矩阵 ``M``，用线性规划 ``solve_zero_sum_game`` 求解受限博弈
   混合纳什元策略 ``(p*, q*)``；
3. 干扰机团队（``DualMAPPOAgent``）对抗雷达纳什元策略 ``q*``、雷达（``PPOAgent``）对抗
   干扰机团队纳什元策略 ``p*``，分别从零训练近似最优响应；
4. 将新策略加入双方种群并更新支付矩阵；扩充结束后训练不入池的外部探针
   ``J_PROBE / R_PROBE`` 估算开发集上的近似可利用度 ``ε_total``，并导出纳什均衡下的
   双机异构/同构干扰协同分布（``cooperation_analysis.json``）。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/dual_psro.py
正式运行：
    python src/algorithms/game/dual_psro.py --canonical --initial-checkpoint-dir <dir> --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import DualRadarGameEnv

from algorithms.agents.dual_action_mask import feasible_action_mask
from algorithms.agents.dual_mappo import (
    DualMAPPOAgent,
    DualMAPPOBatch,
    DualMAPPOConfig,
    compute_gae as compute_dual_gae,
    encode_mappo_observation,
)
from algorithms.agents.ppo import (
    PPOAgent,
    PPOConfig,
    RolloutBatch,
    compute_gae as compute_single_gae,
)
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.budgets import DUAL_GAME_META_EPISODES
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_json
from algorithms.game.dual_selfplay import (
    DUAL_GAME_VALIDATION_START,
    ENVIRONMENT_ID,
    JAMMER_LOCAL_OBS_DIM,
    JAMMER_SINGLE_ACTION_DIM,
    RADAR_ACTION_DIM,
    RADAR_STATE_DIM,
    RESOURCE_CAPACITY,
    SCENARIO_NAME,
    DualMatchSummary,
    DualSelfPlayRuntime,
    FixedDualNormalRadarPolicy,
    FrozenDualMAPPOPolicy,
    FrozenDualPolicy,
    FrozenDualRadarPPOPolicy,
    _pattern_of,
    _rng,
    _summarize_match_records,
    _training_seed,
    dual_selfplay_mappo_config,
    dual_selfplay_ppo_config,
    dual_summary_dict,
    evaluate_dual_match,
    frozen_dual_policy_from_checkpoint,
    load_dual_jammer_checkpoint,
    save_dual_jammer_checkpoint,
    seed_dual_game,
    write_dual_crossplay_csv,
)
from algorithms.game.population import (
    MetaStrategy,
    PolicyPopulation,
    PolicyPopulationView,
    solution_record,
    strategy_from_solution,
)
from algorithms.game.selfplay import (
    Role,
    _better_own_return,
    _own_reward,
    load_selfplay_checkpoint,
    save_selfplay_checkpoint,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/dual_psro）| "formal"（正式 12 轮 -> local_runs/formal/dual_radar_game/dual_psro）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

PROTOCOL_ID = "dual_radar_mappo_psro_v0.1"

DUAL_CHECKPOINT_VAL_START = 2_100_000
DUAL_META_GAME_START = 2_100_200
DUAL_META_GAME_STOP = DUAL_META_GAME_START + DUAL_GAME_META_EPISODES  # 800 回合（2_100_200..2_101_000）
DUAL_PROBE_AUDIT_START = 2_111_000
DUAL_PROBE_AUDIT_STOP = 2_111_200
DUAL_FULL_GAME_VAL_START = 2_111_200
DUAL_FULL_GAME_VAL_STOP = 2_112_200

# 预冻结的 12 轮 2v1 PSRO 扩充随机种子：(干扰机团队 MAPPO BR 种子, 雷达 PPO BR 种子)
DUAL_PSRO_ITERATION_SEEDS: tuple[tuple[int, int], ...] = (
    (93101, 94101),
    (93102, 94102),
    (93103, 94103),
    (93104, 94104),
    (93105, 94105),
    (93106, 94106),
    (93107, 94107),
    (93108, 94108),
    (93109, 94109),
    (93110, 94110),
    (93111, 94111),
    (93112, 94112),
)
DUAL_JAMMER_PROBE_SEED = 93999
DUAL_RADAR_PROBE_SEED = 94999


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="dual_psro.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "dual_psro"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--initial-checkpoint-dir",
        "local_runs/formal/dual_radar_game/dual_selfplay/checkpoints",
        "--output",
        "local_runs/formal/dual_radar_game/dual_psro",
    )


@dataclass(frozen=True)
class DualMixtureEvaluation:
    """单个 2v1 候选策略对抗对手混合元策略时的评估与协同统计结果。"""

    jammer_mean_return: float
    radar_mean_return: float
    own_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    heterogeneous_active_rate: float
    homogeneous_active_rate: float
    single_active_rate: float
    both_no_jam_rate: float


class DualEmpiricalGame:
    """2v1 ``(jammer_id, radar_id)`` 增量式经验支付矩阵缓存。"""

    def __init__(self) -> None:
        self._payoffs: dict[tuple[str, str], float] = {}

    def set_payoff(self, jammer_id: str, radar_id: str, value: float) -> None:
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("empirical payoff must be finite")
        self._payoffs[(str(jammer_id), str(radar_id))] = value

    def get_payoff(self, jammer_id: str, radar_id: str) -> float | None:
        return self._payoffs.get((str(jammer_id), str(radar_id)))

    def matrix(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
    ) -> np.ndarray:
        rows: list[list[float]] = []
        for jammer_id in jammer_population.ids:
            row: list[float] = []
            for radar_id in radar_population.ids:
                value = self.get_payoff(jammer_id, radar_id)
                if value is None:
                    raise ValueError(
                        f"missing empirical payoff {jammer_id} vs {radar_id}"
                    )
                row.append(value)
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)

    def complete(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
        episode_seeds: Sequence[int] | range,
    ) -> int:
        missing = [
            (jammer_id, radar_id)
            for jammer_id in jammer_population.ids
            for radar_id in radar_population.ids
            if self.get_payoff(jammer_id, radar_id) is None
        ]
        total_missing = len(missing)
        added = 0
        for jammer_id, radar_id in missing:
            summary = evaluate_dual_match(
                jammer_population[jammer_id],  # type: ignore[arg-type]
                radar_population[radar_id],  # type: ignore[arg-type]
                episode_seeds,
                deterministic=True,
                policy_seed=99301,
            )
            self.set_payoff(jammer_id, radar_id, summary.jammer_mean_return)
            added += 1
            if total_missing >= 10 and (added % 10 == 0 or added == total_missing):
                print(
                    f"[DUAL-PSRO][PAYOFF] {added}/{total_missing} "
                    f"({100.0 * added / total_missing:5.1f}%)",
                    flush=True,
                )
        return added


def dual_payoff_snapshot(
    game: DualEmpiricalGame,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
) -> dict[str, object]:
    return {
        "jammer_ids": list(jammer_population.ids),
        "radar_ids": list(radar_population.ids),
        "matrix": game.matrix(jammer_population, radar_population).tolist(),
    }


def load_dual_phase2_population(
    checkpoint_dir: str | Path,
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation, dict[str, str]]:
    """从 2v1 Phase-2 目录加载初始种群（干扰机团队 J1~J3，雷达 R0~R3）。"""

    directory = Path(checkpoint_dir)
    jammer = PolicyPopulation("jammer")
    radar = PolicyPopulation("radar")
    checkpoints: dict[str, str] = {}

    for policy_id in ("J1", "J2", "J3"):
        path = directory / f"{policy_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        jammer.add(
            frozen_dual_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="jammer", device=device
            )
        )
        checkpoints[policy_id] = str(path)

    radar.add(FixedDualNormalRadarPolicy())  # type: ignore[arg-type]
    for policy_id in ("R1", "R2", "R3"):
        path = directory / f"{policy_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        radar.add(
            frozen_dual_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="radar", device=device
            )
        )
        checkpoints[policy_id] = str(path)
    return jammer, radar, checkpoints


def evaluate_dual_candidate_against_meta(
    *,
    role: Role,
    candidate: FrozenDualPolicy,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    mixture_seed: int,
) -> DualMixtureEvaluation:
    """在指定种子集上评估单个 2v1 候选策略对抗对手混合元策略。"""

    if candidate.role != role:
        raise ValueError("candidate role mismatch")
    expected_opponent_role: Role = "radar" if role == "jammer" else "jammer"
    if opponent_population.role != expected_opponent_role:
        raise ValueError("opponent population role mismatch")
    opponent_population.validate_strategy(opponent_strategy)

    env = DualRadarGameEnv(SCENARIO_NAME, debug_truth=False)
    mixture_rng = _rng(mixture_seed, 701)
    candidate_rng = _rng(mixture_seed, 702)
    opponent_rng = _rng(mixture_seed, 703)

    jammer_returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    hetero_steps = 0
    homo_steps = 0
    single_steps = 0
    no_jam_steps = 0
    total_steps = 0

    for seed in episode_seeds:
        opponent: FrozenDualPolicy = opponent_population.sample(  # type: ignore[assignment]
            opponent_strategy, mixture_rng
        )
        observation, _ = env.reset(seed=int(seed))
        done = False
        jammer_return = 0.0
        resource_used = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            candidate_action = candidate.act(
                observation, env, candidate_rng, deterministic=True
            )
            opponent_action = opponent.act(
                observation, env, opponent_rng, deterministic=True
            )
            joint = (
                (candidate_action, opponent_action)
                if role == "jammer"
                else (opponent_action, candidate_action)
            )
            observation, reward, terminated, truncated, info = env.step(joint)
            jammer_return += float(reward)
            resource_used += float(info.get("resource_used", 0.0))

            p1 = _pattern_of(str(info["action_1"]))
            p2 = _pattern_of(str(info["action_2"]))
            if p1 == "NO_JAM" and p2 == "NO_JAM":
                no_jam_steps += 1
            elif p1 == "NO_JAM" or p2 == "NO_JAM":
                single_steps += 1
            elif p1 != p2:
                hetero_steps += 1
            else:
                homo_steps += 1
            total_steps += 1
            final_info = info
            done = bool(terminated or truncated)

        jammer_returns.append(jammer_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(float(env.state.step_index if env.state is not None else 0))
        resources.append(resource_used)

    env.close()
    denom = max(total_steps, 1)
    jammer_mean = float(np.mean(jammer_returns))
    return DualMixtureEvaluation(
        jammer_mean_return=jammer_mean,
        radar_mean_return=-jammer_mean,
        own_mean_return=jammer_mean if role == "jammer" else -jammer_mean,
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
        heterogeneous_active_rate=float(hetero_steps / denom),
        homogeneous_active_rate=float(homo_steps / denom),
        single_active_rate=float(single_steps / denom),
        both_no_jam_rate=float(no_jam_steps / denom),
    )


def evaluate_dual_meta_mixture(
    *,
    jammer_population: PolicyPopulation,
    jammer_strategy: MetaStrategy,
    radar_population: PolicyPopulation,
    radar_strategy: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    mixture_seed: int = 99701,
) -> DualMatchSummary:
    """评估 2v1 双方混合纳什元策略对阵时的收益、成功率及协同干扰模式分布。"""

    jammer_population.validate_strategy(jammer_strategy)
    radar_population.validate_strategy(radar_strategy)
    env = DualRadarGameEnv(SCENARIO_NAME, debug_truth=False)
    jammer_mix_rng = _rng(mixture_seed, 1)
    radar_mix_rng = _rng(mixture_seed, 2)
    jammer_action_rng = _rng(mixture_seed, 3)
    radar_action_rng = _rng(mixture_seed, 4)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    j1_counts: dict[str, int] = {}
    j2_counts: dict[str, int] = {}
    radar_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    hetero_steps = 0
    homo_steps = 0
    single_steps = 0
    no_jam_steps = 0
    total_steps = 0

    for seed in episode_seeds:
        jammer: FrozenDualPolicy = jammer_population.sample(  # type: ignore[assignment]
            jammer_strategy, jammer_mix_rng
        )
        radar: FrozenDualPolicy = radar_population.sample(  # type: ignore[assignment]
            radar_strategy, radar_mix_rng
        )
        observation, _ = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        episode_resource = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            jammer_joint = jammer.act(
                observation, env, jammer_action_rng, deterministic=True
            )
            radar_action = radar.act(
                observation, env, radar_action_rng, deterministic=True
            )
            observation, reward, terminated, truncated, info = env.step(
                (jammer_joint, radar_action)
            )
            episode_return += float(reward)
            episode_resource += float(info.get("resource_used", 0.0))

            a1_name = str(info["action_1"])
            a2_name = str(info["action_2"])
            r_name = str(info["radar_action"])
            j1_counts[a1_name] = j1_counts.get(a1_name, 0) + 1
            j2_counts[a2_name] = j2_counts.get(a2_name, 0) + 1
            radar_counts[r_name] = radar_counts.get(r_name, 0) + 1

            p1, p2 = _pattern_of(a1_name), _pattern_of(a2_name)
            pair_key = f"{p1}|{p2}"
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
            if p1 == "NO_JAM" and p2 == "NO_JAM":
                no_jam_steps += 1
            elif p1 == "NO_JAM" or p2 == "NO_JAM":
                single_steps += 1
            elif p1 != p2:
                hetero_steps += 1
            else:
                homo_steps += 1
            total_steps += 1
            final_info = info
            done = bool(terminated or truncated)

        returns.append(episode_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(float(env.state.step_index if env.state is not None else 0))
        resources.append(episode_resource)

    env.close()
    return _summarize_match_records(
        returns=returns,
        successes=successes,
        lengths=lengths,
        resources=resources,
        j1_counts=j1_counts,
        j2_counts=j2_counts,
        radar_counts=radar_counts,
        pair_counts=pair_counts,
        hetero_steps=hetero_steps,
        homo_steps=homo_steps,
        single_steps=single_steps,
        no_jam_steps=no_jam_steps,
        total_steps=total_steps,
    )


def dual_population_crossplay(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    episode_seeds: Sequence[int] | range,
) -> list[dict[str, object]]:
    """对 2v1 干扰机种群与雷达种群的全部策略组合做确定性交叉对战评估。"""

    rows: list[dict[str, object]] = []
    total_cells = len(jammer_population.ids) * len(radar_population.ids)
    for jammer_id in jammer_population.ids:
        for radar_id in radar_population.ids:
            summary = evaluate_dual_match(
                jammer_population[jammer_id],  # type: ignore[arg-type]
                radar_population[radar_id],  # type: ignore[arg-type]
                episode_seeds,
                deterministic=True,
                policy_seed=99801,
            )
            rows.append(
                {"jammer": jammer_id, "radar": radar_id, **dual_summary_dict(summary)}
            )
        if total_cells >= 10:
            print(
                f"[DUAL-PSRO][CROSSPLAY] {len(rows)}/{total_cells} "
                f"({100.0 * len(rows) / total_cells:5.1f}%) jammer={jammer_id} done",
                flush=True,
            )
    return rows


def _collect_jammer_meta_rollout(
    *,
    learner: DualMAPPOAgent,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    env: DualRadarGameEnv,
    cursor: dict[str, object],
    learner_rng: np.random.Generator,
    mixture_rng: np.random.Generator,
    opponent_action_rng: np.random.Generator,
    rollout_end: int,
    runtime: DualSelfPlayRuntime,
    config: DualMAPPOConfig,
) -> DualMAPPOBatch:
    states: list[np.ndarray] = []
    locals_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    log_probs_list: list[np.ndarray] = []
    values: list[float] = []
    rewards: list[float] = []
    dones: list[float] = []

    obs = cursor["obs"]
    assert isinstance(obs, Mapping)
    while int(cursor["global_step"]) < rollout_end:
        global_state, local_obs = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        masks = feasible_action_mask(env, obs)
        actions, log_probs, value = learner.select_actions(
            local_obs, masks, global_state, rng=learner_rng, deterministic=False
        )
        joint_jammer = env.encode_joint_action(int(actions[0]), int(actions[1]))
        current_opponent: FrozenDualPolicy = cursor["current_opponent"]  # type: ignore[assignment]
        radar_action = current_opponent.act(
            obs, env, opponent_action_rng, deterministic=True
        )
        next_obs, jammer_reward, terminated, truncated, info = env.step(
            (joint_jammer, radar_action)
        )
        if info["action_fallback_1"] or info["action_fallback_2"]:
            raise RuntimeError("MAPPO PSRO selected an infeasible action")
        done = bool(terminated or truncated)

        states.append(global_state)
        locals_list.append(local_obs)
        masks_list.append(masks)
        actions_list.append(actions)
        log_probs_list.append(log_probs)
        values.append(float(value))
        rewards.append(float(jammer_reward))
        dones.append(float(done))

        cursor["global_step"] = int(cursor["global_step"]) + 1
        obs = next_obs
        if done and int(cursor["global_step"]) < runtime.total_steps:
            cursor["episode_index"] = int(cursor["episode_index"]) + 1
            obs, _ = env.reset(seed=_training_seed(int(cursor["episode_index"])))
            cursor["current_opponent"] = opponent_population.sample(
                opponent_strategy, mixture_rng
            )
    cursor["obs"] = obs

    if bool(dones[-1]):
        next_value = 0.0
    else:
        next_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        next_value = learner.value(next_state)

    advantages, returns = compute_dual_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    return DualMAPPOBatch(
        global_states=np.asarray(states, dtype=np.float32),
        agent_observations=np.asarray(locals_list, dtype=np.float32),
        action_masks=np.asarray(masks_list, dtype=np.bool_),
        actions=np.asarray(actions_list, dtype=np.int64),
        log_probs=np.asarray(log_probs_list, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )


def _collect_radar_meta_rollout(
    *,
    learner: PPOAgent,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    env: DualRadarGameEnv,
    cursor: dict[str, object],
    learner_rng: np.random.Generator,
    mixture_rng: np.random.Generator,
    opponent_action_rng: np.random.Generator,
    rollout_end: int,
    runtime: DualSelfPlayRuntime,
    config: PPOConfig,
) -> RolloutBatch:
    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []

    obs = cursor["obs"]
    assert isinstance(obs, Mapping)
    while int(cursor["global_step"]) < rollout_end:
        global_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        radar_action, log_prob, value = learner.act(
            global_state, learner_rng, deterministic=False
        )
        current_opponent: FrozenDualPolicy = cursor["current_opponent"]  # type: ignore[assignment]
        jammer_joint = current_opponent.act(
            obs, env, opponent_action_rng, deterministic=True
        )
        next_obs, jammer_reward, terminated, truncated, _ = env.step(
            (jammer_joint, radar_action)
        )
        done = bool(terminated or truncated)

        observations.append(global_state.copy())
        actions.append(int(radar_action))
        rewards.append(_own_reward("radar", float(jammer_reward)))
        dones.append(float(done))
        log_probs.append(float(log_prob))
        values.append(float(value))

        cursor["global_step"] = int(cursor["global_step"]) + 1
        obs = next_obs
        if done and int(cursor["global_step"]) < runtime.total_steps:
            cursor["episode_index"] = int(cursor["episode_index"]) + 1
            obs, _ = env.reset(seed=_training_seed(int(cursor["episode_index"])))
            cursor["current_opponent"] = opponent_population.sample(
                opponent_strategy, mixture_rng
            )
    cursor["obs"] = obs

    if bool(dones[-1]):
        next_value = 0.0
    else:
        next_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        next_value = learner.value(next_state)

    advantages, returns = compute_single_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    return RolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )


def train_dual_br_against_meta(
    *,
    role: Role,
    policy_id: str,
    algorithm_seed: int,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    checkpoint_path: str | Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
) -> tuple[DualMAPPOAgent | PPOAgent, Path, dict[str, object], list[dict[str, object]]]:
    """对抗冻结对手混合元策略从零训练 2v1 近似最优响应（MAPPO 团队或 PPO 雷达）。"""

    expected_opponent: Role = "radar" if role == "jammer" else "jammer"
    if opponent_population.role != expected_opponent:
        raise ValueError("learner/opponent population role mismatch")
    opponent_population.validate_strategy(opponent_strategy)

    runtime = runtime or DualSelfPlayRuntime()
    seed_dual_game(int(algorithm_seed))
    env = DualRadarGameEnv(SCENARIO_NAME, debug_truth=False)

    first_obs, _ = env.reset(seed=_training_seed(0))
    initial_state, initial_locals = encode_mappo_observation(
        first_obs, resource_capacity=runtime.resource_capacity
    )
    if role == "jammer":
        mappo_cfg = dual_selfplay_mappo_config(runtime)
        learner: DualMAPPOAgent | PPOAgent = DualMAPPOAgent(
            n_agents=2,
            agent_observation_dim=int(initial_locals.shape[1]),
            action_dim=env.n_single_actions,
            state_dim=int(initial_state.size),
            config=mappo_cfg,
            device=device,
        )
    else:
        ppo_cfg = dual_selfplay_ppo_config(runtime)
        learner = PPOAgent(
            int(initial_state.size), RADAR_ACTION_DIM, ppo_cfg, device
        )

    learner_rng = _rng(algorithm_seed, 801)
    mixture_rng = _rng(algorithm_seed, 802)
    opponent_action_rng = _rng(algorithm_seed, 803)
    minibatch_rng = _rng(algorithm_seed, 804)
    opponent_before = opponent_population.checksums()
    meta_digest = opponent_strategy.digest()

    cursor: dict[str, object] = {
        "obs": first_obs,
        "current_opponent": opponent_population.sample(
            opponent_strategy, mixture_rng
        ),
        "episode_index": 0,
        "global_step": 0,
    }
    best: tuple[float, int] | None = None
    destination = Path(checkpoint_path)
    logs: list[dict[str, object]] = []

    while int(cursor["global_step"]) < runtime.total_steps:
        current_step = int(cursor["global_step"])
        next_val = (
            (current_step // runtime.evaluation_interval) + 1
        ) * runtime.evaluation_interval
        rollout_end = min(
            current_step + runtime.rollout_steps, next_val, runtime.total_steps
        )
        if role == "jammer":
            assert isinstance(learner, DualMAPPOAgent)
            batch = _collect_jammer_meta_rollout(
                learner=learner,
                opponent_population=opponent_population,
                opponent_strategy=opponent_strategy,
                env=env,
                cursor=cursor,
                learner_rng=learner_rng,
                mixture_rng=mixture_rng,
                opponent_action_rng=opponent_action_rng,
                rollout_end=rollout_end,
                runtime=runtime,
                config=mappo_cfg,
            )
            learner.anneal_learning_rate(
                int(cursor["global_step"]) / max(runtime.total_steps, 1)
            )
            metrics = learner.update(batch, minibatch_rng)
        else:
            assert isinstance(learner, PPOAgent)
            batch_single = _collect_radar_meta_rollout(
                learner=learner,
                opponent_population=opponent_population,
                opponent_strategy=opponent_strategy,
                env=env,
                cursor=cursor,
                learner_rng=learner_rng,
                mixture_rng=mixture_rng,
                opponent_action_rng=opponent_action_rng,
                rollout_end=rollout_end,
                runtime=runtime,
                config=ppo_cfg,
            )
            learner.anneal_learning_rate(
                int(cursor["global_step"]) / max(runtime.total_steps, 1)
            )
            metrics = learner.update(batch_single, minibatch_rng)

        updated_step = int(cursor["global_step"])
        logs.append(
            {
                "record_type": "update",
                "policy_id": policy_id,
                "role": role,
                "global_step": updated_step,
                **metrics,
            }
        )

        if (
            updated_step % runtime.evaluation_interval == 0
            or updated_step == runtime.total_steps
        ):
            if role == "jammer":
                assert isinstance(learner, DualMAPPOAgent)
                candidate_policy: FrozenDualPolicy = FrozenDualMAPPOPolicy(
                    policy_id, learner, resource_capacity=runtime.resource_capacity
                )
            else:
                assert isinstance(learner, PPOAgent)
                candidate_policy = FrozenDualRadarPPOPolicy(
                    policy_id, learner, resource_capacity=runtime.resource_capacity
                )
            validation = evaluate_dual_candidate_against_meta(
                role=role,
                candidate=candidate_policy,
                opponent_population=opponent_population,
                opponent_strategy=opponent_strategy,
                episode_seeds=range(
                    DUAL_CHECKPOINT_VAL_START,
                    DUAL_CHECKPOINT_VAL_START + runtime.validation_episodes,
                ),
                mixture_seed=int(algorithm_seed) + 900_000,
            )
            print_validation_progress(
                ValidationEvent(
                    family="DUAL_PSRO",
                    algorithm=str(policy_id),
                    step=updated_step,
                    total_steps=runtime.total_steps,
                    mean_return=float(validation.own_mean_return),
                    success_rate=float(validation.success_rate),
                    train_metrics=interval_log_means(
                        logs,
                        record_type="update",
                        keys=("loss", "policy_loss", "value_loss", "entropy"),
                    ),
                )
            )
            logs.append(
                {
                    "record_type": "validation",
                    "policy_id": policy_id,
                    "role": role,
                    "global_step": updated_step,
                    "validation_own_mean_return": validation.own_mean_return,
                    "validation_jammer_mean_return": validation.jammer_mean_return,
                    "validation_success_rate": validation.success_rate,
                    "heterogeneous_active_rate": validation.heterogeneous_active_rate,
                }
            )
            candidate = (float(validation.own_mean_return), updated_step)
            if _better_own_return(candidate, best):
                best = candidate
                metadata: dict[str, object] = {
                    "protocol_id": PROTOCOL_ID,
                    "environment_id": ENVIRONMENT_ID,
                    "policy_id": str(policy_id),
                    "role": role,
                    "algorithm_seed": int(algorithm_seed),
                    "global_step": updated_step,
                    "resource_capacity": runtime.resource_capacity,
                    "opponent_policy_ids": list(opponent_strategy.policy_ids),
                    "opponent_weights": opponent_strategy.as_dict(),
                    "opponent_meta_digest": meta_digest,
                    "opponent_checksums": dict(opponent_before),
                    "validation_own_mean_return": float(validation.own_mean_return),
                    "validation_jammer_mean_return": float(
                        validation.jammer_mean_return
                    ),
                    "validation_success_rate": float(validation.success_rate),
                    "heterogeneous_active_rate": float(
                        validation.heterogeneous_active_rate
                    ),
                    "fresh_policy_initialization": True,
                }
                if role == "jammer":
                    assert isinstance(learner, DualMAPPOAgent)
                    save_dual_jammer_checkpoint(
                        destination, agent=learner, metadata=metadata
                    )
                else:
                    assert isinstance(learner, PPOAgent)
                    save_selfplay_checkpoint(
                        destination, agent=learner, metadata=metadata
                    )

    env.close()
    if opponent_population.checksums() != opponent_before:
        raise RuntimeError("population policy checksum changed during 2v1 BR training")
    if best is None or not destination.is_file():
        raise RuntimeError("no 2v1 PSRO best-response checkpoint selected")

    if role == "jammer":
        selected, metadata = load_dual_jammer_checkpoint(destination, device=device)
        return selected, destination, metadata, logs
    selected_ppo, metadata = load_selfplay_checkpoint(destination, device=device)
    return selected_ppo, destination, metadata, logs


def _run_dual_external_probes(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    final_jammer_meta: MetaStrategy,
    final_radar_meta: MetaStrategy,
    final_value: float,
    checkpoint_dir: Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime,
    probe_audit_seeds: Sequence[int] | range,
    jammer_probe_seed: int = DUAL_JAMMER_PROBE_SEED,
    radar_probe_seed: int = DUAL_RADAR_PROBE_SEED,
    jammer_probe_id: str = "J_PROBE",
    radar_probe_id: str = "R_PROBE",
) -> tuple[dict[str, str], dict[str, dict[str, object]], dict[str, object]]:
    """训练独立外部探针估算 2v1 纳什元策略的可利用度（不加入种群）。"""

    probe_jammer_agent, probe_jammer_path, probe_jammer_meta, _ = (
        train_dual_br_against_meta(
            role="jammer",
            policy_id=jammer_probe_id,
            algorithm_seed=jammer_probe_seed,
            opponent_population=radar_population,
            opponent_strategy=final_radar_meta,
            checkpoint_path=checkpoint_dir / f"{jammer_probe_id}.pt",
            device=device,
            runtime=runtime,
        )
    )
    probe_radar_agent, probe_radar_path, probe_radar_meta, _ = (
        train_dual_br_against_meta(
            role="radar",
            policy_id=radar_probe_id,
            algorithm_seed=radar_probe_seed,
            opponent_population=jammer_population,
            opponent_strategy=final_jammer_meta,
            checkpoint_path=checkpoint_dir / f"{radar_probe_id}.pt",
            device=device,
            runtime=runtime,
        )
    )
    assert isinstance(probe_jammer_agent, DualMAPPOAgent)
    assert isinstance(probe_radar_agent, PPOAgent)

    jammer_probe_eval = evaluate_dual_candidate_against_meta(
        role="jammer",
        candidate=FrozenDualMAPPOPolicy(
            jammer_probe_id,
            probe_jammer_agent,
            resource_capacity=runtime.resource_capacity,
        ),
        opponent_population=radar_population,
        opponent_strategy=final_radar_meta,
        episode_seeds=probe_audit_seeds,
        mixture_seed=jammer_probe_seed + 910_000,
    )
    radar_probe_eval = evaluate_dual_candidate_against_meta(
        role="radar",
        candidate=FrozenDualRadarPPOPolicy(
            radar_probe_id,
            probe_radar_agent,
            resource_capacity=runtime.resource_capacity,
        ),
        opponent_population=jammer_population,
        opponent_strategy=final_jammer_meta,
        episode_seeds=probe_audit_seeds,
        mixture_seed=radar_probe_seed + 910_000,
    )
    epsilon_j = max(0.0, jammer_probe_eval.jammer_mean_return - final_value)
    epsilon_r = max(0.0, final_value - radar_probe_eval.jammer_mean_return)
    exploitability = {
        "epsilon_jammer": float(epsilon_j),
        "epsilon_radar": float(epsilon_r),
        "epsilon_total": float(epsilon_j + epsilon_r),
        "restricted_game_value": float(final_value),
        "jammer_probe_vs_radar_meta": asdict(jammer_probe_eval),
        "jammer_meta_vs_radar_probe": asdict(radar_probe_eval),
        "probe_policies_added_to_population": False,
    }
    return (
        {
            jammer_probe_id: str(probe_jammer_path),
            radar_probe_id: str(probe_radar_path),
        },
        {jammer_probe_id: probe_jammer_meta, radar_probe_id: probe_radar_meta},
        exploitability,
    )


def run_dual_psro(
    *,
    initial_checkpoint_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
    iteration_seeds: Sequence[tuple[int, int]] = DUAL_PSRO_ITERATION_SEEDS,
    meta_game_seeds: Sequence[int] | range = range(
        DUAL_META_GAME_START, DUAL_META_GAME_STOP
    ),
    probe_audit_seeds: Sequence[int] | range = range(
        DUAL_PROBE_AUDIT_START, DUAL_PROBE_AUDIT_STOP
    ),
    full_report_seeds: Sequence[int] | range = range(
        DUAL_FULL_GAME_VAL_START, DUAL_FULL_GAME_VAL_STOP
    ),
) -> dict[str, object]:
    """执行 2v1 MAPPO-PSRO 主迭代、外部探针可利用度审计与协同行为分析。"""

    runtime = runtime or DualSelfPlayRuntime()
    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    jammer_population, radar_population, checkpoints = load_dual_phase2_population(
        initial_checkpoint_dir, device=device
    )
    initial_population_ids = {
        "jammer": list(jammer_population.ids),
        "radar": list(radar_population.ids),
    }
    game = DualEmpiricalGame()
    iteration_records: list[dict[str, object]] = []

    for iteration_index, (jammer_seed, radar_seed) in enumerate(
        iteration_seeds, start=1
    ):
        game.complete(jammer_population, radar_population, meta_game_seeds)
        pre_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        jammer_meta = strategy_from_solution(
            jammer_population, pre_solution.row_strategy
        )
        radar_meta = strategy_from_solution(
            radar_population, pre_solution.column_strategy
        )
        common_pre_digest = hashlib.sha256(
            (jammer_meta.digest() + radar_meta.digest()).encode("ascii")
        ).hexdigest()

        jammer_id, radar_id = f"PJ{iteration_index}", f"PR{iteration_index}"
        jammer_agent, jammer_path, jammer_metadata, _ = (
            train_dual_br_against_meta(
                role="jammer",
                policy_id=jammer_id,
                algorithm_seed=int(jammer_seed),
                opponent_population=radar_population,
                opponent_strategy=radar_meta,
                checkpoint_path=checkpoint_dir / f"{jammer_id}.pt",
                device=device,
                runtime=runtime,
            )
        )
        radar_agent, radar_path, radar_metadata, _ = train_dual_br_against_meta(
            role="radar",
            policy_id=radar_id,
            algorithm_seed=int(radar_seed),
            opponent_population=jammer_population,
            opponent_strategy=jammer_meta,
            checkpoint_path=checkpoint_dir / f"{radar_id}.pt",
            device=device,
            runtime=runtime,
        )
        assert isinstance(jammer_agent, DualMAPPOAgent)
        assert isinstance(radar_agent, PPOAgent)
        jammer_metadata["pre_expansion_solution_digest"] = common_pre_digest
        radar_metadata["pre_expansion_solution_digest"] = common_pre_digest

        jammer_population.add(
            FrozenDualMAPPOPolicy(  # type: ignore[arg-type]
                jammer_id,
                jammer_agent,
                resource_capacity=runtime.resource_capacity,
            )
        )
        radar_population.add(
            FrozenDualRadarPPOPolicy(  # type: ignore[arg-type]
                radar_id,
                radar_agent,
                resource_capacity=runtime.resource_capacity,
            )
        )
        checkpoints[jammer_id] = str(jammer_path)
        checkpoints[radar_id] = str(radar_path)

        new_cells = game.complete(
            jammer_population, radar_population, meta_game_seeds
        )
        post_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        record = {
            "iteration": int(iteration_index),
            "jammer_policy": jammer_id,
            "radar_policy": radar_id,
            "jammer_seed": int(jammer_seed),
            "radar_seed": int(radar_seed),
            "pre_expansion_solution_digest": common_pre_digest,
            "pre_solution": solution_record(
                pre_solution,
                PolicyPopulationView(jammer_population, exclude_last=1),
                PolicyPopulationView(radar_population, exclude_last=1),
            ),
            "jammer_br_metadata": jammer_metadata,
            "radar_br_metadata": radar_metadata,
            "new_payoff_cells": int(new_cells),
            "post_solution": solution_record(
                post_solution, jammer_population, radar_population
            ),
            "post_payoff": dual_payoff_snapshot(
                game, jammer_population, radar_population
            ),
        }
        iteration_records.append(record)
        write_json(
            output / f"iteration_{iteration_index}.json", record, sort_keys=True
        )

    final_solution = solve_zero_sum_game(
        game.matrix(jammer_population, radar_population)
    )
    final_jammer_meta = strategy_from_solution(
        jammer_population, final_solution.row_strategy
    )
    final_radar_meta = strategy_from_solution(
        radar_population, final_solution.column_strategy
    )
    probe_checkpoints, probe_metadata, exploitability = _run_dual_external_probes(
        jammer_population=jammer_population,
        radar_population=radar_population,
        final_jammer_meta=final_jammer_meta,
        final_radar_meta=final_radar_meta,
        final_value=float(final_solution.value),
        checkpoint_dir=checkpoint_dir,
        device=device,
        runtime=runtime,
        probe_audit_seeds=probe_audit_seeds,
    )

    full_crossplay = dual_population_crossplay(
        jammer_population=jammer_population,
        radar_population=radar_population,
        episode_seeds=full_report_seeds,
    )
    full_meta_summary = evaluate_dual_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=final_jammer_meta,
        radar_population=radar_population,
        radar_strategy=final_radar_meta,
        episode_seeds=full_report_seeds,
    )
    cooperation_analysis = {
        "restricted_game_value": float(final_solution.value),
        "jammer_support_size": int(final_solution.row_support_size),
        "radar_support_size": int(final_solution.column_support_size),
        "jammer_meta": final_jammer_meta.as_dict(),
        "radar_meta": final_radar_meta.as_dict(),
        "nash_mixture_summary": dual_summary_dict(full_meta_summary),
    }

    final_record = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "phase2_source_checkpoint_dir": str(Path(initial_checkpoint_dir)),
        "meta_game_episode_count": len(list(meta_game_seeds)),
        "runtime": asdict(runtime),
        "initial_population": initial_population_ids,
        "final_population": {
            "jammer": list(jammer_population.ids),
            "radar": list(radar_population.ids),
        },
        "checkpoints": checkpoints,
        "probe_checkpoints": probe_checkpoints,
        "probe_metadata": probe_metadata,
        "iterations": iteration_records,
        "final_solution": solution_record(
            final_solution, jammer_population, radar_population
        ),
        "final_payoff": dual_payoff_snapshot(
            game, jammer_population, radar_population
        ),
        "exploitability": exploitability,
        "cooperation_analysis": cooperation_analysis,
        "full_game_val_meta_summary": dual_summary_dict(full_meta_summary),
        "full_game_val_crossplay": full_crossplay,
    }
    write_json(output / "manifest.json", final_record, sort_keys=True)
    write_json(output / "exploitability.json", exploitability, sort_keys=True)
    write_json(
        output / "cooperation_analysis.json",
        cooperation_analysis,
        sort_keys=True,
    )
    write_json(
        output / "full_game_val_crossplay.json", full_crossplay, sort_keys=True
    )
    write_dual_crossplay_csv(
        output / "full_game_val_crossplay.csv", full_crossplay
    )
    write_json(
        output / "final_nash.json", final_record["final_solution"], sort_keys=True
    )
    return final_record


def _make_smoke_initial_checkpoints(
    directory: Path, runtime: DualSelfPlayRuntime
) -> Path:
    """仅用于 smoke 测试：生成随机初始化的 2v1 Phase-2 初始策略集合（J1~J3, R1~R3）。"""

    directory.mkdir(parents=True, exist_ok=True)
    mappo_cfg = dual_selfplay_mappo_config(runtime)
    ppo_cfg = dual_selfplay_ppo_config(runtime)

    for offset, policy_id in enumerate(("J1", "J2", "J3")):
        seed_dual_game(98001 + offset)
        agent = DualMAPPOAgent(
            n_agents=2,
            agent_observation_dim=JAMMER_LOCAL_OBS_DIM,
            action_dim=JAMMER_SINGLE_ACTION_DIM,
            state_dim=RADAR_STATE_DIM,
            config=mappo_cfg,
            device=torch.device("cpu"),
        )
        save_dual_jammer_checkpoint(
            directory / f"{policy_id}.pt",
            agent=agent,
            metadata={
                "role": "jammer",
                "policy_id": policy_id,
                "resource_capacity": runtime.resource_capacity,
                "smoke_only": True,
            },
        )
    for offset, policy_id in enumerate(("R1", "R2", "R3")):
        seed_dual_game(98101 + offset)
        agent_ppo = PPOAgent(
            RADAR_STATE_DIM,
            RADAR_ACTION_DIM,
            ppo_cfg,
            torch.device("cpu"),
        )
        save_selfplay_checkpoint(
            directory / f"{policy_id}.pt",
            agent=agent_ppo,
            metadata={
                "role": "radar",
                "policy_id": policy_id,
                "resource_capacity": runtime.resource_capacity,
                "smoke_only": True,
            },
        )
    return directory


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="dual_psro.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="2v1 双干扰机协同对抗自适应雷达 MAPPO-PSRO 运行器。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--initial-checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    if args.output is None:
        args.output = (
            DEFAULT_DEBUG_ROOT / "dual_psro"
            if args.smoke
            else Path("local_runs/formal/dual_radar_game/dual_psro")
        )
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.smoke:
        runtime = DualSelfPlayRuntime(
            total_steps=64,
            rollout_steps=32,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=1,
            minibatch_size=16,
        )
        initial_dir = _make_smoke_initial_checkpoints(
            args.output / "smoke_phase2_checkpoints", runtime
        )
        print(f"[DUAL-PSRO] start iterations=1 device={device}", flush=True)
        manifest = run_dual_psro(
            initial_checkpoint_dir=initial_dir,
            output_dir=args.output,
            device=device,
            runtime=runtime,
            iteration_seeds=DUAL_PSRO_ITERATION_SEEDS[:1],
            meta_game_seeds=range(2_100_200, 2_100_202),
            probe_audit_seeds=range(2_100_400, 2_100_402),
            full_report_seeds=range(2_100_600, 2_100_602),
        )
        print(
            "[DUAL-PSRO] complete "
            f"epsilon_total={float(manifest['exploitability']['epsilon_total']):.6f} "
            f"hetero_rate={float(manifest['cooperation_analysis']['nash_mixture_summary']['heterogeneous_active_rate']):.4f}",
            flush=True,
        )
        write_json(
            args.output / "smoke_summary.json",
            {
                "status": "ok",
                "final_population": manifest["final_population"],
                "epsilon_total": manifest["exploitability"]["epsilon_total"],
                "heterogeneous_active_rate": manifest["cooperation_analysis"][
                    "nash_mixture_summary"
                ]["heterogeneous_active_rate"],
            },
            sort_keys=True,
        )
        return

    if args.initial_checkpoint_dir is None:
        args.initial_checkpoint_dir = Path(
            "local_runs/formal/dual_radar_game/dual_selfplay/checkpoints"
        )
    print(
        f"[DUAL-PSRO] start iterations={len(DUAL_PSRO_ITERATION_SEEDS)} device={device}",
        flush=True,
    )
    manifest = run_dual_psro(
        initial_checkpoint_dir=args.initial_checkpoint_dir,
        output_dir=args.output,
        device=device,
    )
    print(
        "[DUAL-PSRO] complete "
        f"epsilon_total={float(manifest['exploitability']['epsilon_total']):.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

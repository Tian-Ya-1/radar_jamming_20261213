"""第7章单雷达零和马尔可夫博弈的种群响应空间预言机（PPO-PSRO，Phase-3 核心算法）。

算法流程（1 屏总览）：
1. 从 Phase-2 交替自博弈产出的冻结策略集合（J1..J3, R0..R3）出发初始化种群；
2. 每轮迭代补全有限经验支付矩阵 ``M``，用线性规划求解受限博弈混合纳什元策略 ``(p*, q*)``；
3. 干扰机与雷达各自针对对手的回合冻结混合元策略，独立从零训练一个新的 PPO 近似最优响应；
4. 将新策略加入双方种群并更新支付矩阵；8 轮扩充结束后，额外训练不入池的外部探针
   ``J_PROBE / R_PROBE`` 估算开发集上的近似可利用度 ``ε_total``。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/psro.py
正式运行：
    python src/algorithms/game/psro.py --canonical --initial-checkpoint-dir <dir> --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, SingleRadarGameEnv

from algorithms.agents.ppo import PPOAgent, RolloutBatch, compute_gae
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import SINGLE_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_crossplay_csv, write_json
from algorithms.game.population import (  # noqa: F401 (re-export public APIs)
    EmpiricalGame,
    MetaStrategy,
    MixtureEvaluation,
    PolicyPopulation,
    PolicyPopulationView,
    evaluate_candidate_against_meta,
    evaluate_meta_mixture,
    load_phase2_population,
    payoff_snapshot,
    population_crossplay,
    solution_record,
    strategy_from_solution,
)
from algorithms.game.selfplay import (
    FrozenPPOPolicy,
    FrozenPolicy,
    Role,
    SelfPlayRuntime,
    _better_own_return,
    _joint_action,
    _own_reward,
    _rng,
    _training_seed,
    action_dim,
    load_selfplay_checkpoint,
    save_selfplay_checkpoint,
    seed_selfplay,
    selfplay_ppo_config,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/psro）| "formal"（正式 8 轮 PSRO -> local_runs/formal/single_radar_game/...）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

PROTOCOL_ID = "single_radar_psro_windows_cuda_v0.2"
ENVIRONMENT_ID = SINGLE_RADAR_GAME_ENV_ID
PHASE2_RUN_ID: int | None = None
PHASE2_COMMIT: str | None = None
PHASE2_SOURCE_KIND = "local_windows_cuda_selfplay_rerun"

CHECKPOINT_VALIDATION_START = 1_100_000
META_GAME_START = 1_100_200
META_GAME_STOP = 1_100_400
PROBE_AUDIT_START = 1_111_000
PROBE_AUDIT_STOP = 1_111_200
FULL_GAME_VAL_START = 1_111_200
FULL_GAME_VAL_STOP = 1_112_200

# 预冻结的 8 轮 PSRO 扩充随机种子：(干扰机 BR 种子, 雷达 BR 种子)
PSRO_ITERATION_SEEDS: tuple[tuple[int, int], ...] = (
    (83101, 84101),
    (83102, 84102),
    (83103, 84103),
    (83104, 84104),
    (83105, 84105),
    (83106, 84106),
    (83107, 84107),
    (83108, 84108),
)
JAMMER_PROBE_SEED = 83999
RADAR_PROBE_SEED = 84999


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="psro.py")
    if mode == "smoke":
        return ("--smoke", "--device", DEVICE, "--output", str(DEFAULT_DEBUG_ROOT / "psro"))
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--initial-checkpoint-dir",
        "local_runs/formal/single_radar_game/phase3_source/phase2_source/checkpoints",
        "--output",
        "local_runs/formal/single_radar_game/phase3_source/psro",
    )


@dataclass
class _MetaRolloutCursor:
    """跨多个 PSRO 最优响应采样段维护的可变环境与对手游标状态。"""

    observation: np.ndarray
    current_opponent: FrozenPolicy  # 本回合按纳什混合策略抽样并锁定的冻结对手策略
    episode_index: int = 0
    global_step: int = 0


def _collect_meta_rollout(
    *,
    role: Role,
    learner: PPOAgent,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    env,
    cursor: _MetaRolloutCursor,
    learner_rng: np.random.Generator,
    mixture_rng: np.random.Generator,
    opponent_action_rng: np.random.Generator,
    rollout_end: int,
    config,
) -> RolloutBatch:
    """对抗“按回合锁定的纳什混合策略对手”采集一段同策略轨迹并计算 GAE 优势与目标回报。"""

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []

    while cursor.global_step < rollout_end:
        learner_action, log_prob, value = learner.act(
            np.asarray(cursor.observation), learner_rng, deterministic=False
        )
        opponent_action = cursor.current_opponent.act(
            np.asarray(cursor.observation), opponent_action_rng, deterministic=True
        )
        next_obs, jammer_reward, terminated, truncated, _ = env.step(
            _joint_action(role, learner_action, opponent_action)
        )
        done = bool(terminated or truncated)
        observations.append(np.asarray(cursor.observation, dtype=np.float32).copy())
        actions.append(int(learner_action))
        rewards.append(_own_reward(role, float(jammer_reward)))
        dones.append(float(done))
        log_probs.append(float(log_prob))
        values.append(float(value))
        cursor.global_step += 1
        cursor.observation = next_obs

        # 回合结束时切换新种子，并按对手纳什混合分布重新抽取下一回合的冻结对手
        if done and cursor.global_step < config.total_steps:
            cursor.episode_index += 1
            cursor.observation, _ = env.reset(seed=_training_seed(cursor.episode_index))
            cursor.current_opponent = opponent_population.sample(
                opponent_strategy, mixture_rng
            )

    next_value = 0.0 if bool(dones[-1]) else learner.value(np.asarray(cursor.observation))
    advantages, returns = compute_gae(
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


def train_best_response_against_meta(
    *,
    role: Role,
    policy_id: str,
    algorithm_seed: int,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    checkpoint_path: str | Path,
    device: torch.device,
    runtime: SelfPlayRuntime | None = None,
) -> tuple[PPOAgent, Path, dict[str, object], list[dict[str, object]]]:
    """从零初始化训练一个 PPO 近似最优响应（BR）策略，对抗冻结的对手纳什元策略。"""

    expected_opponent_role: Role = "radar" if role == "jammer" else "jammer"
    if opponent_population.role != expected_opponent_role:
        raise ValueError("learner/opponent population role mismatch")
    opponent_population.validate_strategy(opponent_strategy)
    runtime = runtime or SelfPlayRuntime()
    config = selfplay_ppo_config(runtime)
    seed_selfplay(int(algorithm_seed))

    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    observation_dim = int(np.prod(env.observation_space.shape))
    learner = PPOAgent(observation_dim, action_dim(role), config, device)

    learner_rng = _rng(algorithm_seed, 801)
    mixture_rng = _rng(algorithm_seed, 802)
    opponent_action_rng = _rng(algorithm_seed, 803)
    minibatch_rng = _rng(algorithm_seed, 804)
    opponent_before = opponent_population.checksums()
    meta_digest = opponent_strategy.digest()

    first_obs, _ = env.reset(seed=_training_seed(0))
    cursor = _MetaRolloutCursor(
        observation=first_obs,
        current_opponent=opponent_population.sample(opponent_strategy, mixture_rng),
    )
    best: tuple[float, int] | None = None
    destination = Path(checkpoint_path)
    logs: list[dict[str, object]] = []

    while cursor.global_step < config.total_steps:
        next_val = ((cursor.global_step // config.evaluation_interval) + 1) * config.evaluation_interval
        rollout_end = min(cursor.global_step + config.rollout_steps, next_val, config.total_steps)
        batch = _collect_meta_rollout(
            role=role,
            learner=learner,
            opponent_population=opponent_population,
            opponent_strategy=opponent_strategy,
            env=env,
            cursor=cursor,
            learner_rng=learner_rng,
            mixture_rng=mixture_rng,
            opponent_action_rng=opponent_action_rng,
            rollout_end=rollout_end,
            config=config,
        )
        learner.anneal_learning_rate(cursor.global_step / max(config.total_steps, 1))
        metrics = learner.update(batch, minibatch_rng)
        logs.append(
            {
                "record_type": "update",
                "policy_id": policy_id,
                "role": role,
                "global_step": cursor.global_step,
                **metrics,
            }
        )

        if cursor.global_step % config.evaluation_interval == 0 or cursor.global_step == config.total_steps:
            validation = evaluate_candidate_against_meta(
                role=role,
                candidate=FrozenPPOPolicy(policy_id, role, learner),
                opponent_population=opponent_population,
                opponent_strategy=opponent_strategy,
                episode_seeds=range(
                    CHECKPOINT_VALIDATION_START,
                    CHECKPOINT_VALIDATION_START + runtime.validation_episodes,
                ),
                mixture_seed=int(algorithm_seed) + 900_000,
            )
            print_validation_progress(
                ValidationEvent(
                    family="PSRO",
                    algorithm=str(policy_id),
                    step=cursor.global_step,
                    total_steps=config.total_steps,
                    mean_return=float(validation.own_mean_return),
                    success_rate=float(validation.success_rate),
                    train_metrics=interval_log_means(
                        logs, record_type="update", keys=("loss", "policy_loss", "value_loss", "entropy")
                    ),
                )
            )
            logs.append(
                {
                    "record_type": "validation",
                    "policy_id": policy_id,
                    "role": role,
                    "global_step": cursor.global_step,
                    "validation_own_mean_return": validation.own_mean_return,
                    "validation_jammer_mean_return": validation.jammer_mean_return,
                    "validation_success_rate": validation.success_rate,
                }
            )
            candidate = (float(validation.own_mean_return), int(cursor.global_step))
            if _better_own_return(candidate, best):
                best = candidate
                metadata: dict[str, object] = {
                    "protocol_id": PROTOCOL_ID,
                    "environment_id": ENVIRONMENT_ID,
                    "policy_id": str(policy_id),
                    "role": role,
                    "algorithm_seed": int(algorithm_seed),
                    "global_step": int(cursor.global_step),
                    "opponent_policy_ids": list(opponent_strategy.policy_ids),
                    "opponent_weights": opponent_strategy.as_dict(),
                    "opponent_meta_digest": meta_digest,
                    "opponent_checksums": dict(opponent_before),
                    "validation_own_mean_return": float(validation.own_mean_return),
                    "validation_jammer_mean_return": float(validation.jammer_mean_return),
                    "validation_success_rate": float(validation.success_rate),
                    "training_opponent_identity_sampling": "episode_frozen_nash_mixture",
                    "training_opponent_action_mode": "deterministic_frozen_policy",
                    "validation_opponent_action_mode": "deterministic_frozen_policy",
                    "fresh_policy_initialization": True,
                    "game_final_a_opened": False,
                    "historical_final_c_used": False,
                }
                save_selfplay_checkpoint(destination, agent=learner, metadata=metadata)

    env.close()
    if opponent_population.checksums() != opponent_before:
        raise RuntimeError("population policy checksum changed during BR training")
    if best is None or not destination.is_file():
        raise RuntimeError("no PSRO best-response checkpoint selected")

    selected, metadata = load_selfplay_checkpoint(destination, device=device)
    return selected, destination, metadata, logs


def _run_external_probes(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    final_jammer_meta: MetaStrategy,
    final_radar_meta: MetaStrategy,
    final_value: float,
    checkpoint_dir: Path,
    device: torch.device,
    runtime: SelfPlayRuntime,
    probe_audit_seeds: Sequence[int] | range,
) -> tuple[dict[str, str], dict[str, dict[str, object]], dict[str, object]]:
    """训练独立外部探针 ``J_PROBE`` / ``R_PROBE`` 审计最终纳什元策略的可利用度（不加入种群）。"""

    probe_jammer_agent, probe_jammer_path, probe_jammer_meta, _ = train_best_response_against_meta(
        role="jammer",
        policy_id="J_PROBE",
        algorithm_seed=JAMMER_PROBE_SEED,
        opponent_population=radar_population,
        opponent_strategy=final_radar_meta,
        checkpoint_path=checkpoint_dir / "J_PROBE.pt",
        device=device,
        runtime=runtime,
    )
    probe_radar_agent, probe_radar_path, probe_radar_meta, _ = train_best_response_against_meta(
        role="radar",
        policy_id="R_PROBE",
        algorithm_seed=RADAR_PROBE_SEED,
        opponent_population=jammer_population,
        opponent_strategy=final_jammer_meta,
        checkpoint_path=checkpoint_dir / "R_PROBE.pt",
        device=device,
        runtime=runtime,
    )
    jammer_probe_eval = evaluate_candidate_against_meta(
        role="jammer",
        candidate=FrozenPPOPolicy("J_PROBE", "jammer", probe_jammer_agent),
        opponent_population=radar_population,
        opponent_strategy=final_radar_meta,
        episode_seeds=probe_audit_seeds,
        mixture_seed=JAMMER_PROBE_SEED + 910_000,
    )
    radar_probe_eval = evaluate_candidate_against_meta(
        role="radar",
        candidate=FrozenPPOPolicy("R_PROBE", "radar", probe_radar_agent),
        opponent_population=jammer_population,
        opponent_strategy=final_jammer_meta,
        episode_seeds=probe_audit_seeds,
        mixture_seed=RADAR_PROBE_SEED + 910_000,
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
        {"J_PROBE": str(probe_jammer_path), "R_PROBE": str(probe_radar_path)},
        {"J_PROBE": probe_jammer_meta, "R_PROBE": probe_radar_meta},
        exploitability,
    )


def run_psro(
    *,
    initial_checkpoint_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    runtime: SelfPlayRuntime | None = None,
    iteration_seeds: Sequence[tuple[int, int]] = PSRO_ITERATION_SEEDS,
    meta_game_seeds: Sequence[int] | range = range(META_GAME_START, META_GAME_STOP),
    probe_audit_seeds: Sequence[int] | range = range(PROBE_AUDIT_START, PROBE_AUDIT_STOP),
    full_report_seeds: Sequence[int] | range = range(FULL_GAME_VAL_START, FULL_GAME_VAL_STOP),
) -> dict[str, object]:
    """执行 Phase-3 PSRO 主迭代、最终外部探针审计与开发验证集全量交叉汇报。"""

    runtime = runtime or SelfPlayRuntime()
    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    jammer_population, radar_population, checkpoints = load_phase2_population(
        initial_checkpoint_dir, device=device
    )
    initial_population_ids = {"jammer": list(jammer_population.ids), "radar": list(radar_population.ids)}
    game = EmpiricalGame()
    iteration_records: list[dict[str, object]] = []

    for iteration_index, (jammer_seed, radar_seed) in enumerate(iteration_seeds, start=1):
        # 1. 补全当前经验支付矩阵并求解受限零和博弈混合纳什元策略
        game.complete(jammer_population, radar_population, meta_game_seeds)
        pre_solution = solve_zero_sum_game(game.matrix(jammer_population, radar_population))
        jammer_meta = strategy_from_solution(jammer_population, pre_solution.row_strategy)
        radar_meta = strategy_from_solution(radar_population, pre_solution.column_strategy)
        common_pre_digest = hashlib.sha256(
            (jammer_meta.digest() + radar_meta.digest()).encode("ascii")
        ).hexdigest()

        # 2. 双方各自对抗对手当前混合元策略从零训练近似最优响应
        jammer_id, radar_id = f"PJ{iteration_index}", f"PR{iteration_index}"
        jammer_agent, jammer_path, jammer_metadata, _ = train_best_response_against_meta(
            role="jammer",
            policy_id=jammer_id,
            algorithm_seed=int(jammer_seed),
            opponent_population=radar_population,
            opponent_strategy=radar_meta,
            checkpoint_path=checkpoint_dir / f"{jammer_id}.pt",
            device=device,
            runtime=runtime,
        )
        radar_agent, radar_path, radar_metadata, _ = train_best_response_against_meta(
            role="radar",
            policy_id=radar_id,
            algorithm_seed=int(radar_seed),
            opponent_population=jammer_population,
            opponent_strategy=jammer_meta,
            checkpoint_path=checkpoint_dir / f"{radar_id}.pt",
            device=device,
            runtime=runtime,
        )
        jammer_metadata["pre_expansion_solution_digest"] = common_pre_digest
        radar_metadata["pre_expansion_solution_digest"] = common_pre_digest

        # 3. 扩充双方策略池，补全矩阵新增行列并重解受限纳什均衡
        jammer_population.add(FrozenPPOPolicy(jammer_id, "jammer", jammer_agent))
        radar_population.add(FrozenPPOPolicy(radar_id, "radar", radar_agent))
        checkpoints[jammer_id], checkpoints[radar_id] = str(jammer_path), str(radar_path)

        new_cells = game.complete(jammer_population, radar_population, meta_game_seeds)
        post_solution = solve_zero_sum_game(game.matrix(jammer_population, radar_population))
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
            "post_solution": solution_record(post_solution, jammer_population, radar_population),
            "post_payoff": payoff_snapshot(game, jammer_population, radar_population),
        }
        iteration_records.append(record)
        write_json(output / f"iteration_{iteration_index}.json", record, sort_keys=True)

    # 4. 求解最终均衡并用外部独立探针量化可利用度
    final_solution = solve_zero_sum_game(game.matrix(jammer_population, radar_population))
    final_jammer_meta = strategy_from_solution(jammer_population, final_solution.row_strategy)
    final_radar_meta = strategy_from_solution(radar_population, final_solution.column_strategy)
    probe_checkpoints, probe_metadata, exploitability = _run_external_probes(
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

    # 5. 全量开发验证集交叉对战并写出清单 JSON
    full_crossplay = population_crossplay(
        jammer_population=jammer_population,
        radar_population=radar_population,
        episode_seeds=full_report_seeds,
    )
    full_meta_summary = evaluate_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=final_jammer_meta,
        radar_population=radar_population,
        radar_strategy=final_radar_meta,
        episode_seeds=full_report_seeds,
    )
    final_record = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "phase2_source_run_id": PHASE2_RUN_ID,
        "phase2_source_commit": PHASE2_COMMIT,
        "phase2_source_kind": PHASE2_SOURCE_KIND,
        "phase2_source_checkpoint_dir": str(Path(initial_checkpoint_dir)),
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
        "final_solution": solution_record(final_solution, jammer_population, radar_population),
        "final_payoff": payoff_snapshot(game, jammer_population, radar_population),
        "exploitability": exploitability,
        "full_game_val_meta_summary": asdict(full_meta_summary),
        "full_game_val_crossplay": full_crossplay,
        "game_final_a_opened": False,
        "historical_final_c_used": False,
    }
    write_json(output / "manifest.json", final_record, sort_keys=True)
    write_json(output / "exploitability.json", exploitability, sort_keys=True)
    write_json(output / "full_game_val_crossplay.json", full_crossplay, sort_keys=True)
    return final_record


def _make_smoke_initial_checkpoints(directory: Path, runtime: SelfPlayRuntime) -> Path:
    """仅用于 smoke 测试：生成随机初始化的 Phase-2 初始策略集合（J1~J3, R1~R3）。"""

    directory.mkdir(parents=True, exist_ok=True)
    env = FlatObservationWrapper(SingleRadarGameEnv("thesis_mdp"))
    observation_dim = int(np.prod(env.observation_space.shape))
    env.close()
    for offset, (policy_id, role) in enumerate(
        [("J1", "jammer"), ("J2", "jammer"), ("J3", "jammer"), ("R1", "radar"), ("R2", "radar"), ("R3", "radar")]
    ):
        seed_selfplay(88001 + offset)
        agent = PPOAgent(observation_dim, action_dim(role), selfplay_ppo_config(runtime), torch.device("cpu"))
        save_selfplay_checkpoint(
            directory / f"{policy_id}.pt",
            agent=agent,
            metadata={"role": role, "policy_id": policy_id, "smoke_only": True},
        )
    return directory


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv, default_args=_default_cli_args(), script_name="psro.py", mode=RUN_MODE
    )
    parser = argparse.ArgumentParser(description="第 7 章 Phase-3 单雷达零和博弈 PPO-PSRO 独立运行器。")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--initial-checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_DEBUG_ROOT / "psro")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.smoke:
        runtime = SelfPlayRuntime(
            total_steps=64,
            rollout_steps=32,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=1,
            minibatch_size=16,
        )
        initial_dir = _make_smoke_initial_checkpoints(args.output / "smoke_phase2_checkpoints", runtime)
        print(f"[PSRO] start iterations=1 device={device}", flush=True)
        manifest = run_psro(
            initial_checkpoint_dir=initial_dir,
            output_dir=args.output,
            device=device,
            runtime=runtime,
            iteration_seeds=PSRO_ITERATION_SEEDS[:1],
            meta_game_seeds=range(1_100_200, 1_100_202),
            probe_audit_seeds=range(1_100_400, 1_100_402),
            full_report_seeds=range(1_100_600, 1_100_602),
        )
        print(f"[PSRO] complete epsilon_total={float(manifest['exploitability']['epsilon_total']):.6f}", flush=True)
        summary = {
            "status": "ok",
            "final_population": manifest["final_population"],
            "epsilon_total": manifest["exploitability"]["epsilon_total"],
            "probe_policies_added_to_population": manifest["exploitability"]["probe_policies_added_to_population"],
            "game_final_a_opened": manifest["game_final_a_opened"],
            "historical_final_c_used": manifest["historical_final_c_used"],
        }
        write_json(args.output / "smoke_summary.json", summary, sort_keys=True)
        return

    if args.initial_checkpoint_dir is None:
        parser.error("--canonical requires --initial-checkpoint-dir")
    print(f"[PSRO] start iterations={len(PSRO_ITERATION_SEEDS)} device={device}", flush=True)
    manifest = run_psro(
        initial_checkpoint_dir=args.initial_checkpoint_dir,
        output_dir=args.output,
        device=device,
    )
    print(f"[PSRO] complete epsilon_total={float(manifest['exploitability']['epsilon_total']):.6f}", flush=True)
    write_crossplay_csv(args.output / "full_game_val_crossplay.csv", list(manifest["full_game_val_crossplay"]))
    (args.output / "final_nash.json").write_text(
        json.dumps(manifest["final_solution"], indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

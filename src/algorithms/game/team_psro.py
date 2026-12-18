"""拓展研究：2v2 组网雷达团队零和博弈双侧 CTDE MAPPO-PSRO（Phase-3 核心算法）。

算法流程：
1. 从 2v2 Phase-2 交替自博弈（``team_selfplay.py``）产出的冻结种群（``J1..J3``, ``R0:BOTH_NORMAL, R1..R3``）出发初始化种群；
2. 每轮迭代增量补全经验支付矩阵 ``M``（800 回合/格，实时打印补全进度），并用线性规划
   ``solve_zero_sum_game`` 求解受限零和博弈的混合纳什元策略 ``(p*, q*)``；
3. 蓝方干扰机团队（CTDE ``DualMAPPOAgent``）对抗红方混合元策略 ``q*``、红方组网雷达团队
   （CTDE ``DualMAPPOAgent``）对抗蓝方混合元策略 ``p*``，分别从零训练 75,000 步近似最优响应；
4. 将新策略 ``PJk / PRk`` 加入双方策略种群并更新经验支付矩阵；12 轮扩充完成后（种群规模 15×16），
   训练不入池的外部开发探针 ``J_PROBE / R_PROBE`` 估算开发集可利用度 ``ε_total``，并导出
   纳什均衡下 2v2 双边协同战术统计（``team_cooperation_analysis.json``）与全量交叉对战矩阵。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/team_psro.py
正式运行：
    python src/algorithms/game/team_psro.py --canonical --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import TeamRadarGameEnv

from algorithms.agents.dual_mappo import (
    DualMAPPOBatch,
    compute_gae as compute_team_gae,
)
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.budgets import (
    TEAM_GAME_META_EPISODES,
    TEAM_GAME_TOTAL_STEPS,
)
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import file_sha256, write_json
from algorithms.game.population import (
    MetaStrategy,
    PolicyPopulation,
    PolicyPopulationView,
    solution_record,
    strategy_from_solution,
)
from algorithms.game.selfplay import _better_own_return, _own_reward
from algorithms.game.team_selfplay import (
    ENVIRONMENT_ID,
    RESOURCE_CAPACITY,
    SCENARIO_NAME,
    TEAM_GAME_VALIDATION_START,
    TEAM_GLOBAL_STATE_DIM,
    FixedTeamNormalRadarPolicy,
    FrozenTeamMAPPOPolicy,
    FrozenTeamPolicy,
    Role,
    TeamMatchSummary,
    TeamSelfPlayRuntime,
    _action_dims_for,
    _rng,
    _summarize_team_records,
    _training_seed,
    encode_team_observation,
    evaluate_team_match,
    frozen_team_policy_from_checkpoint,
    make_team_mappo_agent,
    run_team_selfplay,
    save_team_checkpoint,
    seed_team_game,
    team_action_mask,
    team_mappo_config,
    team_summary_dict,
    write_team_crossplay_csv,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/team_psro）| "formal"（正式 12 轮 -> local_runs/formal/team_radar_game/team_psro）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

PROTOCOL_ID = "team_radar_mappo_psro_v0.1"

TEAM_CHECKPOINT_VAL_START = 3_100_000
TEAM_META_GAME_START = 3_100_200
TEAM_META_GAME_STOP = TEAM_META_GAME_START + TEAM_GAME_META_EPISODES  # 800 回合（3_100_200..3_101_000）
TEAM_PROBE_AUDIT_START = 3_111_000
TEAM_PROBE_AUDIT_STOP = 3_111_200
TEAM_FULL_GAME_VAL_START = 3_111_200
TEAM_FULL_GAME_VAL_STOP = 3_112_200

# 预冻结的 12 轮 2v2 PSRO 扩充随机种子：(蓝方干扰机团队 MAPPO BR 种子, 红方组网雷达团队 MAPPO BR 种子)
TEAM_PSRO_ITERATION_SEEDS: tuple[tuple[int, int], ...] = (
    (103101, 104101),
    (103102, 104102),
    (103103, 104103),
    (103104, 104104),
    (103105, 104105),
    (103106, 104106),
    (103107, 104107),
    (103108, 104108),
    (103109, 104109),
    (103110, 104110),
    (103111, 104111),
    (103112, 104112),
)
TEAM_JAMMER_PROBE_SEED = 103999
TEAM_RADAR_PROBE_SEED = 104999


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="team_psro.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "team_psro"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--initial-checkpoint-dir",
        "local_runs/formal/team_radar_game/team_selfplay/checkpoints",
        "--output",
        "local_runs/formal/team_radar_game/team_psro",
    )


@dataclass(frozen=True)
class TeamMixtureEvaluation:
    """单个 2v2 候选团队策略对抗对手混合元策略时的评估与协同统计结果。"""

    jammer_mean_return: float
    radar_mean_return: float
    own_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    focus_hetero_rate: float
    focus_homo_rate: float
    split_target_rate: float
    single_active_rate: float
    both_no_jam_rate: float
    radar_hetero_eccm_rate: float
    radar_homo_eccm_rate: float
    radar_partial_normal_rate: float
    radar_both_normal_rate: float
    mean_cue_strength: float


class TeamEmpiricalGame:
    """2v2 ``(jammer_id, radar_id)`` 增量式经验支付矩阵缓存（带实时进度打印）。"""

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
        *,
        progress_label: str = "PAYOFF",
    ) -> int:
        missing = [
            (jammer_id, radar_id)
            for jammer_id in jammer_population.ids
            for radar_id in radar_population.ids
            if self.get_payoff(jammer_id, radar_id) is None
        ]
        total = len(missing)
        if total == 0:
            return 0
        t0 = time.monotonic()
        n_eps = len(episode_seeds)
        for idx, (jammer_id, radar_id) in enumerate(missing, start=1):
            j_pol = jammer_population[jammer_id]
            r_pol = radar_population[radar_id]
            summary = evaluate_team_match(
                j_pol, r_pol, episode_seeds, deterministic=True  # type: ignore[arg-type]
            )
            self.set_payoff(jammer_id, radar_id, summary.jammer_mean_return)
            if idx == 1 or idx == total or idx % max(1, min(10, total // 4 or 1)) == 0:
                elapsed = time.monotonic() - t0
                print(
                    f"[TEAM-PSRO][{progress_label}] {idx}/{total} "
                    f"({100.0 * idx / total:5.1f}%) {jammer_id} vs {radar_id} "
                    f"({n_eps} eps) -> {summary.jammer_mean_return:+.4f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
        return total


def evaluate_team_candidate_against_meta(
    *,
    role: Role,
    candidate: FrozenTeamPolicy,
    opponent_population: PolicyPopulationView | PolicyPopulation,
    opponent_meta: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    deterministic: bool = True,
) -> TeamMixtureEvaluation:
    """在指定种子集上评估 2v2 单个团队候选策略对抗对手混合元策略的表现与协同统计。"""

    env = TeamRadarGameEnv(SCENARIO_NAME)
    jammer_returns: list[float] = []
    radar_returns: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    resources_used: list[float] = []
    jammer_tactic_counts: dict[str, int] = {}
    radar_tactic_counts: dict[str, int] = {}
    cue_strength_sum = 0.0
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        meta_rng = _rng(seed_int, f"team_meta_opp:{candidate.policy_id}:{role}")
        opp_id = opponent_meta.sample_id(meta_rng)
        opponent = opponent_population[opp_id]

        obs, _ = env.reset(seed=seed_int)
        cand_rng = _rng(seed_int, f"team_cand:{candidate.policy_id}")
        opp_rng = _rng(seed_int, f"team_opp:{opp_id}")
        done = False
        ep_jammer = 0.0
        ep_radar = 0.0
        ep_len = 0
        ep_res = 0.0
        terminated = False

        while not done:
            if role == "jammer":
                j_act = candidate.act(obs, env, cand_rng, deterministic=deterministic)
                r_act = opponent.act(obs, env, opp_rng, deterministic=deterministic)  # type: ignore[arg-type]
            else:
                j_act = opponent.act(obs, env, opp_rng, deterministic=deterministic)  # type: ignore[arg-type]
                r_act = candidate.act(obs, env, cand_rng, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step((j_act, r_act))
            done = bool(terminated or truncated)
            ep_jammer += float(info["jammer_reward"])
            ep_radar += float(info["radar_reward"])
            ep_len += 1
            ep_res += float(info["resource_used"])
            total_steps += 1
            jt = str(info["jammer_tactic"])
            rt = str(info["radar_tactic"])
            jammer_tactic_counts[jt] = jammer_tactic_counts.get(jt, 0) + 1
            radar_tactic_counts[rt] = radar_tactic_counts.get(rt, 0) + 1
            cue_strength_sum += 0.5 * (float(info["cue_to_1"]) + float(info["cue_to_2"]))

        jammer_returns.append(ep_jammer)
        radar_returns.append(ep_radar)
        successes.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        resources_used.append(ep_res)

    j_mean = float(np.mean(jammer_returns))
    r_mean = float(np.mean(radar_returns))
    denom = float(max(total_steps, 1))
    return TeamMixtureEvaluation(
        jammer_mean_return=j_mean,
        radar_mean_return=r_mean,
        own_mean_return=_own_reward(role, j_mean),
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources_used)),
        focus_hetero_rate=float(jammer_tactic_counts.get("focus_hetero", 0)) / denom,
        focus_homo_rate=float(jammer_tactic_counts.get("focus_homo", 0)) / denom,
        split_target_rate=float(jammer_tactic_counts.get("split_target", 0)) / denom,
        single_active_rate=float(jammer_tactic_counts.get("single_active", 0)) / denom,
        both_no_jam_rate=float(jammer_tactic_counts.get("both_no_jam", 0)) / denom,
        radar_hetero_eccm_rate=float(radar_tactic_counts.get("radar_hetero_eccm", 0))
        / denom,
        radar_homo_eccm_rate=float(radar_tactic_counts.get("radar_homo_eccm", 0))
        / denom,
        radar_partial_normal_rate=float(
            radar_tactic_counts.get("radar_partial_normal", 0)
        )
        / denom,
        radar_both_normal_rate=float(radar_tactic_counts.get("radar_both_normal", 0))
        / denom,
        mean_cue_strength=float(cue_strength_sum) / denom,
    )


def evaluate_team_meta_mixture(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    jammer_meta: MetaStrategy,
    radar_meta: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    deterministic: bool = True,
) -> TeamMatchSummary:
    """在指定测试种子集上评测 2v2 双侧受限纳什混合元策略的对局表现与协同分工统计。"""

    env = TeamRadarGameEnv(SCENARIO_NAME)
    jammer_returns: list[float] = []
    radar_returns: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    resources_used: list[float] = []

    jammer_tactic_counts: dict[str, int] = {}
    radar_tactic_counts: dict[str, int] = {}
    j1_counts: dict[str, int] = {}
    j2_counts: dict[str, int] = {}
    r1_counts: dict[str, int] = {}
    r2_counts: dict[str, int] = {}
    jammer_pattern_pair_counts: dict[str, int] = {}
    radar_eccm_pair_counts: dict[str, int] = {}
    cue_strength_sum = 0.0
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        j_id = jammer_meta.sample_id(_rng(seed_int, "team_nash_j"))
        r_id = radar_meta.sample_id(_rng(seed_int, "team_nash_r"))
        j_pol = jammer_population[j_id]
        r_pol = radar_population[r_id]

        obs, _ = env.reset(seed=seed_int)
        j_rng = _rng(seed_int, f"team_nash_eval_j:{j_id}")
        r_rng = _rng(seed_int, f"team_nash_eval_r:{r_id}")
        done = False
        ep_jammer = 0.0
        ep_radar = 0.0
        ep_len = 0
        ep_res = 0.0
        terminated = False

        while not done:
            j_act = j_pol.act(obs, env, j_rng, deterministic=deterministic)  # type: ignore[arg-type]
            r_act = r_pol.act(obs, env, r_rng, deterministic=deterministic)  # type: ignore[arg-type]
            obs, _, terminated, truncated, info = env.step((j_act, r_act))
            done = bool(terminated or truncated)
            ep_jammer += float(info["jammer_reward"])
            ep_radar += float(info["radar_reward"])
            ep_len += 1
            ep_res += float(info["resource_used"])
            total_steps += 1

            jt = str(info["jammer_tactic"])
            rt = str(info["radar_tactic"])
            jammer_tactic_counts[jt] = jammer_tactic_counts.get(jt, 0) + 1
            radar_tactic_counts[rt] = radar_tactic_counts.get(rt, 0) + 1
            cue_strength_sum += 0.5 * (float(info["cue_to_1"]) + float(info["cue_to_2"]))

            a1_name = str(info["action_1"])
            a2_name = str(info["action_2"])
            r1_name = str(info["radar_action_1"])
            r2_name = str(info["radar_action_2"])
            j1_counts[a1_name] = j1_counts.get(a1_name, 0) + 1
            j2_counts[a2_name] = j2_counts.get(a2_name, 0) + 1
            r1_counts[r1_name] = r1_counts.get(r1_name, 0) + 1
            r2_counts[r2_name] = r2_counts.get(r2_name, 0) + 1

            p1 = str(info["pattern_1"])
            p2 = str(info["pattern_2"])
            jp_key = f"{p1}|{p2}"
            jammer_pattern_pair_counts[jp_key] = (
                jammer_pattern_pair_counts.get(jp_key, 0) + 1
            )
            rp_key = f"{r1_name}|{r2_name}"
            radar_eccm_pair_counts[rp_key] = radar_eccm_pair_counts.get(rp_key, 0) + 1

        jammer_returns.append(ep_jammer)
        radar_returns.append(ep_radar)
        successes.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        resources_used.append(ep_res)

    return _summarize_team_records(
        jammer_returns=jammer_returns,
        radar_returns=radar_returns,
        successes=successes,
        lengths=lengths,
        resources_used=resources_used,
        jammer_tactic_counts=jammer_tactic_counts,
        radar_tactic_counts=radar_tactic_counts,
        cue_strength_sum=cue_strength_sum,
        j1_counts=j1_counts,
        j2_counts=j2_counts,
        r1_counts=r1_counts,
        r2_counts=r2_counts,
        jammer_pattern_pair_counts=jammer_pattern_pair_counts,
        radar_eccm_pair_counts=radar_eccm_pair_counts,
        total_steps=total_steps,
    )


def train_team_br_against_meta(
    *,
    role: Role,
    policy_id: str,
    opponent_population: PolicyPopulationView | PolicyPopulation,
    opponent_meta: MetaStrategy,
    seed: int,
    runtime: TeamSelfPlayRuntime,
    device: torch.device,
    checkpoint_path: Path,
    validation_seeds: Sequence[int] | range | None = None,
    progress_family: str = "TEAM_PSRO",
) -> tuple[FrozenTeamPolicy, dict[str, object], list[dict[str, object]]]:
    """对抗对手混合元策略，从零训练 2v2 CTDE ``DualMAPPOAgent`` 近似最优响应。"""

    seed_team_game(seed)
    config = team_mappo_config(runtime)
    agent = make_team_mappo_agent(role=role, config=config, device=device)

    env = TeamRadarGameEnv(SCENARIO_NAME)
    action_rng = _rng(seed, f"psro_act:{policy_id}")
    opp_meta_rng = _rng(seed, f"psro_opp_meta:{policy_id}")
    opp_act_rng = _rng(seed, f"psro_opp_act:{policy_id}")
    minibatch_rng = _rng(seed, f"psro_mb:{policy_id}")
    val_seeds = (
        validation_seeds
        if validation_seeds is not None
        else range(
            TEAM_CHECKPOINT_VAL_START,
            TEAM_CHECKPOINT_VAL_START + runtime.validation_episodes,
        )
    )

    obs_dim, act_dim = _action_dims_for(role)
    episode_index = 0
    observation, _ = env.reset(seed=_training_seed(seed, episode_index))
    episode_index += 1
    current_opp = opponent_population[opponent_meta.sample_id(opp_meta_rng)]

    logs: list[dict[str, object]] = []
    selection_history: list[dict[str, object]] = []
    best_step = 0
    best_eval: TeamMixtureEvaluation | None = None
    best_own_return = float("-inf")

    steps_done = 0
    next_eval_step = runtime.evaluation_interval

    while steps_done < runtime.total_steps:
        rollout_len = min(runtime.rollout_steps, runtime.total_steps - steps_done)
        global_states = np.empty((rollout_len, TEAM_GLOBAL_STATE_DIM), dtype=np.float32)
        agent_obs = np.empty((rollout_len, 2, obs_dim), dtype=np.float32)
        action_masks = np.empty((rollout_len, 2, act_dim), dtype=np.bool_)
        actions_buf = np.empty((rollout_len, 2), dtype=np.int64)
        log_probs_buf = np.empty((rollout_len, 2), dtype=np.float32)
        rewards_buf = np.empty(rollout_len, dtype=np.float32)
        values_buf = np.empty(rollout_len, dtype=np.float32)
        dones_buf = np.empty(rollout_len, dtype=np.float32)

        for t in range(rollout_len):
            g_state, local_obs = encode_team_observation(
                observation, role=role, resource_capacity=runtime.resource_capacity
            )
            masks = team_action_mask(env, observation, role=role)
            acts, lps, value = agent.select_actions(
                local_obs, masks, g_state, rng=action_rng, deterministic=False
            )
            opp_joint = current_opp.act(  # type: ignore[arg-type]
                observation, env, opp_act_rng, deterministic=False
            )

            if role == "jammer":
                own_joint = env.encode_jammer_joint_action(int(acts[0]), int(acts[1]))
                joint_pair = (own_joint, opp_joint)
            else:
                own_joint = env.encode_radar_joint_action(int(acts[0]), int(acts[1]))
                joint_pair = (opp_joint, own_joint)

            next_obs, _, terminated, truncated, info = env.step(joint_pair)
            done = bool(terminated or truncated)
            reward = float(
                info["jammer_reward"] if role == "jammer" else info["radar_reward"]
            )

            global_states[t] = g_state
            agent_obs[t] = local_obs
            action_masks[t] = masks
            actions_buf[t] = acts
            log_probs_buf[t] = lps
            rewards_buf[t] = reward
            values_buf[t] = value
            dones_buf[t] = 1.0 if done else 0.0

            observation = next_obs
            steps_done += 1
            if done:
                observation, _ = env.reset(seed=_training_seed(seed, episode_index))
                episode_index += 1
                current_opp = opponent_population[opponent_meta.sample_id(opp_meta_rng)]

        if dones_buf[-1] > 0.5:
            next_value = 0.0
        else:
            last_g_state, _ = encode_team_observation(
                observation, role=role, resource_capacity=runtime.resource_capacity
            )
            next_value = agent.value(last_g_state)

        advantages, returns = compute_team_gae(
            rewards_buf,
            values_buf,
            dones_buf,
            next_value=next_value,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        progress = min(float(steps_done) / float(runtime.total_steps), 1.0)
        lr = agent.anneal_learning_rate(progress)
        update_metrics = agent.update(
            DualMAPPOBatch(
                global_states=global_states,
                agent_observations=agent_obs,
                action_masks=action_masks,
                actions=actions_buf,
                log_probs=log_probs_buf,
                advantages=advantages,
                returns=returns,
            ),
            minibatch_rng,
        )
        logs.append(
            {
                "record_type": "update",
                "step": int(steps_done),
                "lr": float(lr),
                **update_metrics,
            }
        )

        if steps_done >= next_eval_step or steps_done >= runtime.total_steps:
            candidate = FrozenTeamMAPPOPolicy(
                policy_id=policy_id,
                role=role,
                agent=agent,
                resource_capacity=runtime.resource_capacity,
            )
            mix_eval = evaluate_team_candidate_against_meta(
                role=role,
                candidate=candidate,
                opponent_population=opponent_population,
                opponent_meta=opponent_meta,
                episode_seeds=val_seeds,
                deterministic=True,
            )
            val_metrics = interval_log_means(
                logs,
                record_type="update",
                keys=("loss", "policy_loss", "value_loss", "entropy"),
            )
            print_validation_progress(
                ValidationEvent(
                    family=progress_family,
                    algorithm=policy_id,
                    step=steps_done,
                    total_steps=runtime.total_steps,
                    mean_return=mix_eval.own_mean_return,
                    success_rate=mix_eval.success_rate,
                    train_metrics=val_metrics,
                )
            )
            logs.append(
                {
                    "record_type": "validation",
                    "step": int(steps_done),
                    "own_mean_return": float(mix_eval.own_mean_return),
                    "jammer_mean_return": float(mix_eval.jammer_mean_return),
                    "radar_mean_return": float(mix_eval.radar_mean_return),
                    "success_rate": float(mix_eval.success_rate),
                }
            )
            selection_history.append(
                {
                    "step": int(steps_done),
                    **asdict(mix_eval),
                }
            )
            incumbent = None if best_eval is None else (best_own_return, best_step)
            if _better_own_return(
                (float(mix_eval.own_mean_return), int(steps_done)), incumbent
            ):
                best_own_return = float(mix_eval.own_mean_return)
                best_step = int(steps_done)
                best_eval = mix_eval
                save_team_checkpoint(
                    checkpoint_path,
                    agent=agent,
                    policy_id=policy_id,
                    role=role,
                    metadata={
                        "seed": int(seed),
                        "selected_step": int(best_step),
                        "selected_own_return": float(best_own_return),
                        "opponent_meta": opponent_meta.as_dict(),
                    },
                )
            while next_eval_step <= steps_done:
                next_eval_step += runtime.evaluation_interval

    assert best_eval is not None
    selected_policy = frozen_team_policy_from_checkpoint(
        checkpoint_path,
        policy_id=policy_id,
        role=role,
        device=device,
        resource_capacity=runtime.resource_capacity,
    )
    br_report = {
        "policy_id": policy_id,
        "role": role,
        "seed": int(seed),
        "selected_step": int(best_step),
        "selected_own_return": float(best_own_return),
        "selected_validation": asdict(best_eval),
        "selection_history": selection_history,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "model_checksum": selected_policy.checksum(),
    }
    return selected_policy, br_report, logs


def load_team_phase2_population(
    checkpoint_dir: Path,
    *,
    device: torch.device,
    jammer_ids: Sequence[str] = ("J1", "J2", "J3"),
    radar_ids: Sequence[str] = ("R1", "R2", "R3"),
    resource_capacity: float = RESOURCE_CAPACITY,
) -> tuple[PolicyPopulation, PolicyPopulation, dict[str, str]]:
    """从 2v2 Phase-2 交替自博弈检查点目录加载初始双侧策略种群。"""

    jammer_pop = PolicyPopulation("jammer")
    radar_pop = PolicyPopulation("radar")
    radar_pop.add(FixedTeamNormalRadarPolicy())  # type: ignore[arg-type]
    checkpoints: dict[str, str] = {}

    for pid in jammer_ids:
        path = checkpoint_dir / f"{pid}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        jammer_pop.add(
            frozen_team_policy_from_checkpoint(  # type: ignore[arg-type]
                path,
                policy_id=pid,
                role="jammer",
                device=device,
                resource_capacity=resource_capacity,
            )
        )
        checkpoints[pid] = str(path.resolve())

    for pid in radar_ids:
        path = checkpoint_dir / f"{pid}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        radar_pop.add(
            frozen_team_policy_from_checkpoint(  # type: ignore[arg-type]
                path,
                policy_id=pid,
                role="radar",
                device=device,
                resource_capacity=resource_capacity,
            )
        )
        checkpoints[pid] = str(path.resolve())

    return jammer_pop, radar_pop, checkpoints


def _write_sha256sums(root: Path) -> None:
    lines: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        rel = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest} *{rel}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def run_team_psro(
    *,
    initial_checkpoint_dir: Path,
    output: Path,
    device: torch.device,
    iterations: int = 12,
    runtime: TeamSelfPlayRuntime | None = None,
    meta_episodes: int = TEAM_GAME_META_EPISODES,
    probe_audit_episodes: int = 200,
    full_crossplay_episodes: int = 1_000,
    initial_jammer_ids: Sequence[str] = ("J1", "J2", "J3"),
    initial_radar_ids: Sequence[str] = ("R1", "R2", "R3"),
) -> dict[str, object]:
    """执行完整的 2v2 双侧 CTDE MAPPO-PSRO 主循环与开发探针闭合评估。"""

    if not 1 <= int(iterations) <= len(TEAM_PSRO_ITERATION_SEEDS):
        raise ValueError(
            f"iterations must be in [1, {len(TEAM_PSRO_ITERATION_SEEDS)}], got {iterations}"
        )

    runtime = runtime or TeamSelfPlayRuntime()
    output = output.resolve()
    ckpt_dir = output / "checkpoints"
    iter_dir = output / "iterations"
    logs_dir = output / "logs"
    for d in (ckpt_dir, iter_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    print(
        f"[TEAM-PSRO] start iterations={iterations} steps={runtime.total_steps} "
        f"meta_eps={meta_episodes} device={device}",
        flush=True,
    )

    jammer_pop, radar_pop, checkpoints = load_team_phase2_population(
        initial_checkpoint_dir,
        device=device,
        jammer_ids=initial_jammer_ids,
        radar_ids=initial_radar_ids,
        resource_capacity=runtime.resource_capacity,
    )

    meta_seeds = range(TEAM_META_GAME_START, TEAM_META_GAME_START + int(meta_episodes))
    probe_seeds = range(
        TEAM_PROBE_AUDIT_START, TEAM_PROBE_AUDIT_START + int(probe_audit_episodes)
    )
    full_val_seeds = range(
        TEAM_FULL_GAME_VAL_START,
        TEAM_FULL_GAME_VAL_START + int(full_crossplay_episodes),
    )

    game = TeamEmpiricalGame()
    game.complete(jammer_pop, radar_pop, meta_seeds, progress_label="INIT_PAYOFF")

    iteration_records: list[dict[str, object]] = []
    for iter_idx in range(1, int(iterations) + 1):
        j_seed, r_seed = TEAM_PSRO_ITERATION_SEEDS[iter_idx - 1]
        pre_matrix = game.matrix(jammer_pop, radar_pop)
        pre_solution = solve_zero_sum_game(pre_matrix)
        pre_jammer_meta = strategy_from_solution(jammer_pop, pre_solution.row_strategy)
        pre_radar_meta = strategy_from_solution(radar_pop, pre_solution.column_strategy)

        # 冻结视图确保该轮双侧 BR 同时仅面对前一轮既有种群
        frozen_jammer_view = PolicyPopulationView(jammer_pop, exclude_last=0)
        frozen_radar_view = PolicyPopulationView(radar_pop, exclude_last=0)

        pj_id = f"PJ{iter_idx}"
        pr_id = f"PR{iter_idx}"
        pj_ckpt = ckpt_dir / f"{pj_id}.pt"
        pr_ckpt = ckpt_dir / f"{pr_id}.pt"

        pj_pol, pj_report, pj_logs = train_team_br_against_meta(
            role="jammer",
            policy_id=pj_id,
            opponent_population=frozen_radar_view,
            opponent_meta=pre_radar_meta,
            seed=j_seed,
            runtime=runtime,
            device=device,
            checkpoint_path=pj_ckpt,
            progress_family="TEAM_PSRO",
        )
        pr_pol, pr_report, pr_logs = train_team_br_against_meta(
            role="radar",
            policy_id=pr_id,
            opponent_population=frozen_jammer_view,
            opponent_meta=pre_jammer_meta,
            seed=r_seed,
            runtime=runtime,
            device=device,
            checkpoint_path=pr_ckpt,
            progress_family="TEAM_PSRO",
        )

        jammer_pop.add(pj_pol)  # type: ignore[arg-type]
        radar_pop.add(pr_pol)  # type: ignore[arg-type]
        checkpoints[pj_id] = str(pj_ckpt)
        checkpoints[pr_id] = str(pr_ckpt)

        game.complete(
            jammer_pop,
            radar_pop,
            meta_seeds,
            progress_label=f"ITER{iter_idx}_PAYOFF",
        )
        post_matrix = game.matrix(jammer_pop, radar_pop)
        post_solution = solve_zero_sum_game(post_matrix)

        iter_payload: dict[str, object] = {
            "iteration": int(iter_idx),
            "pre_solution": solution_record(
                pre_solution, frozen_jammer_view, frozen_radar_view
            ),
            "post_solution": solution_record(
                post_solution, jammer_pop, radar_pop
            ),
            "post_payoff": {
                "jammer_ids": list(jammer_pop.ids),
                "radar_ids": list(radar_pop.ids),
                "matrix": post_matrix.tolist(),
            },
            "jammer_br": pj_report,
            "radar_br": pr_report,
        }
        write_json(iter_dir / f"iteration_{iter_idx}.json", iter_payload)
        write_json(logs_dir / f"{pj_id}.json", {"policy_id": pj_id, "logs": pj_logs})
        write_json(logs_dir / f"{pr_id}.json", {"policy_id": pr_id, "logs": pr_logs})
        iteration_records.append(iter_payload)

        j_sup = int(np.sum(post_solution.row_strategy > 1e-6))
        r_sup = int(np.sum(post_solution.column_strategy > 1e-6))
        print(
            f"[TEAM-PSRO][ITER {iter_idx:02d}/{iterations:02d}] "
            f"v={pre_solution.value:+.6f} -> {post_solution.value:+.6f} "
            f"support={j_sup}x{r_sup} pop={len(jammer_pop.ids)}x{len(radar_pop.ids)}",
            flush=True,
        )

    final_matrix = game.matrix(jammer_pop, radar_pop)
    final_solution = solve_zero_sum_game(final_matrix)
    final_jammer_meta = strategy_from_solution(jammer_pop, final_solution.row_strategy)
    final_radar_meta = strategy_from_solution(radar_pop, final_solution.column_strategy)
    final_nash_record = solution_record(final_solution, jammer_pop, radar_pop)
    write_json(output / "final_nash.json", final_nash_record)

    # 1. 开发阶段外部探针（不入池）评估近似可利用度
    j_probe_ckpt = ckpt_dir / "J_PROBE.pt"
    r_probe_ckpt = ckpt_dir / "R_PROBE.pt"
    j_probe_pol, j_probe_report, j_probe_logs = train_team_br_against_meta(
        role="jammer",
        policy_id="J_PROBE",
        opponent_population=PolicyPopulationView(radar_pop, exclude_last=0),
        opponent_meta=final_radar_meta,
        seed=TEAM_JAMMER_PROBE_SEED,
        runtime=runtime,
        device=device,
        checkpoint_path=j_probe_ckpt,
        validation_seeds=probe_seeds,
        progress_family="TEAM_PSRO",
    )
    r_probe_pol, r_probe_report, r_probe_logs = train_team_br_against_meta(
        role="radar",
        policy_id="R_PROBE",
        opponent_population=PolicyPopulationView(jammer_pop, exclude_last=0),
        opponent_meta=final_jammer_meta,
        seed=TEAM_RADAR_PROBE_SEED,
        runtime=runtime,
        device=device,
        checkpoint_path=r_probe_ckpt,
        validation_seeds=probe_seeds,
        progress_family="TEAM_PSRO",
    )
    write_json(logs_dir / "J_PROBE.json", {"policy_id": "J_PROBE", "logs": j_probe_logs})
    write_json(logs_dir / "R_PROBE.json", {"policy_id": "R_PROBE", "logs": r_probe_logs})

    j_probe_eval = evaluate_team_candidate_against_meta(
        role="jammer",
        candidate=j_probe_pol,
        opponent_population=radar_pop,
        opponent_meta=final_radar_meta,
        episode_seeds=probe_seeds,
        deterministic=True,
    )
    r_probe_eval = evaluate_team_candidate_against_meta(
        role="radar",
        candidate=r_probe_pol,
        opponent_population=jammer_pop,
        opponent_meta=final_jammer_meta,
        episode_seeds=probe_seeds,
        deterministic=True,
    )
    eps_jammer = max(0.0, float(j_probe_eval.jammer_mean_return - final_solution.value))
    eps_radar = max(0.0, float(final_solution.value - r_probe_eval.jammer_mean_return))
    eps_total = float(eps_jammer + eps_radar)
    exploitability_payload = {
        "restricted_game_value": float(final_solution.value),
        "probe_episodes": int(probe_audit_episodes),
        "jammer_probe_vs_radar_meta": asdict(j_probe_eval),
        "jammer_meta_vs_radar_probe": asdict(r_probe_eval),
        "epsilon_jammer": float(eps_jammer),
        "epsilon_radar": float(eps_radar),
        "epsilon_total": float(eps_total),
        "jammer_probe": j_probe_report,
        "radar_probe": r_probe_report,
    }
    write_json(output / "exploitability.json", exploitability_payload)

    # 2. 1000 回合开发集受限纳什混合均衡协同战术统计
    print(
        f"[TEAM-PSRO][COOP] evaluating Nash mixture ({len(full_val_seeds)} eps)...",
        flush=True,
    )
    coop_summary = evaluate_team_meta_mixture(
        jammer_population=jammer_pop,
        radar_population=radar_pop,
        jammer_meta=final_jammer_meta,
        radar_meta=final_radar_meta,
        episode_seeds=full_val_seeds,
        deterministic=True,
    )
    coop_payload = {
        "episodes": len(full_val_seeds),
        "seed_range": [int(full_val_seeds[0]), int(full_val_seeds[-1]) + 1],
        "nash_mixture_summary": team_summary_dict(coop_summary),
    }
    write_json(output / "team_cooperation_analysis.json", coop_payload)

    # 3. 最终全量种群交叉对战 CSV（附实时进度打印，避免长时间静默）
    total_pairs = len(jammer_pop.ids) * len(radar_pop.ids)
    crossplay_rows: list[dict[str, object]] = []
    t_cp = time.monotonic()
    pair_idx = 0
    for j_id in jammer_pop.ids:
        for r_id in radar_pop.ids:
            pair_idx += 1
            j_pol = jammer_pop[j_id]
            r_pol = radar_pop[r_id]
            summary = evaluate_team_match(
                j_pol, r_pol, full_val_seeds, deterministic=True  # type: ignore[arg-type]
            )
            crossplay_rows.append(
                {"jammer": j_id, "radar": r_id, **team_summary_dict(summary)}
            )
            if pair_idx == 1 or pair_idx == total_pairs or pair_idx % 10 == 0:
                elapsed = time.monotonic() - t_cp
                eta = elapsed * (total_pairs - pair_idx) / float(pair_idx)
                print(
                    f"[TEAM-PSRO][FINAL-CROSSPLAY] {pair_idx}/{total_pairs} "
                    f"({100.0 * pair_idx / total_pairs:5.1f}%) "
                    f"{j_id} vs {r_id} -> {summary.jammer_mean_return:+.4f} "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )
    write_team_crossplay_csv(output / "final_crossplay_matrix.csv", crossplay_rows)

    manifest: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "iterations": int(iterations),
        "runtime": asdict(runtime),
        "meta_episodes": int(meta_episodes),
        "probe_audit_episodes": int(probe_audit_episodes),
        "full_crossplay_episodes": int(full_crossplay_episodes),
        "final_population": {
            "jammer": list(jammer_pop.ids),
            "radar": list(radar_pop.ids),
        },
        "final_payoff": {
            "jammer_ids": list(jammer_pop.ids),
            "radar_ids": list(radar_pop.ids),
            "matrix": final_matrix.tolist(),
        },
        "final_solution": final_nash_record,
        "checkpoints": checkpoints,
        "exploitability": {
            "epsilon_jammer": float(eps_jammer),
            "epsilon_radar": float(eps_radar),
            "epsilon_total": float(eps_total),
        },
        "cooperation_summary": {
            "jammer_mean_return": coop_summary.jammer_mean_return,
            "success_rate": coop_summary.success_rate,
            "mean_episode_length": coop_summary.mean_episode_length,
            "mean_resource_used": coop_summary.mean_resource_used,
            "focus_hetero_rate": coop_summary.focus_hetero_rate,
            "focus_homo_rate": coop_summary.focus_homo_rate,
            "split_target_rate": coop_summary.split_target_rate,
            "single_active_rate": coop_summary.single_active_rate,
            "both_no_jam_rate": coop_summary.both_no_jam_rate,
            "radar_hetero_eccm_rate": coop_summary.radar_hetero_eccm_rate,
            "radar_homo_eccm_rate": coop_summary.radar_homo_eccm_rate,
            "mean_cue_strength": coop_summary.mean_cue_strength,
        },
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    write_json(output / "manifest.json", manifest)
    _write_sha256sums(output)

    print(
        f"[TEAM-PSRO] complete value={final_solution.value:+.6f} "
        f"epsilon_total={eps_total:.6f} elapsed={manifest['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2v2 组网雷达团队零和博弈双侧 CTDE MAPPO-PSRO 主循环"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="快速 CPU 1 轮 smoke 调试")
    mode.add_argument("--canonical", action="store_true", help="正式 12 轮全量预算运行")
    parser.add_argument("--device", type=str, default=DEVICE, help="训练设备（cpu | cuda）")
    parser.add_argument(
        "--initial-checkpoint-dir",
        type=Path,
        default=Path("local_runs/formal/team_radar_game/team_selfplay/checkpoints"),
        help="Phase-2 2v2 交替自博弈检查点目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("local_runs/formal/team_radar_game/team_psro"),
        help="结果输出目录",
    )
    parser.add_argument("--iterations", type=int, default=None, help="PSRO 迭代轮数（默认 12）")
    parser.add_argument("--total-steps", type=int, default=None, help="覆盖每轮 BR 训练步数")
    parser.add_argument("--meta-episodes", type=int, default=None, help="覆盖经验矩阵每格回合数")
    return parser.parse_args(
        resolve_cli_argv(
            argv,
            default_args=_default_cli_args(),
            script_name="team_psro.py",
            mode=RUN_MODE,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.smoke:
        smoke_runtime = TeamSelfPlayRuntime(
            total_steps=int(args.total_steps or 128),
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=4,
            update_epochs=2,
            minibatch_size=32,
        )
        phase2_dir = args.output / "smoke_phase2_source"
        run_team_selfplay(
            output=phase2_dir,
            device=device,
            runtime=smoke_runtime,
            stage_seeds=(("jammer", 1, 101001), ("radar", 1, 102001)),
            crossplay_episodes=4,
        )
        run_team_psro(
            initial_checkpoint_dir=phase2_dir / "checkpoints",
            output=args.output,
            device=device,
            iterations=int(args.iterations or 1),
            runtime=smoke_runtime,
            meta_episodes=int(args.meta_episodes or 4),
            probe_audit_episodes=4,
            full_crossplay_episodes=4,
            initial_jammer_ids=("J1",),
            initial_radar_ids=("R1",),
        )
        return

    runtime = TeamSelfPlayRuntime(
        total_steps=int(args.total_steps or TEAM_GAME_TOTAL_STEPS),
    )
    run_team_psro(
        initial_checkpoint_dir=args.initial_checkpoint_dir,
        output=args.output,
        device=device,
        iterations=int(args.iterations or 12),
        runtime=runtime,
        meta_episodes=int(args.meta_episodes or TEAM_GAME_META_EPISODES),
    )


if __name__ == "__main__":
    main()

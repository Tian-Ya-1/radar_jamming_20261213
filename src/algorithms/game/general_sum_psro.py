"""拓展研究：1v1 一般和（非零和）雷达干扰博弈 PPO-PSRO（支持 α-Rank / CCE-LP / Regret Matching）。

在第 7 章单雷达博弈基础上完全零侵入构建：
- **环境**：``GeneralSumRadarGameEnv``（蓝方保留第 7 章回报，红方拥有独立防空 + LPI 隐蔽代价）；
- **双支付矩阵**：同时维护蓝方经验矩阵 ``M_J`` 与红方经验矩阵 ``M_R``（``M_J + M_R != 0``）；
- **可切换一般和元求解器**：
  - ``--meta-solver alpha_rank``：DeepMind α-Rank 费米演化平稳分布；
  - ``--meta-solver cce_lp``：精确线性规划求解最大社会福利粗相关均衡（Max-Welfare CCE）；
  - ``--meta-solver cce_rm``：Hart & Mas-Colell 无悔学习（Regret Matching）逼近 CCE；
- **独立闭环遗憾审计**：扩充结束后，在同一最终双矩阵上横向对比三种元求解器，并训练全新双边外部探针
  ``J_PROBE_FINAL / R_PROBE_FINAL`` 在隔离种子区间（``4_120_000..4_121_000``）测算真实外部遗憾。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/general_sum_psro.py
正式运行（α-Rank 与 CCE-LP 可分别指定）：
    python src/algorithms/game/general_sum_psro.py --canonical --meta-solver alpha_rank --device cuda
    python src/algorithms/game/general_sum_psro.py --canonical --meta-solver cce_lp --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, GeneralSumRadarGameEnv

from algorithms.agents.general_sum_game import (
    CCEObjective,
    GeneralSumSolution,
    MetaSolverName,
    solve_general_sum_game,
)
from algorithms.agents.ppo import PPOAgent, RolloutBatch, compute_gae
from algorithms.common.budgets import (
    GAME_SELFPLAY_EVALUATION_INTERVAL,
    GAME_SELFPLAY_TOTAL_STEPS,
)
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import GENERAL_SUM_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import file_sha256, write_csv, write_json
from algorithms.game.population import MetaStrategy, PolicyPopulation, PolicyPopulationView
from algorithms.game.selfplay import (
    JAMMER_ACTION_DIM,
    RADAR_ACTION_DIM,
    FixedNormalRadarPolicy,
    FrozenPolicy,
    FrozenPPOPolicy,
    Role,
    SelfPlayRuntime,
    _better_own_return,
    frozen_policy_from_checkpoint,
    save_selfplay_checkpoint,
    selfplay_ppo_config,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"        # "smoke"（快速调试 -> local_runs/debug/general_sum_psro）| "formal"（正式 8 轮 -> local_runs/formal/general_sum_game/<solver>）
META_SOLVER: MetaSolverName = "alpha_rank"  # "alpha_rank" | "cce_lp" | "cce_rm"
ALPHA_RANK_ALPHA = 50.0   # α-Rank 选择强度参数 α
DEVICE = "cpu"            # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "general_sum_radar_psro_v0.1"
ENVIRONMENT_ID = GENERAL_SUM_RADAR_GAME_ENV_ID
SCENARIO_NAME = "thesis_mdp"

# 与 1v1(1_xxx_xxx) / 2v1(2_xxx_xxx) / 2v2(3_xxx_xxx) 完全隔离的 4_xxx_xxx 种子分区
GS_TRAIN_START = 4_000_000
GS_TRAIN_STOP = 4_100_000
GS_VAL_CHECKPOINT_START = 4_100_000
GS_VAL_CHECKPOINT_STOP = 4_100_200
GS_META_GAME_START = 4_100_200
GS_META_GAME_STOP = 4_100_600  # 默认 400 回合/格，1v1 推理极快且方差低
GS_AUDIT_START = 4_120_000
GS_AUDIT_STOP = 4_121_000

GS_INIT_SEEDS: tuple[int, int] = (111001, 112001)  # J1, R1
GS_PSRO_ITERATION_SEEDS: tuple[tuple[int, int], ...] = (
    (113101, 114101),
    (113102, 114102),
    (113103, 114103),
    (113104, 114104),
    (113105, 114105),
    (113106, 114106),
    (113107, 114107),
    (113108, 114108),
)
GS_JAMMER_PROBE_SEED = 115999
GS_RADAR_PROBE_SEED = 116999


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="general_sum_psro.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--meta-solver",
            META_SOLVER,
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / f"general_sum_psro_{META_SOLVER}"),
        )
    return (
        "--canonical",
        "--meta-solver",
        META_SOLVER,
        "--device",
        DEVICE,
        "--output",
        f"local_runs/formal/general_sum_game/{META_SOLVER}",
    )


@dataclass(frozen=True)
class GeneralSumMatchSummary:
    """一般和 1v1 对战汇总：同时记录双边独立回报、社会福利与红方 LPI 节能率。"""

    jammer_mean_return: float
    radar_mean_return: float
    social_welfare: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    mean_radar_lpi_cost: float
    jammer_no_jam_rate: float
    radar_normal_lpi_rate: float
    jammer_action_frequencies: dict[str, float]
    radar_action_frequencies: dict[str, float]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng(base_seed: int, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{salt}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _training_seed(seed: int, episode_index: int) -> int:
    span = GS_TRAIN_STOP - GS_TRAIN_START
    offset = (int(seed) * 1_009 + int(episode_index) * 9_173) % span
    return GS_TRAIN_START + offset


def _make_env() -> FlatObservationWrapper:
    return FlatObservationWrapper(GeneralSumRadarGameEnv(SCENARIO_NAME))


def _normalize_counts(counts: Mapping[str, int], total: int) -> dict[str, float]:
    denom = float(max(total, 1))
    return {key: float(val) / denom for key, val in sorted(counts.items())}


def evaluate_general_sum_match(
    jammer_policy: FrozenPolicy,
    radar_policy: FrozenPolicy,
    episode_seeds: Iterable[int],
    *,
    deterministic: bool = True,
) -> GeneralSumMatchSummary:
    """在一般和环境中评测一对冻结策略的双边独立收益与 LPI 节能指标。"""

    env = _make_env()
    j_rets: list[float] = []
    r_rets: list[float] = []
    welfares: list[float] = []
    succs: list[float] = []
    lengths: list[int] = []
    res_used: list[float] = []
    lpi_costs: list[float] = []
    j_counts: dict[str, int] = {}
    r_counts: dict[str, int] = {}
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        obs, _ = env.reset(seed=seed_int)
        j_rng = _rng(seed_int, f"gs_eval_j:{jammer_policy.policy_id}")
        r_rng = _rng(seed_int, f"gs_eval_r:{radar_policy.policy_id}")
        done = False
        ep_j = 0.0
        ep_r = 0.0
        ep_res = 0.0
        ep_lpi = 0.0
        ep_len = 0
        terminated = False

        while not done:
            j_act = jammer_policy.act(obs, j_rng, deterministic=deterministic)
            r_act = radar_policy.act(obs, r_rng, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step((j_act, r_act))
            done = bool(terminated or truncated)
            ep_j += float(info["jammer_reward"])
            ep_r += float(info["radar_reward"])
            ep_res += float(info["resource_used"])
            ep_lpi += float(info["radar_lpi_cost"])
            ep_len += 1
            total_steps += 1
            ja = str(info["jammer_action"])
            ra = str(info["radar_action"])
            j_counts[ja] = j_counts.get(ja, 0) + 1
            r_counts[ra] = r_counts.get(ra, 0) + 1

        j_rets.append(ep_j)
        r_rets.append(ep_r)
        welfares.append(ep_j + ep_r)
        succs.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        res_used.append(ep_res)
        lpi_costs.append(ep_lpi)

    j_freqs = _normalize_counts(j_counts, total_steps)
    r_freqs = _normalize_counts(r_counts, total_steps)
    return GeneralSumMatchSummary(
        jammer_mean_return=float(np.mean(j_rets)),
        radar_mean_return=float(np.mean(r_rets)),
        social_welfare=float(np.mean(welfares)),
        success_rate=float(np.mean(succs)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(res_used)),
        mean_radar_lpi_cost=float(np.mean(lpi_costs)),
        jammer_no_jam_rate=float(j_freqs.get("NO_JAM", 0.0)),
        radar_normal_lpi_rate=float(r_freqs.get("NORMAL", 0.0)),
        jammer_action_frequencies=j_freqs,
        radar_action_frequencies=r_freqs,
    )


def evaluate_general_sum_candidate_against_meta(
    *,
    role: Role,
    candidate: FrozenPolicy,
    opponent_population: PolicyPopulation,
    opponent_meta: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    deterministic: bool = True,
) -> GeneralSumMatchSummary:
    """在一般和环境中评估单个候选策略对抗对手边际混合元策略的表现。"""

    env = _make_env()
    j_rets: list[float] = []
    r_rets: list[float] = []
    welfares: list[float] = []
    succs: list[float] = []
    lengths: list[int] = []
    res_used: list[float] = []
    lpi_costs: list[float] = []
    j_counts: dict[str, int] = {}
    r_counts: dict[str, int] = {}
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        opp_id = opponent_meta.sample_id(
            _rng(seed_int, f"gs_meta_opp:{candidate.policy_id}:{role}")
        )
        opponent = opponent_population[opp_id]
        obs, _ = env.reset(seed=seed_int)
        c_rng = _rng(seed_int, f"gs_cand:{candidate.policy_id}")
        o_rng = _rng(seed_int, f"gs_opp:{opp_id}")
        done = False
        ep_j = 0.0
        ep_r = 0.0
        ep_res = 0.0
        ep_lpi = 0.0
        ep_len = 0
        terminated = False

        while not done:
            if role == "jammer":
                j_act = candidate.act(obs, c_rng, deterministic=deterministic)
                r_act = opponent.act(obs, o_rng, deterministic=deterministic)
            else:
                j_act = opponent.act(obs, o_rng, deterministic=deterministic)
                r_act = candidate.act(obs, c_rng, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step((j_act, r_act))
            done = bool(terminated or truncated)
            ep_j += float(info["jammer_reward"])
            ep_r += float(info["radar_reward"])
            ep_res += float(info["resource_used"])
            ep_lpi += float(info["radar_lpi_cost"])
            ep_len += 1
            total_steps += 1
            ja = str(info["jammer_action"])
            ra = str(info["radar_action"])
            j_counts[ja] = j_counts.get(ja, 0) + 1
            r_counts[ra] = r_counts.get(ra, 0) + 1

        j_rets.append(ep_j)
        r_rets.append(ep_r)
        welfares.append(ep_j + ep_r)
        succs.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        res_used.append(ep_res)
        lpi_costs.append(ep_lpi)

    j_freqs = _normalize_counts(j_counts, total_steps)
    r_freqs = _normalize_counts(r_counts, total_steps)
    return GeneralSumMatchSummary(
        jammer_mean_return=float(np.mean(j_rets)),
        radar_mean_return=float(np.mean(r_rets)),
        social_welfare=float(np.mean(welfares)),
        success_rate=float(np.mean(succs)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(res_used)),
        mean_radar_lpi_cost=float(np.mean(lpi_costs)),
        jammer_no_jam_rate=float(j_freqs.get("NO_JAM", 0.0)),
        radar_normal_lpi_rate=float(r_freqs.get("NORMAL", 0.0)),
        jammer_action_frequencies=j_freqs,
        radar_action_frequencies=r_freqs,
    )


def evaluate_general_sum_joint_distribution(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    joint_distribution: np.ndarray,
    episode_seeds: Sequence[int] | range,
    deterministic: bool = True,
) -> GeneralSumMatchSummary:
    """按一般和联合均衡分布 ``σ(i, j)``（支持相关性采样）评测双边表现与 LPI 节能率。"""

    env = _make_env()
    probs = np.asarray(joint_distribution, dtype=np.float64).reshape(-1)
    probs = np.maximum(probs, 0.0)
    probs /= float(probs.sum())
    n_cols = len(radar_population.ids)

    j_rets: list[float] = []
    r_rets: list[float] = []
    welfares: list[float] = []
    succs: list[float] = []
    lengths: list[int] = []
    res_used: list[float] = []
    lpi_costs: list[float] = []
    j_counts: dict[str, int] = {}
    r_counts: dict[str, int] = {}
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        flat_idx = int(_rng(seed_int, "gs_joint").choice(len(probs), p=probs))
        i_idx, j_idx = divmod(flat_idx, n_cols)
        j_id = jammer_population.ids[i_idx]
        r_id = radar_population.ids[j_idx]
        j_pol = jammer_population[j_id]
        r_pol = radar_population[r_id]

        obs, _ = env.reset(seed=seed_int)
        j_rng = _rng(seed_int, f"gs_joint_j:{j_id}")
        r_rng = _rng(seed_int, f"gs_joint_r:{r_id}")
        done = False
        ep_j = 0.0
        ep_r = 0.0
        ep_res = 0.0
        ep_lpi = 0.0
        ep_len = 0
        terminated = False

        while not done:
            j_act = j_pol.act(obs, j_rng, deterministic=deterministic)
            r_act = r_pol.act(obs, r_rng, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step((j_act, r_act))
            done = bool(terminated or truncated)
            ep_j += float(info["jammer_reward"])
            ep_r += float(info["radar_reward"])
            ep_res += float(info["resource_used"])
            ep_lpi += float(info["radar_lpi_cost"])
            ep_len += 1
            total_steps += 1
            ja = str(info["jammer_action"])
            ra = str(info["radar_action"])
            j_counts[ja] = j_counts.get(ja, 0) + 1
            r_counts[ra] = r_counts.get(ra, 0) + 1

        j_rets.append(ep_j)
        r_rets.append(ep_r)
        welfares.append(ep_j + ep_r)
        succs.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        res_used.append(ep_res)
        lpi_costs.append(ep_lpi)

    j_freqs = _normalize_counts(j_counts, total_steps)
    r_freqs = _normalize_counts(r_counts, total_steps)
    return GeneralSumMatchSummary(
        jammer_mean_return=float(np.mean(j_rets)),
        radar_mean_return=float(np.mean(r_rets)),
        social_welfare=float(np.mean(welfares)),
        success_rate=float(np.mean(succs)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(res_used)),
        mean_radar_lpi_cost=float(np.mean(lpi_costs)),
        jammer_no_jam_rate=float(j_freqs.get("NO_JAM", 0.0)),
        radar_normal_lpi_rate=float(r_freqs.get("NORMAL", 0.0)),
        jammer_action_frequencies=j_freqs,
        radar_action_frequencies=r_freqs,
    )


class BimatrixEmpiricalGame:
    """一般和双支付矩阵增量缓存：同时维护 ``M_J``、``M_R`` 与对局明细摘要。"""

    def __init__(self) -> None:
        self._cells: dict[tuple[str, str], GeneralSumMatchSummary] = {}

    def set_cell(
        self, jammer_id: str, radar_id: str, summary: GeneralSumMatchSummary
    ) -> None:
        self._cells[(str(jammer_id), str(radar_id))] = summary

    def get_cell(
        self, jammer_id: str, radar_id: str
    ) -> GeneralSumMatchSummary | None:
        return self._cells.get((str(jammer_id), str(radar_id)))

    def matrices(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
    ) -> tuple[np.ndarray, np.ndarray]:
        rows_j: list[list[float]] = []
        rows_r: list[list[float]] = []
        for j_id in jammer_population.ids:
            rj: list[float] = []
            rr: list[float] = []
            for r_id in radar_population.ids:
                cell = self.get_cell(j_id, r_id)
                if cell is None:
                    raise ValueError(f"missing bimatrix cell {j_id} vs {r_id}")
                rj.append(cell.jammer_mean_return)
                rr.append(cell.radar_mean_return)
            rows_j.append(rj)
            rows_r.append(rr)
        return np.asarray(rows_j, dtype=np.float64), np.asarray(
            rows_r, dtype=np.float64
        )

    def complete(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
        episode_seeds: Sequence[int] | range,
        *,
        progress_label: str = "BIMATRIX",
    ) -> int:
        missing = [
            (j_id, r_id)
            for j_id in jammer_population.ids
            for r_id in radar_population.ids
            if self.get_cell(j_id, r_id) is None
        ]
        total = len(missing)
        if total == 0:
            return 0
        t0 = time.monotonic()
        for idx, (j_id, r_id) in enumerate(missing, start=1):
            summary = evaluate_general_sum_match(
                jammer_population[j_id],
                radar_population[r_id],
                episode_seeds,
                deterministic=True,
            )
            self.set_cell(j_id, r_id, summary)
            if idx == 1 or idx == total or idx % max(1, min(8, total // 3 or 1)) == 0:
                print(
                    f"[GS-PSRO][{progress_label}] {idx}/{total} "
                    f"{j_id} vs {r_id} -> J={summary.jammer_mean_return:+.4f} "
                    f"R={summary.radar_mean_return:+.4f} "
                    f"W={summary.social_welfare:+.4f} "
                    f"LPI_norm={summary.radar_normal_lpi_rate:.2f} "
                    f"elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        return total


def train_general_sum_br(
    *,
    role: Role,
    policy_id: str,
    opponent_population: PolicyPopulation,
    opponent_meta: MetaStrategy,
    seed: int,
    runtime: SelfPlayRuntime,
    device: torch.device,
    checkpoint_path: Path,
    progress_family: str = "GS_PSRO",
) -> tuple[FrozenPolicy, dict[str, object]]:
    """在一般和环境中对抗对手边际混合元策略，从零训练自身独立收益最大化的 PPO BR。"""

    _seed_all(seed)
    config = selfplay_ppo_config(runtime)
    env = _make_env()
    obs_dim = int(env.observation_space.shape[0])  # type: ignore[index]
    act_dim = JAMMER_ACTION_DIM if role == "jammer" else RADAR_ACTION_DIM
    agent = PPOAgent(
        observation_dim=obs_dim, action_dim=act_dim, config=config, device=device
    )

    act_rng = _rng(seed, f"gs_act:{policy_id}")
    opp_meta_rng = _rng(seed, f"gs_opp_meta:{policy_id}")
    opp_act_rng = _rng(seed, f"gs_opp_act:{policy_id}")
    mb_rng = _rng(seed, f"gs_mb:{policy_id}")
    val_seeds = range(
        GS_VAL_CHECKPOINT_START, GS_VAL_CHECKPOINT_START + runtime.validation_episodes
    )

    episode_index = 0
    observation, _ = env.reset(seed=_training_seed(seed, episode_index))
    episode_index += 1
    current_opp = opponent_population[opponent_meta.sample_id(opp_meta_rng)]

    logs: list[dict[str, object]] = []
    selection_history: list[dict[str, object]] = []
    best_step = 0
    best_own_return = float("-inf")
    best_eval: GeneralSumMatchSummary | None = None

    steps_done = 0
    next_eval_step = runtime.evaluation_interval

    while steps_done < runtime.total_steps:
        rollout_len = min(runtime.rollout_steps, runtime.total_steps - steps_done)
        obs_buf = np.empty((rollout_len, obs_dim), dtype=np.float32)
        act_buf = np.empty(rollout_len, dtype=np.int64)
        lp_buf = np.empty(rollout_len, dtype=np.float32)
        rew_buf = np.empty(rollout_len, dtype=np.float32)
        val_buf = np.empty(rollout_len, dtype=np.float32)
        done_buf = np.empty(rollout_len, dtype=np.float32)

        for t in range(rollout_len):
            own_act, lp, val = agent.act(
                observation, act_rng, deterministic=False
            )
            opp_act = current_opp.act(observation, opp_act_rng, deterministic=False)
            joint_pair = (own_act, opp_act) if role == "jammer" else (opp_act, own_act)

            next_obs, _, terminated, truncated, info = env.step(joint_pair)
            done = bool(terminated or truncated)
            # 关键：一般和下双方各自优化自己的独立奖励（不再是 -jammer_reward）
            own_reward = float(
                info["jammer_reward"] if role == "jammer" else info["radar_reward"]
            )

            obs_buf[t] = observation
            act_buf[t] = own_act
            lp_buf[t] = lp
            rew_buf[t] = own_reward
            val_buf[t] = val
            done_buf[t] = 1.0 if done else 0.0

            observation = next_obs
            steps_done += 1
            if done:
                observation, _ = env.reset(seed=_training_seed(seed, episode_index))
                episode_index += 1
                current_opp = opponent_population[opponent_meta.sample_id(opp_meta_rng)]

        next_value = 0.0 if done_buf[-1] > 0.5 else agent.value(observation)
        advantages, returns = compute_gae(
            rew_buf,
            val_buf,
            done_buf,
            next_value=next_value,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        progress = min(float(steps_done) / float(runtime.total_steps), 1.0)
        agent.anneal_learning_rate(progress)
        update_metrics = agent.update(
            RolloutBatch(
                observations=obs_buf,
                actions=act_buf,
                log_probs=lp_buf,
                advantages=advantages,
                returns=returns,
            ),
            mb_rng,
        )
        logs.append({"record_type": "update", "step": int(steps_done), **update_metrics})

        if steps_done >= next_eval_step or steps_done >= runtime.total_steps:
            candidate = FrozenPPOPolicy(policy_id, role, agent)
            summary = evaluate_general_sum_candidate_against_meta(
                role=role,
                candidate=candidate,
                opponent_population=opponent_population,
                opponent_meta=opponent_meta,
                episode_seeds=val_seeds,
                deterministic=True,
            )
            own_ret = (
                summary.jammer_mean_return
                if role == "jammer"
                else summary.radar_mean_return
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
                    mean_return=own_ret,
                    success_rate=summary.success_rate,
                    train_metrics=val_metrics,
                )
            )
            selection_history.append(
                {
                    "step": int(steps_done),
                    "own_mean_return": float(own_ret),
                    "jammer_mean_return": float(summary.jammer_mean_return),
                    "radar_mean_return": float(summary.radar_mean_return),
                    "social_welfare": float(summary.social_welfare),
                    "radar_normal_lpi_rate": float(summary.radar_normal_lpi_rate),
                }
            )
            incumbent = None if best_eval is None else (best_own_return, best_step)
            if _better_own_return((float(own_ret), int(steps_done)), incumbent):
                best_own_return = float(own_ret)
                best_step = int(steps_done)
                best_eval = summary
                save_selfplay_checkpoint(
                    checkpoint_path,
                    agent=agent,
                    metadata={
                        "policy_id": policy_id,
                        "role": role,
                        "seed": int(seed),
                        "environment_id": ENVIRONMENT_ID,
                        "protocol_id": PROTOCOL_ID,
                        "selected_step": int(best_step),
                        "selected_own_return": float(best_own_return),
                        "opponent_meta": opponent_meta.as_dict(),
                    },
                )
            while next_eval_step <= steps_done:
                next_eval_step += runtime.evaluation_interval

    assert best_eval is not None
    selected = frozen_policy_from_checkpoint(
        checkpoint_path, policy_id=policy_id, role=role, device=device
    )
    report = {
        "policy_id": policy_id,
        "role": role,
        "seed": int(seed),
        "selected_step": int(best_step),
        "selected_own_return": float(best_own_return),
        "selected_validation": asdict(best_eval),
        "selection_history": selection_history,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
    }
    return selected, report


def _solution_to_dict(
    sol: GeneralSumSolution,
    jammer_ids: Sequence[str],
    radar_ids: Sequence[str],
) -> dict[str, object]:
    return {
        "solver": sol.solver,
        "row_value": float(sol.row_value),
        "column_value": float(sol.column_value),
        "social_welfare": float(sol.social_welfare),
        "row_external_regret": float(sol.row_external_regret),
        "column_external_regret": float(sol.column_external_regret),
        "total_external_regret": float(sol.total_external_regret),
        "row_support_size": sol.row_support_size,
        "column_support_size": sol.column_support_size,
        "jammer_meta": {
            jid: float(w) for jid, w in zip(jammer_ids, sol.row_strategy, strict=True)
        },
        "radar_meta": {
            rid: float(w)
            for rid, w in zip(radar_ids, sol.column_strategy, strict=True)
        },
        "joint_distribution": sol.joint_distribution.tolist(),
        "diagnostics": dict(sol.diagnostics),
    }


def run_general_sum_psro(
    *,
    output: Path,
    device: torch.device,
    meta_solver: MetaSolverName = "alpha_rank",
    alpha: float = ALPHA_RANK_ALPHA,
    cce_objective: CCEObjective = "max_welfare",
    iterations: int = 8,
    runtime: SelfPlayRuntime | None = None,
    meta_episodes: int = 400,
    audit_episodes: int = 1_000,
) -> dict[str, object]:
    """执行 1v1 一般和雷达博弈的完整自包含 PPO-PSRO（初始化 + 扩充 + 三求解器对比 + 外部遗憾审计）。"""

    if not 1 <= int(iterations) <= len(GS_PSRO_ITERATION_SEEDS):
        raise ValueError(
            f"iterations must be in [1, {len(GS_PSRO_ITERATION_SEEDS)}], got {iterations}"
        )

    t0 = time.monotonic()
    runtime = runtime or SelfPlayRuntime()
    output = output.resolve()
    ckpt_dir = output / "checkpoints"
    iter_dir = output / "iterations"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    iter_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[GS-PSRO] start solver={meta_solver} iterations={iterations} "
        f"steps={runtime.total_steps} meta_eps={meta_episodes} device={device}",
        flush=True,
    )

    jammer_pop = PolicyPopulation("jammer")
    radar_pop = PolicyPopulation("radar")
    radar_pop.add(FixedNormalRadarPolicy())
    checkpoints: dict[str, str] = {}

    # 1. 自包含热启动：J1 对抗 R0:NORMAL，R1 对抗 J1
    j1_ckpt = ckpt_dir / "J1.pt"
    j1_pol, j1_rep = train_general_sum_br(
        role="jammer",
        policy_id="J1",
        opponent_population=PolicyPopulationView(radar_pop, exclude_last=0),
        opponent_meta=MetaStrategy(("R0:NORMAL",), np.asarray([1.0])),
        seed=GS_INIT_SEEDS[0],
        runtime=runtime,
        device=device,
        checkpoint_path=j1_ckpt,
        progress_family="GS_INIT",
    )
    jammer_pop.add(j1_pol)
    checkpoints["J1"] = str(j1_ckpt)

    r1_ckpt = ckpt_dir / "R1.pt"
    r1_pol, r1_rep = train_general_sum_br(
        role="radar",
        policy_id="R1",
        opponent_population=PolicyPopulationView(jammer_pop, exclude_last=0),
        opponent_meta=MetaStrategy(("J1",), np.asarray([1.0])),
        seed=GS_INIT_SEEDS[1],
        runtime=runtime,
        device=device,
        checkpoint_path=r1_ckpt,
        progress_family="GS_INIT",
    )
    radar_pop.add(r1_pol)
    checkpoints["R1"] = str(r1_ckpt)

    meta_seeds = range(GS_META_GAME_START, GS_META_GAME_START + int(meta_episodes))
    audit_seeds = range(GS_AUDIT_START, GS_AUDIT_START + int(audit_episodes))

    game = BimatrixEmpiricalGame()
    game.complete(jammer_pop, radar_pop, meta_seeds, progress_label="INIT_BIMATRIX")

    # 2. PSRO 迭代扩充主循环
    trajectory: list[dict[str, object]] = []
    for iter_idx in range(1, int(iterations) + 1):
        j_seed, r_seed = GS_PSRO_ITERATION_SEEDS[iter_idx - 1]
        m_j, m_r = game.matrices(jammer_pop, radar_pop)
        pre_sol = solve_general_sum_game(
            m_j,
            m_r,
            solver=meta_solver,
            alpha=alpha,
            cce_objective=cce_objective,
        )
        pre_j_meta = MetaStrategy(jammer_pop.ids, pre_sol.row_strategy)
        pre_r_meta = MetaStrategy(radar_pop.ids, pre_sol.column_strategy)
        frozen_j_view = PolicyPopulationView(jammer_pop, exclude_last=0)
        frozen_r_view = PolicyPopulationView(radar_pop, exclude_last=0)

        pj_id = f"PJ{iter_idx}"
        pr_id = f"PR{iter_idx}"
        pj_ckpt = ckpt_dir / f"{pj_id}.pt"
        pr_ckpt = ckpt_dir / f"{pr_id}.pt"

        pj_pol, pj_rep = train_general_sum_br(
            role="jammer",
            policy_id=pj_id,
            opponent_population=frozen_r_view,
            opponent_meta=pre_r_meta,
            seed=j_seed,
            runtime=runtime,
            device=device,
            checkpoint_path=pj_ckpt,
            progress_family="GS_PSRO",
        )
        pr_pol, pr_rep = train_general_sum_br(
            role="radar",
            policy_id=pr_id,
            opponent_population=frozen_j_view,
            opponent_meta=pre_j_meta,
            seed=r_seed,
            runtime=runtime,
            device=device,
            checkpoint_path=pr_ckpt,
            progress_family="GS_PSRO",
        )

        jammer_pop.add(pj_pol)
        radar_pop.add(pr_pol)
        checkpoints[pj_id] = str(pj_ckpt)
        checkpoints[pr_id] = str(pr_ckpt)

        game.complete(
            jammer_pop,
            radar_pop,
            meta_seeds,
            progress_label=f"ITER{iter_idx}_BIMATRIX",
        )
        post_mj, post_mr = game.matrices(jammer_pop, radar_pop)
        post_sol = solve_general_sum_game(
            post_mj,
            post_mr,
            solver=meta_solver,
            alpha=alpha,
            cce_objective=cce_objective,
        )

        # 计算该轮联合分布下的红方 LPI NORMAL 节能率期望
        lpi_mat = np.asarray(
            [
                [game.get_cell(jid, rid).radar_normal_lpi_rate for rid in radar_pop.ids]  # type: ignore[union-attr]
                for jid in jammer_pop.ids
            ],
            dtype=np.float64,
        )
        expected_lpi_normal = float(np.sum(post_sol.joint_distribution * lpi_mat))

        iter_payload = {
            "iteration": int(iter_idx),
            "pre_solution": _solution_to_dict(pre_sol, frozen_j_view.ids, frozen_r_view.ids),
            "post_solution": _solution_to_dict(post_sol, jammer_pop.ids, radar_pop.ids),
            "expected_radar_normal_lpi_rate": expected_lpi_normal,
            "jammer_br": pj_rep,
            "radar_br": pr_rep,
        }
        write_json(iter_dir / f"iteration_{iter_idx}.json", iter_payload)
        trajectory.append(
            {
                "iteration": int(iter_idx),
                "row_value": float(post_sol.row_value),
                "column_value": float(post_sol.column_value),
                "social_welfare": float(post_sol.social_welfare),
                "row_external_regret": float(post_sol.row_external_regret),
                "column_external_regret": float(post_sol.column_external_regret),
                "row_support_size": post_sol.row_support_size,
                "column_support_size": post_sol.column_support_size,
                "expected_radar_normal_lpi_rate": expected_lpi_normal,
            }
        )
        print(
            f"[GS-PSRO][ITER {iter_idx:02d}/{iterations:02d}] "
            f"J={post_sol.row_value:+.4f} R={post_sol.column_value:+.4f} "
            f"W={post_sol.social_welfare:+.4f} LPI_norm={expected_lpi_normal:.3f} "
            f"sup={post_sol.row_support_size}x{post_sol.column_support_size}",
            flush=True,
        )

    # 3. 最终双矩阵上横向对比三种一般和元求解器（α-Rank / CCE-LP / Regret Matching）
    final_mj, final_mr = game.matrices(jammer_pop, radar_pop)
    final_sol = solve_general_sum_game(
        final_mj,
        final_mr,
        solver=meta_solver,
        alpha=alpha,
        cce_objective=cce_objective,
    )
    solver_comparison: dict[str, object] = {}
    for s_name in ("alpha_rank", "cce_lp", "cce_rm"):
        s_sol = solve_general_sum_game(
            final_mj,
            final_mr,
            solver=s_name,  # type: ignore[arg-type]
            alpha=alpha,
            cce_objective=cce_objective,
        )
        solver_comparison[s_name] = _solution_to_dict(
            s_sol, jammer_pop.ids, radar_pop.ids
        )
    write_json(
        output / "solver_comparison.json",
        {
            "primary_solver": meta_solver,
            "jammer_ids": list(jammer_pop.ids),
            "radar_ids": list(radar_pop.ids),
            "solvers": solver_comparison,
        },
    )

    # 导出完整双矩阵 CSV（供绘图与复盘）
    bimatrix_rows: list[dict[str, object]] = []
    for j_id in jammer_pop.ids:
        for r_id in radar_pop.ids:
            cell = game.get_cell(j_id, r_id)
            assert cell is not None
            bimatrix_rows.append(
                {
                    "jammer": j_id,
                    "radar": r_id,
                    "jammer_mean_return": cell.jammer_mean_return,
                    "radar_mean_return": cell.radar_mean_return,
                    "social_welfare": cell.social_welfare,
                    "success_rate": cell.success_rate,
                    "mean_episode_length": cell.mean_episode_length,
                    "mean_resource_used": cell.mean_resource_used,
                    "mean_radar_lpi_cost": cell.mean_radar_lpi_cost,
                    "jammer_no_jam_rate": cell.jammer_no_jam_rate,
                    "radar_normal_lpi_rate": cell.radar_normal_lpi_rate,
                }
            )
    write_csv(output / "bimatrix_crossplay.csv", bimatrix_rows)

    # 4. 独立外部遗憾审计（隔离审计种子 4_120_000..）
    final_j_meta = MetaStrategy(jammer_pop.ids, final_sol.row_strategy)
    final_r_meta = MetaStrategy(radar_pop.ids, final_sol.column_strategy)
    joint_audit = evaluate_general_sum_joint_distribution(
        jammer_population=jammer_pop,
        radar_population=radar_pop,
        joint_distribution=final_sol.joint_distribution,
        episode_seeds=audit_seeds,
        deterministic=True,
    )
    j_probe_pol, j_probe_rep = train_general_sum_br(
        role="jammer",
        policy_id="J_PROBE_FINAL",
        opponent_population=PolicyPopulationView(radar_pop, exclude_last=0),
        opponent_meta=final_r_meta,
        seed=GS_JAMMER_PROBE_SEED,
        runtime=runtime,
        device=device,
        checkpoint_path=ckpt_dir / "J_PROBE_FINAL.pt",
        progress_family="GS_AUDIT",
    )
    r_probe_pol, r_probe_rep = train_general_sum_br(
        role="radar",
        policy_id="R_PROBE_FINAL",
        opponent_population=PolicyPopulationView(jammer_pop, exclude_last=0),
        opponent_meta=final_j_meta,
        seed=GS_RADAR_PROBE_SEED,
        runtime=runtime,
        device=device,
        checkpoint_path=ckpt_dir / "R_PROBE_FINAL.pt",
        progress_family="GS_AUDIT",
    )
    j_probe_eval = evaluate_general_sum_candidate_against_meta(
        role="jammer",
        candidate=j_probe_pol,
        opponent_population=radar_pop,
        opponent_meta=final_r_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )
    r_probe_eval = evaluate_general_sum_candidate_against_meta(
        role="radar",
        candidate=r_probe_pol,
        opponent_population=jammer_pop,
        opponent_meta=final_j_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )
    ext_regret_j = max(0.0, float(j_probe_eval.jammer_mean_return - joint_audit.jammer_mean_return))
    ext_regret_r = max(0.0, float(r_probe_eval.radar_mean_return - joint_audit.radar_mean_return))
    ext_regret_total = float(ext_regret_j + ext_regret_r)

    regret_audit = {
        "meta_solver": meta_solver,
        "audit_episodes": len(audit_seeds),
        "audit_seed_range": [int(audit_seeds[0]), int(audit_seeds[-1]) + 1],
        "joint_equilibrium_audit": asdict(joint_audit),
        "jammer_probe_vs_radar_meta": asdict(j_probe_eval),
        "radar_probe_vs_jammer_meta": asdict(r_probe_eval),
        "external_regret_jammer": ext_regret_j,
        "external_regret_radar": ext_regret_r,
        "external_regret_total": ext_regret_total,
        "jammer_probe_training": j_probe_rep,
        "radar_probe_training": r_probe_rep,
    }
    write_json(output / "regret_audit.json", regret_audit)

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "meta_solver": meta_solver,
        "alpha": float(alpha),
        "cce_objective": cce_objective,
        "iterations": int(iterations),
        "runtime": asdict(runtime),
        "final_population": {
            "jammer": list(jammer_pop.ids),
            "radar": list(radar_pop.ids),
        },
        "final_bimatrix": {
            "jammer_ids": list(jammer_pop.ids),
            "radar_ids": list(radar_pop.ids),
            "payoff_jammer": final_mj.tolist(),
            "payoff_radar": final_mr.tolist(),
        },
        "final_solution": _solution_to_dict(final_sol, jammer_pop.ids, radar_pop.ids),
        "init_reports": {"J1": j1_rep, "R1": r1_rep},
        "trajectory": trajectory,
        "checkpoints": checkpoints,
        "regret_summary": {
            "external_regret_jammer": ext_regret_j,
            "external_regret_radar": ext_regret_r,
            "external_regret_total": ext_regret_total,
        },
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    write_json(output / "manifest.json", manifest)
    print(
        f"[GS-PSRO] complete solver={meta_solver} "
        f"J={joint_audit.jammer_mean_return:+.4f} R={joint_audit.radar_mean_return:+.4f} "
        f"W={joint_audit.social_welfare:+.4f} LPI_norm={joint_audit.radar_normal_lpi_rate:.3f} "
        f"ext_regret={ext_regret_total:.4f} elapsed={manifest['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="1v1 一般和雷达博弈 PPO-PSRO（α-Rank / CCE-LP / Regret Matching）"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="快速 CPU 1 轮 smoke 调试")
    mode.add_argument("--canonical", action="store_true", help="正式 8 轮一般和 PSRO")
    parser.add_argument(
        "--meta-solver",
        type=str,
        choices=("alpha_rank", "cce_lp", "cce_rm"),
        default=META_SOLVER,
        help="一般和元博弈求解器",
    )
    parser.add_argument("--alpha", type=float, default=ALPHA_RANK_ALPHA, help="α-Rank 选择强度")
    parser.add_argument("--device", type=str, default=DEVICE, help="训练设备（cpu | cuda）")
    parser.add_argument("--iterations", type=int, default=None, help="PSRO 迭代轮数（默认 8）")
    parser.add_argument("--total-steps", type=int, default=None, help="覆盖单轮 BR 训练步数")
    parser.add_argument("--meta-episodes", type=int, default=None, help="覆盖双矩阵每格评估回合数")
    parser.add_argument("--output", type=Path, default=None, help="结果输出目录")
    return parser.parse_args(
        resolve_cli_argv(
            argv,
            default_args=_default_cli_args(),
            script_name="general_sum_psro.py",
            mode=RUN_MODE,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    solver: MetaSolverName = args.meta_solver
    if args.smoke:
        runtime = SelfPlayRuntime(
            total_steps=int(args.total_steps or 128),
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=4,
            update_epochs=2,
            minibatch_size=32,
        )
        out = args.output or (DEFAULT_DEBUG_ROOT / f"general_sum_psro_{solver}")
        run_general_sum_psro(
            output=out,
            device=device,
            meta_solver=solver,
            alpha=float(args.alpha),
            iterations=int(args.iterations or 1),
            runtime=runtime,
            meta_episodes=int(args.meta_episodes or 4),
            audit_episodes=4,
        )
        return

    runtime = SelfPlayRuntime(
        total_steps=int(args.total_steps or GAME_SELFPLAY_TOTAL_STEPS),
        evaluation_interval=GAME_SELFPLAY_EVALUATION_INTERVAL,
    )
    out = args.output or Path(f"local_runs/formal/general_sum_game/{solver}")
    run_general_sum_psro(
        output=out,
        device=device,
        meta_solver=solver,
        alpha=float(args.alpha),
        iterations=int(args.iterations or 8),
        runtime=runtime,
        meta_episodes=int(args.meta_episodes or 400),
        audit_episodes=1_000,
    )


if __name__ == "__main__":
    main()

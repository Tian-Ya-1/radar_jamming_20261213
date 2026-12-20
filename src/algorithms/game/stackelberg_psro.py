"""拓展研究：1v1 一般和雷达对抗主从博弈（Stackelberg PPO-PSRO + 承诺稳健性审计）。

在第 10 章一般和环境 ``GeneralSumRadarGameEnv("thesis_mdp")`` 上研究先手承诺（Leader-Follower）博弈，
支持两个对称方向：
- ``--leader radar``（经典雷达安防博弈 / Security Game）：红方雷达率先承诺抗干扰混合策略 ``q*``，
  蓝方干扰机侦察后选择最优干扰响应；
- ``--leader jammer``（蓝方先手主从博弈）：蓝方干扰机率先承诺干扰混合策略 ``p*``，
  红方雷达观测后选择最优 ECCM 响应。

每轮 PSRO 核心循环：
1. 在当前双支付矩阵 ``(M_J, M_R)`` 上调用 Conitzer & Sandholm **Multiple-LP** 精确求强主从均衡
   （SSE）：得到 Leader 最优承诺分布 ``π_L*`` 与被诱导的 Follower 最优纯策略 ``a_F*``；
2. **Follower 最佳响应**：针对 Leader 承诺分布 ``π_L*`` 用 PPO 训练全新 Follower 最优响应，
   检验现实深度 RL 跟随者能否找到比矩阵内更优的应对策略；
3. **Leader 承诺空间扩充**：针对当前 Follower 诱导响应 ``a_F*`` 用 PPO 训练新 Leader 策略加入种群，
   供下一轮 Multiple-LP 构造更强先手承诺分布；
4. **独立闭环与承诺稳健性审计（1000 回合，隔离种子 ``6_120_000..6_121_000``）**：
   - 在同一最终双矩阵上横向对比 ``α-Rank``、``CCE-LP``、``Regret Matching``、``蓝方先手 SSE``、
     ``红方先手 SSE`` 五类求解器，精确量化**先手承诺红利（First-Mover Advantage）**；
   - 训练独立外部 Follower 探针 ``FOLLOWER_PROBE_FINAL`` 专门攻击冻结的 Leader 承诺分布 ``π_L*``，
     检验先手承诺在真实闭环下的外部遗憾与收益守恒性。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/stackelberg_psro.py
正式运行（分别跑红方先手与蓝方先手）：
    python src/algorithms/game/stackelberg_psro.py --canonical --leader radar --device cuda
    python src/algorithms/game/stackelberg_psro.py --canonical --leader jammer --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, GeneralSumRadarGameEnv

from algorithms.agents.ppo import PPOAgent, RolloutBatch, compute_gae
from algorithms.agents.stackelberg_game import (
    LeaderRole,
    StackelbergSolution,
    compare_stackelberg_and_simultaneous,
    solve_stackelberg_sse,
)
from algorithms.common.budgets import (
    GAME_SELFPLAY_EVALUATION_INTERVAL,
    GAME_SELFPLAY_TOTAL_STEPS,
)
from algorithms.common.callbacks import ValidationEvent, print_validation_progress
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import GENERAL_SUM_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_csv, write_json
from algorithms.game.general_sum_psro import (
    BimatrixEmpiricalGame,
    evaluate_general_sum_candidate_against_meta,
    evaluate_general_sum_joint_distribution,
)
from algorithms.game.population import MetaStrategy, PolicyPopulation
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
RUN_MODE = "smoke"              # "smoke" | "formal"
LEADER: LeaderRole = "radar"    # "radar"（雷达安防先手）| "jammer"（蓝方先手）
DEVICE = "cpu"                  # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "stackelberg_radar_psro_v0.1"
ENVIRONMENT_ID = GENERAL_SUM_RADAR_GAME_ENV_ID
SCENARIO_NAME = "thesis_mdp"
OBS_DIM = 7

# 与 1v1(1_xxx)/2v1(2_xxx)/2v2(3_xxx)/GeneralSum(4_xxx)/POSG(5_xxx) 完全隔离的 6_xxx_xxx 种子分区
STK_TRAIN_START = 6_000_000
STK_TRAIN_STOP = 6_100_000
STK_VAL_START = 6_100_000
STK_VAL_STOP = 6_100_200
STK_META_START = 6_100_200
STK_META_STOP = 6_100_600
STK_AUDIT_START = 6_120_000
STK_AUDIT_STOP = 6_121_000

STK_INIT_SEEDS: tuple[int, int] = (311001, 312001)  # J1, R1
STK_PSRO_SEEDS: tuple[tuple[int, int], ...] = (
    (313101, 314101),
    (313102, 314102),
    (313103, 314103),
    (313104, 314104),
    (313105, 314105),
    (313106, 314106),
    (313107, 314107),
    (313108, 314108),
)
STK_FOLLOWER_PROBE_SEED = 315999


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="stackelberg_psro.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--leader",
            LEADER,
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / f"stackelberg_psro_{LEADER}_leader"),
        )
    return (
        "--canonical",
        "--leader",
        LEADER,
        "--device",
        DEVICE,
        "--output",
        f"local_runs/formal/stackelberg_game/{LEADER}_leader",
    )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng(base_seed: int, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{salt}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _make_env() -> FlatObservationWrapper:
    return FlatObservationWrapper(GeneralSumRadarGameEnv(SCENARIO_NAME))


def _train_stackelberg_br(
    *,
    role: Role,
    policy_id: str,
    opponent_population: PolicyPopulation,
    opponent_meta: MetaStrategy,
    seed: int,
    runtime: SelfPlayRuntime,
    checkpoint_path: Path,
    device: torch.device,
    tag: str,
) -> tuple[FrozenPPOPolicy, dict[str, object]]:
    """在一般和环境中针对冻结对手分布训练单侧 PPO 最佳响应。"""

    _seed_all(seed)
    action_dim = JAMMER_ACTION_DIM if role == "jammer" else RADAR_ACTION_DIM
    ppo_cfg = selfplay_ppo_config(runtime)
    agent = PPOAgent(OBS_DIM, action_dim, ppo_cfg, device)

    env = _make_env()
    train_rng = _rng(seed, f"stk_train:{policy_id}")
    opp_sample_rng = _rng(seed, f"stk_opp:{policy_id}")
    val_seeds = tuple(range(STK_VAL_START, STK_VAL_START + runtime.validation_episodes))

    def _reset_ep() -> tuple[np.ndarray, FrozenPolicy, np.random.Generator]:
        ep_seed = int(train_rng.integers(STK_TRAIN_START, STK_TRAIN_STOP))
        obs_arr, _ = env.reset(seed=ep_seed)
        opp_id = opponent_meta.sample_id(opp_sample_rng)
        return obs_arr, opponent_population[opp_id], _rng(ep_seed, f"opp_act:{opp_id}")

    obs, active_opp, opp_act_rng = _reset_ep()
    best_return: float | None = None
    best_success = 0.0
    best_step = 0
    total_collected = 0
    next_eval = runtime.evaluation_interval
    update_logs: list[dict[str, float]] = []

    try:
        while total_collected < runtime.total_steps:
            steps_now = min(runtime.rollout_steps, runtime.total_steps - total_collected)
            progress = total_collected / max(float(runtime.total_steps), 1.0)
            agent.anneal_learning_rate(progress, min_ratio=0.1)

            obs_buf = np.zeros((steps_now, OBS_DIM), dtype=np.float32)
            act_buf = np.zeros(steps_now, dtype=np.int64)
            lp_buf = np.zeros(steps_now, dtype=np.float32)
            rew_buf = np.zeros(steps_now, dtype=np.float32)
            done_buf = np.zeros(steps_now, dtype=np.float32)
            val_buf = np.zeros(steps_now, dtype=np.float32)

            agent.model.eval()
            for t in range(steps_now):
                obs_buf[t] = obs
                action, lp, val = agent.act(obs, train_rng, deterministic=False)
                opp_act = active_opp.act(obs, opp_act_rng, deterministic=True)
                joint_act = (action, opp_act) if role == "jammer" else (opp_act, action)
                next_obs, _, terminated, truncated, info = env.step(joint_act)
                done = bool(terminated or truncated)

                act_buf[t] = action
                lp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = float(
                    info["jammer_reward"] if role == "jammer" else info["radar_reward"]
                )
                done_buf[t] = 1.0 if done else 0.0
                total_collected += 1
                if done:
                    obs, active_opp, opp_act_rng = _reset_ep()
                else:
                    obs = next_obs

            next_val = 0.0 if done_buf[-1] > 0.5 else agent.value(obs)
            advantages, returns = compute_gae(
                rew_buf,
                val_buf,
                done_buf,
                next_value=next_val,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
            )
            metrics = agent.update(
                RolloutBatch(
                    observations=obs_buf,
                    actions=act_buf,
                    log_probs=lp_buf,
                    advantages=advantages,
                    returns=returns,
                ),
                minibatch_rng=train_rng,
            )
            update_logs.append(metrics)

            if total_collected >= next_eval or total_collected >= runtime.total_steps:
                cand = FrozenPPOPolicy(policy_id, role, agent)
                val_summary = evaluate_general_sum_candidate_against_meta(
                    role=role,
                    candidate=cand,
                    opponent_population=opponent_population,
                    opponent_meta=opponent_meta,
                    episode_seeds=val_seeds,
                    deterministic=True,
                )
                own_ret = (
                    val_summary.jammer_mean_return
                    if role == "jammer"
                    else val_summary.radar_mean_return
                )
                means = (
                    tuple(
                        (k, float(np.mean([entry[k] for entry in update_logs])))
                        for k in ("loss", "policy_loss", "value_loss", "entropy")
                    )
                    if update_logs
                    else ()
                )
                update_logs.clear()
                print_validation_progress(
                    ValidationEvent(
                        family=tag,
                        algorithm=policy_id,
                        step=total_collected,
                        total_steps=runtime.total_steps,
                        mean_return=own_ret,
                        success_rate=val_summary.success_rate,
                        train_metrics=means,
                    )
                )
                if best_return is None or _better_own_return(
                    (own_ret, val_summary.success_rate),
                    (best_return, best_success),
                ):
                    best_return = own_ret
                    best_success = val_summary.success_rate
                    best_step = total_collected
                    save_selfplay_checkpoint(
                        checkpoint_path,
                        agent=agent,
                        metadata={
                            "policy_id": policy_id,
                            "role": role,
                            "seed": int(seed),
                            "protocol_id": PROTOCOL_ID,
                            "environment_id": ENVIRONMENT_ID,
                        },
                    )
                while next_eval <= total_collected:
                    next_eval += runtime.evaluation_interval
    finally:
        env.close()

    if not checkpoint_path.is_file():
        save_selfplay_checkpoint(
            checkpoint_path,
            agent=agent,
            metadata={
                "policy_id": policy_id,
                "role": role,
                "seed": int(seed),
                "protocol_id": PROTOCOL_ID,
                "environment_id": ENVIRONMENT_ID,
            },
        )
    frozen = frozen_policy_from_checkpoint(
        checkpoint_path, policy_id=policy_id, role=role, device=device
    )
    return frozen, {
        "policy_id": policy_id,
        "role": role,
        "best_val_return": float(best_return or 0.0),
        "best_step": int(best_step),
        "checkpoint": str(checkpoint_path),
    }


def _meta_from_weights(ids: Sequence[str], weights: np.ndarray, *, role: Role) -> MetaStrategy:
    del role
    probs = np.asarray(weights, dtype=np.float64)
    probs = np.maximum(probs, 0.0)
    probs /= float(probs.sum())
    return MetaStrategy(
        policy_ids=tuple(ids),
        weights=probs,
    )


def run_stackelberg_psro(
    *,
    output: Path,
    device: torch.device,
    leader: LeaderRole = "radar",
    iterations: int = 8,
    runtime: SelfPlayRuntime | None = None,
    meta_episodes: int = 200,
    audit_episodes: int = 1000,
) -> dict[str, object]:
    """运行完整的 1v1 一般和主从博弈 Stackelberg PPO-PSRO 与承诺稳健性审计。"""

    t0 = time.perf_counter()
    follower: Role = "jammer" if leader == "radar" else "radar"
    rt = runtime or SelfPlayRuntime(
        total_steps=GAME_SELFPLAY_TOTAL_STEPS,
        evaluation_interval=GAME_SELFPLAY_EVALUATION_INTERVAL,
    )
    output.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta_seeds = tuple(range(STK_META_START, STK_META_START + meta_episodes))
    audit_seeds = tuple(range(STK_AUDIT_START, STK_AUDIT_START + audit_episodes))
    tag_prefix = f"STK_{leader.upper()}"

    print(
        f"[STK-PSRO] start leader={leader} follower={follower} iterations={iterations} "
        f"steps={rt.total_steps} meta_eps={meta_episodes} device={device}",
        flush=True,
    )

    # 1. 初始化基础策略池：R0:NORMAL -> J1 -> R1
    r0 = FixedNormalRadarPolicy()
    radar_init_pop = PolicyPopulation(role="radar")
    radar_init_pop.add(r0)
    j1, _ = _train_stackelberg_br(
        role="jammer",
        policy_id="J1",
        opponent_population=radar_init_pop,
        opponent_meta=_meta_from_weights(["R0:NORMAL"], np.asarray([1.0]), role="radar"),
        seed=STK_INIT_SEEDS[0],
        runtime=rt,
        checkpoint_path=ckpt_dir / "J1.pt",
        device=device,
        tag=f"{tag_prefix}_INIT",
    )
    jammer_pop = PolicyPopulation(role="jammer")
    jammer_pop.add(j1)

    r1, _ = _train_stackelberg_br(
        role="radar",
        policy_id="R1",
        opponent_population=jammer_pop,
        opponent_meta=_meta_from_weights(["J1"], np.asarray([1.0]), role="jammer"),
        seed=STK_INIT_SEEDS[1],
        runtime=rt,
        checkpoint_path=ckpt_dir / "R1.pt",
        device=device,
        tag=f"{tag_prefix}_INIT",
    )
    radar_pop = PolicyPopulation(role="radar")
    radar_pop.add(r0)
    radar_pop.add(r1)

    game = BimatrixEmpiricalGame()
    game.complete(jammer_pop, radar_pop, meta_seeds, progress_label="INIT_BIMATRIX")
    m_j, m_r = game.matrices(jammer_pop, radar_pop)
    sol: StackelbergSolution = solve_stackelberg_sse(m_j, m_r, leader=leader)
    comp0 = compare_stackelberg_and_simultaneous(m_j, m_r)
    sse_key = f"sse_{leader}_leader"

    def _induced_follower_id(s: StackelbergSolution) -> str:
        ids = jammer_pop.ids if follower == "jammer" else radar_pop.ids
        return str(ids[s.follower_best_response])

    history: list[dict[str, object]] = [
        {
            "iteration": 0,
            "jammer_count": len(jammer_pop.ids),
            "radar_count": len(radar_pop.ids),
            "leader_value": float(sol.leader_value),
            "follower_value": float(sol.follower_value),
            "jammer_value": float(sol.row_value),
            "radar_value": float(sol.column_value),
            "social_welfare": float(sol.social_welfare),
            "leader_support": int(sol.leader_support_size),
            "induced_follower_id": _induced_follower_id(sol),
            "first_mover_gain_vs_cce": float(comp0[sse_key]["first_mover_gain_vs_cce"]),
            "first_mover_gain_vs_alpha_rank": float(
                comp0[sse_key]["first_mover_gain_vs_alpha_rank"]
            ),
        }
    ]

    # 2. N 轮 Stackelberg PSRO 扩充
    for it in range(1, iterations + 1):
        j_seed, r_seed = STK_PSRO_SEEDS[(it - 1) % len(STK_PSRO_SEEDS)]
        j_id = f"PJ{it}"
        r_id = f"PR{it}"

        j_meta = _meta_from_weights(jammer_pop.ids, sol.row_strategy, role="jammer")
        r_meta = _meta_from_weights(radar_pop.ids, sol.column_strategy, role="radar")

        # 蓝方针对红方当前 SSE 策略（若红为 Leader 则为承诺混合分布 q*；若蓝为 Leader 则为诱导纯响应 j*）训练
        new_j, _ = _train_stackelberg_br(
            role="jammer",
            policy_id=j_id,
            opponent_population=radar_pop,
            opponent_meta=r_meta,
            seed=j_seed,
            runtime=rt,
            checkpoint_path=ckpt_dir / f"{j_id}.pt",
            device=device,
            tag=f"{tag_prefix}_PSRO",
        )
        # 红方针对蓝方当前 SSE 策略（若蓝为 Leader 则为承诺混合分布 p*；若红为 Leader 则为诱导纯响应 i*）训练
        new_r, _ = _train_stackelberg_br(
            role="radar",
            policy_id=r_id,
            opponent_population=jammer_pop,
            opponent_meta=j_meta,
            seed=r_seed,
            runtime=rt,
            checkpoint_path=ckpt_dir / f"{r_id}.pt",
            device=device,
            tag=f"{tag_prefix}_PSRO",
        )
        jammer_pop.add(new_j)
        radar_pop.add(new_r)

        game.complete(jammer_pop, radar_pop, meta_seeds, progress_label=f"ITER{it}_BIMATRIX")
        m_j, m_r = game.matrices(jammer_pop, radar_pop)
        sol = solve_stackelberg_sse(m_j, m_r, leader=leader)
        comp = compare_stackelberg_and_simultaneous(m_j, m_r)
        gain_cce = float(comp[sse_key]["first_mover_gain_vs_cce"])

        print(
            f"[STK-PSRO][ITER {it:02d}/{iterations:02d}] leader={leader} "
            f"L={sol.leader_value:+.4f} F={sol.follower_value:+.4f} "
            f"W={sol.social_welfare:+.4f} induced={_induced_follower_id(sol)} "
            f"L_sup={sol.leader_support_size} gain_vs_cce={gain_cce:+.4f}",
            flush=True,
        )
        history.append(
            {
                "iteration": it,
                "jammer_count": len(jammer_pop.ids),
                "radar_count": len(radar_pop.ids),
                "leader_value": float(sol.leader_value),
                "follower_value": float(sol.follower_value),
                "jammer_value": float(sol.row_value),
                "radar_value": float(sol.column_value),
                "social_welfare": float(sol.social_welfare),
                "leader_support": int(sol.leader_support_size),
                "induced_follower_id": _induced_follower_id(sol),
                "first_mover_gain_vs_cce": gain_cce,
                "first_mover_gain_vs_alpha_rank": float(
                    comp[sse_key]["first_mover_gain_vs_alpha_rank"]
                ),
            }
        )

    # 3. 最终 1000 回合独立审计：SSE 承诺组合 + 外部 RL Follower 探针攻击（检验承诺稳健性）
    sse_audit = evaluate_general_sum_joint_distribution(
        jammer_population=jammer_pop,
        radar_population=radar_pop,
        joint_distribution=sol.joint_distribution,
        episode_seeds=audit_seeds,
        deterministic=True,
    )

    leader_pop = radar_pop if leader == "radar" else jammer_pop
    leader_meta = _meta_from_weights(leader_pop.ids, sol.leader_strategy, role=leader)

    follower_probe, _ = _train_stackelberg_br(
        role=follower,
        policy_id="FOLLOWER_PROBE_FINAL",
        opponent_population=leader_pop,
        opponent_meta=leader_meta,
        seed=STK_FOLLOWER_PROBE_SEED,
        runtime=rt,
        checkpoint_path=ckpt_dir / "FOLLOWER_PROBE_FINAL.pt",
        device=device,
        tag=f"{tag_prefix}_AUDIT",
    )
    probe_eval = evaluate_general_sum_candidate_against_meta(
        role=follower,
        candidate=follower_probe,
        opponent_population=leader_pop,
        opponent_meta=leader_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )

    sse_leader_audit = (
        sse_audit.radar_mean_return if leader == "radar" else sse_audit.jammer_mean_return
    )
    sse_follower_audit = (
        sse_audit.jammer_mean_return if leader == "radar" else sse_audit.radar_mean_return
    )
    probe_leader_realized = (
        probe_eval.radar_mean_return if leader == "radar" else probe_eval.jammer_mean_return
    )
    probe_follower_realized = (
        probe_eval.jammer_mean_return if leader == "radar" else probe_eval.radar_mean_return
    )
    follower_external_regret = max(0.0, float(probe_follower_realized - sse_follower_audit))
    leader_commitment_drop = float(sse_leader_audit - probe_leader_realized)

    # 4. 同矩阵 5 求解器横向对比 + 全量落盘
    final_comp = compare_stackelberg_and_simultaneous(m_j, m_r)
    write_json(output / "solver_comparison.json", final_comp)

    bimatrix_rows = []
    for j_id in jammer_pop.ids:
        for r_id in radar_pop.ids:
            cell = game.get_cell(j_id, r_id)
            assert cell is not None
            bimatrix_rows.append(
                {
                    "jammer_id": j_id,
                    "radar_id": r_id,
                    "jammer_mean_return": float(cell.jammer_mean_return),
                    "radar_mean_return": float(cell.radar_mean_return),
                    "social_welfare": float(cell.social_welfare),
                    "success_rate": float(cell.success_rate),
                    "mean_episode_length": float(cell.mean_episode_length),
                    "mean_resource_used": float(cell.mean_resource_used),
                    "mean_radar_lpi_cost": float(cell.mean_radar_lpi_cost),
                    "jammer_no_jam_rate": float(cell.jammer_no_jam_rate),
                    "radar_normal_lpi_rate": float(cell.radar_normal_lpi_rate),
                }
            )
    write_csv(output / "bimatrix_crossplay.csv", bimatrix_rows)
    write_csv(output / "psro_history.csv", history)

    commitment_audit = {
        "leader": leader,
        "follower": follower,
        "audit_episodes": audit_episodes,
        "induced_follower_id": _induced_follower_id(sol),
        "sse_committed_audit": asdict(sse_audit),
        "external_follower_probe_audit": asdict(probe_eval),
        "sse_leader_return_audit": float(sse_leader_audit),
        "sse_follower_return_audit": float(sse_follower_audit),
        "leader_realized_under_external_follower": float(probe_leader_realized),
        "follower_realized_under_external_probe": float(probe_follower_realized),
        "follower_external_regret": float(follower_external_regret),
        "leader_commitment_drop": float(leader_commitment_drop),
    }
    write_json(output / "commitment_audit.json", commitment_audit)

    manifest: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "leader": leader,
        "follower": follower,
        "iterations": iterations,
        "runtime": asdict(rt),
        "meta_episodes": meta_episodes,
        "audit_episodes": audit_episodes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "final_population": {
            "jammer": list(jammer_pop.ids),
            "radar": list(radar_pop.ids),
        },
        "final_sse": {
            "leader_weights": {
                pid: float(w) for pid, w in zip(leader_pop.ids, sol.leader_strategy)
            },
            "induced_follower_id": _induced_follower_id(sol),
            "leader_value": float(sol.leader_value),
            "follower_value": float(sol.follower_value),
            "jammer_value": float(sol.row_value),
            "radar_value": float(sol.column_value),
            "social_welfare": float(sol.social_welfare),
            "leader_support": int(sol.leader_support_size),
            "in_matrix_follower_regret": float(sol.follower_regret),
        },
        "first_mover_gain_vs_cce": float(final_comp[sse_key]["first_mover_gain_vs_cce"]),
        "first_mover_gain_vs_alpha_rank": float(
            final_comp[sse_key]["first_mover_gain_vs_alpha_rank"]
        ),
        "follower_external_regret": float(follower_external_regret),
    }
    write_json(output / "manifest.json", manifest)

    print(
        f"[STK-PSRO] complete leader={leader} "
        f"L_audit={sse_leader_audit:+.4f} (under_ext_F={probe_leader_realized:+.4f}) "
        f"F_ext_regret={follower_external_regret:.4f} "
        f"gain_vs_cce={manifest['first_mover_gain_vs_cce']:+.4f} "
        f"elapsed={manifest['elapsed_seconds']}s",
        flush=True,
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1v1 一般和雷达主从博弈（Strong Stackelberg Equilibrium PPO-PSRO）"
    )
    parser.add_argument(
        "--leader",
        choices=("radar", "jammer"),
        default="radar",
        help="先手 Leader 角色：radar（雷达安防博弈）或 jammer（蓝方先手）",
    )
    parser.add_argument("--canonical", action="store_true", help="使用 8 轮正式协议")
    parser.add_argument("--smoke", action="store_true", help="使用 1 轮快速调试协议")
    parser.add_argument("--iterations", type=int, default=None, help="覆盖 PSRO 扩充轮数")
    parser.add_argument("--total-steps", type=int, default=None, help="覆盖每轮训练步数")
    parser.add_argument("--meta-episodes", type=int, default=None, help="覆盖矩阵评估回合数")
    parser.add_argument("--audit-episodes", type=int, default=None, help="覆盖独立审计回合数")
    parser.add_argument("--device", type=str, default="cpu", help="运行设备（cpu 或 cuda）")
    parser.add_argument("--output", type=Path, default=None, help="输出目录")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    resolved = resolve_cli_argv(
        list(argv) if argv is not None else None,
        default_args=_default_cli_args(),
        script_name="stackelberg_psro.py",
        mode=RUN_MODE,
    )
    args = parser.parse_args(resolved)
    device = torch.device(args.device)

    is_smoke = bool(args.smoke or not args.canonical)
    if is_smoke:
        iterations = args.iterations or 1
        rt = SelfPlayRuntime(
            total_steps=args.total_steps or 128,
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=2,
            minibatch_size=32,
        )
        meta_eps = args.meta_episodes or 2
        audit_eps = args.audit_episodes or 2
        out_dir = args.output or (DEFAULT_DEBUG_ROOT / f"stackelberg_psro_{args.leader}_leader")
    else:
        iterations = args.iterations or 8
        rt = SelfPlayRuntime(
            total_steps=args.total_steps or GAME_SELFPLAY_TOTAL_STEPS,
            evaluation_interval=GAME_SELFPLAY_EVALUATION_INTERVAL,
        )
        meta_eps = args.meta_episodes or 200
        audit_eps = args.audit_episodes or 1000
        out_dir = args.output or Path(f"local_runs/formal/stackelberg_game/{args.leader}_leader")

    run_stackelberg_psro(
        output=out_dir,
        device=device,
        leader=args.leader,
        iterations=iterations,
        runtime=rt,
        meta_episodes=meta_eps,
        audit_episodes=audit_eps,
    )


if __name__ == "__main__":
    main()

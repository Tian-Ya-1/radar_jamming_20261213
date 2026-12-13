"""第6章双干扰机协同 QMIX 独立训练器（奖励对齐 Final-C 协议）。

VS Code 直接运行（无参数 -> 自动执行 CPU 快速 smoke 调试，输出至 ``local_runs/debug/qmix``）：
    python src/algorithms/trainers/qmix_trainer.py
自定义运行：
    python src/algorithms/trainers/qmix_trainer.py --smoke --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import DualJammerRadarEnv

from algorithms.agents.dual_action_mask import feasible_action_mask
from algorithms.agents.dual_qmix import (
    DualQMixAgent,
    DualQMixConfig,
    encode_qmix_observation,
)
from algorithms.agents.dual_qmix_replay import DualQMixReplayBuffer
from algorithms.common.bootstrap import paired_reference_bootstrap_rows
from algorithms.common.callbacks import (
    StageCallback,
    ValidationCallback,
    ValidationEvent,
    print_stage_progress,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv
from algorithms.common.config import linear_epsilon_decay
from algorithms.common.paths import DEFAULT_DEBUG_ROOT, ROOT, protocol_path
from algorithms.common.reporting import file_sha256, write_csv
from algorithms.trainers.dual_common import (
    default_dual_cli_args,
    evaluate_dual_episodes,
    export_dual_results,
    load_dual_protocol,
    summarize_dual_rows,
)
from algorithms.trainers.single_eval import better_checkpoint

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "formal"  # "smoke"（快速调试 -> local_runs/debug/qmix）| "formal"（正式全量 -> local_runs/formal/qmix）
DEVICE = "cuda"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

DEFAULT_CONFIG_PATH = protocol_path("qmix.yaml")
POLICY = "DUAL_QMIX"


def load_protocol(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    smoke: bool = False,
    single_jammer_metrics: Path | None = None,
    dual_masked_tabular_metrics: Path | None = None,
) -> dict[str, object]:
    """加载并严格校验 ``protocols/qmix.yaml`` 冻结协议与双干扰机 CTDE 配置。"""

    raw = load_dual_protocol(
        config_path,
        expected_version="dual_jammer_qmix_reward_aligned_v0_1",
        label="QMIX",
        smoke=smoke,
    )
    if not smoke:
        from algorithms.common.budgets import (
            DUAL_QMIX_EPSILON_DECAY_STEPS,
            DUAL_QMIX_LEARNING_STARTS,
            DUAL_QMIX_TARGET_SYNC_INTERVAL,
            DUAL_QMIX_TOTAL_STEPS,
            DUAL_QMIX_VALIDATION_INTERVAL_STEPS,
        )

        qmix_cfg = dict(raw["qmix"])
        qmix_cfg["total_environment_steps"] = DUAL_QMIX_TOTAL_STEPS
        qmix_cfg["learning_starts"] = DUAL_QMIX_LEARNING_STARTS
        qmix_cfg["target_sync_interval"] = DUAL_QMIX_TARGET_SYNC_INTERVAL
        qmix_cfg["validation_interval_steps"] = DUAL_QMIX_VALIDATION_INTERVAL_STEPS
        qmix_cfg["epsilon_decay_steps"] = DUAL_QMIX_EPSILON_DECAY_STEPS
        raw["qmix"] = qmix_cfg

    comparisons = dict(raw.get("comparisons", {}))
    if single_jammer_metrics is not None:
        comparisons["single_jammer"] = str(single_jammer_metrics)
    if dual_masked_tabular_metrics is not None:
        comparisons["dual_masked_tabular"] = str(dual_masked_tabular_metrics)
    raw["comparisons"] = comparisons
    return raw


def _config(raw: Mapping[str, object]) -> DualQMixConfig:
    """从已校验协议字典构造 ``DualQMixConfig`` 超参数对象。"""

    q = raw["qmix"]
    return DualQMixConfig(
        hidden_size=int(q["agent_hidden_size"]),
        mixer_embed_dim=int(q["mixer_embed_dim"]),
        learning_rate=float(q["learning_rate"]),
        gamma=float(q["gamma"]),
        gradient_clip_norm=float(q["gradient_clip_norm"]),
    )


def evaluate_qmix(
    agent: DualQMixAgent,
    episode_seeds: tuple[int, ...],
    *,
    resource_capacity: float,
    policy_seed: int,
) -> list[dict[str, object]]:
    """在可行动作掩码约束下对双干扰机 QMIX 执行分散纯贪心评估。"""

    def select(obs, masks, rng):
        _, local_obs = encode_qmix_observation(obs, resource_capacity=resource_capacity)
        return agent.greedy_actions(local_obs, masks, rng)

    return evaluate_dual_episodes(
        policy_name=POLICY,
        episode_seeds=episode_seeds,
        policy_seed=policy_seed,
        select_actions_fn=select,
    )


def summarize_qmix(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """聚合双干扰机 QMIX 逐回合评估结果。"""

    return summarize_dual_rows(POLICY, rows)


def _train_qmix_loop(
    *,
    raw: Mapping[str, object],
    config: DualQMixConfig,
    device: torch.device,
    smoke: bool,
    checkpoint: Path,
    protocol_sha: str,
    on_validation: ValidationCallback | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], int]:
    """执行基于环境步数的双干扰机 QMIX 经验回放训练循环，并保存验证最优检查点。

    核心步骤：
    1. 每步编码全局状态与双机局部观测，计算严格可行动作掩码后按掩码 ``epsilon-greedy`` 采样联合动作。
    2. 与双机环境交互并将转移写入 ``DualQMixReplayBuffer``；校验绝不触发环境动作回退。
    3. 满足预热步数与训练频率后采样小批量更新 Q 网络与单调混合网络，并周期性同步目标网络。
    4. 到达验证间隔时在验证分区评估贪心协作策略，择优落盘 ``.pt`` 检查点。
    """

    q = raw["qmix"]
    algorithm_seed = int(raw["algorithm_seed"])
    resource_capacity = float(q["resource_capacity"])

    total_steps = 1200 if smoke else int(q["total_environment_steps"])
    learning_starts = 64 if smoke else int(q["learning_starts"])
    batch_size = 32 if smoke else int(q["batch_size"])
    target_sync_interval = 200 if smoke else int(q["target_sync_interval"])
    validation_interval = 300 if smoke else int(q["validation_interval_steps"])
    validation_count = 20 if smoke else int(q["validation_episodes"])
    replay_capacity = 2000 if smoke else int(q["replay_capacity"])

    env = DualJammerRadarEnv()
    training_low, training_high = [int(v) for v in raw["seed_partitions"]["training"]]
    validation_low = int(raw["seed_partitions"]["validation"][0])
    initial_observation, _ = env.reset(seed=training_low)
    initial_state, initial_locals = encode_qmix_observation(
        initial_observation, resource_capacity=resource_capacity
    )
    n_agents = 2
    action_dim = env.n_single_actions
    agent = DualQMixAgent(
        n_agents=n_agents,
        agent_observation_dim=initial_locals.shape[1],
        action_dim=action_dim,
        state_dim=initial_state.size,
        config=config,
        device=device,
    )
    # 使用独立 spawn_key 隔离动作探索流（10）与经验回放采样流（30）
    action_rng = np.random.default_rng(
        np.random.SeedSequence(algorithm_seed, spawn_key=(10,))
    )
    replay = DualQMixReplayBuffer(
        replay_capacity,
        n_agents=n_agents,
        state_dim=initial_state.size,
        agent_observation_dim=initial_locals.shape[1],
        action_dim=action_dim,
        rng=np.random.default_rng(
            np.random.SeedSequence(algorithm_seed, spawn_key=(30,))
        ),
    )

    episode_seed = training_low
    observation = initial_observation
    episode_return = 0.0
    episode_length = 0
    training_rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    best_record: dict[str, object] | None = None
    optimize_steps = 0
    loss_interval: list[float] = []
    td_interval: list[float] = []

    for global_step in range(1, total_steps + 1):
        # 第 1 步：编码当前观测、生成资源可行动作掩码，并采样双机联合动作推进环境
        state, local_observations = encode_qmix_observation(
            observation, resource_capacity=resource_capacity
        )
        masks = feasible_action_mask(env, observation)
        epsilon = linear_epsilon_decay(
            global_step - 1,
            start=float(q["epsilon_start"]),
            end=float(q["epsilon_end"]),
            decay_horizon=int(q["epsilon_decay_steps"]),
        )
        actions = agent.select_actions(
            local_observations, masks, epsilon=epsilon, rng=action_rng
        )
        joint_action = env.encode_joint_action(int(actions[0]), int(actions[1]))
        next_observation, reward, terminated, truncated, info = env.step(joint_action)
        if info["action_fallback_1"] or info["action_fallback_2"]:
            raise RuntimeError("QMIX training selected an infeasible action")
        done = bool(terminated or truncated)
        next_state, next_locals = encode_qmix_observation(
            next_observation, resource_capacity=resource_capacity
        )
        # 终止态下保留全 0 掩码并将空闲动作 0 置 True，确保 Double-Q 目标值计算不产生 NaN
        if done:
            next_masks = np.zeros((n_agents, action_dim), dtype=np.bool_)
            next_masks[:, 0] = True
        else:
            next_masks = feasible_action_mask(env, next_observation)
        replay.add(
            state,
            local_observations,
            actions,
            float(reward),
            next_state,
            next_locals,
            done,
            next_masks,
        )
        episode_return += float(reward)
        episode_length += 1

        # 第 2 步：达到预热步数后按固定频率采样小批量更新 QMIX 网络，并定期同步目标网络
        if (
            global_step >= learning_starts
            and len(replay) >= batch_size
            and global_step % int(q["train_frequency"]) == 0
        ):
            loss, td_abs = agent.optimize(replay.sample(batch_size))
            optimize_steps += 1
            loss_interval.append(loss)
            td_interval.append(td_abs)
            if optimize_steps % target_sync_interval == 0:
                agent.sync_targets()

        # 第 3 步：回合结束时记录轨迹回报，并顺序切换至下一个训练种子重置环境
        if done:
            training_rows.append(
                {
                    "global_step": global_step,
                    "environment_seed": episode_seed,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                    "epsilon": epsilon,
                }
            )
            episode_seed += 1
            if episode_seed > training_high:
                raise RuntimeError("QMIX training seed partition exhausted")
            observation, _ = env.reset(seed=episode_seed)
            episode_return = 0.0
            episode_length = 0
        else:
            observation = next_observation

        # 第 4 步：到达验证间隔或训练终点时在验证集评估并按择优准则保存检查点
        if global_step % validation_interval == 0 or global_step == total_steps:
            seeds = tuple(range(validation_low, validation_low + validation_count))
            rows = evaluate_qmix(
                agent,
                seeds,
                resource_capacity=resource_capacity,
                policy_seed=algorithm_seed + 1000,
            )
            summary = summarize_qmix(rows)[0]
            if on_validation is not None:
                on_validation(
                    ValidationEvent(
                        family="QMIX",
                        algorithm="QMIX",
                        step=global_step,
                        total_steps=total_steps,
                        mean_return=float(summary["return_mean"]),
                        success_rate=float(summary["success_rate"]),
                        train_metrics=(
                            (
                                ("loss", float(np.mean(loss_interval))),
                                ("td_abs_mean", float(np.mean(td_interval))),
                            )
                            if loss_interval
                            else ()
                        ),
                    )
                )
            record = {
                "global_step": global_step,
                "validation_mean_return": summary["return_mean"],
                "validation_success_rate": summary["success_rate"],
                "epsilon": epsilon,
                "loss_mean_since_validation": (
                    float(np.mean(loss_interval)) if loss_interval else float("nan")
                ),
                "td_abs_mean_since_validation": (
                    float(np.mean(td_interval)) if td_interval else float("nan")
                ),
                "replay_size": len(replay),
                "optimizer_steps": optimize_steps,
            }
            validation_rows.append(record)
            loss_interval.clear()
            td_interval.clear()
            candidate = (
                float(summary["return_mean"]),
                float(summary["success_rate"]),
                global_step,
            )
            if better_checkpoint(candidate, best):
                best = candidate
                best_record = dict(record)
                agent.save_checkpoint(
                    checkpoint,
                    metadata={
                        "protocol_sha256": protocol_sha,
                        "selected": best_record,
                    },
                )

    env.close()
    if best_record is None:
        raise RuntimeError("no QMIX checkpoint selected")
    return training_rows, validation_rows, best_record, total_steps


def _evaluate_and_export(
    *,
    raw: Mapping[str, object],
    config: DualQMixConfig,
    device: torch.device,
    smoke: bool,
    output: Path,
    checkpoint: Path,
    protocol_sha: str,
    training_rows: list[dict[str, object]],
    validation_rows: list[dict[str, object]],
    best_record: Mapping[str, object],
    total_steps: int,
    on_stage: StageCallback | None,
) -> None:
    """重新加载验证最优的 QMIX 检查点，在留出集评估并导出 CSV 表格、Bootstrap 检验与审计清单。"""

    q = raw["qmix"]
    algorithm_seed = int(raw["algorithm_seed"])
    resource_capacity = float(q["resource_capacity"])
    final_count = 50 if smoke else int(q["final_test_episodes"])
    final_low = int(raw["seed_partitions"]["final_test"][0])

    selected, checkpoint_metadata = DualQMixAgent.load_checkpoint(
        checkpoint, config=config, device=device
    )
    final_seeds = tuple(range(final_low, final_low + final_count))
    label = "development-smoke" if smoke else "Final-C"
    if on_stage is not None:
        on_stage(f"[QMIX][{label}] start episodes={len(final_seeds)}")
    final_rows = evaluate_qmix(
        selected,
        final_seeds,
        resource_capacity=resource_capacity,
        policy_seed=algorithm_seed + 2000,
    )
    final_summary = summarize_qmix(final_rows)
    if on_stage is not None:
        on_stage(
            f"[QMIX][{label}] complete "
            f"return={float(final_summary[0]['return_mean']):.6f} "
            f"success={float(final_summary[0]['success_rate']):.3f}"
        )

    export_dual_results(
        output=output,
        algo_section="qmix",
        raw=raw,
        protocol_sha=protocol_sha,
        log_filename="training_episode_log.csv",
        training_rows=training_rows,
        validation_rows=validation_rows,
        final_rows=final_rows,
        final_summary=final_summary,
        best_record=best_record,
        checkpoint_metadata=checkpoint_metadata,
        total_steps=total_steps,
        final_count=final_count,
        device=device,
        smoke=smoke,
    )

    comparisons = raw["comparisons"]
    paired_single = paired_reference_bootstrap_rows(
        final_rows,
        left_policy=POLICY,
        reference_path=ROOT / str(comparisons["single_jammer"]),
        right_policy="TABULAR_Q",
        algorithm_seed=algorithm_seed,
        stream_offset=0,
    )
    paired_tabular = paired_reference_bootstrap_rows(
        final_rows,
        left_policy=POLICY,
        reference_path=ROOT / str(comparisons["dual_masked_tabular"]),
        right_policy="DUAL_TABULAR_Q_MASKED",
        algorithm_seed=algorithm_seed,
        stream_offset=100,
    )
    if paired_single:
        write_csv(output / "paired_bootstrap_vs_single_q.csv", paired_single)
    if paired_tabular:
        write_csv(output / "paired_bootstrap_vs_dual_masked_tabular.csv", paired_tabular)


def run(
    output: Path,
    artifacts: Path,
    *,
    smoke: bool = False,
    device_name: str = "cpu",
    single_jammer_metrics: Path | None = None,
    dual_masked_tabular_metrics: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    on_validation: ValidationCallback | None = None,
    on_stage: StageCallback | None = None,
) -> None:
    """在冻结协议下端到端执行双干扰机 QMIX 训练、验证与 Final-C 评估。"""

    torch.set_num_threads(1)
    torch.manual_seed(65001)
    np.random.seed(65001)
    torch.use_deterministic_algorithms(True)

    raw = load_protocol(
        config_path,
        smoke=smoke,
        single_jammer_metrics=single_jammer_metrics,
        dual_masked_tabular_metrics=dual_masked_tabular_metrics,
    )
    config = _config(raw)
    device = torch.device(device_name)
    protocol_sha = file_sha256(config_path)

    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint = artifacts / "dual_qmix_selected.pt"

    training_rows, validation_rows, best_record, total_steps = _train_qmix_loop(
        raw=raw,
        config=config,
        device=device,
        smoke=smoke,
        checkpoint=checkpoint,
        protocol_sha=protocol_sha,
        on_validation=on_validation,
    )
    _evaluate_and_export(
        raw=raw,
        config=config,
        device=device,
        smoke=smoke,
        output=output,
        checkpoint=checkpoint,
        protocol_sha=protocol_sha,
        training_rows=training_rows,
        validation_rows=validation_rows,
        best_record=best_record,
        total_steps=total_steps,
        on_stage=on_stage,
    )


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=default_dual_cli_args(
            script_name="qmix_trainer.py",
            run_key="qmix",
            run_mode=RUN_MODE,
            device=DEVICE,
        ),
        script_name="qmix_trainer.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(description="第 6 章双干扰机协作 QMIX 独立训练器。")
    parser.add_argument("--output", type=Path, default=DEFAULT_DEBUG_ROOT / "qmix")
    parser.add_argument(
        "--artifacts", type=Path, default=DEFAULT_DEBUG_ROOT / "qmix" / "artifacts"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--single-jammer-metrics", type=Path)
    parser.add_argument("--dual-masked-tabular-metrics", type=Path)
    args = parser.parse_args(effective_argv)
    run(
        args.output,
        args.artifacts,
        smoke=args.smoke,
        device_name=args.device,
        single_jammer_metrics=args.single_jammer_metrics,
        dual_masked_tabular_metrics=args.dual_masked_tabular_metrics,
        on_validation=print_validation_progress,
        on_stage=print_stage_progress,
    )


if __name__ == "__main__":
    main()

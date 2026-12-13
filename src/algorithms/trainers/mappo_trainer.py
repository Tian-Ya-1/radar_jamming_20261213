"""第6章双干扰机协同 MAPPO 独立训练器（奖励对齐 Final-C 协议）。

VS Code 直接运行（无参数 -> 自动执行 CPU 快速 smoke 调试，输出至 ``local_runs/debug/mappo``）：
    python src/algorithms/trainers/mappo_trainer.py
自定义运行：
    python src/algorithms/trainers/mappo_trainer.py --smoke --device cuda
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
from algorithms.agents.dual_mappo import (
    DualMAPPOAgent,
    DualMAPPOBatch,
    DualMAPPOConfig,
    compute_gae,
    encode_mappo_observation,
)
from algorithms.common.bootstrap import paired_reference_bootstrap_rows
from algorithms.common.callbacks import (
    StageCallback,
    ValidationCallback,
    ValidationEvent,
    mean_metrics,
    print_stage_progress,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv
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
RUN_MODE = "formal"  # "smoke"（快速调试 -> local_runs/debug/mappo）| "formal"（正式全量 -> local_runs/formal/mappo）
DEVICE = "cuda"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

DEFAULT_CONFIG_PATH = protocol_path("mappo.yaml")
POLICY = "DUAL_MAPPO"


def load_protocol(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    smoke: bool = False,
    qmix_metrics: Path | None = None,
    single_jammer_metrics: Path | None = None,
) -> dict[str, object]:
    """加载并严格校验 ``protocols/mappo.yaml`` 冻结协议与双干扰机 CTDE 配置。"""

    raw = load_dual_protocol(
        config_path,
        expected_version="dual_jammer_mappo_reward_aligned_v0_1",
        label="MAPPO",
        smoke=smoke,
    )
    if not smoke:
        from algorithms.common.budgets import (
            DUAL_MAPPO_TOTAL_STEPS,
            DUAL_MAPPO_VALIDATION_INTERVAL_STEPS,
        )

        mappo_cfg = dict(raw["mappo"])
        mappo_cfg["total_environment_steps"] = DUAL_MAPPO_TOTAL_STEPS
        mappo_cfg["validation_interval_steps"] = DUAL_MAPPO_VALIDATION_INTERVAL_STEPS
        raw["mappo"] = mappo_cfg

    comparisons = dict(raw.get("comparisons", {}))
    if qmix_metrics is not None:
        comparisons["qmix"] = str(qmix_metrics)
    if single_jammer_metrics is not None:
        comparisons["single_jammer"] = str(single_jammer_metrics)
    raw["comparisons"] = comparisons
    return raw


def _config(raw: Mapping[str, object]) -> DualMAPPOConfig:
    """从已校验协议字典构造 ``DualMAPPOConfig`` 超参数对象。"""

    p = raw["mappo"]
    return DualMAPPOConfig(
        hidden_size=int(p["hidden_size"]),
        learning_rate=float(p["learning_rate"]),
        gamma=float(p["gamma"]),
        gae_lambda=float(p["gae_lambda"]),
        clip_coef=float(p["clip_coef"]),
        update_epochs=int(p["update_epochs"]),
        minibatch_size=int(p["minibatch_size"]),
        entropy_coef=float(p["entropy_coef"]),
        value_coef=float(p["value_coef"]),
        max_grad_norm=float(p["max_grad_norm"]),
        normalize_advantage=bool(p["normalize_advantage"]),
    )


def evaluate_mappo(
    agent: DualMAPPOAgent,
    episode_seeds: tuple[int, ...],
    *,
    resource_capacity: float,
    policy_seed: int,
) -> list[dict[str, object]]:
    """在可行动作掩码约束下对双干扰机 MAPPO 执行确定性分散评估。"""

    def select(obs, masks, rng):
        state, local_obs = encode_mappo_observation(obs, resource_capacity=resource_capacity)
        actions, _, _ = agent.select_actions(local_obs, masks, state, rng=rng, deterministic=True)
        return actions

    return evaluate_dual_episodes(
        policy_name=POLICY,
        episode_seeds=episode_seeds,
        policy_seed=policy_seed,
        select_actions_fn=select,
    )


def summarize_mappo(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """聚合双干扰机 MAPPO 逐回合评估结果。"""

    return summarize_dual_rows(POLICY, rows)


def _empty_rollout_buffer() -> dict[str, list[object]]:
    """创建一个空的 MAPPO 同策略（on-policy）轨迹采样缓存字典。"""

    return {
        key: []
        for key in (
            "states",
            "locals",
            "masks",
            "actions",
            "log_probs",
            "values",
            "rewards",
            "dones",
        )
    }


def _train_mappo_loop(
    *,
    raw: Mapping[str, object],
    config: DualMAPPOConfig,
    device: torch.device,
    smoke: bool,
    checkpoint: Path,
    protocol_sha: str,
    on_validation: ValidationCallback | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], int]:
    """执行双干扰机同策略 MAPPO 训练循环，并按验证集性能保存最优检查点。

    核心步骤：
    1. 每步编码全局状态与双机局部观测，使用集中式 Critic 估计状态价值，并按可行动作掩码采样联合动作。
    2. 采集满 ``rollout_steps`` 步（或到达总步数终点）后，通过 ``compute_gae`` 计算优势与回报，
       执行多轮小批量裁剪 PPO 更新并清空缓存。
    3. 到达验证间隔时在验证分区评估确定性贪心协作策略，择优保存 ``.pt`` 检查点。
    """

    p = raw["mappo"]
    algorithm_seed = int(raw["algorithm_seed"])
    resource_capacity = float(p["resource_capacity"])

    total_steps = 2048 if smoke else int(p["total_environment_steps"])
    rollout_steps = 256 if smoke else int(p["rollout_steps"])
    validation_interval = 512 if smoke else int(p["validation_interval_steps"])
    validation_count = 20 if smoke else int(p["validation_episodes"])

    env = DualJammerRadarEnv()
    train_low, train_high = [int(v) for v in raw["seed_partitions"]["training"]]
    validation_low = int(raw["seed_partitions"]["validation"][0])
    episode_seed = train_low
    observation, _ = env.reset(seed=episode_seed)
    initial_state, initial_locals = encode_mappo_observation(
        observation, resource_capacity=resource_capacity
    )
    agent = DualMAPPOAgent(
        n_agents=2,
        agent_observation_dim=initial_locals.shape[1],
        action_dim=env.n_single_actions,
        state_dim=initial_state.size,
        config=config,
        device=device,
    )
    # 独立随机流：spawn_key=(10,) 用于动作采样，spawn_key=(20,) 用于小批量打乱
    action_rng = np.random.default_rng(
        np.random.SeedSequence(algorithm_seed, spawn_key=(10,))
    )
    minibatch_rng = np.random.default_rng(
        np.random.SeedSequence(algorithm_seed, spawn_key=(20,))
    )

    rollout = _empty_rollout_buffer()
    update_rows: list[dict[str, object]] = []
    interval_start = 0  # 上一次验证时 update_rows 的长度，用于统计区间平均损失
    validation_rows: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    best_record: dict[str, object] | None = None
    update_index = 0
    last_done = False

    for global_step in range(1, total_steps + 1):
        # 第 1 步：编码双机观测并按可行动作掩码采样联合动作，记录价值与对数概率
        state, local_obs = encode_mappo_observation(
            observation, resource_capacity=resource_capacity
        )
        masks = feasible_action_mask(env, observation)
        actions, log_probs, value = agent.select_actions(
            local_obs, masks, state, rng=action_rng, deterministic=False
        )
        joint_action = env.encode_joint_action(int(actions[0]), int(actions[1]))
        next_observation, reward, terminated, truncated, info = env.step(joint_action)
        if info["action_fallback_1"] or info["action_fallback_2"]:
            raise RuntimeError("MAPPO training selected an infeasible action")
        done = bool(terminated or truncated)

        rollout["states"].append(state)
        rollout["locals"].append(local_obs)
        rollout["masks"].append(masks)
        rollout["actions"].append(actions)
        rollout["log_probs"].append(log_probs)
        rollout["values"].append(value)
        rollout["rewards"].append(float(reward))
        rollout["dones"].append(done)
        last_done = done

        if done:
            episode_seed += 1
            if episode_seed > train_high:
                raise RuntimeError("MAPPO training seed partition exhausted")
            observation, _ = env.reset(seed=episode_seed)
        else:
            observation = next_observation

        # 第 2 步：轨迹缓存满时计算 GAE 优势与目标回报，并执行裁剪 MAPPO 参数更新
        if len(rollout["rewards"]) >= rollout_steps or global_step == total_steps:
            if last_done:
                next_value = 0.0
            else:
                next_state, _ = encode_mappo_observation(
                    observation, resource_capacity=resource_capacity
                )
                next_value = agent.value(next_state)
            advantages, returns = compute_gae(
                np.asarray(rollout["rewards"]),
                np.asarray(rollout["values"]),
                np.asarray(rollout["dones"]),
                next_value=next_value,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            batch = DualMAPPOBatch(
                global_states=np.asarray(rollout["states"], dtype=np.float32),
                agent_observations=np.asarray(rollout["locals"], dtype=np.float32),
                action_masks=np.asarray(rollout["masks"], dtype=np.bool_),
                actions=np.asarray(rollout["actions"], dtype=np.int64),
                log_probs=np.asarray(rollout["log_probs"], dtype=np.float32),
                advantages=advantages,
                returns=returns,
            )
            agent.anneal_learning_rate(global_step / max(total_steps, 1))
            metrics = agent.update(batch, minibatch_rng)
            update_index += 1
            update_rows.append(
                {"global_step": global_step, "update": update_index, **metrics}
            )
            for values in rollout.values():
                values.clear()

        # 第 3 步：周期性验证评估，按验证集回报/成功率择优落盘检查点
        if global_step % validation_interval == 0 or global_step == total_steps:
            rows = evaluate_mappo(
                agent,
                tuple(range(validation_low, validation_low + validation_count)),
                resource_capacity=resource_capacity,
                policy_seed=algorithm_seed + 1000,
            )
            summary = summarize_mappo(rows)[0]
            if on_validation is not None:
                on_validation(
                    ValidationEvent(
                        family="MAPPO",
                        algorithm="MAPPO",
                        step=global_step,
                        total_steps=total_steps,
                        mean_return=float(summary["return_mean"]),
                        success_rate=float(summary["success_rate"]),
                        train_metrics=mean_metrics(
                            update_rows[interval_start:],
                            ("loss", "policy_loss", "value_loss", "entropy"),
                        ),
                    )
                )
            interval_start = len(update_rows)
            record = {
                "global_step": global_step,
                "validation_mean_return": summary["return_mean"],
                "validation_success_rate": summary["success_rate"],
                "updates": update_index,
            }
            validation_rows.append(record)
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
        raise RuntimeError("no MAPPO checkpoint selected")
    return update_rows, validation_rows, best_record, total_steps


def _evaluate_and_export(
    *,
    raw: Mapping[str, object],
    config: DualMAPPOConfig,
    device: torch.device,
    smoke: bool,
    output: Path,
    checkpoint: Path,
    protocol_sha: str,
    update_rows: list[dict[str, object]],
    validation_rows: list[dict[str, object]],
    best_record: Mapping[str, object],
    total_steps: int,
    on_stage: StageCallback | None,
) -> None:
    """重新加载验证最优的 MAPPO 检查点，在留出集评估并导出 CSV 表格、Bootstrap 检验与审计清单。"""

    p = raw["mappo"]
    algorithm_seed = int(raw["algorithm_seed"])
    resource_capacity = float(p["resource_capacity"])
    final_count = 50 if smoke else int(p["final_test_episodes"])
    final_low = int(raw["seed_partitions"]["final_test"][0])

    selected, checkpoint_metadata = DualMAPPOAgent.load_checkpoint(
        checkpoint, config=config, device=device
    )
    final_seeds = tuple(range(final_low, final_low + final_count))
    label = "development-smoke" if smoke else "Final-C"
    if on_stage is not None:
        on_stage(f"[MAPPO][{label}] start episodes={len(final_seeds)}")
    final_rows = evaluate_mappo(
        selected,
        final_seeds,
        resource_capacity=resource_capacity,
        policy_seed=algorithm_seed + 2000,
    )
    final_summary = summarize_mappo(final_rows)
    if on_stage is not None:
        on_stage(
            f"[MAPPO][{label}] complete "
            f"return={float(final_summary[0]['return_mean']):.6f} "
            f"success={float(final_summary[0]['success_rate']):.3f}"
        )

    export_dual_results(
        output=output,
        algo_section="mappo",
        raw=raw,
        protocol_sha=protocol_sha,
        log_filename="training_update_log.csv",
        training_rows=update_rows,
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
    paired_qmix = paired_reference_bootstrap_rows(
        final_rows,
        left_policy=POLICY,
        reference_path=ROOT / str(comparisons["qmix"]),
        right_policy="DUAL_QMIX",
        algorithm_seed=algorithm_seed,
        stream_offset=0,
    )
    paired_single = paired_reference_bootstrap_rows(
        final_rows,
        left_policy=POLICY,
        reference_path=ROOT / str(comparisons["single_jammer"]),
        right_policy="TABULAR_Q",
        algorithm_seed=algorithm_seed,
        stream_offset=100,
    )
    if paired_qmix:
        write_csv(output / "paired_bootstrap_vs_qmix.csv", paired_qmix)
    if paired_single:
        write_csv(output / "paired_bootstrap_vs_single_q.csv", paired_single)


def run(
    output: Path,
    artifacts: Path,
    *,
    smoke: bool = False,
    device_name: str = "cpu",
    qmix_metrics: Path | None = None,
    single_jammer_metrics: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    on_validation: ValidationCallback | None = None,
    on_stage: StageCallback | None = None,
) -> None:
    """在冻结协议下端到端执行双干扰机 MAPPO 训练、验证与 Final-C 评估。"""

    raw = load_protocol(
        config_path,
        smoke=smoke,
        qmix_metrics=qmix_metrics,
        single_jammer_metrics=single_jammer_metrics,
    )
    config = _config(raw)
    algorithm_seed = int(raw["algorithm_seed"])
    torch.set_num_threads(1)
    torch.manual_seed(algorithm_seed)
    np.random.seed(algorithm_seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    protocol_sha = file_sha256(config_path)

    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint = artifacts / "dual_mappo_selected.pt"

    update_rows, validation_rows, best_record, total_steps = _train_mappo_loop(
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
        update_rows=update_rows,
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
            script_name="mappo_trainer.py",
            run_key="mappo",
            run_mode=RUN_MODE,
            device=DEVICE,
        ),
        script_name="mappo_trainer.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(description="第 6 章双干扰机协作 MAPPO 独立训练器。")
    parser.add_argument("--output", type=Path, default=DEFAULT_DEBUG_ROOT / "mappo")
    parser.add_argument(
        "--artifacts", type=Path, default=DEFAULT_DEBUG_ROOT / "mappo" / "artifacts"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--qmix-metrics", type=Path)
    parser.add_argument("--single-jammer-metrics", type=Path)
    args = parser.parse_args(effective_argv)
    run(
        args.output,
        args.artifacts,
        smoke=args.smoke,
        device_name=args.device,
        qmix_metrics=args.qmix_metrics,
        single_jammer_metrics=args.single_jammer_metrics,
        on_validation=print_validation_progress,
        on_stage=print_stage_progress,
    )


if __name__ == "__main__":
    main()

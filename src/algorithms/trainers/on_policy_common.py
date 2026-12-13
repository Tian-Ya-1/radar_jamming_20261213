"""单机同策略强化学习训练器公共工具（PPO / LSTM-PPO / Hybrid-PPO / Hierarchical Hybrid-PPO）。

将原本分散在 4 个训练器中的重复工程逻辑（命令行解析、预算覆盖、滚动步长边界、
统一训练日志构造、周期验证与择优存盘）集中到本模块，使各算法训练器文件只保留
核心的轨迹采样与策略更新循环。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from algorithms.common.budgets import (
    SINGLE_DEEP_EVALUATION_INTERVAL,
    SINGLE_DEEP_TOTAL_STEPS,
    SINGLE_DEEP_VALIDATION_EPISODES,
)
from algorithms.common.callbacks import (
    ValidationCallback,
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.config import ExperimentConfig
from algorithms.common.formal_config import load_formal_experiment
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_csv
from algorithms.common.seeding import partition_seeds
from algorithms.trainers.single_eval import (
    better_checkpoint,
    resolve_device,
    summarize_evaluations,
)

STANDARD_PPO_METRIC_KEYS = (
    "loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
)


@dataclass(frozen=True)
class OnPolicySmokeOverrides:
    """用于快速烟雾测试（smoke test）的短时域同策略 PPO 超参数覆盖配置。"""

    total_steps: int
    rollout_steps: int
    update_epochs: int
    minibatch_size: int
    evaluation_interval: int
    validation_episodes: int


@dataclass
class RolloutCursor:
    """跨多个采样段维护的统一环境交互游标状态（兼容前馈、循环与分层策略）。"""

    observation: np.ndarray
    env_seed: int
    episode: int = 1
    episode_return: float = 0.0
    global_step: int = 0
    # 循环策略可选状态
    state: Any = None
    episode_start: bool = True
    episode_history: list[np.ndarray] = field(default_factory=list)
    # 分层策略可选统计
    episode_steps: int = 0
    episode_jam_count: int = 0


def default_standalone_cli_args(
    *,
    script_name: str,
    run_key: str,
    run_mode: str,
    scenario: str,
    device: str,
) -> tuple[str, ...]:
    """根据文件顶部直跑开关组装无参启动时的 CLI 参数。"""

    mode = validate_run_mode(run_mode, script_name=script_name)
    if mode == "smoke":
        return (
            "--scenario",
            scenario,
            "--smoke",
            "--device",
            device,
            "--output",
            str(DEFAULT_DEBUG_ROOT / f"{run_key}_{scenario}"),
        )
    return (
        "--scenario",
        scenario,
        "--device",
        device,
        "--output",
        f"local_runs/standalone/{run_key}_{scenario}",
    )


def apply_on_policy_budget(cfg: Any, *, smoke: bool) -> Any:
    """按 ``budgets.py`` 为同策略 PPO 配置应用正式全量或快速 smoke 预算。"""

    return replace(
        cfg,
        total_steps=256 if smoke else SINGLE_DEEP_TOTAL_STEPS,
        rollout_steps=64 if smoke else cfg.rollout_steps,
        update_epochs=2 if smoke else cfg.update_epochs,
        minibatch_size=32 if smoke else cfg.minibatch_size,
        evaluation_interval=128 if smoke else SINGLE_DEEP_EVALUATION_INTERVAL,
        validation_episodes=2 if smoke else SINGLE_DEEP_VALIDATION_EPISODES,
    )


def resolve_on_policy_smoke_config(
    experiment: ExperimentConfig,
    base_config: Any,
    smoke: OnPolicySmokeOverrides | None,
    *,
    label: str,
) -> Any:
    """校验可选 smoke 覆盖参数并返回实际生效的运行时配置对象。"""

    if smoke is None:
        return base_config
    if min(
        smoke.total_steps,
        smoke.rollout_steps,
        smoke.update_epochs,
        smoke.minibatch_size,
        smoke.evaluation_interval,
        smoke.validation_episodes,
    ) <= 0:
        raise ValueError(f"all {label} smoke overrides must be positive")
    if smoke.validation_episodes > experiment.partitions["validation"].size:
        raise ValueError(f"{label} smoke validation count exceeds validation partition")
    return replace(
        base_config,
        total_steps=smoke.total_steps,
        rollout_steps=smoke.rollout_steps,
        update_epochs=smoke.update_epochs,
        minibatch_size=smoke.minibatch_size,
        evaluation_interval=smoke.evaluation_interval,
        validation_episodes=smoke.validation_episodes,
    )


def next_rollout_end(
    global_step: int,
    *,
    rollout_steps: int,
    evaluation_interval: int,
    total_steps: int,
) -> int:
    """计算下一段采样截止步数，自动对齐验证间隔与总步数上限。"""

    next_eval = ((global_step // evaluation_interval) + 1) * evaluation_interval
    return min(global_step + rollout_steps, next_eval, total_steps)


def build_ppo_log_row(
    *,
    algorithm: str,
    record_type: str,
    step: int,
    episode: int,
    env_seed: int,
    episode_return: float,
    episode_length: int,
    metrics: Mapping[str, float] | None = None,
    metric_keys: Sequence[str] = STANDARD_PPO_METRIC_KEYS,
    validation_mean_return: float = 0.0,
    validation_success_rate: float = 0.0,
    extra_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """构造标准化的同策略训练/回合/验证 CSV 日志行。"""

    m = metrics or {}
    row: dict[str, object] = {
        "algorithm": algorithm,
        "record_type": record_type,
        "step": step,
        "episode": episode,
        "environment_seed": env_seed,
        "return": episode_return,
        "episode_length": episode_length,
        **{key: float(m.get(key, 0.0)) for key in metric_keys},
        "validation_mean_return": validation_mean_return,
        "validation_success_rate": validation_success_rate,
    }
    if extra_fields:
        row.update(extra_fields)
    return row


def maybe_validate_and_save_ppo(
    *,
    algorithm: str,
    agent: Any,
    experiment: ExperimentConfig,
    runtime: Any,
    cursor: RolloutCursor,
    episode_length: int,
    metrics: Mapping[str, float],
    best: tuple[float, float, int] | None,
    destination: Path,
    logs: list[dict[str, object]],
    on_validation: ValidationCallback | None,
    evaluate_fn: Callable[[], tuple[float, float, dict[str, float]]],
    metric_keys: Sequence[str] = STANDARD_PPO_METRIC_KEYS,
    progress_keys: Sequence[str] = ("loss", "policy_loss", "value_loss", "entropy"),
    extra_log_fields: Mapping[str, object] | None = None,
    checkpoint_extra_keys: Sequence[str] = (),
) -> tuple[float, float, int] | None:
    """若到达验证节点，则评估当前策略、汇报进度、记入日志并择优保存检查点。"""

    should_validate = (
        cursor.global_step % runtime.evaluation_interval == 0
        or cursor.global_step == runtime.total_steps
    )
    if not should_validate:
        return best

    mean_return, success_rate, extra_val_metrics = evaluate_fn()
    if on_validation is not None:
        family = "MDP" if experiment.scenario == "thesis_mdp" else "POMDP"
        on_validation(
            ValidationEvent(
                family=family,
                algorithm=algorithm,
                step=cursor.global_step,
                total_steps=runtime.total_steps,
                mean_return=mean_return,
                success_rate=success_rate,
                train_metrics=interval_log_means(
                    logs, record_type="update", keys=progress_keys
                ),
            )
        )

    merged_extra: dict[str, object] = dict(extra_log_fields or {})
    merged_extra.update(extra_val_metrics)
    logs.append(
        build_ppo_log_row(
            algorithm=algorithm,
            record_type="validation",
            step=cursor.global_step,
            episode=cursor.episode,
            env_seed=cursor.env_seed,
            episode_return=cursor.episode_return,
            episode_length=episode_length,
            metrics=metrics,
            metric_keys=metric_keys,
            validation_mean_return=mean_return,
            validation_success_rate=success_rate,
            extra_fields=merged_extra or None,
        )
    )
    candidate = (mean_return, success_rate, cursor.global_step)
    if better_checkpoint(candidate, best):
        best = candidate
        save_kwargs: dict[str, object] = {
            "global_step": cursor.global_step,
            "algorithm_seed": experiment.algorithm_seed,
            "experiment_config_sha256": experiment.source_sha256,
            "frozen_environment_commit": experiment.frozen_environment_commit,
            "validation_mean_return": mean_return,
            "validation_success_rate": success_rate,
        }
        for key in checkpoint_extra_keys:
            save_kwargs[key] = float(extra_val_metrics[key])
        agent.save_checkpoint(destination, **save_kwargs)
    return best


def run_single_trainer_cli(
    argv: list[str] | None,
    *,
    script_name: str,
    description: str,
    algorithm_tag: str,
    run_key: str,
    run_mode: str,
    default_scenario: str,
    default_device: str,
    checkpoint_prefix: str,
    load_config_fn: Callable[[bool], Any],
    train_fn: Callable[..., tuple[Any, list[dict[str, object]], Path, Mapping[str, object]]],
    eval_fn: Callable[[Any, str, Sequence[int], int], list[dict[str, object]]],
    eval_policy_index: int,
) -> None:
    """统一的单干扰机训练器 CLI 与 VS Code 直跑入口。"""

    default_args = default_standalone_cli_args(
        script_name=script_name,
        run_key=run_key,
        run_mode=run_mode,
        scenario=default_scenario,
        device=default_device,
    )
    effective_argv = resolve_cli_argv(
        argv, default_args=default_args, script_name=script_name, mode=run_mode
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scenario", choices=("mdp", "pomdp"), default=default_scenario)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(effective_argv)

    _, experiment = load_formal_experiment(args.scenario, smoke=args.smoke)
    cfg = load_config_fn(args.smoke)
    device = resolve_device(args.device)
    out_dir = args.output or (DEFAULT_DEBUG_ROOT / f"{run_key}_{args.scenario}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{checkpoint_prefix}_{args.scenario}_selected.pt"

    agent, logs, _, _ = train_fn(
        experiment,
        cfg,
        checkpoint_path=ckpt_path,
        device=device,
        on_validation=print_validation_progress,
    )
    write_csv(out_dir / "training_log.csv", logs)
    eval_seeds = partition_seeds(experiment, "validation", count=2 if args.smoke else 200)
    eval_rows = eval_fn(agent, experiment.scenario, eval_seeds, eval_policy_index)
    summary = summarize_evaluations(eval_rows, scenario=experiment.scenario)
    write_csv(out_dir / "summary.csv", summary)
    print(f"[{algorithm_tag}] saved checkpoint={ckpt_path} summary={summary[0]}", flush=True)


def evaluate_hybrid_episodes(
    *,
    policy_name: str,
    scenario: str,
    episode_seeds: Sequence[int],
    policy_index: int,
    select_action_fn: Callable[[np.ndarray, np.random.Generator], tuple[int, float]],
    include_jam_fractions: bool = False,
    zero_failure_on_mdp: bool = False,
) -> list[dict[str, object]]:
    """统一评估扁平/分层混合动作策略，避免在两个训练器中重复编写整段评估循环。"""

    from radar_jamming_env import FlatObservationWrapper, HybridActionWrapper, RadarJammingEnv

    from algorithms.common.seeding import SEED_NAMESPACES, child_rng

    base_env = RadarJammingEnv(scenario, debug_truth=True)
    hybrid_env = HybridActionWrapper(base_env)
    env = FlatObservationWrapper(hybrid_env)
    rows: list[dict[str, object]] = []

    for episode_seed in episode_seeds:
        observation, _ = env.reset(seed=int(episode_seed))
        policy_rng = child_rng(
            int(episode_seed),
            SEED_NAMESPACES["evaluation_policy"],
            int(policy_index),
        )
        total_return = resource_used = applied_intensity_sum = 0.0
        fallback_count = high_threat_count = length = 0
        active_intensity_count = jam_count = 0
        true_threats: list[float] = []
        action_counts = np.zeros(len(base_env.action_catalog), dtype=np.int64)
        pattern_counts = np.zeros(base_env.config.n_patterns, dtype=np.int64)
        terminal_reason = "horizon"

        for length in range(1, base_env.config.max_steps + 1):
            pattern, intensity = select_action_fn(np.asarray(observation), policy_rng)
            hybrid_action = {
                "pattern": int(pattern),
                "intensity": np.asarray([intensity], dtype=np.float32),
            }
            if not hybrid_env.action_space.contains(hybrid_action):
                raise ValueError(f"{policy_name} returned invalid action {hybrid_action!r}")
            jam_count += int(pattern > 0)
            pattern_counts[pattern] += 1
            observation, reward, terminated, truncated, info = env.step(hybrid_action)
            total_return += float(reward)
            resource_used += float(info["resource_used"])
            fallback_count += int(info["action_fallback"])
            action_counts[int(info["action_proxy_index"])] += 1
            applied_intensity = float(info["action_intensity"])
            applied_intensity_sum += applied_intensity
            active_intensity_count += int(applied_intensity > 0.0)
            truth = info["truth"]
            true_threats.append(float(truth["threat"]))
            high_threat_count += int(int(truth["mode"]) == base_env.config.failure_mode)
            if terminated or truncated:
                terminal_reason = str(info["terminal_reason"])
                break

        failure_flag = (
            0 if (zero_failure_on_mdp and scenario == "thesis_mdp") else int(terminal_reason == "failure")
        )
        row: dict[str, object] = {
            "scenario": scenario,
            "policy": policy_name,
            "seed": int(episode_seed),
            "return": total_return,
            "success": int(terminal_reason == "success"),
            "failure": failure_flag,
            "horizon": int(terminal_reason == "horizon"),
            "episode_length": length,
            "resource_used": resource_used,
            "fallback_count": fallback_count,
        }
        if include_jam_fractions:
            row["jam_fraction"] = jam_count / length
            row["no_jam_fraction"] = 1.0 - (jam_count / length)
        row["diagnostic_mean_true_threat"] = float(np.mean(true_threats))
        row["diagnostic_high_threat_occupancy"] = high_threat_count / length
        row["mean_applied_intensity"] = applied_intensity_sum / length
        row["mean_active_intensity"] = (
            applied_intensity_sum / active_intensity_count if active_intensity_count else 0.0
        )
        for action_index, count in enumerate(action_counts):
            row[f"action_{action_index}_count"] = int(count)
        for pattern_index, count in enumerate(pattern_counts):
            row[f"pattern_{pattern_index}_count"] = int(count)
        rows.append(row)

    env.close()
    return rows

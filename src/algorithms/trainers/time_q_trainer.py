"""第4章 50k 回合时间感知表格型 Q-learning 独立训练器（奖励对齐 Final-C 协议）。

VS Code 直接运行（无参数 -> 自动执行快速 smoke 调试，输出至 ``local_runs/debug/time_q``）：
    python src/algorithms/trainers/time_q_trainer.py
自定义运行：
    python src/algorithms/trainers/time_q_trainer.py --smoke --output local_runs/debug/time_q
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import yaml

from algorithms.agents.time_aware_tabular_q import (
    TimeAwareQConfig,
    TimeAwareTabularQAgent,
    linear_epsilon,
)
from algorithms.common.callbacks import (
    StageCallback,
    ValidationCallback,
    ValidationEvent,
    print_stage_progress,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.config import SeedPartition
from algorithms.common.constants import FROZEN_ENVIRONMENT_COMMIT
from algorithms.common.final_c import (
    assert_disjoint,
    assert_final_c_partition,
    final_c_seeds,
)
from algorithms.common.paths import DEFAULT_DEBUG_ROOT, protocol_path
from algorithms.common.reporting import (
    file_sha256,
    read_csv_rows,
    write_csv,
    write_json,
)
from algorithms.common.seeding import (
    EnvironmentSeedStream,
    SEED_NAMESPACES,
    child_rng,
    seed_everything,
)
from algorithms.trainers.single_eval import (
    EvaluationPolicy,
    better_checkpoint,
    evaluate_policy,
    make_mdp_env,
    paired_bootstrap_difference,
    summarize_evaluations,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "formal"  # "smoke"（快速调试 -> local_runs/debug/time_q）| "formal"（正式 25k 回合 -> local_runs/formal/time_q）
DEEP_METRICS_PATH = Path("local_runs/formal/mdp/final_episode_metrics.csv")  # formal 模式下用于配对 Bootstrap 对比
# ==============================================================================

DEFAULT_CONFIG_PATH = protocol_path("time_q.yaml")
FROZEN_ENV = FROZEN_ENVIRONMENT_COMMIT
DEEP_POLICIES = ("DQN", "PPO", "LSTM_PPO")
BOOTSTRAP_METRICS = (
    "return",
    "success",
    "horizon",
    "episode_length",
    "resource_used",
    "fallback_count",
)


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="time_q_trainer.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--output",
            str(DEFAULT_DEBUG_ROOT / "time_q"),
            "--artifacts",
            str(DEFAULT_DEBUG_ROOT / "time_q" / "artifacts"),
        )
    args = [
        "--output",
        "local_runs/formal/time_q",
        "--artifacts",
        "local_runs/formal_artifacts/time_q",
    ]
    if DEEP_METRICS_PATH.is_file():
        args.extend(["--deep-metrics", str(DEEP_METRICS_PATH)])
    return tuple(args)


def load_protocol(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    """加载并严格校验 ``protocols/time_q.yaml`` 冻结协议与种子分区。"""

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw["version"] != "mdp_qlearning_time_reward_aligned_v0_1":
        raise ValueError("unexpected reward-aligned Q-learning protocol")
    if raw["scenario"] != "thesis_mdp":
        raise ValueError("time-aware Q-learning must use thesis_mdp")
    if raw.get("frozen_environment_commit") != FROZEN_ENV:
        raise ValueError("reward-aligned environment revision changed")
    if raw.get("evaluation_revision") != "reward_aligned_final_c_v0_1":
        raise ValueError("Q-learning evaluation revision changed")
    if int(raw["algorithm_seed"]) != 61001:
        raise ValueError("Q-learning algorithm seed changed")

    q = raw["q_learning"]
    expected = {
        "train_episodes": 50000,
        "validation_interval_episodes": 5000,
        "validation_episodes": 200,
        "final_test_episodes": 1000,
        "alpha": 0.10,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_episodes": 4000,
        "mode_count": 4,
        "threat_bins": 5,
        "resource_bins": 5,
        "time_bins": 8,
        "q_initialization": 0.0,
    }
    for key, value in expected.items():
        if float(q[key]) != float(value):
            raise ValueError(f"q_learning.{key} changed")

    training = tuple(int(v) for v in raw["seed_partitions"]["training"])
    validation = tuple(int(v) for v in raw["seed_partitions"]["validation"])
    final_test = tuple(int(v) for v in raw["seed_partitions"]["final_test"])
    if training != (160000, 219999) or validation != (221000, 221199):
        raise ValueError("Q-learning training/validation partition changed")
    assert_final_c_partition(*final_test)
    assert_disjoint(training=training, validation=validation)
    return raw


def _agent_config(raw: Mapping[str, object]) -> TimeAwareQConfig:
    """从已校验的 YAML 协议字典提取 ``TimeAwareQConfig`` 超参数对象。"""

    q = raw["q_learning"]
    return TimeAwareQConfig(
        alpha=float(q["alpha"]),
        gamma=float(q["gamma"]),
        epsilon_start=float(q["epsilon_start"]),
        epsilon_end=float(q["epsilon_end"]),
        epsilon_decay_episodes=int(q["epsilon_decay_episodes"]),
        threat_bins=int(q["threat_bins"]),
        resource_bins=int(q["resource_bins"]),
        time_bins=int(q["time_bins"]),
        q_initialization=float(q["q_initialization"]),
    )


def _policy(agent: TimeAwareTabularQAgent) -> EvaluationPolicy:
    """将时间感知 Q 表智能体封装为统一评估器所需的纯贪心策略接口。"""

    def select(
        observation,
        action_names: Sequence[str],
        rng: np.random.Generator,
    ) -> int:
        del action_names
        if not isinstance(observation, Mapping):
            raise TypeError("time-aware Q requires dictionary MDP observation")
        return agent.greedy_action(observation, rng)

    return EvaluationPolicy("TABULAR_Q", select, False)


def _policy_change(previous: dict | None, current: dict) -> tuple[float, int, int]:
    """计算相邻两次验证点之间共同访问状态下贪心动作发生变化的比例（收敛诊断指标）。"""

    if previous is None:
        return float("nan"), 0, len(current)
    common = sorted(set(previous) & set(current))
    if not common:
        return float("nan"), 0, len(current)
    changed = sum(int(previous[s] != current[s]) for s in common)
    return changed / len(common), len(common), len(current)


def _read_csv(path: Path) -> list[dict[str, object]]:
    """读取 UTF-8 CSV 为字典列表（委托至公共 ``reporting.read_csv_rows``）。"""

    return read_csv_rows(path)


def _train_time_q_loop(
    *,
    config: TimeAwareQConfig,
    train_episodes: int,
    eval_interval: int,
    validation_count: int,
    checkpoint: Path,
    on_validation: ValidationCallback | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """执行回合制时间感知表格 Q-Learning 训练循环，并按验证集性能保存最优检查点。

    训练流程：
    1. 每个回合从固定训练种子分区 ``[160000, 219999]`` 顺序抽取环境种子。
    2. 按回合线性衰减探索率 ``epsilon``，在 ``thesis_mdp`` 中单步交互并执行表格 TD(0) 更新。
    3. 每隔 ``eval_interval`` 回合（及最后一个回合）在独立验证集上评估贪心策略，
       同时统计两次验证间共同访问状态的贪心策略变化率（收敛诊断指标），若优于历史最佳则保存 ``.npz``。
    """

    base_env, env = make_mdp_env(debug_truth=False, flat=False)
    agent = TimeAwareTabularQAgent(
        env.action_space.n,
        config,
        child_rng(61001, SEED_NAMESPACES["tabular_action"]),
    )
    train_seeds = EnvironmentSeedStream(SeedPartition(160000, 219999))
    validation_seeds = tuple(range(221000, 221000 + validation_count))
    validation_rows: list[dict[str, object]] = []
    episode_rows: list[dict[str, object]] = []
    previous_signature = None
    best = None
    best_record = None
    td_interval: list[float] = []

    for episode in range(1, train_episodes + 1):
        env_seed = train_seeds.next()
        observation, _ = env.reset(seed=env_seed)
        # epsilon 按回合索引（0-based）线性衰减
        epsilon = linear_epsilon(episode - 1, config)
        total_return = 0.0
        td_sum = 0.0
        length = 0

        # 单回合环境交互与实时表格 TD(0) 更新
        for length in range(1, base_env.config.max_steps + 1):
            action = agent.select_action(observation, epsilon)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            td_sum += abs(
                agent.update(observation, action, reward, next_observation, done)
            )
            total_return += float(reward)
            observation = next_observation
            if done:
                break

        td_mean = td_sum / max(length, 1)
        td_interval.append(td_mean)
        episode_rows.append(
            {
                "algorithm": "TABULAR_Q",
                "record_type": "episode",
                "episode": episode,
                "environment_seed": env_seed,
                "return": total_return,
                "episode_length": length,
                "epsilon": epsilon,
                "td_abs_mean": td_mean,
            }
        )

        # 定期验证评估与贪心策略漂移（收敛稳定性）审计
        if episode % eval_interval == 0 or episode == train_episodes:
            rows = evaluate_policy(
                _policy(agent),
                scenario="thesis_mdp",
                episode_seeds=validation_seeds,
                policy_index=910,
            )
            mean_return = float(np.mean([float(r["return"]) for r in rows]))
            success_rate = float(np.mean([float(r["success"]) for r in rows]))
            if on_validation is not None:
                on_validation(
                    ValidationEvent(
                        family="TIME-Q",
                        algorithm="TABULAR_Q",
                        step=episode,
                        total_steps=train_episodes,
                        mean_return=mean_return,
                        success_rate=success_rate,
                        train_metrics=(
                            (("td_abs_mean", float(np.mean(td_interval))),)
                            if td_interval
                            else ()
                        ),
                    )
                )
            signature = agent.policy_signature()
            change_rate, common_states, visited_states = _policy_change(
                previous_signature, signature
            )
            record = {
                "algorithm": "TABULAR_Q",
                "episode": episode,
                "validation_mean_return": mean_return,
                "validation_success_rate": success_rate,
                "epsilon": epsilon,
                "td_abs_mean_last_interval": float(np.mean(td_interval)),
                "greedy_policy_change_rate": change_rate,
                "common_states_for_change_rate": common_states,
                "visited_discrete_states": visited_states,
            }
            validation_rows.append(record)
            td_interval.clear()
            previous_signature = signature
            # 模型选择优先级：验证平均回报最高 > 验证成功率最高 > 回合数更早
            candidate = (mean_return, success_rate, episode)
            if better_checkpoint(candidate, best):
                best = candidate
                best_record = dict(record)
                agent.save(checkpoint)

    env.close()
    if best_record is None:
        raise RuntimeError("no Q-learning checkpoint selected")
    return validation_rows, episode_rows, best_record


def _evaluate_final_and_paired(
    *,
    checkpoint: Path,
    config: TimeAwareQConfig,
    smoke: bool,
    final_count: int,
    deep_metrics: Path | None,
    output: Path,
    on_stage: StageCallback | None,
) -> tuple[tuple[int, ...], list[dict[str, object]], list[dict[str, object]]]:
    """重新加载验证最优的 Q 表，在留出测试集（Final-C）上评估，并计算与深度 RL 基线的配对 Bootstrap 差异。"""

    eval_env_base, eval_env = make_mdp_env(debug_truth=False, flat=False)
    selected = TimeAwareTabularQAgent.load(
        checkpoint,
        config=config,
        rng=child_rng(61001, SEED_NAMESPACES["tabular_action"]),
        expected_actions=eval_env.action_space.n,
    )
    eval_env.close()
    eval_env_base.close()

    # smoke 模式使用开发留出块，正式模式使用冻结的 Final-C 测试分区
    final_seeds = (
        tuple(range(221100, 221100 + final_count))
        if smoke
        else final_c_seeds(count=final_count)
    )
    label = "development-smoke" if smoke else "Final-C"
    if on_stage is not None:
        on_stage(f"[TIME-Q][{label}] start episodes={len(final_seeds)}")
    final_rows = evaluate_policy(
        _policy(selected),
        scenario="thesis_mdp",
        episode_seeds=final_seeds,
        policy_index=911,
    )
    summary = summarize_evaluations(final_rows, scenario="thesis_mdp")
    if on_stage is not None:
        on_stage(
            f"[TIME-Q][{label}] complete "
            f"return={float(summary[0]['return_mean']):.6f} "
            f"success={float(summary[0]['success_rate']):.3f}"
        )

    # 正式评估且提供深度强化学习对比指标文件时，输出与 DQN/PPO/HYBRID_PPO 的配对 Bootstrap 置信区间
    if not smoke and deep_metrics is not None:
        if not deep_metrics.is_file():
            raise FileNotFoundError(deep_metrics)
        deep_rows = [
            r for r in _read_csv(deep_metrics) if r.get("policy") in DEEP_POLICIES
        ]
        combined = deep_rows + final_rows
        paired_rows: list[dict[str, object]] = []
        stream = 0
        for right in DEEP_POLICIES:
            for metric in BOOTSTRAP_METRICS:
                result = paired_bootstrap_difference(
                    combined,
                    left_policy="TABULAR_Q",
                    right_policy=right,
                    metric=metric,
                    resamples=2000,
                    stream=stream,
                )
                paired_rows.append(
                    {
                        "left_policy": "TABULAR_Q",
                        "right_policy": right,
                        "metric": metric,
                        **result,
                    }
                )
                stream += 1
        write_csv(output / "paired_bootstrap_vs_deep.csv", paired_rows)

    return final_seeds, final_rows, summary


def _build_manifest(
    *,
    raw: Mapping[str, object],
    config_path: Path,
    train_episodes: int,
    eval_interval: int,
    validation_count: int,
    best_record: Mapping[str, object],
    final_seeds: Sequence[int],
    final_count: int,
    checkpoint: Path,
    deep_metrics: Path | None,
    smoke: bool,
) -> dict[str, object]:
    """构造可复现审计清单 JSON，完整记录协议哈希、状态离散化规格、选中检查点与运行环境。"""

    return {
        "protocol_version": raw["version"],
        "protocol_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "frozen_environment_commit": FROZEN_ENV,
        "evaluation_revision": raw["evaluation_revision"],
        "scenario": "thesis_mdp",
        "algorithm_seed": 61001,
        "training_seed_scope": "single",
        "state_key": ["mode", "threat_bin", "resource_bin", "time_bin"],
        "discretization": {
            "mode_count": 4,
            "threat_bins": 5,
            "resource_bins": 5,
            "time_bins": 8,
            "maximum_states": 800,
        },
        "train_episodes": train_episodes,
        "validation_interval_episodes": eval_interval,
        "validation_episodes_per_checkpoint": validation_count,
        "checkpoint_selection": "max validation return; then validation success; then earlier episode",
        "selected": best_record,
        "final_holdout": "development-smoke" if smoke else "Final-C",
        "final_test_partition": [final_seeds[0], final_seeds[-1]],
        "final_test_episodes": final_count,
        "final_c_accessed": not smoke,
        "checkpoint_sha256": file_sha256(checkpoint),
        "pomdp_tabular_q": "excluded by thesis protocol",
        "deep_metrics": str(deep_metrics) if deep_metrics is not None else None,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_num_threads": torch.get_num_threads(),
        },
        "interpretation": "fixed single training seed; Final-C is evaluation-only",
        "smoke": smoke,
    }


def run(
    output: Path,
    artifacts: Path,
    *,
    smoke: bool = False,
    deep_metrics: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    on_validation: ValidationCallback | None = None,
    on_stage: StageCallback | None = None,
) -> None:
    """端到端运行冻结协议下的第 4 章时间感知表格 Q-Learning 实验。"""

    # 第 1 步：加载协议配置并固定单线程确定性随机种子
    from algorithms.common.budgets import (
        SINGLE_DEEP_VALIDATION_EPISODES,
        TIME_Q_EPSILON_DECAY_EPISODES,
        TIME_Q_TRAIN_EPISODES,
        TIME_Q_VALIDATION_INTERVAL_EPISODES,
    )

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    raw = load_protocol(config_path)
    qraw = raw["q_learning"]
    config = _agent_config(raw)
    if not smoke:
        config = TimeAwareQConfig(
            alpha=config.alpha,
            gamma=config.gamma,
            epsilon_start=config.epsilon_start,
            epsilon_end=config.epsilon_end,
            epsilon_decay_episodes=TIME_Q_EPSILON_DECAY_EPISODES,
            threat_bins=config.threat_bins,
            resource_bins=config.resource_bins,
            time_bins=config.time_bins,
            q_initialization=config.q_initialization,
        )
    seed_everything(61001)

    train_episodes = 100 if smoke else TIME_Q_TRAIN_EPISODES
    eval_interval = 50 if smoke else TIME_Q_VALIDATION_INTERVAL_EPISODES
    validation_count = 4 if smoke else SINGLE_DEEP_VALIDATION_EPISODES
    final_count = 8 if smoke else int(qraw["final_test_episodes"])

    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint = artifacts / "tabular_q_time_mdp_selected.npz"

    # 第 2 步：执行时间感知 Q 表训练并保存验证集最优检查点
    validation_rows, episode_rows, best_record = _train_time_q_loop(
        config=config,
        train_episodes=train_episodes,
        eval_interval=eval_interval,
        validation_count=validation_count,
        checkpoint=checkpoint,
        on_validation=on_validation,
    )

    # 第 3 步：在留出集（smoke 验证块或正式 Final-C）上评估并执行配对 Bootstrap 统计检验
    final_seeds, final_rows, summary = _evaluate_final_and_paired(
        checkpoint=checkpoint,
        config=config,
        smoke=smoke,
        final_count=final_count,
        deep_metrics=deep_metrics,
        output=output,
        on_stage=on_stage,
    )

    # 第 4 步：落盘训练日志、验证曲线、最终评估指标表与可复现清单 JSON
    write_csv(output / "validation_curve.csv", validation_rows)
    write_csv(output / "training_episode_log.csv", episode_rows)
    write_csv(output / "final_episode_metrics.csv", final_rows)
    write_csv(output / "final_algorithm_summary.csv", summary)
    manifest = _build_manifest(
        raw=raw,
        config_path=config_path,
        train_episodes=train_episodes,
        eval_interval=eval_interval,
        validation_count=validation_count,
        best_record=best_record,
        final_seeds=final_seeds,
        final_count=final_count,
        checkpoint=checkpoint,
        deep_metrics=deep_metrics,
        smoke=smoke,
    )
    write_json(output / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="time_q_trainer.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="第 4 章时间感知表格 Q-Learning 独立训练器（含时间桶离散化）。"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_DEBUG_ROOT / "time_q")
    parser.add_argument(
        "--artifacts", type=Path, default=DEFAULT_DEBUG_ROOT / "time_q" / "artifacts"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deep-metrics", type=Path)
    args = parser.parse_args(effective_argv)
    run(
        args.output,
        args.artifacts,
        smoke=args.smoke,
        deep_metrics=args.deep_metrics,
        on_validation=print_validation_progress,
        on_stage=print_stage_progress,
    )


if __name__ == "__main__":
    main()

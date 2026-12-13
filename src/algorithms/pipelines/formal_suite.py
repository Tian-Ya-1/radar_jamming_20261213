"""第 4 章（MDP）与第 5 章（POMDP）正式单种子 6 算法对比套件总控流水线。

支持的 6 种策略：
``TABULAR_Q``、``DQN``、``PPO``、``LSTM_PPO``、``HYBRID_PPO``、``HIERARCHICAL_HYBRID_PPO``。
支持通过 ``--only ppo,dqn`` 仅重跑部分策略；当目标输出目录已存在同场景、同预算、同测试集的结果时，会自动增量合并更新对应策略的曲线、明细、汇总与统计检验表，保留其余已跑策略结果。

在 VS Code 中无参直接运行（自动启用 CPU 上的快速 MDP PPO ``--smoke`` 调试）：
    python src/algorithms/pipelines/formal_suite.py
自定义命令行运行示例：
    python src/algorithms/pipelines/formal_suite.py --scenario mdp --smoke
    python src/algorithms/pipelines/formal_suite.py --scenario pomdp --only ppo,dqn --smoke
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

# 支持直接以脚本形式运行，将项目 src/ 目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from algorithms.common.callbacks import ValidationCallback, print_validation_progress
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.config import ExperimentConfig
from algorithms.common.formal_config import load_formal_experiment
from algorithms.common.paths import DEFAULT_DEBUG_ROOT, ROOT
from algorithms.common.reporting import (
    file_sha256,
    read_csv_rows,
    read_json,
    write_csv,
    write_json,
)
from algorithms.common.seeding import partition_seeds
from algorithms.trainers.dqn_trainer import train_dqn
from algorithms.trainers.hierarchical_ppo_trainer import (
    evaluate_hierarchical_hybrid_ppo,
    load_runtime_hierarchical_config,
    train_hierarchical_hybrid_ppo,
)
from algorithms.trainers.hybrid_ppo_trainer import (
    evaluate_hybrid_ppo,
    load_runtime_hybrid_config,
    train_hybrid_ppo,
)
from algorithms.trainers.lstm_ppo_trainer import (
    evaluate_lstm_ppo,
    load_runtime_lstm_config,
    train_lstm_ppo,
)
from algorithms.trainers.ppo_trainer import load_runtime_ppo_config, train_ppo
from algorithms.trainers.single_eval import (
    dqn_policy,
    evaluate_policy,
    paired_bootstrap_difference,
    ppo_policy,
    resolve_device,
    summarize_evaluations,
    tabular_policy,
)
from algorithms.trainers.tabular_q_trainer import train_tabular_q, validate_tabular_q

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"         # "smoke"（快速调试 -> local_runs/debug/）| "formal"（正式全量 -> local_runs/formal/）
SCENARIO = "mdp"           # "mdp"（第 4 章完全可观测）| "pomdp"（第 5 章部分可观测）
DEVICE = "cpu"             # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
ONLY_POLICIES: str | None = None  # 指定子集如 "dqn,ppo"；为 None 时 smoke 默认仅跑 "ppo"，formal 默认跑全部 6 算法
# ==============================================================================

# 规范化的 6 种对比策略顺序（输出表与统计检验均遵循此顺序）
POLICIES = (
    "TABULAR_Q",
    "DQN",
    "PPO",
    "LSTM_PPO",
    "HYBRID_PPO",
    "HIERARCHICAL_HYBRID_PPO",
)
# CLI 参数 ``--only`` 支持的小写别名映射
POLICY_ALIASES = {
    "tabular_q": "TABULAR_Q",
    "q": "TABULAR_Q",
    "dqn": "DQN",
    "ppo": "PPO",
    "lstm": "LSTM_PPO",
    "lstm_ppo": "LSTM_PPO",
    "hybrid": "HYBRID_PPO",
    "hybrid_ppo": "HYBRID_PPO",
    "hierarchical": "HIERARCHICAL_HYBRID_PPO",
    "hierarchical_hybrid_ppo": "HIERARCHICAL_HYBRID_PPO",
}
# 配对 Bootstrap 显著性检验覆盖的 6 项核心评估指标
BOOTSTRAP_METRICS = (
    "return",
    "success",
    "horizon",
    "episode_length",
    "resource_used",
    "fallback_count",
)
# 各策略对应的训练过程日志文件名
LOG_FILENAMES = {
    "TABULAR_Q": "training_log_tabular_q.csv",
    "DQN": "training_log_dqn.csv",
    "PPO": "training_log_ppo.csv",
    "LSTM_PPO": "training_log_lstm_ppo.csv",
    "HYBRID_PPO": "training_log_hybrid_ppo.csv",
    "HIERARCHICAL_HYBRID_PPO": "training_log_hierarchical_hybrid_ppo.csv",
}


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / SCENARIO / DEVICE / ONLY_POLICIES`` 组装直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="formal_suite.py")
    if mode == "smoke":
        args = [
            "--scenario",
            SCENARIO,
            "--device",
            DEVICE,
            "--smoke",
            "--output-root",
            str(DEFAULT_DEBUG_ROOT / "formal"),
            "--artifact-root",
            str(DEFAULT_DEBUG_ROOT / "formal_artifacts"),
        ]
        only = "ppo" if ONLY_POLICIES is None else ONLY_POLICIES
        if only.strip().lower() != "all":
            args.extend(["--only", only])
        return tuple(args)

    args = [
        "--scenario",
        SCENARIO,
        "--device",
        DEVICE,
        "--output-root",
        "local_runs/formal",
        "--artifact-root",
        "local_runs/formal_artifacts",
    ]
    if ONLY_POLICIES and ONLY_POLICIES.strip().lower() != "all":
        args.extend(["--only", ONLY_POLICIES])
    return tuple(args)


@dataclass
class _TrainingBundle:
    """``formal_suite`` 训练阶段返回的汇总数据包。"""

    trained_agents: dict[str, object]  # 策略名 -> 已加载的验证最优智能体实例
    checkpoint_paths: dict[str, Path]  # 策略名 -> 检查点磁盘路径
    training_logs: dict[str, list[dict[str, object]]]  # 策略名 -> 完整训练日志列表
    validation_rows: list[dict[str, object]]  # 所有策略汇总后的精简验证曲线行
    selected: dict[str, object]  # 策略名 -> 入选验证节点的指标摘要


def parse_only_policies(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """解析 ``--only`` 策略过滤参数，按 ``POLICIES`` 规范顺序返回标准策略名元组。"""

    if raw is None:
        return POLICIES
    tokens = [
        t.strip().lower()
        for t in (raw.split(",") if isinstance(raw, str) else raw)
        if t.strip()
    ]
    if not tokens:
        return POLICIES
    requested: set[str] = set()
    for token in tokens:
        if token not in POLICY_ALIASES:
            valid = ", ".join(sorted(POLICY_ALIASES))
            raise ValueError(f"unknown policy {token!r}; expected one of: {valid}")
        requested.add(POLICY_ALIASES[token])
    return tuple(policy for policy in POLICIES if policy in requested)


def _selected_from_logs(logs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """从训练日志的验证记录中选出最优节点（回报最高 > 成功率最高 > 步数更早）。"""

    rows = [row for row in logs if row.get("record_type") == "validation"]
    if not rows:
        raise ValueError("no validation rows available for checkpoint selection")
    row = max(
        rows,
        key=lambda item: (
            float(item["validation_mean_return"]),
            float(item["validation_success_rate"]),
            -int(item["step"]),
        ),
    )
    return {
        "step": int(row["step"]),
        "validation_mean_return": float(row["validation_mean_return"]),
        "validation_success_rate": float(row["validation_success_rate"]),
    }


def _compact_validation(logs: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """从完整训练日志中抽取精简验证曲线行，便于汇总到 ``validation_curve.csv``。"""

    rows: list[dict[str, object]] = []
    for row in logs:
        if row.get("record_type") != "validation":
            continue
        item: dict[str, object] = {
            "algorithm": str(row["algorithm"]),
            "step": int(row["step"]),
            "validation_mean_return": float(row["validation_mean_return"]),
            "validation_success_rate": float(row["validation_success_rate"]),
        }
        for key in ("validation_jam_fraction", "validation_mean_active_intensity"):
            if key in row:
                item[key] = float(row[key])
        rows.append(item)
    return rows


def _paired_bootstrap(
    rows: Sequence[Mapping[str, object]],
    *,
    policies: Sequence[str],
    resamples: int,
) -> list[dict[str, object]]:
    """对所有参与对比的策略两两组合与 6 项核心指标执行配对 Bootstrap 差异估计。"""

    output: list[dict[str, object]] = []
    stream = 0
    for left, right in combinations(policies, 2):
        for metric in BOOTSTRAP_METRICS:
            result = paired_bootstrap_difference(
                rows,
                left_policy=left,
                right_policy=right,
                metric=metric,
                resamples=resamples,
                stream=stream,
            )
            stream += 1
            output.append(
                {
                    "left_policy": left,
                    "right_policy": right,
                    "metric": metric,
                    **result,
                }
            )
    return output


def _evaluation_seeds(
    experiment: ExperimentConfig, *, smoke: bool
) -> tuple[tuple[int, ...], str]:
    """根据运行模式选择最终评估种子块（smoke 使用验证分区，正式模式使用冻结 Final-C）。"""

    if smoke:
        # 烟雾调试严格限制在验证分区内，绝不触碰 Final-C 留出测试集
        return partition_seeds(experiment, "validation", count=4), "validation_smoke"
    return (
        partition_seeds(experiment, "thesis_main_test", final_test=True),
        "Final-C",
    )


def _train_selected_policies(
    *,
    scenario: str,
    family: str,
    experiment: ExperimentConfig,
    active_policies: tuple[str, ...],
    smoke: bool,
    device: torch.device,
    checkpoints: Path,
    q_budgets: tuple[int, ...],
    validation_count: int,
    on_validation: ValidationCallback | None,
) -> _TrainingBundle:
    """依次调用各独立算法训练器完成训练，并收集检查点、训练日志与验证曲线。"""

    ppo_cfg = load_runtime_ppo_config(smoke=smoke)
    lstm_cfg = load_runtime_lstm_config(smoke=smoke)
    hybrid_cfg = load_runtime_hybrid_config(smoke=smoke)
    hierarchical_cfg = load_runtime_hierarchical_config(smoke=smoke)

    validation_rows: list[dict[str, object]] = []
    selected: dict[str, object] = {}
    trained_agents: dict[str, object] = {}
    checkpoint_paths: dict[str, Path] = {}
    training_logs: dict[str, list[dict[str, object]]] = {}

    # 表格 Q-Learning 按阶梯预算重训并记录验证曲线
    if "TABULAR_Q" in active_policies:
        q_agent = None
        q_logs: list[dict[str, object]] = []
        for budget in q_budgets:
            q_agent, q_logs = train_tabular_q(
                experiment,
                train_episodes=budget,
                epsilon_decay_episodes=experiment.tabular_q.epsilon_decay_episodes,
            )
            validation_rows.append(
                validate_tabular_q(
                    q_agent,
                    experiment,
                    budget=budget,
                    count=validation_count,
                    total_budget=q_budgets[-1],
                    on_validation=on_validation,
                )
            )
        assert q_agent is not None
        q_path = checkpoints / f"tabular_q_{scenario}_final.npz"
        q_agent.save(q_path)
        trained_agents["TABULAR_Q"] = q_agent
        checkpoint_paths["TABULAR_Q"] = q_path
        training_logs["TABULAR_Q"] = q_logs
        selected["TABULAR_Q"] = {"step": q_budgets[-1]}
        print(f"[{family}][TABULAR_Q] training complete", flush=True)

    # 5 种深度强化学习算法按统一规格表逐一调度训练
    deep_specs = (
        ("DQN", f"dqn_{scenario}_selected.pt", lambda p: train_dqn(experiment, checkpoint_path=p, device=device, on_validation=on_validation)),
        ("PPO", f"ppo_{scenario}_selected.pt", lambda p: train_ppo(experiment, ppo_cfg, checkpoint_path=p, device=device, on_validation=on_validation)),
        ("LSTM_PPO", f"lstm_ppo_{scenario}_selected.pt", lambda p: train_lstm_ppo(experiment, lstm_cfg, checkpoint_path=p, device=device, on_validation=on_validation)),
        ("HYBRID_PPO", f"hybrid_ppo_{scenario}_selected.pt", lambda p: train_hybrid_ppo(experiment, hybrid_cfg, checkpoint_path=p, device=device, on_validation=on_validation)),
        ("HIERARCHICAL_HYBRID_PPO", f"hierarchical_hybrid_ppo_{scenario}_selected.pt", lambda p: train_hierarchical_hybrid_ppo(experiment, hierarchical_cfg, checkpoint_path=p, device=device, on_validation=on_validation)),
    )
    for policy_name, ckpt_name, train_fn in deep_specs:
        if policy_name not in active_policies:
            continue
        print(f"[{family}][{policy_name}] start", flush=True)
        ckpt_path = checkpoints / ckpt_name
        agent, logs, _, _ = train_fn(ckpt_path)
        trained_agents[policy_name] = agent
        checkpoint_paths[policy_name] = ckpt_path
        training_logs[policy_name] = logs
        validation_rows.extend(_compact_validation(logs))
        selected[policy_name] = _selected_from_logs(logs)
        print(f"[{family}][{policy_name}] training complete", flush=True)

    return _TrainingBundle(
        trained_agents=trained_agents,
        checkpoint_paths=checkpoint_paths,
        training_logs=training_logs,
        validation_rows=validation_rows,
        selected=selected,
    )


def _evaluate_selected_policies(
    *,
    scenario: str,
    family: str,
    experiment: ExperimentConfig,
    active_policies: tuple[str, ...],
    trained_agents: Mapping[str, object],
    final_seeds: tuple[int, ...],
    evaluation_source: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """在统一测试种子集 ``final_seeds`` 上按冻结 ``policy_index`` 评估全部已训练策略。"""

    print(
        f"[{family}][{evaluation_source}] start episodes_per_policy={len(final_seeds)}",
        flush=True,
    )
    episode_rows: list[dict[str, object]] = []
    # MDP 与 POMDP 分别采用冻结基准偏移 700 / 800，确保配对评估随机流严格可复现
    idx_base = 700 if experiment.scenario == "thesis_mdp" else 800

    evaluators = (
        ("TABULAR_Q", lambda a: evaluate_policy(tabular_policy(a), scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=0)),
        ("DQN", lambda a: evaluate_policy(dqn_policy(a), scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=1)),
        ("PPO", lambda a: evaluate_policy(ppo_policy(a), scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=2)),
        ("LSTM_PPO", lambda a: evaluate_lstm_ppo(a, scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=idx_base + 3)),
        ("HYBRID_PPO", lambda a: evaluate_hybrid_ppo(a, scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=idx_base + 4)),
        ("HIERARCHICAL_HYBRID_PPO", lambda a: evaluate_hierarchical_hybrid_ppo(a, scenario=experiment.scenario, episode_seeds=final_seeds, policy_index=idx_base + 5)),
    )
    for policy_name, eval_fn in evaluators:
        if policy_name not in active_policies:
            continue
        print(f"[{family}][{evaluation_source}] evaluating {policy_name}", flush=True)
        episode_rows.extend(eval_fn(trained_agents[policy_name]))

    summary = summarize_evaluations(episode_rows, scenario=experiment.scenario)
    # 强校验：每个策略的评估种子集合必须完全一致，保证配对统计检验合法
    expected_seeds = {int(seed) for seed in final_seeds}
    for policy in active_policies:
        actual = {int(row["seed"]) for row in episode_rows if row["policy"] == policy}
        if actual != expected_seeds:
            raise ValueError(f"{scenario} {policy} evaluation seed block mismatch")
    return episode_rows, summary


def _can_merge_existing(
    output: Path,
    *,
    scenario: str,
    smoke: bool,
    final_seeds: tuple[int, ...],
    total_steps: int,
) -> Mapping[str, object] | None:
    """若目标目录已存在同场景、同模式、同测试集与预算的旧输出，返回其 manifest 供增量合并。"""

    required = (
        output / "manifest.json",
        output / "validation_curve.csv",
        output / "final_episode_metrics.csv",
        output / "final_algorithm_summary.csv",
    )
    if not all(path.is_file() for path in required):
        return None
    existing = read_json(output / "manifest.json")
    if (
        existing.get("scenario") != scenario
        or bool(existing.get("smoke")) is not bool(smoke)
        or list(existing.get("evaluation_partition", []))
        != [int(final_seeds[0]), int(final_seeds[-1])]
        or int(existing.get("deep_train_steps", -1)) != int(total_steps)
    ):
        return None
    return existing


def _export_suite_outputs(
    *,
    scenario: str,
    family: str,
    protocol_path: Path,
    experiment: ExperimentConfig,
    active_policies: tuple[str, ...],
    bundle: _TrainingBundle,
    episode_rows: list[dict[str, object]],
    summary: list[dict[str, object]],
    final_seeds: tuple[int, ...],
    evaluation_source: str,
    output: Path,
    logs_dir: Path,
    q_budgets: tuple[int, ...],
    total_steps: int,
    validation_count: int,
    smoke: bool,
    device: torch.device,
) -> None:
    """导出验证曲线、逐回合指标、算法汇总表、配对 Bootstrap 统计检验、训练日志与审计清单。"""

    checkpoint_hashes = {
        bundle.checkpoint_paths[policy].name: file_sha256(
            bundle.checkpoint_paths[policy]
        )
        for policy in active_policies
    }
    validation_rows: list[dict[str, object]] = list(bundle.validation_rows)
    merged_episode_rows: list[dict[str, object]] = list(episode_rows)
    merged_summary: list[dict[str, object]] = list(summary)
    merged_policies = active_policies
    merged_selected: dict[str, object] = dict(bundle.selected)
    merged_checkpoint_hashes: dict[str, str] = dict(checkpoint_hashes)

    # 若使用 --only 仅重跑部分策略且输出目录已有兼容结果，则只替换选中策略并增量合并
    if len(active_policies) < len(POLICIES):
        existing_manifest = _can_merge_existing(
            output,
            scenario=scenario,
            smoke=smoke,
            final_seeds=final_seeds,
            total_steps=total_steps,
        )
        if existing_manifest is not None:
            active_set = set(active_policies)
            order_map = {name: idx for idx, name in enumerate(POLICIES)}

            prev_val: list[dict[str, object]] = [
                dict(row)
                for row in read_csv_rows(output / "validation_curve.csv")
                if str(row.get("algorithm", "")) not in active_set
            ]
            validation_rows = sorted(
                prev_val + validation_rows,
                key=lambda row: (
                    order_map.get(str(row["algorithm"]), len(POLICIES)),
                    int(row["step"]),
                ),
            )

            prev_ep: list[dict[str, object]] = [
                dict(row)
                for row in read_csv_rows(output / "final_episode_metrics.csv")
                if str(row.get("policy", "")) not in active_set
            ]
            merged_episode_rows = sorted(
                prev_ep + merged_episode_rows,
                key=lambda row: (
                    order_map.get(str(row["policy"]), len(POLICIES)),
                    int(row["seed"]),
                ),
            )

            present = {str(row["policy"]) for row in merged_episode_rows}
            merged_policies = tuple(p for p in POLICIES if p in present)
            merged_summary = summarize_evaluations(
                merged_episode_rows, scenario=experiment.scenario
            )

            raw_selected = existing_manifest.get("selected")
            if isinstance(raw_selected, Mapping):
                merged_selected = {
                    p: (bundle.selected[p] if p in active_set else raw_selected[p])
                    for p in merged_policies
                    if (p in active_set or p in raw_selected)
                }

            raw_hashes = existing_manifest.get("checkpoint_sha256")
            if isinstance(raw_hashes, Mapping):
                merged_checkpoint_hashes = {
                    **{str(k): str(v) for k, v in raw_hashes.items()},
                    **checkpoint_hashes,
                }

            kept = [p for p in merged_policies if p not in active_set]
            print(
                f"[{family}][MERGE] updated={','.join(active_policies)} kept={','.join(kept)}",
                flush=True,
            )

    write_csv(output / "validation_curve.csv", validation_rows)
    write_csv(output / "final_episode_metrics.csv", merged_episode_rows)
    write_csv(output / "final_algorithm_summary.csv", merged_summary)

    if len(merged_policies) >= 2:
        resamples = 200 if smoke else 2_000
        print(f"[{family}][STATS] paired bootstrap resamples={resamples}", flush=True)
        write_csv(
            output / "paired_bootstrap_differences.csv",
            _paired_bootstrap(
                merged_episode_rows, policies=merged_policies, resamples=resamples
            ),
        )

    for policy in active_policies:
        write_csv(logs_dir / LOG_FILENAMES[policy], bundle.training_logs[policy])

    configured_final = experiment.partitions["thesis_main_test"]
    manifest = {
        "scenario": scenario,
        "policies": list(merged_policies),
        "protocol_version": experiment.version,
        "protocol_sha256": experiment.source_sha256,
        "protocol_path": str(protocol_path.relative_to(ROOT)),
        "frozen_environment_commit": experiment.frozen_environment_commit,
        "algorithm_seed": experiment.algorithm_seed,
        "training_seed_scope": "single",
        "training_partition": [
            experiment.partitions["training"].first,
            experiment.partitions["training"].last,
        ],
        "validation_partition": [
            experiment.partitions["validation"].first,
            experiment.partitions["validation"].last,
        ],
        "configured_final_test_partition": [
            configured_final.first,
            configured_final.last,
        ],
        "evaluation_partition": [final_seeds[0], final_seeds[-1]],
        "evaluation_source": evaluation_source,
        "final_c_accessed": not smoke,
        "q_train_episodes": q_budgets[-1],
        "deep_train_steps": total_steps,
        "validation_episodes_per_checkpoint": validation_count,
        "checkpoint_selection": "max validation return; then validation success; then earlier step",
        "selected": merged_selected,
        "checkpoint_sha256": merged_checkpoint_hashes,
        "evaluation_episodes_per_policy": len(final_seeds),
        "bootstrap_resamples": 200 if smoke else 2_000,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": __import__("numpy").__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "device": str(device),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "github_sha": os.environ.get("GITHUB_SHA", ""),
        },
        "interpretation": "single canonical training seed; episode bootstrap quantifies fixed-policy test uncertainty only",
        "smoke": smoke,
    }
    write_json(output / "manifest.json", manifest)
    print(f"formal-v2 {scenario} complete: {output.resolve()}", flush=True)


def run(
    scenario: str,
    output: Path,
    artifacts: Path,
    *,
    smoke: bool,
    device: torch.device,
    only: Sequence[str] | None = None,
    on_validation: ValidationCallback | None = print_validation_progress,
) -> None:
    """运行正式 MDP 或 POMDP 对比实验套件（支持全量 6 算法或 ``--only`` 子集）。"""

    # 第 1 步：解析策略过滤、固定单线程确定性运行环境并加载冻结协议
    active_policies = parse_only_policies(only)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from algorithms.common.budgets import (
        SINGLE_DEEP_TOTAL_STEPS,
        SINGLE_DEEP_VALIDATION_EPISODES,
        TABULAR_Q_BUDGET_STEPS,
    )

    protocol_path, experiment = load_formal_experiment(scenario, smoke=smoke)
    total_steps = 256 if smoke else SINGLE_DEEP_TOTAL_STEPS
    validation_count = 2 if smoke else SINGLE_DEEP_VALIDATION_EPISODES
    q_budgets = (4, 8, 16) if smoke else TABULAR_Q_BUDGET_STEPS

    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoints = artifacts / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    logs_dir = output / "training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    family = scenario.upper()
    print(
        f"[{family}] formal run start device={device} smoke={smoke} "
        f"policies={','.join(active_policies)}",
        flush=True,
    )

    # 第 2 步：依次训练选中的各个算法并保存验证最优检查点
    bundle = _train_selected_policies(
        scenario=scenario,
        family=family,
        experiment=experiment,
        active_policies=active_policies,
        smoke=smoke,
        device=device,
        checkpoints=checkpoints,
        q_budgets=q_budgets,
        validation_count=validation_count,
        on_validation=on_validation,
    )

    # 第 3 步：在留出评估集（smoke 验证块或正式 Final-C）上配对评估所有策略
    final_seeds, evaluation_source = _evaluation_seeds(experiment, smoke=smoke)
    episode_rows, summary = _evaluate_selected_policies(
        scenario=scenario,
        family=family,
        experiment=experiment,
        active_policies=active_policies,
        trained_agents=bundle.trained_agents,
        final_seeds=final_seeds,
        evaluation_source=evaluation_source,
    )

    # 第 4 步：落盘指标 CSV、配对 Bootstrap 检验、训练日志与可复现审计清单
    _export_suite_outputs(
        scenario=scenario,
        family=family,
        protocol_path=protocol_path,
        experiment=experiment,
        active_policies=active_policies,
        bundle=bundle,
        episode_rows=episode_rows,
        summary=summary,
        final_seeds=final_seeds,
        evaluation_source=evaluation_source,
        output=output,
        logs_dir=logs_dir,
        q_budgets=q_budgets,
        total_steps=total_steps,
        validation_count=validation_count,
        smoke=smoke,
        device=device,
    )


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / SCENARIO / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="formal_suite.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="第 4/5 章正式单种子 MDP / POMDP 多算法对比实验套件。"
    )
    parser.add_argument("--scenario", choices=("mdp", "pomdp"), required=True)
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_DEBUG_ROOT / "formal"
    )
    parser.add_argument(
        "--artifact-root", type=Path, default=DEFAULT_DEBUG_ROOT / "formal_artifacts"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="逗号分隔的策略子集，例如 'ppo' 或 'dqn,ppo'。",
    )
    args = parser.parse_args(effective_argv)
    # 兼容传入根目录（local_runs/formal）或已含场景后缀的目录（local_runs/formal/mdp）
    out_dir = (
        args.output_root
        if args.output_root.name == args.scenario
        else args.output_root / args.scenario
    )
    art_dir = (
        args.artifact_root
        if args.artifact_root.name == args.scenario
        else args.artifact_root / args.scenario
    )
    run(
        args.scenario,
        out_dir,
        art_dir,
        smoke=args.smoke,
        device=resolve_device(args.device),
        only=args.only,
    )


if __name__ == "__main__":
    main()

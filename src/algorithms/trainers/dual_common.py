"""第 6 章双干扰机协同训练器公共工具（QMIX / MAPPO 共享）。

集中封装双干扰机协议的冻结校验、分散掩码评估、结果汇总及清单导出，
使 ``qmix_trainer.py`` 与 ``mappo_trainer.py`` 仅保留各自的核心训练循环。
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import yaml

from radar_jamming_env import DualJammerRadarEnv

from algorithms.agents.dual_action_mask import feasible_action_mask
from algorithms.common.cli import validate_run_mode
from algorithms.common.constants import FROZEN_ENVIRONMENT_COMMIT
from algorithms.common.final_c import assert_disjoint, assert_final_c_partition
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_csv, write_json


def default_dual_cli_args(
    *,
    script_name: str,
    run_key: str,
    run_mode: str,
    device: str,
) -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装双干扰机训练器无参直跑参数。"""

    mode = validate_run_mode(run_mode, script_name=script_name)
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            device,
            "--output",
            str(DEFAULT_DEBUG_ROOT / run_key),
            "--artifacts",
            str(DEFAULT_DEBUG_ROOT / run_key / "artifacts"),
        )
    return (
        "--device",
        device,
        "--output",
        f"local_runs/formal/{run_key}",
        "--artifacts",
        f"local_runs/formal_artifacts/{run_key}",
    )


def load_dual_protocol(
    config_path: Path,
    *,
    expected_version: str,
    label: str,
    smoke: bool,
) -> dict[str, object]:
    """加载并严格校验双干扰机 YAML 冻结协议（种子分区、CTDE 约定与可行性掩码）。"""

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw["version"] != expected_version:
        raise ValueError(f"unexpected reward-aligned {label} protocol")
    if raw["scenario"] != "dual_jammer_mdp_v1":
        raise ValueError(f"reward-aligned {label} must keep dual_jammer_mdp_v1")
    if raw.get("evaluation_revision") != "reward_aligned_final_c_v0_1":
        raise ValueError(f"{label} evaluation revision changed")
    if raw.get("frozen_environment_commit") != FROZEN_ENVIRONMENT_COMMIT:
        raise ValueError(f"{label} reward-aligned environment revision changed")

    training = tuple(int(v) for v in raw["seed_partitions"]["training"])
    validation = tuple(int(v) for v in raw["seed_partitions"]["validation"])
    final_test = tuple(int(v) for v in raw["seed_partitions"]["final_test"])
    if validation != (221000, 221199):
        raise ValueError(f"{label} validation partition changed")
    assert_final_c_partition(*final_test)
    assert_disjoint(training=training, validation=validation)

    if int(raw["ctde"]["n_agents"]) != 2 or int(raw["ctde"]["per_agent_actions"]) != 10:
        raise ValueError(f"{label} requires two 10-action jammer agents")
    if bool(raw["ctde"]["parameter_sharing"]):
        raise ValueError(f"{label} protocol uses independent agent parameters")
    if not bool(raw["action_feasibility"]["per_agent_mask"]):
        raise ValueError(f"{label} requires per-agent feasibility masks")

    if smoke:
        raw["seed_partitions"]["final_test"] = [221100, 221149]
    return raw


def evaluate_dual_episodes(
    *,
    policy_name: str,
    episode_seeds: Sequence[int],
    policy_seed: int,
    select_actions_fn: Callable[[dict[str, object], np.ndarray, np.random.Generator], Sequence[int]],
) -> list[dict[str, object]]:
    """在可行动作掩码约束下统一执行双干扰机确定性评估，严防不可行动作。"""

    env = DualJammerRadarEnv()
    rows: list[dict[str, object]] = []
    for episode_seed in episode_seeds:
        observation, _ = env.reset(seed=int(episode_seed))
        rng = np.random.default_rng(policy_seed + int(episode_seed))
        total_return = 0.0
        total_resource = 0.0
        both_active_steps = 0
        length = 0
        terminal_reason = "horizon"

        for length in range(1, env.config.max_steps + 1):
            masks = feasible_action_mask(env, observation)
            actions = select_actions_fn(observation, masks, rng)
            joint_action = env.encode_joint_action(int(actions[0]), int(actions[1]))
            observation, reward, terminated, truncated, info = env.step(joint_action)
            if info["action_fallback_1"] or info["action_fallback_2"]:
                raise RuntimeError(f"{policy_name} selected an infeasible action")
            total_return += float(reward)
            total_resource += float(info["resource_used"])
            both_active_steps += int(
                info["action_1"] != "NO_JAM" and info["action_2"] != "NO_JAM"
            )
            if terminated or truncated:
                terminal_reason = str(info["terminal_reason"])
                break

        rows.append(
            {
                "scenario": "dual_jammer_mdp_v1",
                "policy": policy_name,
                "seed": int(episode_seed),
                "return": total_return,
                "success": int(terminal_reason == "success"),
                "failure": 0,
                "horizon": int(terminal_reason == "horizon"),
                "episode_length": length,
                "resource_used": total_resource,
                "fallback_count": 0,
                "both_active_rate": both_active_steps / max(length, 1),
            }
        )
    env.close()
    return rows


def summarize_dual_rows(policy_name: str, rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """聚合双干扰机逐回合评估指标。"""

    def mean(key: str) -> float:
        return float(np.mean([float(row[key]) for row in rows]))

    returns = np.asarray([float(row["return"]) for row in rows], dtype=np.float64)
    return [
        {
            "scenario": "dual_jammer_mdp_v1",
            "policy": policy_name,
            "episodes": len(rows),
            "return_mean": float(returns.mean()),
            "return_std": float(returns.std(ddof=1)) if len(rows) > 1 else 0.0,
            "success_rate": mean("success"),
            "horizon_rate": mean("horizon"),
            "episode_length_mean": mean("episode_length"),
            "resource_used_mean": mean("resource_used"),
            "fallback_count_mean": mean("fallback_count"),
            "both_active_rate_mean": mean("both_active_rate"),
        }
    ]


def export_dual_results(
    *,
    output: Path,
    algo_section: str,
    raw: Mapping[str, Any],
    protocol_sha: str,
    log_filename: str,
    training_rows: Sequence[Mapping[str, object]],
    validation_rows: Sequence[Mapping[str, object]],
    final_rows: Sequence[Mapping[str, object]],
    final_summary: Sequence[Mapping[str, object]],
    best_record: Mapping[str, object],
    checkpoint_metadata: Mapping[str, object],
    total_steps: int,
    final_count: int,
    device: torch.device,
    smoke: bool,
) -> None:
    """统一写出双干扰机训练/验证/测试 CSV 文件与 ``manifest.json`` 审计清单。"""

    write_csv(output / log_filename, list(training_rows))
    write_csv(output / "validation_curve.csv", list(validation_rows))
    write_csv(output / "final_episode_metrics.csv", list(final_rows))
    write_csv(output / "final_algorithm_summary.csv", list(final_summary))
    write_json(
        output / "manifest.json",
        {
            "protocol_version": raw["version"],
            "protocol_sha256": protocol_sha,
            "scenario": raw["scenario"],
            "algorithm_seed": int(raw["algorithm_seed"]),
            "ctde": raw["ctde"],
            "action_feasibility": raw["action_feasibility"],
            algo_section: raw[algo_section],
            "literature_basis": raw["literature_basis"],
            "selected": best_record,
            "checkpoint_metadata": checkpoint_metadata,
            "total_environment_steps": total_steps,
            "final_test_episodes": final_count,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "device": str(device),
            },
            "smoke": smoke,
        },
    )

"""论文第4~5章奖励对齐单种子实验协议（YAML）的加载与严格校验。

所有正式实验协议均绑定冻结环境修订号与 Final-C 留出测试区（900000..900999），
防止在开发调试阶段意外改动超参数、训练预算或测试集种子区间。
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from algorithms.common.budgets import (
    SINGLE_DEEP_EVALUATION_INTERVAL,
    SINGLE_DEEP_TOTAL_STEPS,
    SINGLE_DEEP_VALIDATION_EPISODES,
    SINGLE_DQN_EPSILON_DECAY_STEPS,
    SINGLE_DQN_LEARNING_STARTS,
    SINGLE_DQN_TARGET_SYNC_INTERVAL,
    TABULAR_Q_BUDGET_STEPS,
    TABULAR_Q_EPSILON_DECAY_EPISODES,
)
from algorithms.common.config import (
    DQNConfig,
    ExperimentConfig,
    SeedPartition,
    TabularConfig,
)
from algorithms.common.constants import FROZEN_ENVIRONMENT_COMMIT
from algorithms.common.final_c import assert_final_c_partition
from algorithms.common.paths import protocol_path

ALGORITHM_SEED = 61_001
EVALUATION_REVISION = "reward_aligned_final_c_v0_1"
EXPECTED_PARTITIONS = {
    "training": (160_000, 219_999),        # 60,000 个独立训练种子
    "validation": (221_000, 221_199),      # 200 个验证/模型选择种子
    "thesis_main_test": (900_000, 900_999),  # 1,000 个只读 Final-C 最终测试种子
}


def _require(mapping: Mapping[str, Any], key: str) -> Any:
    """读取必需字段，缺失时抛出明确的协议校验异常。"""

    if key not in mapping:
        raise ValueError(f"reward-aligned protocol missing {key}")
    return mapping[key]


def _parse_partitions(raw: Mapping[str, Any]) -> dict[str, SeedPartition]:
    """解析并校验训练/验证/Final-C 三个种子分区互不重叠且与冻结区间完全一致。"""

    partition_raw = _require(raw, "seed_partitions")
    partitions: dict[str, SeedPartition] = {}
    occupied: set[int] = set()
    for name, expected in EXPECTED_PARTITIONS.items():
        values = tuple(int(v) for v in _require(partition_raw, name))
        if values != expected:
            raise ValueError(f"reward-aligned {name} must be exactly {expected}")
        partition = SeedPartition(*values)
        values_set = set(partition.values())
        if occupied & values_set:
            raise ValueError("reward-aligned seed partitions overlap")
        occupied |= values_set
        partitions[name] = partition

    assert_final_c_partition(
        partitions["thesis_main_test"].first,
        partitions["thesis_main_test"].last,
    )
    return partitions


def load_formal_v2_experiment(
    path: str | Path, *, expected_scenario: str
) -> ExperimentConfig:
    """加载并严格校验单个正式 YAML 协议文件（``formal_mdp.yaml`` 或 ``formal_pomdp.yaml``）。"""

    source = Path(path)
    payload = source.read_bytes()
    raw = yaml.safe_load(payload)
    if not isinstance(raw, Mapping):
        raise ValueError("reward-aligned config root must be a mapping")

    # 1. 校验冻结环境提交哈希、评估修订版、固定算法种子与场景名称
    if raw.get("frozen_environment_commit") != FROZEN_ENVIRONMENT_COMMIT:
        raise ValueError("reward-aligned frozen environment commit changed")
    if raw.get("evaluation_revision") != EVALUATION_REVISION:
        raise ValueError("reward-aligned evaluation revision changed")
    if int(raw.get("algorithm_seed", -1)) != ALGORITHM_SEED:
        raise ValueError("reward-aligned algorithm seed must be 61001")
    if raw.get("scenario") != expected_scenario:
        raise ValueError(f"reward-aligned scenario must be {expected_scenario}")
    expected_version = (
        "model_simplified_mdp_reward_aligned_v0_1"
        if expected_scenario == "thesis_mdp"
        else "model_simplified_pomdp_reward_aligned_v0_1"
    )
    if raw.get("version") != expected_version:
        raise ValueError(
            f"unexpected reward-aligned version: {raw.get('version')!r}"
        )

    # 2. 校验三段随机种子分区
    partitions = _parse_partitions(raw)

    # 3. 解析并校验表格型 Q-learning 与深度强化学习（DQN 及公共预算）配置
    tab_raw = dict(_require(raw, "tabular_q"))
    if int(tab_raw["train_episodes"]) != 15_000:
        raise ValueError("reward-aligned Q budget must be 15000 episodes")
    tabular = TabularConfig(
        train_episodes=int(tab_raw["train_episodes"]),
        alpha=float(tab_raw["alpha"]),
        gamma=float(tab_raw["gamma"]),
        epsilon_start=float(tab_raw["epsilon_start"]),
        epsilon_end=float(tab_raw["epsilon_end"]),
        epsilon_decay_episodes=int(tab_raw["epsilon_decay_episodes"]),
        threat_bins=int(tab_raw["threat_bins"]),
        resource_bins=int(tab_raw["resource_bins"]),
        q_initialization=float(tab_raw["q_initialization"]),
    )

    dqn_raw = dict(_require(raw, "dqn"))
    if int(dqn_raw["total_steps"]) != 250_000:
        raise ValueError("reward-aligned deep budget must be 250000 steps")
    if int(dqn_raw["evaluation_interval"]) != 10_000:
        raise ValueError("reward-aligned evaluation interval must be 10000")
    if int(dqn_raw["validation_episodes"]) != 200:
        raise ValueError("reward-aligned validation count must be 200")
    dqn = DQNConfig(
        hidden_sizes=tuple(int(v) for v in dqn_raw["hidden_sizes"]),
        total_steps=int(dqn_raw["total_steps"]),
        learning_rate=float(dqn_raw["learning_rate"]),
        gamma=float(dqn_raw["gamma"]),
        replay_capacity=int(dqn_raw["replay_capacity"]),
        batch_size=int(dqn_raw["batch_size"]),
        learning_starts=int(dqn_raw["learning_starts"]),
        train_frequency=int(dqn_raw["train_frequency"]),
        gradient_steps=int(dqn_raw["gradient_steps"]),
        loss=str(dqn_raw["loss"]),
        target_sync_interval=int(dqn_raw["target_sync_interval"]),
        epsilon_start=float(dqn_raw["epsilon_start"]),
        epsilon_end=float(dqn_raw["epsilon_end"]),
        epsilon_decay_steps=int(dqn_raw["epsilon_decay_steps"]),
        gradient_clip_norm=float(dqn_raw["gradient_clip_norm"]),
        evaluation_interval=int(dqn_raw["evaluation_interval"]),
        validation_episodes=int(dqn_raw["validation_episodes"]),
    )

    common = dict(_require(raw, "common_deep_budget"))
    if (
        int(common["total_steps"]) != 250_000
        or int(common["evaluation_interval"]) != 10_000
        or int(common["validation_episodes"]) != 200
    ):
        raise ValueError("reward-aligned common deep budget changed")

    return ExperimentConfig(
        version=str(raw["version"]),
        frozen_environment_commit=FROZEN_ENVIRONMENT_COMMIT,
        scenario=expected_scenario,
        algorithm_seed=ALGORITHM_SEED,
        partitions=partitions,
        tabular_q=tabular,
        dqn=dqn,
        source_path=source.resolve(),
        source_sha256=hashlib.sha256(payload).hexdigest(),
    )


def load_formal_experiment(
    scenario: str, *, smoke: bool = False
) -> tuple[Path, ExperimentConfig]:
    """按场景简称（``'mdp'`` 或 ``'pomdp'``）加载冻结实验协议。

    当 ``smoke=True`` 时，仅等比例缩小训练步数与验证回合数以支持秒级调试，
    不改动任何随机种子分区或超参数结构。
    """

    if scenario in ("mdp", "thesis_mdp"):
        path = protocol_path("formal_mdp.yaml")
        experiment = load_formal_v2_experiment(path, expected_scenario="thesis_mdp")
    elif scenario in ("pomdp", "thesis_main"):
        path = protocol_path("formal_pomdp.yaml")
        experiment = load_formal_v2_experiment(path, expected_scenario="thesis_main")
    else:
        raise ValueError(
            f"unsupported scenario: {scenario!r} (expected 'mdp' or 'pomdp')"
        )

    if smoke:
        experiment = replace(
            experiment,
            tabular_q=replace(experiment.tabular_q, train_episodes=16),
            dqn=replace(
                experiment.dqn,
                total_steps=256,
                evaluation_interval=128,
                validation_episodes=2,
            ),
        )
    else:
        experiment = replace(
            experiment,
            tabular_q=replace(
                experiment.tabular_q,
                train_episodes=TABULAR_Q_BUDGET_STEPS[-1],
                epsilon_decay_episodes=TABULAR_Q_EPSILON_DECAY_EPISODES,
            ),
            dqn=replace(
                experiment.dqn,
                total_steps=SINGLE_DEEP_TOTAL_STEPS,
                learning_starts=SINGLE_DQN_LEARNING_STARTS,
                target_sync_interval=SINGLE_DQN_TARGET_SYNC_INTERVAL,
                epsilon_decay_steps=SINGLE_DQN_EPSILON_DECAY_STEPS,
                evaluation_interval=SINGLE_DEEP_EVALUATION_INTERVAL,
                validation_episodes=SINGLE_DEEP_VALIDATION_EPISODES,
            ),
        )
    return path, experiment

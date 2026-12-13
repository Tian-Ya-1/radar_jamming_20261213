"""双干扰机 QMIX/MAPPO 共用的配对 Bootstrap 统计显著性检验工具。

在相同测试种子集合上对两个策略的逐回合指标做差值配对，并通过有放回重采样计算
均值差估计及 95% 百分位置信区间。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

# 论文第6章双干扰机配对对比所统计的 6 项核心指标
PAIRED_METRICS = (
    "return",
    "success",
    "horizon",
    "episode_length",
    "resource_used",
    "fallback_count",
)


def _paired_bootstrap_difference(
    rows: Sequence[Mapping[str, object]],
    *,
    left_policy: str,
    right_policy: str,
    metric: str,
    root_seed: int,
    stream: int,
    resamples: int = 2_000,
) -> dict[str, float]:
    """计算 ``left_policy - right_policy`` 在指定指标上的配对 Bootstrap 均值差与 95% CI。

    参数：
        rows: 包含两个策略逐回合评估记录的合并列表。
        left_policy: 被减策略名称（如 ``DUAL_QMIX`` 或 ``DUAL_MAPPO``）。
        right_policy: 参考基线策略名称（如 ``TABULAR_Q``）。
        metric: 指标列名（如 ``"return"``、``"success"``）。
        root_seed: 算法主随机种子。
        stream: 子流索引（与 ``spawn_key=(50, stream)`` 绑定，确保可复现）。
        resamples: Bootstrap 重采样次数，默认 2000。
    """

    left = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["policy"] == left_policy
    }
    right = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["policy"] == right_policy
    }
    if not left or set(left) != set(right):
        raise ValueError("paired policies must have identical non-empty episode seeds")

    # 按种子升序对齐，构造逐回合配对差值向量 d_i = left_i - right_i
    differences = np.asarray(
        [left[key] - right[key] for key in sorted(left)], dtype=np.float64
    )
    rng = np.random.default_rng(
        np.random.SeedSequence(int(root_seed), spawn_key=(50, int(stream)))
    )
    means = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(differences), size=len(differences))
        means[index] = differences[sample].mean()

    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "estimate": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "episode_count": float(len(differences)),
        "bootstrap_resamples": float(resamples),
    }


def read_reference_episode_rows(
    path: Path,
    *,
    policy: str,
    seeds: set[int],
) -> list[dict[str, object]]:
    """读取参考策略的逐回合评估 CSV，并筛选出与当前测试种子完全一致的行。"""

    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return [
            dict(row)
            for row in csv.DictReader(stream)
            if row.get("policy") == policy and int(row["seed"]) in seeds
        ]


def paired_reference_bootstrap_rows(
    left_rows: Sequence[Mapping[str, object]],
    *,
    left_policy: str,
    reference_path: Path,
    right_policy: str,
    algorithm_seed: int,
    stream_offset: int,
) -> list[dict[str, object]]:
    """将当前策略结果与外部参考 CSV 在 6 项核心指标上批量做配对 Bootstrap 对比。"""

    seeds = {int(row["seed"]) for row in left_rows}
    right_rows = read_reference_episode_rows(
        reference_path, policy=right_policy, seeds=seeds
    )
    if not right_rows:
        return []

    combined: list[Mapping[str, object]] = [*right_rows, *left_rows]
    output: list[dict[str, object]] = []
    for index, metric in enumerate(PAIRED_METRICS):
        result = _paired_bootstrap_difference(
            combined,
            left_policy=left_policy,
            right_policy=right_policy,
            metric=metric,
            root_seed=algorithm_seed,
            stream=stream_offset + index,
        )
        output.append(
            {
                "left_policy": left_policy,
                "right_policy": right_policy,
                "metric": metric,
                **result,
            }
        )
    return output

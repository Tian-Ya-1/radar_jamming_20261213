"""双干扰机协同场景（论文第6章）的资源可行动作掩码工具。

根据环境公开观测中的两部干扰机各自剩余资源 ``resource_1`` / ``resource_2`` 与动作目录代价模型，
在决策层屏蔽资源不足的不可行动作，确保始终保留 ``NO_JAM``（索引 0），不改动环境动力学。
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from radar_jamming_env import DualJammerRadarEnv

# 保守浮点裕量：避免 float32 观测舍入导致算法误选略微超出 float64 仿真器真实资源的动作
_RESOURCE_MARGIN = 1.0e-7


def feasible_single_actions(
    env: DualJammerRadarEnv,
    observation: Mapping[str, np.ndarray],
    jammer_index: int,
) -> np.ndarray:
    """返回指定干扰机（0 或 1）在当前剩余资源下可承担的离散动作索引数组。"""

    if jammer_index not in (0, 1):
        raise ValueError("jammer_index must be 0 or 1")
    resource_key = "resource_1" if jammer_index == 0 else "resource_2"
    resource = float(np.asarray(observation[resource_key]).reshape(-1)[0])
    budget = max(resource - _RESOURCE_MARGIN, 0.0)
    model = env.resource_model_1 if jammer_index == 0 else env.resource_model_2
    feasible = np.asarray(
        [
            index
            for index, action in enumerate(env.action_catalog)
            if action.is_no_jam or model.cost(action) <= budget
        ],
        dtype=np.int64,
    )
    if feasible.size == 0 or int(feasible[0]) != 0:
        raise RuntimeError("NO_JAM must always remain feasible")
    return feasible


def feasible_action_mask(
    env: DualJammerRadarEnv,
    observation: Mapping[str, np.ndarray],
) -> np.ndarray:
    """构造形状为 ``(2, n_single_actions)`` 的布尔可行动作掩码，供 QMIX/MAPPO 使用。"""

    mask = np.zeros((2, env.n_single_actions), dtype=np.bool_)
    for jammer_index in (0, 1):
        mask[
            jammer_index, feasible_single_actions(env, observation, jammer_index)
        ] = True
    return mask


def feasible_joint_actions(
    env: DualJammerRadarEnv,
    observation: Mapping[str, np.ndarray],
) -> np.ndarray:
    """返回两部干扰机同时可负担的联合动作编码索引列表（始终非空，至少包含双 NO_JAM）。"""

    feasible_1 = feasible_single_actions(env, observation, 0)
    feasible_2 = feasible_single_actions(env, observation, 1)
    joint = np.asarray(
        [
            env.encode_joint_action(int(action_1), int(action_2))
            for action_1 in feasible_1
            for action_2 in feasible_2
        ],
        dtype=np.int64,
    )
    if joint.size == 0:
        raise RuntimeError("dual-jammer feasible action set must never be empty")
    return joint

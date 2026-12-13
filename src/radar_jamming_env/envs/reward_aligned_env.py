"""Reward-aligned thesis environments.

This module preserves the existing transition, observation, action, resource,
and base reward models, and only augments the scalar reward used for learning.
The alignment terms are deliberately small and interpretable:

- +0.25 on an actual success termination;
- -0.10 / H on every executed step, so the maximum full-horizon time penalty
  is exactly -0.10.

The goal is to make cumulative return better aligned with the task metrics
already reported in the thesis (success and episode length) without changing
any radar dynamics or manufacturing an algorithm-specific advantage.
"""

from __future__ import annotations

from typing import Any

from radar_jamming_env.envs.dual_jammer_env import (
    DualJammerRadarEnv as _BaseDualJammerRadarEnv,
)
from radar_jamming_env.envs.single_radar_env import (
    RadarJammingEnv as _BaseRadarJammingEnv,
)

SUCCESS_TERMINAL_BONUS = 0.25
FULL_HORIZON_TIME_PENALTY = 0.10


def _align_reward(
    *,
    base_reward: float,
    terminated: bool,
    max_steps: int,
    info: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Append success/time terms while preserving the base reward decomposition."""

    if max_steps <= 0:
        raise ValueError("max_steps must be positive for reward alignment")

    success_bonus = SUCCESS_TERMINAL_BONUS if terminated else 0.0
    time_cost = -FULL_HORIZON_TIME_PENALTY / float(max_steps)

    terms = dict(info.get("reward_terms", {}))
    terms["success_bonus"] = float(success_bonus)
    terms["time_cost"] = float(time_cost)

    aligned_reward = float(base_reward + success_bonus + time_cost)
    updated = dict(info)
    updated["reward_terms"] = terms
    updated["reward_alignment"] = {
        "success_terminal_bonus": SUCCESS_TERMINAL_BONUS,
        "full_horizon_time_penalty": FULL_HORIZON_TIME_PENALTY,
        "per_step_time_cost": float(time_cost),
    }
    return aligned_reward, updated


class RewardAlignedRadarJammingEnv(_BaseRadarJammingEnv):
    """Single-jammer environment with task-aligned terminal/time reward terms."""

    def _advance(self, *args: Any, **kwargs: Any):
        observation, reward, terminated, truncated, info = super()._advance(
            *args, **kwargs
        )
        aligned_reward, info = _align_reward(
            base_reward=float(reward),
            terminated=bool(terminated),
            max_steps=self.config.max_steps,
            info=info,
        )
        return observation, aligned_reward, terminated, truncated, info


class RewardAlignedDualJammerRadarEnv(_BaseDualJammerRadarEnv):
    """Dual-jammer environment using the same task-aligned reward terms."""

    def step(self, action: int):
        observation, reward, terminated, truncated, info = super().step(action)
        aligned_reward, info = _align_reward(
            base_reward=float(reward),
            terminated=bool(terminated),
            max_steps=self.config.max_steps,
            info=info,
        )
        return observation, aligned_reward, terminated, truncated, info

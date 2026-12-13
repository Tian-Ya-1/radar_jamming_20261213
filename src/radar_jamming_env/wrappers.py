"""Algorithm-facing wrappers for compact radar-jamming environments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from radar_jamming_env.envs import RadarJammingEnv
from radar_jamming_env.models import ResourceResult
from radar_jamming_env.spaces import ActionSpec


class FlatObservationWrapper(gym.wrappers.FlattenObservation):
    """Named project wrapper around Gymnasium's dictionary flattener."""


class MDPStateWrapper(gym.ObservationWrapper):
    """Backward-compatible identity wrapper for the simplified thesis MDP.

    Earlier revisions augmented the public state with a hidden-termination dwell
    counter.  The compact model has no history-dependent termination, so the
    base fully observable observation is already Markov-sufficient.
    """

    env: RadarJammingEnv

    def __init__(self, env: RadarJammingEnv) -> None:
        if env.config.name != "thesis_mdp" or not env.config.fully_observable:
            raise ValueError("MDPStateWrapper requires fully observable thesis_mdp")
        super().__init__(env)

    def observation(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return observation


class HybridActionWrapper(gym.Wrapper):
    """Execute ``pattern + continuous intensity`` on the same compact dynamics."""

    env: RadarJammingEnv
    _TOLERANCE = 1.0e-12

    def __init__(self, env: RadarJammingEnv) -> None:
        if not isinstance(env, RadarJammingEnv):
            raise TypeError("HybridActionWrapper requires RadarJammingEnv")
        super().__init__(env)
        self.action_space = gym.spaces.Dict(
            {
                "pattern": gym.spaces.Discrete(env.config.n_patterns),
                "intensity": gym.spaces.Box(
                    0.0, 1.0, shape=(1,), dtype=np.float32
                ),
            }
        )

    def _proxy_index(self, pattern_index: int, intensity: float) -> int:
        if pattern_index == 0:
            return 0
        pattern = self.env.config.patterns[pattern_index]
        candidates = [
            spec for spec in self.env.action_catalog if spec.pattern == pattern
        ]
        return min(candidates, key=lambda spec: abs(spec.intensity - intensity)).index

    def _action_spec(self, action: dict[str, Any]) -> ActionSpec:
        if not self.action_space.contains(action):
            raise ValueError(f"hybrid action {action!r} is outside {self.action_space}")
        pattern_index = int(action["pattern"])
        intensity = float(np.asarray(action["intensity"]).reshape(-1)[0])
        if not np.isfinite(intensity):
            raise ValueError("hybrid intensity must be finite")
        if pattern_index == 0:
            return self.env.action_catalog[0]
        return ActionSpec(
            index=self._proxy_index(pattern_index, intensity),
            pattern=self.env.config.patterns[pattern_index],
            intensity_name="CONTINUOUS",
            intensity=intensity,
        )

    def _continuous_cost_scale(self, intensity: float) -> float:
        anchors = np.asarray(
            [0.0, *self.env.config.intensities.values()], dtype=np.float64
        )
        scales = np.asarray(
            [0.0, *self.env.config.intensity_cost_scale.values()], dtype=np.float64
        )
        return float(np.interp(float(intensity), anchors, scales))

    def _continuous_cost(self, action: ActionSpec) -> float:
        if action.is_no_jam:
            return 0.0
        return float(
            self.env.config.pattern_costs[action.pattern]
            * self._continuous_cost_scale(action.intensity)
        )

    def _apply_continuous_resource(
        self, remaining: float, requested: ActionSpec
    ) -> ResourceResult:
        requested_cost = self._continuous_cost(requested)
        if requested_cost <= remaining + self._TOLERANCE:
            used = min(requested_cost, remaining)
            return ResourceResult(
                action=requested,
                remaining=float(np.clip(remaining - used, 0.0, 1.0)),
                used=float(used),
                fallback=False,
            )
        if requested.is_no_jam:
            return ResourceResult(
                action=requested,
                remaining=float(np.clip(remaining, 0.0, 1.0)),
                used=0.0,
                fallback=False,
            )

        pattern_cost = float(self.env.config.pattern_costs[requested.pattern])
        if pattern_cost <= self._TOLERANCE or remaining <= self._TOLERANCE:
            return ResourceResult(
                action=self.env.action_catalog[0],
                remaining=float(np.clip(remaining, 0.0, 1.0)),
                used=0.0,
                fallback=True,
            )

        anchors = np.asarray(
            [0.0, *self.env.config.intensities.values()], dtype=np.float64
        )
        scales = np.asarray(
            [0.0, *self.env.config.intensity_cost_scale.values()], dtype=np.float64
        )
        affordable_scale = float(remaining / pattern_cost)
        affordable_intensity = float(np.interp(affordable_scale, scales, anchors))
        affordable_intensity = min(affordable_intensity, requested.intensity)
        if affordable_intensity <= self._TOLERANCE:
            return ResourceResult(
                action=self.env.action_catalog[0],
                remaining=float(np.clip(remaining, 0.0, 1.0)),
                used=0.0,
                fallback=True,
            )

        pattern_index = self.env.config.patterns.index(requested.pattern)
        applied = ActionSpec(
            index=self._proxy_index(pattern_index, affordable_intensity),
            pattern=requested.pattern,
            intensity_name="CONTINUOUS",
            intensity=affordable_intensity,
        )
        used = min(self._continuous_cost(applied), remaining)
        return ResourceResult(
            action=applied,
            remaining=float(np.clip(remaining - used, 0.0, 1.0)),
            used=float(used),
            fallback=True,
        )

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.env.state is None:
            raise RuntimeError("reset() must be called before step()")
        requested = self._action_spec(action)
        resource_result = self._apply_continuous_resource(
            self.env.state.resource, requested
        )
        applied = resource_result.action
        label = (
            "NO_JAM"
            if applied.is_no_jam
            else f"{applied.pattern}@{applied.intensity:.3f}"
        )
        return self.env._advance(
            requested,
            resource_result,
            action_name=label,
            extra_info={
                "hybrid_action": True,
                "requested_action_intensity": float(requested.intensity),
                "action_intensity": float(applied.intensity),
                "action_proxy_index": int(applied.index),
            },
        )

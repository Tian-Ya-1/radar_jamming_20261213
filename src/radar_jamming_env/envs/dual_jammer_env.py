"""Cooperative two-jammer decision environment against one radar."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym
import numpy as np

from radar_jamming_env.models import (
    EffectResult,
    EffectivenessModel,
    JammerResource,
    RadarFSM,
    RadarObserver,
)
from radar_jamming_env.reward import calculate_reward
from radar_jamming_env.scenario import ScenarioConfig, load_scenario
from radar_jamming_env.spaces import build_dual_observation_space


@dataclass(slots=True)
class DualEnvState:
    """Minimal state for two cooperative jammers facing one radar."""

    mode: int
    threat: float
    resource_1: float
    resource_2: float
    step_index: int

    @property
    def resource(self) -> float:
        """Compatibility scalar used only by the shared observation helper."""
        return 0.5 * (self.resource_1 + self.resource_2)


class DualJammerRadarEnv(gym.Env[dict[str, np.ndarray], int]):
    """Centralized two-jammer extension of the compact thesis environment.

    Each jammer independently selects one action from the single-jammer catalog.
    The pair is encoded as one discrete joint action so tabular and value-based
    algorithms can reuse a conventional ``Discrete`` action interface.

    V1 deliberately excludes geometry, communications, shared-power scheduling,
    and multi-radar assignment.  The two instantaneous nominal effects are fused
    with a bounded diminishing-returns rule:

        e_joint = 1 - (1 - e_1) (1 - e_2)
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "dual_jammer_mdp_v1",
        *,
        fully_observable: bool | None = None,
        debug_truth: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        config = load_scenario(scenario)
        if fully_observable is not None:
            config = replace(config, fully_observable=fully_observable)
        if debug_truth is not None:
            config = replace(config, debug_truth=debug_truth)
        if render_mode not in self.metadata["render_modes"] + [None]:
            raise ValueError(f"unsupported render_mode: {render_mode}")

        self.config = config
        self.render_mode = render_mode
        self.action_catalog = config.action_catalog
        self.n_single_actions = len(self.action_catalog)
        self.action_space = gym.spaces.Discrete(self.n_single_actions**2)
        self.observation_space = build_dual_observation_space(
            n_modes=config.n_modes,
            fully_observable=config.fully_observable,
        )
        self.fsm = RadarFSM(config)
        self.effectiveness_1 = EffectivenessModel(config)
        self.effectiveness_2 = EffectivenessModel(config)
        self.resource_model_1 = JammerResource(config)
        self.resource_model_2 = JammerResource(config)
        self.observer = RadarObserver(config, config.fully_observable)
        self.state: DualEnvState | None = None
        self._last_observation: dict[str, np.ndarray] | None = None
        self._last_action_names = ("NONE", "NONE")
        self._terminal_reason: str | None = None

    def encode_joint_action(self, action_1: int, action_2: int) -> int:
        """Encode two single-jammer action indices into one discrete action."""
        if not 0 <= int(action_1) < self.n_single_actions:
            raise ValueError(f"jammer-1 action out of range: {action_1}")
        if not 0 <= int(action_2) < self.n_single_actions:
            raise ValueError(f"jammer-2 action out of range: {action_2}")
        return int(action_1) * self.n_single_actions + int(action_2)

    def decode_joint_action(self, action: int) -> tuple[int, int]:
        """Decode one joint action into jammer-1 and jammer-2 action indices."""
        if not self.action_space.contains(action):
            raise ValueError(f"joint action {action!r} is outside {self.action_space}")
        return divmod(int(action), self.n_single_actions)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start one seeded cooperative episode."""

        super().reset(seed=seed)
        del options
        self.fsm.reset(self.np_random)
        self.effectiveness_1.reset(self.np_random)
        self.effectiveness_2.reset(self.np_random)
        self.observer.reset(self.np_random)

        mode = int(
            self.np_random.choice(
                self.config.n_modes, p=self.config.initial_mode_probabilities
            )
        )
        initial_threat = self._bounded_state_value(self.config.mode_threat[mode])
        # Sampling this after threat preserves the same RNG call order as the
        # single-jammer baseline.  Doubling the configured half-budget maps
        # [0.39, 0.50] exactly to the baseline's uniform [0.78, 1.0] budget.
        initial_half_resource = float(
            self.np_random.uniform(*self.config.initial_resource)
        )
        self.state = DualEnvState(
            mode=mode,
            threat=initial_threat,
            resource_1=initial_half_resource,
            resource_2=initial_half_resource,
            step_index=0,
        )
        self._last_action_names = ("NONE", "NONE")
        self._terminal_reason = None
        observation, estimated_threat = self._observe(self.state)
        self._last_observation = observation
        info = self._base_info(estimated_threat)
        if self.render_mode == "ansi":
            self.render()
        return observation, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Resolve two resource budgets, fuse effects, and advance once."""

        if self.state is None:
            raise RuntimeError("reset() must be called before step()")

        action_1, action_2 = self.decode_joint_action(action)
        requested_1 = self.action_catalog[action_1]
        requested_2 = self.action_catalog[action_2]
        resource_1 = self.resource_model_1.apply(self.state.resource_1, requested_1)
        resource_2 = self.resource_model_2.apply(self.state.resource_2, requested_2)

        previous = self.state
        effect_1 = self.effectiveness_1.evaluate(
            mode=previous.mode, action=resource_1.action
        )
        effect_2 = self.effectiveness_2.evaluate(
            mode=previous.mode, action=resource_2.action
        )
        joint_effect = self._combine_effects(effect_1, effect_2)
        next_mode, transition_probabilities = self.fsm.sample(
            previous.mode, joint_effect, self.np_random
        )
        next_state = DualEnvState(
            mode=next_mode,
            threat=self._bounded_state_value(
                self.config.mode_threat[next_mode] - joint_effect.threat_delta
            ),
            resource_1=resource_1.remaining,
            resource_2=resource_2.remaining,
            step_index=previous.step_index + 1,
        )

        total_resource_used = resource_1.used + resource_2.used
        in_high_threat = next_mode == self.config.failure_mode
        reward_result = calculate_reward(
            threat_reduction=joint_effect.threat_delta,
            resource_used=total_resource_used,
            high_threat=in_high_threat,
            weights=self.config.reward_weights,
        )

        terminated = bool(next_state.threat < self.config.success_threshold)
        truncated = bool(
            next_state.step_index >= self.config.max_steps and not terminated
        )
        if terminated:
            self._terminal_reason = "success"
        elif truncated:
            self._terminal_reason = "horizon"
        else:
            self._terminal_reason = None

        self.state = next_state
        self._last_action_names = (resource_1.action.name, resource_2.action.name)
        observation, estimated_threat = self._observe(next_state)
        self._last_observation = observation
        info = self._base_info(estimated_threat)
        info.update(
            {
                "reward_terms": reward_result.terms,
                "joint_action": int(action),
                "requested_action_1": requested_1.name,
                "requested_action_2": requested_2.name,
                "action_1": resource_1.action.name,
                "action_2": resource_2.action.name,
                "action_fallback_1": resource_1.fallback,
                "action_fallback_2": resource_2.fallback,
                "resource_used": total_resource_used,
                "resource_used_1": resource_1.used,
                "resource_used_2": resource_2.used,
                "resource_remaining_1": resource_1.remaining,
                "resource_remaining_2": resource_2.remaining,
                "nominal_effect_1": effect_1.nominal_effect,
                "nominal_effect_2": effect_2.nominal_effect,
                "joint_nominal_effect": joint_effect.nominal_effect,
                "terminal_reason": self._terminal_reason,
            }
        )
        if self.config.debug_truth:
            info["truth"] = {
                "mode": next_mode,
                "mode_name": self.config.modes[next_mode],
                "threat": next_state.threat,
                "transition_probabilities": transition_probabilities.copy(),
            }
        if self.render_mode == "ansi":
            self.render()
        return observation, reward_result.total, terminated, truncated, info

    def _combine_effects(
        self, effect_1: EffectResult, effect_2: EffectResult
    ) -> EffectResult:
        """Fuse two jammer effects with bounded diminishing returns."""

        joint_nominal = float(
            np.clip(
                1.0
                - (1.0 - effect_1.nominal_effect)
                * (1.0 - effect_2.nominal_effect),
                0.0,
                1.0,
            )
        )
        centered_threat = (
            float(np.mean(self.config.mode_threat)) - self.config.mode_threat
        )
        transition_delta = (
            self.config.transition_effect_scale * joint_nominal * centered_threat
        )
        threat_delta = float(
            np.clip(
                self.config.threat_effect_scale * joint_nominal,
                0.0,
                1.0,
            )
        )
        return EffectResult(
            transition_delta=transition_delta.astype(np.float64),
            threat_delta=threat_delta,
            nominal_effect=joint_nominal,
        )

    def _observe(
        self, state: DualEnvState
    ) -> tuple[dict[str, np.ndarray], float]:
        """Reuse radar observation semantics and expose both resource budgets."""

        observation, estimated_threat = self.observer.observe(state, self.np_random)
        observation.pop("resource")
        observation["resource_1"] = np.asarray(
            [state.resource_1], dtype=np.float32
        )
        observation["resource_2"] = np.asarray(
            [state.resource_2], dtype=np.float32
        )
        return observation, estimated_threat

    def render(self) -> str | None:
        """Render the compact cooperative state."""

        if self.render_mode is None:
            return None
        if self.state is None or self._last_observation is None:
            return "DualJammerRadarEnv(not reset)"
        mode_key = "mode" if self.config.fully_observable else "mode_belief"
        mode_index = int(np.argmax(self._last_observation[mode_key]))
        mode_label = (
            self.config.modes[mode_index]
            if self.config.fully_observable
            else f"estimate:{self.config.modes[mode_index]}"
        )
        return (
            f"step={self.state.step_index} mode={mode_label} "
            f"threat={float(self._last_observation['threat'][0]):.3f} "
            f"resource_1={self.state.resource_1:.3f} "
            f"resource_2={self.state.resource_2:.3f} "
            f"actions={self._last_action_names}"
        )

    def close(self) -> None:
        """Release resources (the simulator owns no external resources)."""

    def _bounded_state_value(self, prior: float) -> float:
        noise = self.np_random.normal(0.0, self.config.state_noise)
        return float(np.clip(prior + noise, 0.0, 1.0))

    def _base_info(self, estimated_threat: float) -> dict[str, Any]:
        assert self.state is not None
        info: dict[str, Any] = {
            "estimated_threat": float(estimated_threat),
            "episode_step": self.state.step_index,
            "resource_remaining_1": self.state.resource_1,
            "resource_remaining_2": self.state.resource_2,
        }
        if self.config.debug_truth:
            info["truth"] = {
                "mode": self.state.mode,
                "mode_name": self.config.modes[self.state.mode],
                "threat": self.state.threat,
            }
        return info

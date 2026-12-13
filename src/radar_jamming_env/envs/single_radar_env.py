"""Compact Gymnasium environment for single-radar jamming decisions."""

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
from radar_jamming_env.spaces import ActionSpec, build_observation_space


@dataclass(slots=True)
class EnvState:
    """Minimal simulator state used by the thesis decision model."""

    mode: int
    threat: float
    resource: float
    step_index: int


class RadarJammingEnv(gym.Env[dict[str, np.ndarray], int]):
    """Synthetic functional-level environment with an intentionally small state.

    Core state semantics are limited to radar mode, threat, remaining jammer
    resource, and finite-horizon time.  Geometry, explicit radar adaptation,
    task-performance state, previous-action memory, and dwell counters are not
    part of the simplified model.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "thesis_main",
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
        self.action_space = gym.spaces.Discrete(len(self.action_catalog))
        self.observation_space = build_observation_space(
            n_modes=config.n_modes,
            fully_observable=config.fully_observable,
        )
        self.fsm = RadarFSM(config)
        self.effectiveness = EffectivenessModel(config)
        self.resource_model = JammerResource(config)
        self.observer = RadarObserver(config, config.fully_observable)
        self.state: EnvState | None = None
        self._last_observation: dict[str, np.ndarray] | None = None
        self._last_action_name = "NONE"
        self._terminal_reason: str | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start one seeded episode."""

        super().reset(seed=seed)
        del options
        self.fsm.reset(self.np_random)
        self.effectiveness.reset(self.np_random)
        self.observer.reset(self.np_random)

        mode = int(
            self.np_random.choice(
                self.config.n_modes, p=self.config.initial_mode_probabilities
            )
        )
        self.state = EnvState(
            mode=mode,
            threat=self._bounded_state_value(self.config.mode_threat[mode]),
            resource=float(self.np_random.uniform(*self.config.initial_resource)),
            step_index=0,
        )
        self._last_action_name = "NONE"
        self._terminal_reason = None
        observation, estimated_threat = self.observer.observe(self.state, self.np_random)
        self._last_observation = observation
        info = self._base_info(estimated_threat)
        if self.render_mode == "ansi":
            self.render()
        return observation, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Resolve resource feasibility and advance the compact decision model."""

        if self.state is None:
            raise RuntimeError("reset() must be called before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"action {action!r} is outside {self.action_space}")

        requested = self.action_catalog[int(action)]
        resource_result = self.resource_model.apply(self.state.resource, requested)
        return self._advance(requested, resource_result)

    def _advance(
        self,
        requested: ActionSpec,
        resource_result: Any,
        *,
        action_name: str | None = None,
        extra_info: Mapping[str, Any] | None = None,
        effect_override: EffectResult | None = None,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Advance state once using an already resource-resolved action.

        Keeping all dynamics here lets discrete and continuous-action wrappers
        share exactly one transition/reward implementation. ``effect_override``
        is a behavior-neutral injection point for extensions that deterministically
        transform the already-resolved action effect; existing callers leave it
        unset and therefore retain the original dynamics exactly.
        """

        if self.state is None:
            raise RuntimeError("reset() must be called before step()")

        previous = self.state
        applied = resource_result.action
        if effect_override is None:
            effect = self.effectiveness.evaluate(mode=previous.mode, action=applied)
        else:
            effect = effect_override
        next_mode, transition_probabilities = self.fsm.sample(
            previous.mode, effect, self.np_random
        )
        next_state = EnvState(
            mode=next_mode,
            threat=self._bounded_state_value(
                self.config.mode_threat[next_mode] - effect.threat_delta
            ),
            resource=resource_result.remaining,
            step_index=previous.step_index + 1,
        )

        in_high_threat = next_mode == self.config.failure_mode
        reward_result = calculate_reward(
            threat_reduction=effect.threat_delta,
            resource_used=resource_result.used,
            high_threat=in_high_threat,
            weights=self.config.reward_weights,
        )

        terminated = bool(next_state.threat < self.config.success_threshold)
        truncated = bool(next_state.step_index >= self.config.max_steps and not terminated)
        if terminated:
            self._terminal_reason = "success"
        elif truncated:
            self._terminal_reason = "horizon"
        else:
            self._terminal_reason = None

        self.state = next_state
        self._last_action_name = action_name or applied.name
        observation, estimated_threat = self.observer.observe(next_state, self.np_random)
        self._last_observation = observation
        info = self._base_info(estimated_threat)
        info.update(
            {
                "reward_terms": reward_result.terms,
                "resource_used": resource_result.used,
                "resource_remaining": resource_result.remaining,
                "requested_action_name": requested.name,
                "action_name": self._last_action_name,
                "action_fallback": resource_result.fallback,
                "nominal_effect": effect.nominal_effect,
                "terminal_reason": self._terminal_reason,
            }
        )
        if extra_info:
            info.update(dict(extra_info))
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

    def render(self) -> str | None:
        """Render only policy-relevant abstract state."""

        if self.render_mode is None:
            return None
        if self.state is None or self._last_observation is None:
            return "RadarJammingEnv(not reset)"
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
            f"resource={self.state.resource:.3f} action={self._last_action_name}"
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
        }
        if self.config.debug_truth:
            info["truth"] = {
                "mode": self.state.mode,
                "mode_name": self.config.modes[self.state.mode],
                "threat": self.state.threat,
            }
        return info

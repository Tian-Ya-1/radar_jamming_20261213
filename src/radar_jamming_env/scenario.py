"""Validated YAML scenarios for the synthetic decision environment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from radar_jamming_env.spaces import ActionSpec, build_action_catalog


def _range(value: Any, name: str) -> tuple[float, float]:
    if isinstance(value, (int, float)):
        result = (float(value), float(value))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        result = (float(value[0]), float(value[1]))
    else:
        raise ValueError(f"{name} must be a number or [low, high]")
    if result[0] > result[1]:
        raise ValueError(f"{name} has low greater than high")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} bounds must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Immutable, validated environment configuration loaded from YAML."""

    name: str
    modes: tuple[str, ...]
    fully_observable: bool
    debug_truth: bool
    max_steps: int
    initial_mode_probabilities: np.ndarray
    transition_matrix: np.ndarray
    transition_randomization: tuple[float, float]
    transition_disturbance: float
    mode_threat: np.ndarray
    mode_performance: np.ndarray
    state_noise: float
    geometry_dim: int
    geometry_drift: float
    mode_error: tuple[float, float]
    continuous_noise: tuple[float, float]
    adaptation_noise: tuple[float, float]
    geometry_noise: tuple[float, float]
    patterns: tuple[str, ...]
    intensities: dict[str, float]
    action_catalog: tuple[ActionSpec, ...]
    pattern_costs: dict[str, float]
    intensity_cost_scale: dict[str, float]
    initial_resource: tuple[float, float]
    efficacy_priors: np.ndarray
    efficacy_randomization: tuple[float, float]
    transition_effect_scale: float
    performance_effect_scale: float
    threat_effect_scale: float
    adaptation_enabled: bool
    adaptation_gain: tuple[float, float]
    adaptation_decay: tuple[float, float]
    adaptation_strength: float
    reward_weights: dict[str, float]
    success_threshold: float
    success_hold_steps: int
    failure_mode: int
    failure_hold_steps: int

    @property
    def n_modes(self) -> int:
        return len(self.modes)

    @property
    def n_patterns(self) -> int:
        return len(self.patterns)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ScenarioConfig":
        """Validate and construct a configuration from a dictionary-like object."""

        data = deepcopy(dict(raw))
        modes = tuple(str(value) for value in data.get("modes", ()))
        if len(modes) < 2 or len(set(modes)) != len(modes):
            raise ValueError("modes must contain at least two unique names")
        n_modes = len(modes)

        transition = np.asarray(data.get("transition_matrix"), dtype=np.float64)
        if transition.shape != (n_modes, n_modes):
            raise ValueError("transition_matrix shape must match the configured modes")
        if np.any(transition < 0.0) or not np.allclose(transition.sum(axis=1), 1.0):
            raise ValueError("every transition_matrix row must be a probability distribution")

        def mode_vector(key: str) -> np.ndarray:
            values = data.get(key)
            if not isinstance(values, Mapping) or set(values) != set(modes):
                raise ValueError(f"{key} must define every configured mode exactly once")
            array = np.asarray([values[mode] for mode in modes], dtype=np.float64)
            if np.any((array < 0.0) | (array > 1.0)):
                raise ValueError(f"{key} values must be in [0, 1]")
            return array

        initial = np.asarray(
            data.get("initial_mode_probabilities", [1.0 / n_modes] * n_modes),
            dtype=np.float64,
        )
        if initial.shape != (n_modes,) or np.any(initial < 0.0) or not np.isclose(
            initial.sum(), 1.0
        ):
            raise ValueError("initial_mode_probabilities must be a probability vector")

        actions = data.get("actions", {})
        patterns = tuple(str(value) for value in actions.get("patterns", ()))
        intensities = {
            str(key): float(value)
            for key, value in actions.get("intensities", {}).items()
        }
        catalog = build_action_catalog(patterns, intensities)
        pattern_costs = {
            str(key): float(value)
            for key, value in actions.get("pattern_costs", {}).items()
        }
        if set(pattern_costs) != set(patterns):
            raise ValueError("actions.pattern_costs must define every pattern")
        if pattern_costs["NO_JAM"] != 0.0 or any(
            value < 0.0 for value in pattern_costs.values()
        ):
            raise ValueError("pattern costs must be nonnegative and NO_JAM must cost zero")
        intensity_cost_scale = {
            str(key): float(value)
            for key, value in actions.get("intensity_cost_scale", {}).items()
        }
        if set(intensity_cost_scale) != set(intensities):
            raise ValueError("intensity_cost_scale must define every intensity")
        scales = [intensity_cost_scale[key] for key in intensities]
        if any(value <= 0.0 for value in scales) or scales != sorted(scales):
            raise ValueError("intensity cost scales must be positive and monotonic")

        effectiveness = data.get("effectiveness", {})
        priors = effectiveness.get("priors", {})
        efficacy_priors = np.zeros((len(patterns), n_modes), dtype=np.float64)
        for pattern_index, pattern in enumerate(patterns):
            configured = priors.get(pattern, {})
            if pattern == "NO_JAM" and not configured:
                continue
            if not isinstance(configured, Mapping) or set(configured) != set(modes):
                raise ValueError(f"effectiveness.priors.{pattern} must define every mode")
            efficacy_priors[pattern_index] = [configured[mode] for mode in modes]
        if np.any((efficacy_priors < 0.0) | (efficacy_priors > 1.0)):
            raise ValueError("effectiveness priors must be in [0, 1]")

        adaptation = data.get("adaptation", {})
        reward_weights = {
            str(key): float(value) for key, value in data.get("reward_weights", {}).items()
        }
        required_rewards = {"threat", "performance", "resource", "switch", "risk"}
        if set(reward_weights) != required_rewards or any(
            value < 0.0 for value in reward_weights.values()
        ):
            raise ValueError(f"reward_weights must contain nonnegative {required_rewards}")

        termination = data.get("termination", {})
        failure_name = str(termination.get("failure_mode", ""))
        if failure_name not in modes:
            raise ValueError("termination.failure_mode must name a configured mode")

        observation = data.get("observation", {})
        geometry = data.get("geometry", {})
        resource = data.get("resource", {})
        max_steps = int(data.get("max_steps", 0))
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        geometry_dim = int(geometry.get("dim", 0))
        if geometry_dim <= 0:
            raise ValueError("geometry.dim must be positive")

        config = cls(
            name=str(data.get("name", "unnamed")),
            modes=modes,
            fully_observable=bool(data.get("fully_observable", False)),
            debug_truth=bool(data.get("debug_truth", False)),
            max_steps=max_steps,
            initial_mode_probabilities=initial,
            transition_matrix=transition,
            transition_randomization=_range(
                data.get("transition_randomization", 0.0),
                "transition_randomization",
            ),
            transition_disturbance=float(data.get("transition_disturbance", 0.0)),
            mode_threat=mode_vector("mode_threat"),
            mode_performance=mode_vector("mode_performance"),
            state_noise=float(data.get("state_noise", 0.0)),
            geometry_dim=geometry_dim,
            geometry_drift=float(geometry.get("drift", 0.0)),
            mode_error=_range(observation.get("mode_error", 0.0), "mode_error"),
            continuous_noise=_range(
                observation.get("continuous_noise", 0.0), "continuous_noise"
            ),
            adaptation_noise=_range(
                observation.get("adaptation_noise", 0.0), "adaptation_noise"
            ),
            geometry_noise=_range(
                observation.get("geometry_noise", 0.0), "geometry_noise"
            ),
            patterns=patterns,
            intensities=intensities,
            action_catalog=catalog,
            pattern_costs=pattern_costs,
            intensity_cost_scale=intensity_cost_scale,
            initial_resource=_range(resource.get("initial", 1.0), "resource.initial"),
            efficacy_priors=efficacy_priors,
            efficacy_randomization=_range(
                effectiveness.get("randomization", 1.0),
                "effectiveness.randomization",
            ),
            transition_effect_scale=float(
                effectiveness.get("transition_scale", 1.0)
            ),
            performance_effect_scale=float(
                effectiveness.get("performance_scale", 1.0)
            ),
            threat_effect_scale=float(effectiveness.get("threat_scale", 1.0)),
            adaptation_enabled=bool(adaptation.get("enabled", True)),
            adaptation_gain=_range(adaptation.get("gain", 0.1), "adaptation.gain"),
            adaptation_decay=_range(adaptation.get("decay", 0.9), "adaptation.decay"),
            adaptation_strength=float(adaptation.get("strength", 0.8)),
            reward_weights=reward_weights,
            success_threshold=float(termination.get("success_threshold", 0.1)),
            success_hold_steps=int(termination.get("success_hold_steps", 3)),
            failure_mode=modes.index(failure_name),
            failure_hold_steps=int(termination.get("failure_hold_steps", 5)),
        )
        config._validate_bounds()
        return config

    def _validate_bounds(self) -> None:
        scalar_probabilities = {
            "transition_disturbance": self.transition_disturbance,
            "state_noise": self.state_noise,
            "geometry_drift": self.geometry_drift,
            "adaptation_strength": self.adaptation_strength,
            "success_threshold": self.success_threshold,
        }
        if any(
            not np.isfinite(value) or value < 0.0 or value > 1.0
            for value in scalar_probabilities.values()
        ):
            raise ValueError(f"normalized scalar values must be in [0, 1]: {scalar_probabilities}")
        for name, bounds in {
            "transition_randomization": self.transition_randomization,
            "mode_error": self.mode_error,
            "continuous_noise": self.continuous_noise,
            "adaptation_noise": self.adaptation_noise,
            "geometry_noise": self.geometry_noise,
            "initial_resource": self.initial_resource,
            "adaptation_gain": self.adaptation_gain,
            "adaptation_decay": self.adaptation_decay,
        }.items():
            if bounds[0] < 0.0 or bounds[1] > 1.0:
                raise ValueError(f"{name} bounds must be within [0, 1]")
        if self.efficacy_randomization[0] < 0.0:
            raise ValueError("effectiveness.randomization must be nonnegative")
        effect_scales = {
            "effectiveness.transition_scale": self.transition_effect_scale,
            "effectiveness.performance_scale": self.performance_effect_scale,
            "effectiveness.threat_scale": self.threat_effect_scale,
        }
        if any(
            not np.isfinite(value) or value < 0.0
            for value in effect_scales.values()
        ):
            raise ValueError(f"effectiveness scales must be finite and nonnegative: {effect_scales}")
        if self.success_hold_steps <= 0 or self.failure_hold_steps <= 0:
            raise ValueError("termination hold steps must be positive")


def load_scenario(
    scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "thesis_main",
) -> ScenarioConfig:
    """Load a built-in scenario name, YAML path, mapping, or existing config."""

    if isinstance(scenario, ScenarioConfig):
        return scenario
    if isinstance(scenario, Mapping):
        return ScenarioConfig.from_mapping(scenario)
    path = Path(scenario)
    if not path.suffix:
        resource = files("radar_jamming_env").joinpath("configs", f"{path.name}.yaml")
        with resource.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    else:
        with path.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    if not isinstance(raw, Mapping):
        raise ValueError("scenario YAML root must be a mapping")
    return ScenarioConfig.from_mapping(raw)

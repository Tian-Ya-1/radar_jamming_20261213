"""Observation generation for the compact MDP/POMDP pair."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from radar_jamming_env.scenario import ScenarioConfig

if TYPE_CHECKING:
    from radar_jamming_env.envs.single_radar_env import EnvState


class RadarObserver:
    """Expose exact MDP state or a noisy POMDP observation of the same dynamics."""

    def __init__(self, config: ScenarioConfig, fully_observable: bool) -> None:
        self.config = config
        self.fully_observable = fully_observable
        self.mode_error = 0.0
        self.threat_noise = 0.0

    def reset(self, rng: np.random.Generator) -> None:
        """Sample only observation uncertainty; dynamics remain unchanged."""

        self.mode_error = float(rng.uniform(*self.config.mode_error))
        self.threat_noise = float(rng.uniform(*self.config.continuous_noise))

    def observe(
        self, state: "EnvState", rng: np.random.Generator
    ) -> tuple[dict[str, np.ndarray], float]:
        """Return a seven-dimensional policy observation."""

        if self.fully_observable:
            mode_vector = np.zeros(self.config.n_modes, dtype=np.float32)
            mode_vector[state.mode] = 1.0
            mode_key = "mode"
            threat = state.threat
        else:
            observed_mode = state.mode
            if rng.random() < self.mode_error:
                alternatives = np.delete(np.arange(self.config.n_modes), state.mode)
                observed_mode = int(rng.choice(alternatives))

            smoothing = min(self.mode_error, 0.5) / 2.0
            mode_vector = np.full(
                self.config.n_modes,
                smoothing / max(self.config.n_modes - 1, 1),
                dtype=np.float64,
            )
            mode_vector[observed_mode] = 1.0 - smoothing
            mode_vector = mode_vector.astype(np.float32)
            mode_key = "mode_belief"
            threat = state.threat + rng.normal(0.0, self.threat_noise)

        estimated_threat = float(np.clip(threat, 0.0, 1.0))
        observation = {
            mode_key: mode_vector,
            "threat": np.asarray([estimated_threat], dtype=np.float32),
            "resource": np.asarray([state.resource], dtype=np.float32),
            "time": np.asarray(
                [min(state.step_index / self.config.max_steps, 1.0)], dtype=np.float32
            ),
        }
        return observation, estimated_threat

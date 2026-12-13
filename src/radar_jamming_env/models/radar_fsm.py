"""Configurable stochastic finite-state radar abstraction."""

from __future__ import annotations

import numpy as np

from radar_jamming_env.models.effectiveness import EffectResult
from radar_jamming_env.scenario import ScenarioConfig


class RadarFSM:
    """Sample radar-mode transitions from randomized action-conditioned logits."""

    _EPSILON = 1.0e-12

    def __init__(self, config: ScenarioConfig) -> None:
        self.config = config
        self._episode_transition = config.transition_matrix.copy()

    def reset(self, rng: np.random.Generator) -> None:
        """Sample an episode transition matrix around the configured baseline."""

        low, high = self.config.transition_randomization
        amplitude = float(rng.uniform(low, high))
        if amplitude == 0.0:
            self._episode_transition = self.config.transition_matrix.copy()
            return
        multipliers = rng.uniform(
            1.0 - amplitude,
            1.0 + amplitude,
            size=self.config.transition_matrix.shape,
        )
        randomized = self.config.transition_matrix * multipliers
        self._episode_transition = randomized / randomized.sum(axis=1, keepdims=True)

    def probabilities(
        self,
        current_mode: int,
        effect: EffectResult,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return one stochastic transition distribution for inspection or sampling."""

        logits = np.log(self._episode_transition[current_mode] + self._EPSILON)
        logits = logits + effect.transition_delta
        if self.config.transition_disturbance > 0.0:
            logits = logits + rng.normal(
                0.0, self.config.transition_disturbance, size=self.config.n_modes
            )
        logits = logits - np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        return probabilities

    def sample(
        self,
        current_mode: int,
        effect: EffectResult,
        rng: np.random.Generator,
    ) -> tuple[int, np.ndarray]:
        """Sample and return the next mode together with its probability vector."""

        probabilities = self.probabilities(current_mode, effect, rng)
        return int(rng.choice(self.config.n_modes, p=probabilities)), probabilities

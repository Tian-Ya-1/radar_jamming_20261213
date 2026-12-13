"""Minimal decision-level jamming effectiveness model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from radar_jamming_env.scenario import ScenarioConfig
from radar_jamming_env.spaces import ActionSpec


@dataclass(frozen=True, slots=True)
class EffectResult:
    """Immediate consequences of one abstract jamming action."""

    transition_delta: np.ndarray
    threat_delta: float
    nominal_effect: float


class EffectivenessModel:
    """Map ``radar mode × jamming action`` to a normalized decision effect.

    The simplified thesis model deliberately removes geometry factors,
    adaptation memory, and episode-specific efficacy randomization.  This keeps
    the causal path visible: pattern/mode prior × action intensity determines
    the jamming effect, which then changes threat and the radar-mode transition.
    """

    def __init__(self, config: ScenarioConfig) -> None:
        self.config = config

    def reset(self, rng: np.random.Generator) -> None:
        """Keep the interface stable; no hidden episode efficacy is sampled."""

        del rng

    def evaluate(
        self,
        *,
        mode: int,
        action: ActionSpec,
        **_: object,
    ) -> EffectResult:
        """Return the bounded immediate effect for the current mode/action."""

        if action.is_no_jam:
            return EffectResult(
                transition_delta=np.zeros(self.config.n_modes, dtype=np.float64),
                threat_delta=0.0,
                nominal_effect=0.0,
            )

        pattern_index = self.config.patterns.index(action.pattern)
        base = float(self.config.efficacy_priors[pattern_index, mode])
        effective = float(np.clip(base * action.intensity, 0.0, 1.0))

        # Positive entries favor lower-threat modes; negative entries discourage
        # higher-threat modes. The relative ordering comes from the mode threat
        # scale, while the action only controls the magnitude.
        centered_threat = float(np.mean(self.config.mode_threat)) - self.config.mode_threat
        transition_delta = self.config.transition_effect_scale * effective * centered_threat

        return EffectResult(
            transition_delta=transition_delta.astype(np.float64),
            threat_delta=float(
                np.clip(self.config.threat_effect_scale * effective, 0.0, 1.0)
            ),
            nominal_effect=effective,
        )

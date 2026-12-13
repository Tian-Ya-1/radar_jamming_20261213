"""Deterministic interaction layer for the single-jammer/single-radar game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from radar_jamming_env.models.effectiveness import EffectResult
from radar_jamming_env.scenario import ScenarioConfig
from radar_jamming_env.spaces import ActionSpec

RADAR_ACTIONS: Final[tuple[str, ...]] = (
    "NORMAL",
    "ANTI_SUPPRESSION",
    "ANTI_DECEPTION",
    "ANTI_COMPOSITE",
)

ACTIVE_JAMMER_PATTERNS: Final[tuple[str, ...]] = (
    "GENERIC_SUPPRESSION",
    "GENERIC_DECEPTION",
    "GENERIC_COMPOSITE",
)

# Synthetic normalized benchmark parameters. These are intentionally fixed for
# v0.1 and are not measurements from a real radar or jammer.
EFFECT_MULTIPLIERS: Final[np.ndarray] = np.asarray(
    [
        [1.00, 1.00, 1.00],
        [0.60, 1.10, 1.05],
        [1.05, 0.60, 1.10],
        [1.10, 1.05, 0.60],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True)
class GameInteractionResult:
    """One deterministic radar/jammer interaction result."""

    effect: EffectResult
    multiplier: float
    radar_action_name: str


class RadarJammerInteraction:
    """Apply one ECCM choice to an already computed jammer effect.

    This layer is deliberately deterministic and consumes no RNG draws. It
    rescales only the existing normalized effect, then rebuilds the standard
    ``EffectResult`` with the frozen scenario transition/threat scales.
    """

    def __init__(self, config: ScenarioConfig) -> None:
        self.config = config
        if EFFECT_MULTIPLIERS.shape != (
            len(RADAR_ACTIONS),
            len(ACTIVE_JAMMER_PATTERNS),
        ):
            raise RuntimeError("single-radar game multiplier matrix has invalid shape")
        if not np.all(np.isfinite(EFFECT_MULTIPLIERS)) or np.any(
            EFFECT_MULTIPLIERS <= 0.0
        ):
            raise RuntimeError("single-radar game multipliers must be finite and positive")

    def multiplier(self, radar_action: int, jammer_action: ActionSpec) -> float:
        if not 0 <= int(radar_action) < len(RADAR_ACTIONS):
            raise ValueError(f"radar action out of range: {radar_action}")
        if jammer_action.is_no_jam:
            return 1.0
        try:
            pattern_index = ACTIVE_JAMMER_PATTERNS.index(jammer_action.pattern)
        except ValueError as exc:
            raise ValueError(
                f"unsupported jammer pattern for game interaction: {jammer_action.pattern}"
            ) from exc
        return float(EFFECT_MULTIPLIERS[int(radar_action), pattern_index])

    def resolve(
        self,
        *,
        base_effect: EffectResult,
        jammer_action: ActionSpec,
        radar_action: int,
    ) -> GameInteractionResult:
        """Return the game-adjusted effect without consuming randomness."""

        coefficient = self.multiplier(radar_action, jammer_action)
        radar_action_name = RADAR_ACTIONS[int(radar_action)]
        if jammer_action.is_no_jam:
            effective = 0.0
        else:
            effective = float(
                np.clip(base_effect.nominal_effect * coefficient, 0.0, 1.0)
            )

        centered_threat = (
            float(np.mean(self.config.mode_threat)) - self.config.mode_threat
        )
        transition_delta = (
            self.config.transition_effect_scale * effective * centered_threat
        )
        threat_delta = float(
            np.clip(self.config.threat_effect_scale * effective, 0.0, 1.0)
        )
        effect = EffectResult(
            transition_delta=transition_delta.astype(np.float64),
            threat_delta=threat_delta,
            nominal_effect=effective,
        )
        return GameInteractionResult(
            effect=effect,
            multiplier=coefficient,
            radar_action_name=radar_action_name,
        )

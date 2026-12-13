"""Normalized synthetic resource accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from radar_jamming_env.scenario import ScenarioConfig
from radar_jamming_env.spaces import ActionSpec


@dataclass(frozen=True, slots=True)
class ResourceResult:
    action: ActionSpec
    remaining: float
    used: float
    fallback: bool


class JammerResource:
    _TOLERANCE = 1.0e-12

    def __init__(self, config: ScenarioConfig) -> None:
        self.config = config

    def cost(self, action: ActionSpec) -> float:
        if action.is_no_jam:
            return 0.0
        return float(
            self.config.pattern_costs[action.pattern]
            * self.config.intensity_cost_scale[action.intensity_name]
        )

    def apply(self, remaining: float, requested: ActionSpec) -> ResourceResult:
        requested_cost = self.cost(requested)
        if requested_cost <= remaining + self._TOLERANCE:
            used = min(requested_cost, remaining)
            return ResourceResult(
                action=requested,
                remaining=float(np.clip(remaining - used, 0.0, 1.0)),
                used=float(used),
                fallback=False,
            )

        if not requested.is_no_jam:
            affordable = [
                spec
                for spec in self.config.action_catalog
                if spec.pattern == requested.pattern
                and not spec.is_no_jam
                and spec.intensity <= requested.intensity
                and self.cost(spec) <= remaining + self._TOLERANCE
            ]
            if affordable:
                applied = max(affordable, key=lambda spec: spec.intensity)
                applied_cost = self.cost(applied)
                used = min(applied_cost, remaining)
                return ResourceResult(
                    action=applied,
                    remaining=float(np.clip(remaining - used, 0.0, 1.0)),
                    used=float(used),
                    fallback=True,
                )

        return ResourceResult(
            action=self.config.action_catalog[0],
            remaining=float(np.clip(remaining, 0.0, 1.0)),
            used=0.0,
            fallback=True,
        )

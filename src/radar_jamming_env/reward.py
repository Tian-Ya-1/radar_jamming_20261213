"""Explainable reward for the compact thesis model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class RewardResult:
    """Total reward and already-weighted signed components."""

    total: float
    terms: dict[str, float]


def calculate_reward(
    *,
    threat_reduction: float,
    resource_used: float,
    high_threat: bool,
    weights: Mapping[str, float],
    **_: object,
) -> RewardResult:
    """Balance immediate threat suppression, resource use, and high-threat risk."""

    terms = {
        "threat_reduction": float(weights["threat"] * threat_reduction),
        "resource_cost": float(-weights["resource"] * resource_used),
        "high_threat_penalty": float(-weights["risk"] * float(high_threat)),
    }
    return RewardResult(total=float(sum(terms.values())), terms=terms)

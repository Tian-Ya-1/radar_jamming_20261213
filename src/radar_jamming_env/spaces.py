"""Action catalog and compact observation-space helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from gymnasium import spaces


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One human-readable entry in the discrete jamming action catalog."""

    index: int
    pattern: str
    intensity_name: str
    intensity: float

    @property
    def is_no_jam(self) -> bool:
        return self.pattern == "NO_JAM"

    @property
    def name(self) -> str:
        if self.is_no_jam:
            return self.pattern
        return f"{self.pattern}_{self.intensity_name}"


def build_action_catalog(
    patterns: Sequence[str], intensities: Mapping[str, float]
) -> tuple[ActionSpec, ...]:
    """Generate one NO_JAM action plus pattern/intensity combinations."""

    if not patterns or patterns[0] != "NO_JAM":
        raise ValueError("actions.patterns must begin with NO_JAM")
    if len(set(patterns)) != len(patterns):
        raise ValueError("actions.patterns must contain unique names")
    if not intensities:
        raise ValueError("actions.intensities must not be empty")
    values = [float(value) for value in intensities.values()]
    if any(not 0.0 < value <= 1.0 for value in values):
        raise ValueError("action intensity values must be in (0, 1]")
    if values != sorted(values):
        raise ValueError("action intensities must be ordered from low to high")

    catalog: list[ActionSpec] = [ActionSpec(0, "NO_JAM", "NONE", 0.0)]
    for pattern in patterns[1:]:
        for intensity_name, intensity in intensities.items():
            catalog.append(
                ActionSpec(len(catalog), pattern, intensity_name, float(intensity))
            )
    return tuple(catalog)


def build_observation_space(
    *,
    n_modes: int,
    fully_observable: bool,
    **_: object,
) -> spaces.Dict:
    """Build the thesis core observation space.

    The simplified model intentionally exposes only four concepts:
    radar mode information, threat, remaining jamming resource, and normalized
    episode time.  MDP and POMDP therefore have the same seven scalar features;
    only the semantics of the four mode entries differ.

    Extra keyword arguments are accepted temporarily so historical wrappers can
    migrate without changing the public helper call in the same commit.
    """

    mode_key = "mode" if fully_observable else "mode_belief"
    return spaces.Dict(
        {
            mode_key: spaces.Box(0.0, 1.0, shape=(n_modes,), dtype=np.float32),
            "threat": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "resource": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "time": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        }
    )


def build_dual_observation_space(
    *,
    n_modes: int,
    fully_observable: bool,
) -> spaces.Dict:
    """Build the cooperative two-jammer observation space.

    V1 keeps the same radar abstraction as the single-jammer model and replaces
    the single resource scalar with one remaining-resource scalar per jammer.
    """

    mode_key = "mode" if fully_observable else "mode_belief"
    return spaces.Dict(
        {
            mode_key: spaces.Box(0.0, 1.0, shape=(n_modes,), dtype=np.float32),
            "threat": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "resource_1": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "resource_2": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "time": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        }
    )


def build_team_observation_space(
    *,
    n_modes: int,
    fully_observable: bool,
) -> spaces.Dict:
    """Build the 2v2 networked radar team-game observation space.

    Exposes the mode and threat of both networked radars, their fused network
    threat, the remaining resource of both cooperative jammers, and normalized
    episode time.
    """
    if not fully_observable:
        raise ValueError("TeamRadarGameEnv v0.1 currently requires fully_observable=True")
    return spaces.Dict(
        {
            "mode_1": spaces.Box(0.0, 1.0, shape=(n_modes,), dtype=np.float32),
            "mode_2": spaces.Box(0.0, 1.0, shape=(n_modes,), dtype=np.float32),
            "threat_1": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "threat_2": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "network_threat": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "resource_1": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "resource_2": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "time": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        }
    )


"""Synthetic radar-jamming Gymnasium environment v0.1."""

from gymnasium.envs.registration import register, registry

from radar_jamming_env.envs import (
    DualEnvState,
    DualJammerRadarEnv,
    DualRadarGameEnv,
    EnvState,
    GeneralSumRadarGameEnv,
    ImperfectInfoRadarGameEnv,
    RadarJammingEnv,
    SingleRadarGameEnv,
    TeamEnvState,
    TeamJammerActionSpec,
    TeamRadarGameEnv,
)
from radar_jamming_env.scenario import ScenarioConfig, load_scenario
from radar_jamming_env.spaces import ActionSpec
from radar_jamming_env.wrappers import (
    FlatObservationWrapper,
    HybridActionWrapper,
    MDPStateWrapper,
)

if "RadarJamming-v0" not in registry:
    register(
        id="RadarJamming-v0",
        entry_point="radar_jamming_env.envs:RadarJammingEnv",
    )

if "DualJammerRadar-v0" not in registry:
    register(
        id="DualJammerRadar-v0",
        entry_point="radar_jamming_env.envs:DualJammerRadarEnv",
    )

if "SingleRadarGame-v0" not in registry:
    register(
        id="SingleRadarGame-v0",
        entry_point="radar_jamming_env.envs:SingleRadarGameEnv",
    )

if "DualRadarGame-v0" not in registry:
    register(
        id="DualRadarGame-v0",
        entry_point="radar_jamming_env.envs:DualRadarGameEnv",
    )

if "TeamRadarGame-v0" not in registry:
    register(
        id="TeamRadarGame-v0",
        entry_point="radar_jamming_env.envs:TeamRadarGameEnv",
    )

if "GeneralSumRadarGame-v0" not in registry:
    register(
        id="GeneralSumRadarGame-v0",
        entry_point="radar_jamming_env.envs:GeneralSumRadarGameEnv",
    )

if "ImperfectInfoRadarGame-v0" not in registry:
    register(
        id="ImperfectInfoRadarGame-v0",
        entry_point="radar_jamming_env.envs:ImperfectInfoRadarGameEnv",
    )

__all__ = [
    "ActionSpec",
    "DualEnvState",
    "DualJammerRadarEnv",
    "DualRadarGameEnv",
    "EnvState",
    "FlatObservationWrapper",
    "GeneralSumRadarGameEnv",
    "HybridActionWrapper",
    "ImperfectInfoRadarGameEnv",
    "MDPStateWrapper",
    "RadarJammingEnv",
    "ScenarioConfig",
    "SingleRadarGameEnv",
    "TeamEnvState",
    "TeamJammerActionSpec",
    "TeamRadarGameEnv",
    "load_scenario",
]

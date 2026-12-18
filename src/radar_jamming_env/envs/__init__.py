"""Gymnasium environment implementations."""

from radar_jamming_env.envs.dual_jammer_env import (
    DualEnvState,
    DualJammerRadarEnv as BaseDualJammerRadarEnv,
)
from radar_jamming_env.envs.dual_radar_game_env import DualRadarGameEnv
from radar_jamming_env.envs.reward_aligned_env import (
    RewardAlignedDualJammerRadarEnv,
    RewardAlignedRadarJammingEnv,
)
from radar_jamming_env.envs.single_radar_env import (
    EnvState,
    RadarJammingEnv as BaseRadarJammingEnv,
)
from radar_jamming_env.envs.single_radar_game_env import SingleRadarGameEnv
from radar_jamming_env.envs.team_radar_game_env import (
    TeamEnvState,
    TeamJammerActionSpec,
    TeamRadarGameEnv,
)

# The reward-aligned branch makes the aligned environments the public defaults.
# Base classes remain exported for regression tests and historical reproduction.
RadarJammingEnv = RewardAlignedRadarJammingEnv
DualJammerRadarEnv = RewardAlignedDualJammerRadarEnv

__all__ = [
    "BaseDualJammerRadarEnv",
    "BaseRadarJammingEnv",
    "DualEnvState",
    "DualJammerRadarEnv",
    "DualRadarGameEnv",
    "EnvState",
    "RadarJammingEnv",
    "RewardAlignedDualJammerRadarEnv",
    "RewardAlignedRadarJammingEnv",
    "SingleRadarGameEnv",
    "TeamEnvState",
    "TeamJammerActionSpec",
    "TeamRadarGameEnv",
]

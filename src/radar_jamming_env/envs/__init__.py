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
from radar_jamming_env.envs.general_sum_radar_game_env import (
    DEFAULT_RADAR_ECCM_LPI_COSTS,
    GeneralSumRadarGameEnv,
)
from radar_jamming_env.envs.imperfect_info_radar_game_env import (
    ALERT_THRESHOLD,
    ImperfectInfoRadarGameEnv,
    JAMMER_PRIVATE_OBS_DIM,
    POSG_GLOBAL_STATE_DIM,
    RADAR_PRIVATE_OBS_DIM,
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
    "ALERT_THRESHOLD",
    "BaseDualJammerRadarEnv",
    "BaseRadarJammingEnv",
    "DEFAULT_RADAR_ECCM_LPI_COSTS",
    "DualEnvState",
    "DualJammerRadarEnv",
    "DualRadarGameEnv",
    "EnvState",
    "GeneralSumRadarGameEnv",
    "ImperfectInfoRadarGameEnv",
    "JAMMER_PRIVATE_OBS_DIM",
    "POSG_GLOBAL_STATE_DIM",
    "RADAR_PRIVATE_OBS_DIM",
    "RadarJammingEnv",
    "RewardAlignedDualJammerRadarEnv",
    "RewardAlignedRadarJammingEnv",
    "SingleRadarGameEnv",
    "TeamEnvState",
    "TeamJammerActionSpec",
    "TeamRadarGameEnv",
]

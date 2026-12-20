"""1v1 不完全信息一般和雷达对抗博弈环境（POSG，基于 ``thesis_mdp`` 零噪声双边藏底牌）。

在 ``GeneralSumRadarGameEnv("thesis_mdp")`` 基础上保持物理状态转移与一般和收益 100% 不变，
仅将原 7 维共享全知状态做严格的信息视野隔离（无任何人为新增变量，无 POMDP 传感器噪声）：

- **蓝方私密观测 ``jammer_obs``（12 维）**：
  ``[alert(2), resource(1), time(1), prev_radar_action(4), prev_jammer_category(4)]``
  其中 ``alert`` 为粗粒度 2 档威胁告警（``threat < 0.50`` 为低告警 ``[1,0]``，否则为高告警 ``[0,1]``），
  雷达内部真实模式 ``mode(4)`` 与精确威胁值 ``threat(1)`` 对蓝方完全不可见；
- **红方私密观测 ``radar_obs``（14 维）**：
  ``[mode(4), threat(1), time(1), prev_jammer_category(4), prev_radar_action(4)]``
  蓝方机载剩余电量 ``resource(1)`` 与干扰强度档位对红方完全不可见；
- **全局上帝视角 ``global_state``（15 维）**：
  ``[mode(4), threat(1), resource(1), time(1), prev_jammer_category(4), prev_radar_action(4)]``
  严格仅用于训练期非对称 Critic（CTDE）估值，部署与执行阶段 Actor 绝不接触。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, Mapping

from gymnasium import spaces
import numpy as np

from radar_jamming_env.envs.general_sum_radar_game_env import GeneralSumRadarGameEnv
from radar_jamming_env.scenario import ScenarioConfig

ALERT_THRESHOLD: Final[float] = 0.50
JAMMER_CATEGORY_DIM: Final[int] = 4  # NO_JAM / SUPPRESSION / DECEPTION / COMPOSITE
RADAR_ACTION_ONEHOT_DIM: Final[int] = 4

JAMMER_PRIVATE_OBS_DIM: Final[int] = 2 + 1 + 1 + RADAR_ACTION_ONEHOT_DIM + JAMMER_CATEGORY_DIM  # 12
RADAR_PRIVATE_OBS_DIM: Final[int] = 4 + 1 + 1 + JAMMER_CATEGORY_DIM + RADAR_ACTION_ONEHOT_DIM   # 14
POSG_GLOBAL_STATE_DIM: Final[int] = 4 + 1 + 1 + 1 + JAMMER_CATEGORY_DIM + RADAR_ACTION_ONEHOT_DIM  # 15

_PATTERN_TO_CATEGORY: Final[dict[str, int]] = {
    "NO_JAM": 0,
    "GENERIC_SUPPRESSION": 1,
    "GENERIC_DECEPTION": 2,
    "GENERIC_COMPOSITE": 3,
}


class ImperfectInfoRadarGameEnv(GeneralSumRadarGameEnv):
    """1v1 不完全信息一般和雷达对抗 POSG 环境（基于 ``thesis_mdp`` 双边原生底牌隔离）。"""

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "thesis_mdp",
        *,
        eccm_lpi_costs: Mapping[str, float] | None = None,
        alert_threshold: float = ALERT_THRESHOLD,
        debug_truth: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__(
            scenario,
            eccm_lpi_costs=eccm_lpi_costs,
            debug_truth=debug_truth,
            render_mode=render_mode,
        )
        self.alert_threshold = float(alert_threshold)
        self._prev_jammer_category: int | None = None
        self._prev_radar_action: int | None = None

        self.observation_space = spaces.Dict(
            {
                "jammer_obs": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(JAMMER_PRIVATE_OBS_DIM,),
                    dtype=np.float32,
                ),
                "radar_obs": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(RADAR_PRIVATE_OBS_DIM,),
                    dtype=np.float32,
                ),
                "global_state": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(POSG_GLOBAL_STATE_DIM,),
                    dtype=np.float32,
                ),
            }
        )

    def _one_hot(self, index: int | None, dim: int) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        if index is not None and 0 <= int(index) < dim:
            vec[int(index)] = 1.0
        return vec

    def _build_posg_observation(
        self, base_obs: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """将底层 7 维完整 MDP 状态严格切分为蓝方私密、红方私密与上帝视角三份向量。"""

        mode_vec = np.asarray(base_obs["mode"], dtype=np.float32).reshape(4)
        threat_val = float(np.asarray(base_obs["threat"], dtype=np.float32).reshape(-1)[0])
        resource_val = float(np.asarray(base_obs["resource"], dtype=np.float32).reshape(-1)[0])
        time_val = float(np.asarray(base_obs["time"], dtype=np.float32).reshape(-1)[0])

        alert_vec = (
            np.asarray([1.0, 0.0], dtype=np.float32)
            if threat_val < self.alert_threshold
            else np.asarray([0.0, 1.0], dtype=np.float32)
        )
        prev_r = self._one_hot(self._prev_radar_action, RADAR_ACTION_ONEHOT_DIM)
        prev_j = self._one_hot(self._prev_jammer_category, JAMMER_CATEGORY_DIM)

        jammer_obs = np.concatenate(
            [
                alert_vec,
                np.asarray([resource_val, time_val], dtype=np.float32),
                prev_r,
                prev_j,
            ]
        ).astype(np.float32, copy=False)

        radar_obs = np.concatenate(
            [
                mode_vec,
                np.asarray([threat_val, time_val], dtype=np.float32),
                prev_j,
                prev_r,
            ]
        ).astype(np.float32, copy=False)

        global_state = np.concatenate(
            [
                mode_vec,
                np.asarray([threat_val, resource_val, time_val], dtype=np.float32),
                prev_j,
                prev_r,
            ]
        ).astype(np.float32, copy=False)

        return {
            "jammer_obs": jammer_obs,
            "radar_obs": radar_obs,
            "global_state": global_state,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self._prev_jammer_category = None
        self._prev_radar_action = None
        base_obs, info = super().reset(seed=seed, options=options)
        posg_obs = self._build_posg_observation(base_obs)
        updated = dict(info)
        updated["jammer_obs"] = posg_obs["jammer_obs"]
        updated["radar_obs"] = posg_obs["radar_obs"]
        updated["global_state"] = posg_obs["global_state"]
        return posg_obs, updated

    def step(
        self, action: tuple[int, int]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        jammer_action, radar_action = int(action[0]), int(action[1])
        base_obs, jammer_reward, terminated, truncated, info = super().step(
            (jammer_action, radar_action)
        )

        # 使用资源约束结算后的实际生效干扰类别（若电量不足回退为 NO_JAM，红方也仅观测到 NO_JAM）
        applied_name = str(info.get("action_name", "NO_JAM"))
        pattern_key = "NO_JAM"
        for pattern in _PATTERN_TO_CATEGORY:
            if applied_name.startswith(pattern):
                pattern_key = pattern
                break
        self._prev_jammer_category = _PATTERN_TO_CATEGORY[pattern_key]
        self._prev_radar_action = int(radar_action)

        posg_obs = self._build_posg_observation(base_obs)
        updated = dict(info)
        updated["jammer_obs"] = posg_obs["jammer_obs"]
        updated["radar_obs"] = posg_obs["radar_obs"]
        updated["global_state"] = posg_obs["global_state"]
        updated["jammer_category"] = int(self._prev_jammer_category)
        updated["alert_high"] = bool(posg_obs["jammer_obs"][1] > 0.5)
        return posg_obs, float(jammer_reward), terminated, truncated, updated

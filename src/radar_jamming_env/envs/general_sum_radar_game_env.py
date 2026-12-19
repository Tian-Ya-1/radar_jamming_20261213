"""1v1 一般和（非零和）雷达对抗马尔可夫博弈环境（在第 7 章 ``SingleRadarGameEnv`` 基础上零侵入扩展）。

核心机制（打破严格零和假设 ``r_R = -r_J``）：
- **蓝方（干扰机）回报 ``r_J``**：与第 7 章完全一致（威胁削减 + 成功突防奖励 - 自身干扰耗电 - 高威胁惩罚 - 步长代价）；
- **红方（自适应雷达）回报 ``r_R``**：
  1. 对抗核心项：阻止威胁削减（``-threat_reduction``）、维持高威胁（``+high_threat_bonus``）、阻止蓝方突防（``-success_bonus``）以及拖延时间收益（``+time_cost``）；
  2. **去耦蓝方耗电**：蓝方自身是否省电不再算作红方的奖惩；
  3. **引入红方自身 ECCM 暴露/LPI 代价**：开启主动抗干扰（``ANTI_SUPPRESSION / ANTI_DECEPTION / ANTI_COMPOSITE``）
     相比常规模式 ``NORMAL`` 具有独立的低截获概率（LPI）暴露与功耗代价，迫使红方在“节能隐蔽”与“主动防反制”之间权衡。
- 由此构成严格的双支付矩阵一般和博弈 ``(M_J, M_R)``，满足 ``r_J + r_R = resource_cost - eccm_lpi_cost <= 0``，
  适用于 α-Rank、粗相关均衡（CCE）与无悔学习等一般和博弈元求解器研究。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, Mapping

from radar_jamming_env.envs.single_radar_game_env import SingleRadarGameEnv
from radar_jamming_env.scenario import ScenarioConfig

DEFAULT_RADAR_ECCM_LPI_COSTS: Final[dict[str, float]] = {
    "NORMAL": 0.0,
    "ANTI_SUPPRESSION": 0.015,
    "ANTI_DECEPTION": 0.015,
    "ANTI_COMPOSITE": 0.025,
}


class GeneralSumRadarGameEnv(SingleRadarGameEnv):
    """1v1 一般和雷达对抗博弈环境：蓝方保留第 7 章回报，红方拥有独立防空与 LPI 隐蔽目标。"""

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "thesis_mdp",
        *,
        eccm_lpi_costs: Mapping[str, float] | None = None,
        debug_truth: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__(
            scenario,
            debug_truth=debug_truth,
            render_mode=render_mode,
        )
        costs = dict(DEFAULT_RADAR_ECCM_LPI_COSTS)
        if eccm_lpi_costs is not None:
            for key, val in eccm_lpi_costs.items():
                val_f = float(val)
                if val_f < 0.0:
                    raise ValueError(f"ECCM LPI cost must be non-negative: {key}={val}")
                costs[str(key)] = val_f
        self.eccm_lpi_costs = costs

    def step(self, action: tuple[int, int]):
        """同步结算一次一般和 ``(jammer_action, radar_action)`` 交互，返回双边独立回报。"""

        observation, jammer_reward, terminated, truncated, info = super().step(action)

        terms = dict(info["reward_terms"])
        radar_action_name = str(info["radar_action"])
        lpi_cost = float(self.eccm_lpi_costs.get(radar_action_name, 0.0))

        # 红方独立回报：对抗蓝方威胁削减/突防/拖延 + 自身 LPI 暴露代价（与蓝方耗电解耦）
        anti_threat_term = -float(terms["threat_reduction"])
        maintain_high_threat_term = -float(terms["high_threat_penalty"])
        prevent_success_term = -float(terms["success_bonus"])
        delay_bonus_term = -float(terms["time_cost"])
        lpi_penalty_term = -lpi_cost

        radar_reward = float(
            anti_threat_term
            + maintain_high_threat_term
            + prevent_success_term
            + delay_bonus_term
            + lpi_penalty_term
        )
        social_welfare = float(jammer_reward + radar_reward)

        updated = dict(info)
        updated["jammer_reward"] = float(jammer_reward)
        updated["radar_reward"] = float(radar_reward)
        updated["radar_lpi_cost"] = float(lpi_cost)
        updated["social_welfare"] = float(social_welfare)
        updated["radar_reward_terms"] = {
            "anti_threat_reduction": anti_threat_term,
            "maintain_high_threat": maintain_high_threat_term,
            "prevent_success": prevent_success_term,
            "delay_bonus": delay_bonus_term,
            "eccm_lpi_cost": lpi_penalty_term,
        }
        return observation, float(jammer_reward), terminated, truncated, updated

"""2v2 组网雷达团队零和马尔可夫博弈环境（双协同干扰机 vs 双组网自适应雷达）。

核心建模：
- **蓝方（2 架协同干扰机）**：每架干扰机具备独立能量预算 ``[0.78, 1.0]``（按 2 部目标雷达等比配给，
  总预算 ``[1.56, 2.0]``），每步从 ``19`` 个离散动作中选择：
  ``0`` 为 ``NO_JAM``，``1..9`` 为瞄准雷达 1（``R1``）的 3 样式 × 3 强度组合，
  ``10..18`` 为瞄准雷达 2（``R2``）的 3 样式 × 3 强度组合；蓝方联合动作空间为 ``19 × 19 = 361``。
- **红方（2 部组网自适应雷达）**：两部雷达各自维护独立的功能模式（``SEARCH/ACQUIRE/TRACK/HIGH_THREAT``）
  与威胁度，每步各自从 ``4`` 种 ECCM 动作（``NORMAL/ANTI_SUPPRESSION/ANTI_DECEPTION/ANTI_COMPOSITE``）
  中选择应对策略，红方联合动作空间为 ``4 × 4 = 16``。
- **单机 ECCM 交互 + 集火并集融合 + 组网信息引导（Networked Cueing）**：
  1. 对每部雷达 ``r ∈ {1, 2}``，先将瞄准该雷达的每架干扰机基础效能按 ``RadarJammerInteraction``
     乘以雷达 ``r`` 当前 ECCM 的交互系数，再按 ``1 - ∏(1 - e_i)`` 融合得到该雷达所受总有效干扰 ``e_r``；
  2. 两部雷达通过组网数据链共享目标态势：当同伴雷达处于高阶状态且未被深度压制时，向本雷达提供
     定向升级引导 ``cue_to_r = (1 - e_peer) * NETWORK_CUEING_GAIN[mode_peer]``；
  3. 组网联合防空威胁定义为概率并集 ``threat_net = 1 - (1 - threat_1)(1 - threat_2)``，
     蓝方必须同时瓦解两部组网雷达使 ``threat_net < success_threshold (0.10)`` 才触发任务成功。
- **严格零和**：经 ``_align_reward`` 对齐后的蓝方团队回报 ``r^J`` 与红方团队回报 ``r^R = -r^J`` 严格相反。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Mapping

import gymnasium as gym
import numpy as np

from radar_jamming_env.envs.reward_aligned_env import _align_reward
from radar_jamming_env.models import (
    EffectResult,
    EffectivenessModel,
    JammerResource,
    RadarFSM,
)
from radar_jamming_env.models.game_interaction import (
    RADAR_ACTIONS,
    RadarJammerInteraction,
)
from radar_jamming_env.scenario import ScenarioConfig, load_scenario
from radar_jamming_env.spaces import ActionSpec, build_team_observation_space

# 组网雷达同伴状态引导增益（对应 SEARCH / ACQUIRE / TRACK / HIGH_THREAT）
NETWORK_CUEING_GAIN: Final[tuple[float, ...]] = (0.0, 0.04, 0.10, 0.16)
# 未受压制的同伴高阶引导对另一部雷达即时威胁基线的轻微抬升系数
NETWORK_CUEING_THREAT_SHIFT: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class TeamJammerActionSpec:
    """2v2 场景下单架干扰机的一个带目标分配离散动作定义。"""

    index: int
    target_radar: int | None  # None 表示 NO_JAM；0 表示 R1；1 表示 R2
    base_action: ActionSpec

    @property
    def is_no_jam(self) -> bool:
        return self.target_radar is None or self.base_action.is_no_jam

    @property
    def name(self) -> str:
        if self.is_no_jam:
            return "NO_JAM"
        return f"R{int(self.target_radar) + 1}:{self.base_action.name}"


@dataclass(slots=True)
class TeamEnvState:
    """2v2 组网雷达团队博弈环境的完整马尔可夫状态。"""

    mode_1: int
    mode_2: int
    threat_1: float
    threat_2: float
    resource_1: float
    resource_2: float
    step_index: int

    @property
    def network_threat(self) -> float:
        """组网联合防空威胁（概率并集融合，两部雷达均压低才可突破）。"""
        return float(
            np.clip(1.0 - (1.0 - self.threat_1) * (1.0 - self.threat_2), 0.0, 1.0)
        )


def build_team_jammer_catalog(
    base_catalog: tuple[ActionSpec, ...],
) -> tuple[TeamJammerActionSpec, ...]:
    """将单雷达 10 动作目录扩展为带 2 部目标雷达分配的 19 动作目录。"""

    if not base_catalog or not base_catalog[0].is_no_jam:
        raise ValueError("base_catalog must begin with NO_JAM")
    catalog: list[TeamJammerActionSpec] = [
        TeamJammerActionSpec(index=0, target_radar=None, base_action=base_catalog[0])
    ]
    for radar_index in (0, 1):
        for spec in base_catalog[1:]:
            catalog.append(
                TeamJammerActionSpec(
                    index=len(catalog),
                    target_radar=radar_index,
                    base_action=spec,
                )
            )
    return tuple(catalog)


class TeamRadarGameEnv(gym.Env[dict[str, np.ndarray], tuple[int, int]]):
    """2v2 严格零和马尔可夫团队博弈环境：双协同干扰机 vs 双组网自适应雷达。"""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "team_radar_mdp_v1",
        *,
        debug_truth: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        config = load_scenario(scenario)
        config = replace(config, fully_observable=True)
        if debug_truth is not None:
            config = replace(config, debug_truth=debug_truth)
        if render_mode not in self.metadata["render_modes"] + [None]:
            raise ValueError(f"unsupported render_mode: {render_mode}")
        if config.n_modes != len(NETWORK_CUEING_GAIN):
            raise ValueError(
                f"TeamRadarGameEnv requires {len(NETWORK_CUEING_GAIN)} radar modes"
            )

        self.config = config
        self.render_mode = render_mode
        self.base_action_catalog = config.action_catalog
        self.action_catalog = build_team_jammer_catalog(self.base_action_catalog)
        self.n_single_jammer_actions = len(self.action_catalog)  # 19
        self.n_single_radar_actions = len(RADAR_ACTIONS)  # 4

        self.jammer_action_space = gym.spaces.Discrete(
            self.n_single_jammer_actions**2
        )  # 361
        self.radar_action_space = gym.spaces.Discrete(
            self.n_single_radar_actions**2
        )  # 16
        self.action_space = gym.spaces.Tuple(
            (self.jammer_action_space, self.radar_action_space)
        )
        self.observation_space = build_team_observation_space(
            n_modes=config.n_modes,
            fully_observable=True,
        )

        # 两部组网雷达各自拥有独立状态转移 FSM；两架干扰机各自拥有独立效能与资源模型
        self.fsm_1 = RadarFSM(config)
        self.fsm_2 = RadarFSM(config)
        self.effectiveness_1 = EffectivenessModel(config)
        self.effectiveness_2 = EffectivenessModel(config)
        self.resource_model_1 = JammerResource(config)
        self.resource_model_2 = JammerResource(config)
        self.interaction = RadarJammerInteraction(config)

        self.state: TeamEnvState | None = None
        self._last_observation: dict[str, np.ndarray] | None = None
        self._last_jammer_action_names = ("NONE", "NONE")
        self._last_radar_action_names = (RADAR_ACTIONS[0], RADAR_ACTIONS[0])
        self._terminal_reason: str | None = None

    def encode_jammer_joint_action(self, action_1: int, action_2: int) -> int:
        """将两架干扰机的 19 维单机动作编码为 ``[0, 360]`` 联合索引。"""
        if not 0 <= int(action_1) < self.n_single_jammer_actions:
            raise ValueError(f"jammer-1 action out of range: {action_1}")
        if not 0 <= int(action_2) < self.n_single_jammer_actions:
            raise ValueError(f"jammer-2 action out of range: {action_2}")
        return int(action_1) * self.n_single_jammer_actions + int(action_2)

    def decode_jammer_joint_action(self, joint_action: int) -> tuple[int, int]:
        """将蓝方联合动作索引解码为 ``(jammer_1_action, jammer_2_action)``。"""
        if not self.jammer_action_space.contains(joint_action):
            raise ValueError(
                f"joint jammer action {joint_action!r} is outside {self.jammer_action_space}"
            )
        return divmod(int(joint_action), self.n_single_jammer_actions)

    def encode_radar_joint_action(self, action_1: int, action_2: int) -> int:
        """将两部组网雷达的 4 维 ECCM 动作编码为 ``[0, 15]`` 联合索引。"""
        if not 0 <= int(action_1) < self.n_single_radar_actions:
            raise ValueError(f"radar-1 action out of range: {action_1}")
        if not 0 <= int(action_2) < self.n_single_radar_actions:
            raise ValueError(f"radar-2 action out of range: {action_2}")
        return int(action_1) * self.n_single_radar_actions + int(action_2)

    def decode_radar_joint_action(self, joint_action: int) -> tuple[int, int]:
        """将红方联合动作索引解码为 ``(radar_1_eccm, radar_2_eccm)``。"""
        if not self.radar_action_space.contains(joint_action):
            raise ValueError(
                f"joint radar action {joint_action!r} is outside {self.radar_action_space}"
            )
        return divmod(int(joint_action), self.n_single_radar_actions)

    def _bounded_state_value(self, base: float) -> float:
        value = base
        if self.config.state_noise > 0.0:
            value += float(self.np_random.normal(0.0, self.config.state_noise))
        return float(np.clip(value, 0.0, 1.0))

    def _observe(self, state: TeamEnvState) -> dict[str, np.ndarray]:
        mode_1 = np.zeros(self.config.n_modes, dtype=np.float32)
        mode_1[state.mode_1] = 1.0
        mode_2 = np.zeros(self.config.n_modes, dtype=np.float32)
        mode_2[state.mode_2] = 1.0
        time_fraction = float(
            np.clip(state.step_index / float(self.config.max_steps), 0.0, 1.0)
        )
        return {
            "mode_1": mode_1,
            "mode_2": mode_2,
            "threat_1": np.asarray([state.threat_1], dtype=np.float32),
            "threat_2": np.asarray([state.threat_2], dtype=np.float32),
            "network_threat": np.asarray([state.network_threat], dtype=np.float32),
            "resource_1": np.asarray([state.resource_1], dtype=np.float32),
            "resource_2": np.asarray([state.resource_2], dtype=np.float32),
            "time": np.asarray([time_fraction], dtype=np.float32),
        }

    def _base_info(self) -> dict[str, Any]:
        assert self.state is not None
        return {
            "step": self.state.step_index,
            "mode_1": int(self.state.mode_1),
            "mode_2": int(self.state.mode_2),
            "mode_name_1": self.config.modes[self.state.mode_1],
            "mode_name_2": self.config.modes[self.state.mode_2],
            "threat_1": float(self.state.threat_1),
            "threat_2": float(self.state.threat_2),
            "network_threat": float(self.state.network_threat),
            "resource_remaining_1": float(self.state.resource_1),
            "resource_remaining_2": float(self.state.resource_2),
            "radar_action_1": self._last_radar_action_names[0],
            "radar_action_2": self._last_radar_action_names[1],
            "terminal_reason": self._terminal_reason,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """初始化一个固定随机种子的 2v2 组网雷达团队对抗回合。"""

        super().reset(seed=seed)
        del options
        self.fsm_1.reset(self.np_random)
        self.fsm_2.reset(self.np_random)
        self.effectiveness_1.reset(self.np_random)
        self.effectiveness_2.reset(self.np_random)

        mode_1 = int(
            self.np_random.choice(
                self.config.n_modes, p=self.config.initial_mode_probabilities
            )
        )
        mode_2 = int(
            self.np_random.choice(
                self.config.n_modes, p=self.config.initial_mode_probabilities
            )
        )
        threat_1 = self._bounded_state_value(float(self.config.mode_threat[mode_1]))
        threat_2 = self._bounded_state_value(float(self.config.mode_threat[mode_2]))
        resource_1 = float(self.np_random.uniform(*self.config.initial_resource))
        resource_2 = float(self.np_random.uniform(*self.config.initial_resource))

        self.state = TeamEnvState(
            mode_1=mode_1,
            mode_2=mode_2,
            threat_1=threat_1,
            threat_2=threat_2,
            resource_1=resource_1,
            resource_2=resource_2,
            step_index=0,
        )
        self._last_jammer_action_names = ("NONE", "NONE")
        self._last_radar_action_names = (RADAR_ACTIONS[0], RADAR_ACTIONS[0])
        self._terminal_reason = None
        observation = self._observe(self.state)
        self._last_observation = observation
        info = self._base_info()
        if self.render_mode == "ansi":
            self.render()
        return observation, info

    @staticmethod
    def _classify_jammer_tactic(
        spec_1: TeamJammerActionSpec, spec_2: TeamJammerActionSpec
    ) -> str:
        """将蓝方两架干扰机实际执行的联合动作归类为 5 种战术协同模式。"""
        active_1 = not spec_1.is_no_jam
        active_2 = not spec_2.is_no_jam
        if not active_1 and not active_2:
            return "both_no_jam"
        if active_1 != active_2:
            return "single_active"
        if spec_1.target_radar != spec_2.target_radar:
            return "split_target"
        if spec_1.base_action.pattern != spec_2.base_action.pattern:
            return "focus_hetero"
        return "focus_homo"

    @staticmethod
    def _classify_radar_tactic(radar_action_1: int, radar_action_2: int) -> str:
        """将红方两部组网雷达的联合 ECCM 选择归类为 4 种协同反制模式。"""
        active_1 = int(radar_action_1) != 0
        active_2 = int(radar_action_2) != 0
        if not active_1 and not active_2:
            return "radar_both_normal"
        if active_1 != active_2:
            return "radar_partial_normal"
        if int(radar_action_1) != int(radar_action_2):
            return "radar_hetero_eccm"
        return "radar_homo_eccm"

    def _build_radar_transition_effect(
        self, *, nominal_effect: float, cue_from_peer: float
    ) -> EffectResult:
        """结合本雷达受干扰强度与同伴组网引导强度生成状态转移 ``EffectResult``。"""
        centered_threat = (
            float(np.mean(self.config.mode_threat)) - self.config.mode_threat
        )
        net_effective = float(nominal_effect) - float(cue_from_peer)
        transition_delta = (
            self.config.transition_effect_scale * net_effective * centered_threat
        )
        threat_delta = float(
            np.clip(self.config.threat_effect_scale * float(nominal_effect), 0.0, 1.0)
        )
        return EffectResult(
            transition_delta=transition_delta.astype(np.float64),
            threat_delta=threat_delta,
            nominal_effect=float(np.clip(nominal_effect, 0.0, 1.0)),
        )

    def step(
        self, action: tuple[int, int]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """同步结算一次 ``(jammer_joint_action, radar_joint_action)`` 2v2 对抗交互。"""

        if not isinstance(action, (tuple, list)) or len(action) != 2:
            raise ValueError(
                "2v2 game action must be a (jammer_joint_action, radar_joint_action) pair"
            )
        jammer_action, radar_action = action
        if not self.jammer_action_space.contains(jammer_action):
            raise ValueError(f"jammer joint action out of range: {jammer_action}")
        if not self.radar_action_space.contains(radar_action):
            raise ValueError(f"radar joint action out of range: {radar_action}")
        if self.state is None:
            raise RuntimeError("reset() must be called before step()")

        jammer_joint_index = int(jammer_action)
        radar_joint_index = int(radar_action)
        j1_idx, j2_idx = self.decode_jammer_joint_action(jammer_joint_index)
        r1_eccm, r2_eccm = self.decode_radar_joint_action(radar_joint_index)

        req_1 = self.action_catalog[j1_idx]
        req_2 = self.action_catalog[j2_idx]
        res_1 = self.resource_model_1.apply(self.state.resource_1, req_1.base_action)
        res_2 = self.resource_model_2.apply(self.state.resource_2, req_2.base_action)

        # 若资源不足触发回退至 NO_JAM，则目标分配同步清零
        exec_1 = (
            self.action_catalog[0]
            if res_1.action.is_no_jam
            else TeamJammerActionSpec(req_1.index, req_1.target_radar, res_1.action)
        )
        exec_2 = (
            self.action_catalog[0]
            if res_2.action.is_no_jam
            else TeamJammerActionSpec(req_2.index, req_2.target_radar, res_2.action)
        )

        previous = self.state
        prev_modes = (previous.mode_1, previous.mode_2)
        radar_eccms = (r1_eccm, r2_eccm)

        # 逐架干扰机对其指定目标雷达计算基础效能与 ECCM 乘性调制后效能
        per_radar_effects: list[list[float]] = [[], []]
        jammer_multipliers = [1.0, 1.0]
        jammer_post_effects = [0.0, 0.0]

        for j_idx, (exec_spec, eff_model) in enumerate(
            ((exec_1, self.effectiveness_1), (exec_2, self.effectiveness_2))
        ):
            if exec_spec.is_no_jam:
                continue
            assert exec_spec.target_radar is not None
            target = int(exec_spec.target_radar)
            base_eff = eff_model.evaluate(
                mode=prev_modes[target], action=exec_spec.base_action
            )
            inter = self.interaction.resolve(
                base_effect=base_eff,
                jammer_action=exec_spec.base_action,
                radar_action=radar_eccms[target],
            )
            per_radar_effects[target].append(float(inter.effect.nominal_effect))
            jammer_multipliers[j_idx] = float(inter.multiplier)
            jammer_post_effects[j_idx] = float(inter.effect.nominal_effect)

        # 对每部雷达融合所有指向该雷达的有效干扰（集火时按概率并集融合，单机时即单机效能）
        fused_radar_effects: list[float] = []
        for target in (0, 1):
            survival = 1.0
            for eff_val in per_radar_effects[target]:
                survival *= 1.0 - float(np.clip(eff_val, 0.0, 1.0))
            fused_radar_effects.append(float(np.clip(1.0 - survival, 0.0, 1.0)))
        eff_on_r1, eff_on_r2 = fused_radar_effects

        # 组网数据链协同引导：未被压制的高阶雷达向同伴提供目标指示
        cue_to_1 = float((1.0 - eff_on_r2) * NETWORK_CUEING_GAIN[previous.mode_2])
        cue_to_2 = float((1.0 - eff_on_r1) * NETWORK_CUEING_GAIN[previous.mode_1])

        trans_effect_1 = self._build_radar_transition_effect(
            nominal_effect=eff_on_r1, cue_from_peer=cue_to_1
        )
        trans_effect_2 = self._build_radar_transition_effect(
            nominal_effect=eff_on_r2, cue_from_peer=cue_to_2
        )

        next_mode_1, probs_1 = self.fsm_1.sample(
            previous.mode_1, trans_effect_1, self.np_random
        )
        next_mode_2, probs_2 = self.fsm_2.sample(
            previous.mode_2, trans_effect_2, self.np_random
        )
        next_threat_1 = self._bounded_state_value(
            float(self.config.mode_threat[next_mode_1])
            - trans_effect_1.threat_delta
            + NETWORK_CUEING_THREAT_SHIFT * cue_to_1
        )
        next_threat_2 = self._bounded_state_value(
            float(self.config.mode_threat[next_mode_2])
            - trans_effect_2.threat_delta
            + NETWORK_CUEING_THREAT_SHIFT * cue_to_2
        )

        next_state = TeamEnvState(
            mode_1=next_mode_1,
            mode_2=next_mode_2,
            threat_1=next_threat_1,
            threat_2=next_threat_2,
            resource_1=res_1.remaining,
            resource_2=res_2.remaining,
            step_index=previous.step_index + 1,
        )

        # 按两部雷达归一化步进奖励，使奖励量纲与 1v1 / 2v1 保持同级
        total_resource_used = float(res_1.used + res_2.used)
        normalized_resource_used = 0.5 * total_resource_used
        mean_threat_reduction = 0.5 * (
            trans_effect_1.threat_delta + trans_effect_2.threat_delta
        )
        high_threat_fraction = 0.5 * (
            float(next_mode_1 == self.config.failure_mode)
            + float(next_mode_2 == self.config.failure_mode)
        )
        weights = self.config.reward_weights
        reward_terms = {
            "threat_reduction": float(weights["threat"] * mean_threat_reduction),
            "resource_cost": float(-weights["resource"] * normalized_resource_used),
            "high_threat_penalty": float(-weights["risk"] * high_threat_fraction),
        }
        base_reward = float(sum(reward_terms.values()))

        terminated = bool(next_state.network_threat < self.config.success_threshold)
        truncated = bool(
            next_state.step_index >= self.config.max_steps and not terminated
        )
        if terminated:
            self._terminal_reason = "success"
        elif truncated:
            self._terminal_reason = "horizon"
        else:
            self._terminal_reason = None

        self.state = next_state
        self._last_jammer_action_names = (exec_1.name, exec_2.name)
        self._last_radar_action_names = (
            RADAR_ACTIONS[r1_eccm],
            RADAR_ACTIONS[r2_eccm],
        )
        observation = self._observe(next_state)
        self._last_observation = observation

        jammer_tactic = self._classify_jammer_tactic(exec_1, exec_2)
        radar_tactic = self._classify_radar_tactic(r1_eccm, r2_eccm)

        info = self._base_info()
        info.update(
            {
                "reward_terms": reward_terms,
                "jammer_joint_action": jammer_joint_index,
                "radar_joint_action": radar_joint_index,
                "requested_action_1": req_1.name,
                "requested_action_2": req_2.name,
                "action_1": exec_1.name,
                "action_2": exec_2.name,
                "target_1": -1 if exec_1.target_radar is None else int(exec_1.target_radar),
                "target_2": -1 if exec_2.target_radar is None else int(exec_2.target_radar),
                "pattern_1": exec_1.base_action.pattern,
                "pattern_2": exec_2.base_action.pattern,
                "action_fallback_1": bool(res_1.fallback),
                "action_fallback_2": bool(res_2.fallback),
                "resource_used": total_resource_used,
                "resource_used_1": float(res_1.used),
                "resource_used_2": float(res_2.used),
                "game_effect_multiplier_1": jammer_multipliers[0],
                "game_effect_multiplier_2": jammer_multipliers[1],
                "jammer_post_effect_1": jammer_post_effects[0],
                "jammer_post_effect_2": jammer_post_effects[1],
                "fused_effect_on_r1": eff_on_r1,
                "fused_effect_on_r2": eff_on_r2,
                "cue_to_1": cue_to_1,
                "cue_to_2": cue_to_2,
                "jammer_tactic": jammer_tactic,
                "radar_tactic": radar_tactic,
            }
        )
        if self.config.debug_truth:
            info["truth"] = {
                "mode_1": next_mode_1,
                "mode_2": next_mode_2,
                "threat_1": next_threat_1,
                "threat_2": next_threat_2,
                "transition_probabilities_1": probs_1.copy(),
                "transition_probabilities_2": probs_2.copy(),
            }

        jammer_reward, info = _align_reward(
            base_reward=base_reward,
            terminated=terminated,
            max_steps=self.config.max_steps,
            info=info,
        )
        info["jammer_reward"] = float(jammer_reward)
        info["radar_reward"] = float(-jammer_reward)
        if self.render_mode == "ansi":
            self.render()
        return observation, float(jammer_reward), terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode != "ansi" or self.state is None:
            return None
        return (
            f"step={self.state.step_index:02d} "
            f"R1=({self.config.modes[self.state.mode_1]},{self.state.threat_1:.2f},{self._last_radar_action_names[0]}) "
            f"R2=({self.config.modes[self.state.mode_2]},{self.state.threat_2:.2f},{self._last_radar_action_names[1]}) "
            f"net={self.state.network_threat:.2f} "
            f"J1=({self._last_jammer_action_names[0]},res={self.state.resource_1:.2f}) "
            f"J2=({self._last_jammer_action_names[1]},res={self.state.resource_2:.2f})"
        )

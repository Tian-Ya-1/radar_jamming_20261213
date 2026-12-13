"""Two-jammer cooperative vs. one adaptive radar zero-sum Markov-game environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym

from radar_jamming_env.envs.dual_jammer_env import DualEnvState
from radar_jamming_env.envs.reward_aligned_env import (
    RewardAlignedDualJammerRadarEnv,
    _align_reward,
)
from radar_jamming_env.models.game_interaction import (
    RADAR_ACTIONS,
    RadarJammerInteraction,
)
from radar_jamming_env.reward import calculate_reward
from radar_jamming_env.scenario import ScenarioConfig


class DualRadarGameEnv(RewardAlignedDualJammerRadarEnv):
    """Zero-sum 2v1 Markov game: two cooperative jammers vs. one adaptive radar.

    At each step, the jammer team chooses a joint discrete action
    ``(action_1, action_2)`` encoded in ``[0, 99]`` while the radar simultaneously
    selects one ECCM action from ``RADAR_ACTIONS``.

    Interaction happens *per jammer* before bounded diminishing-returns fusion:
    1. Each jammer evaluates its baseline mode/pattern/intensity effect;
    2. ``RadarJammerInteraction`` scales each jammer's effect by the radar's
       ECCM multiplier against that jammer's active pattern;
    3. The two post-ECCM effects fuse via ``1 - (1 - e1_game)(1 - e2_game)``.

    This preserves exact bit-for-bit equivalence to ``DualJammerRadarEnv`` when
    the radar plays ``NORMAL`` (action 0) and creates a genuine strategic
    incentive for heterogeneous jammer coordination against single-mode ECCM.
    """

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "dual_jammer_mdp_v1",
        *,
        debug_truth: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__(
            scenario,
            fully_observable=True,
            debug_truth=debug_truth,
            render_mode=render_mode,
        )
        self.jammer_action_space = gym.spaces.Discrete(self.n_single_actions**2)
        self.radar_action_space = gym.spaces.Discrete(len(RADAR_ACTIONS))
        self.action_space = gym.spaces.Tuple(
            (self.jammer_action_space, self.radar_action_space)
        )
        self.interaction = RadarJammerInteraction(self.config)
        self._last_radar_action_name = RADAR_ACTIONS[0]

    def decode_joint_action(self, action: int) -> tuple[int, int]:
        """Decode one joint jammer action into jammer-1 and jammer-2 indices."""
        if not self.jammer_action_space.contains(action):
            raise ValueError(
                f"joint jammer action {action!r} is outside {self.jammer_action_space}"
            )
        return divmod(int(action), self.n_single_actions)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        observation, info = super().reset(seed=seed, options=options)
        self._last_radar_action_name = RADAR_ACTIONS[0]
        updated = dict(info)
        updated["radar_action"] = self._last_radar_action_name
        return observation, updated

    def step(  # type: ignore[override]
        self, action: tuple[int, int]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Resolve a simultaneous ``(jammer_joint_action, radar_action)`` pair."""

        if not isinstance(action, (tuple, list)) or len(action) != 2:
            raise ValueError(
                "2v1 game action must be a (jammer_joint_action, radar_action) pair"
            )
        jammer_action, radar_action = action
        if not self.jammer_action_space.contains(jammer_action):
            raise ValueError(f"jammer joint action out of range: {jammer_action}")
        if not self.radar_action_space.contains(radar_action):
            raise ValueError(f"radar action out of range: {radar_action}")
        if self.state is None:
            raise RuntimeError("reset() must be called before step()")

        jammer_joint_index = int(jammer_action)
        radar_index = int(radar_action)
        action_1, action_2 = self.decode_joint_action(jammer_joint_index)
        requested_1 = self.action_catalog[action_1]
        requested_2 = self.action_catalog[action_2]
        resource_1 = self.resource_model_1.apply(self.state.resource_1, requested_1)
        resource_2 = self.resource_model_2.apply(self.state.resource_2, requested_2)

        previous = self.state
        base_effect_1 = self.effectiveness_1.evaluate(
            mode=previous.mode, action=resource_1.action
        )
        base_effect_2 = self.effectiveness_2.evaluate(
            mode=previous.mode, action=resource_2.action
        )
        inter_1 = self.interaction.resolve(
            base_effect=base_effect_1,
            jammer_action=resource_1.action,
            radar_action=radar_index,
        )
        inter_2 = self.interaction.resolve(
            base_effect=base_effect_2,
            jammer_action=resource_2.action,
            radar_action=radar_index,
        )
        joint_effect = self._combine_effects(inter_1.effect, inter_2.effect)
        next_mode, transition_probabilities = self.fsm.sample(
            previous.mode, joint_effect, self.np_random
        )
        next_state = DualEnvState(
            mode=next_mode,
            threat=self._bounded_state_value(
                self.config.mode_threat[next_mode] - joint_effect.threat_delta
            ),
            resource_1=resource_1.remaining,
            resource_2=resource_2.remaining,
            step_index=previous.step_index + 1,
        )

        total_resource_used = resource_1.used + resource_2.used
        in_high_threat = next_mode == self.config.failure_mode
        reward_result = calculate_reward(
            threat_reduction=joint_effect.threat_delta,
            resource_used=total_resource_used,
            high_threat=in_high_threat,
            weights=self.config.reward_weights,
        )

        terminated = bool(next_state.threat < self.config.success_threshold)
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
        self._last_action_names = (resource_1.action.name, resource_2.action.name)
        self._last_radar_action_name = inter_1.radar_action_name
        observation, estimated_threat = self._observe(next_state)
        self._last_observation = observation

        info = self._base_info(estimated_threat)
        info.update(
            {
                "reward_terms": reward_result.terms,
                "joint_action": jammer_joint_index,
                "requested_action_1": requested_1.name,
                "requested_action_2": requested_2.name,
                "action_1": resource_1.action.name,
                "action_2": resource_2.action.name,
                "action_fallback_1": resource_1.fallback,
                "action_fallback_2": resource_2.fallback,
                "radar_action": inter_1.radar_action_name,
                "resource_used": total_resource_used,
                "resource_used_1": resource_1.used,
                "resource_used_2": resource_2.used,
                "resource_remaining_1": resource_1.remaining,
                "resource_remaining_2": resource_2.remaining,
                "base_nominal_effect_1": float(base_effect_1.nominal_effect),
                "base_nominal_effect_2": float(base_effect_2.nominal_effect),
                "game_effect_multiplier_1": float(inter_1.multiplier),
                "game_effect_multiplier_2": float(inter_2.multiplier),
                "nominal_effect_1": float(inter_1.effect.nominal_effect),
                "nominal_effect_2": float(inter_2.effect.nominal_effect),
                "joint_nominal_effect": float(joint_effect.nominal_effect),
                "terminal_reason": self._terminal_reason,
            }
        )
        if self.config.debug_truth:
            info["truth"] = {
                "mode": next_mode,
                "mode_name": self.config.modes[next_mode],
                "threat": next_state.threat,
                "transition_probabilities": transition_probabilities.copy(),
            }
        jammer_reward, info = _align_reward(
            base_reward=reward_result.total,
            terminated=terminated,
            max_steps=self.config.max_steps,
            info=info,
        )
        info["jammer_reward"] = float(jammer_reward)
        info["radar_reward"] = float(-jammer_reward)
        if self.render_mode == "ansi":
            self.render()
        return observation, float(jammer_reward), terminated, truncated, info

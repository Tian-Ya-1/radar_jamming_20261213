"""Single-jammer/single-radar zero-sum Markov-game environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym

from radar_jamming_env.envs.reward_aligned_env import RewardAlignedRadarJammingEnv
from radar_jamming_env.models.game_interaction import (
    RADAR_ACTIONS,
    RadarJammerInteraction,
)
from radar_jamming_env.scenario import ScenarioConfig


class SingleRadarGameEnv(RewardAlignedRadarJammingEnv):
    """Two-player zero-sum extension of the frozen reward-aligned MDP.

    The jammer and radar choose simultaneously. The scalar Gymnasium reward is
    the jammer reward; the exactly opposite radar reward is exposed in ``info``.
    """

    def __init__(
        self,
        scenario: str | Path | Mapping[str, Any] | ScenarioConfig = "thesis_mdp",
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
        self.jammer_action_space = gym.spaces.Discrete(len(self.action_catalog))
        self.radar_action_space = gym.spaces.Discrete(len(RADAR_ACTIONS))
        self.action_space = gym.spaces.Tuple(
            (self.jammer_action_space, self.radar_action_space)
        )
        self.interaction = RadarJammerInteraction(self.config)
        self._last_radar_action_name = RADAR_ACTIONS[0]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        observation, info = super().reset(seed=seed, options=options)
        self._last_radar_action_name = RADAR_ACTIONS[0]
        updated = dict(info)
        updated["radar_action"] = self._last_radar_action_name
        return observation, updated

    def step(self, action: tuple[int, int]):
        """Resolve a simultaneous ``(jammer_action, radar_action)`` pair."""

        if not isinstance(action, (tuple, list)) or len(action) != 2:
            raise ValueError("game action must be a (jammer_action, radar_action) pair")
        jammer_action, radar_action = action
        if not self.jammer_action_space.contains(jammer_action):
            raise ValueError(f"jammer action out of range: {jammer_action}")
        if not self.radar_action_space.contains(radar_action):
            raise ValueError(f"radar action out of range: {radar_action}")
        if self.state is None:
            raise RuntimeError("reset() must be called before step()")

        jammer_index = int(jammer_action)
        radar_index = int(radar_action)
        requested = self.action_catalog[jammer_index]
        resource_result = self.resource_model.apply(self.state.resource, requested)
        applied = resource_result.action
        base_effect = self.effectiveness.evaluate(
            mode=self.state.mode,
            action=applied,
        )
        interaction = self.interaction.resolve(
            base_effect=base_effect,
            jammer_action=applied,
            radar_action=radar_index,
        )
        self._last_radar_action_name = interaction.radar_action_name
        game_info = {
            "jammer_action": applied.name,
            "radar_action": interaction.radar_action_name,
            "base_nominal_effect": float(base_effect.nominal_effect),
            "game_effect_multiplier": float(interaction.multiplier),
            "game_nominal_effect": float(interaction.effect.nominal_effect),
        }
        observation, jammer_reward, terminated, truncated, info = super()._advance(
            requested,
            resource_result,
            effect_override=interaction.effect,
            extra_info=game_info,
        )
        updated = dict(info)
        updated["jammer_reward"] = float(jammer_reward)
        updated["radar_reward"] = float(-jammer_reward)
        return observation, float(jammer_reward), terminated, truncated, updated

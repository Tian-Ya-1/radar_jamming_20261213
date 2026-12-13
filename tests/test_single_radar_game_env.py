from __future__ import annotations

import numpy as np
import pytest

from radar_jamming_env import RadarJammingEnv, SingleRadarGameEnv
from radar_jamming_env.models import (
    ACTIVE_JAMMER_PATTERNS,
    EFFECT_MULTIPLIERS,
    RADAR_ACTIONS,
)


def _assert_observation_equal(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for key in left:
        np.testing.assert_allclose(left[key], right[key], rtol=0.0, atol=0.0)


def _find_action(env: SingleRadarGameEnv, pattern: str, intensity: str) -> int:
    return next(
        spec.index
        for spec in env.action_catalog
        if spec.pattern == pattern and spec.intensity_name == intensity
    )


def test_normal_radar_degenerates_to_reward_aligned_mdp() -> None:
    baseline = RadarJammingEnv("thesis_mdp", debug_truth=True)
    game = SingleRadarGameEnv("thesis_mdp", debug_truth=True)
    baseline_obs, _ = baseline.reset(seed=424242)
    game_obs, _ = game.reset(seed=424242)
    _assert_observation_equal(baseline_obs, game_obs)

    sequence = [0, 1, 5, 9, 3, 4, 8, 2, 6, 7] * 4
    for jammer_action in sequence:
        baseline_step = baseline.step(jammer_action)
        game_step = game.step((jammer_action, 0))
        b_obs, b_reward, b_terminated, b_truncated, b_info = baseline_step
        g_obs, g_reward, g_terminated, g_truncated, g_info = game_step
        _assert_observation_equal(b_obs, g_obs)
        assert g_reward == b_reward
        assert g_terminated is b_terminated
        assert g_truncated is b_truncated
        assert game.state is not None and baseline.state is not None
        assert game.state.mode == baseline.state.mode
        assert game.state.threat == baseline.state.threat
        assert game.state.resource == baseline.state.resource
        assert game.state.step_index == baseline.state.step_index
        assert g_info["resource_remaining"] == b_info["resource_remaining"]
        assert g_info["terminal_reason"] == b_info["terminal_reason"]
        assert g_info["game_effect_multiplier"] == 1.0
        assert g_info["game_nominal_effect"] == b_info["nominal_effect"]
        assert g_info["jammer_reward"] == b_reward
        assert g_info["radar_reward"] == -b_reward
        if b_terminated or b_truncated:
            break

    # If the interaction layer consumed a hidden RNG draw, these will differ.
    assert baseline.np_random.random() == game.np_random.random()


def test_targeted_eccm_reduces_every_active_intensity() -> None:
    env = SingleRadarGameEnv("thesis_mdp")
    env.reset(seed=7)
    assert env.state is not None
    matched_radar = {
        "GENERIC_SUPPRESSION": 1,
        "GENERIC_DECEPTION": 2,
        "GENERIC_COMPOSITE": 3,
    }
    for pattern, radar_action in matched_radar.items():
        for intensity in ("LOW", "MED", "HIGH"):
            spec = env.action_catalog[_find_action(env, pattern, intensity)]
            base = env.effectiveness.evaluate(mode=env.state.mode, action=spec)
            result = env.interaction.resolve(
                base_effect=base,
                jammer_action=spec,
                radar_action=radar_action,
            )
            assert result.effect.nominal_effect < base.nominal_effect
            assert result.multiplier == 0.60


def test_mismatched_eccm_can_increase_effect() -> None:
    env = SingleRadarGameEnv("thesis_mdp")
    env.reset(seed=8)
    assert env.state is not None
    spec = env.action_catalog[_find_action(env, "GENERIC_DECEPTION", "MED")]
    base = env.effectiveness.evaluate(mode=env.state.mode, action=spec)
    result = env.interaction.resolve(
        base_effect=base,
        jammer_action=spec,
        radar_action=1,
    )
    assert result.multiplier == 1.10
    assert result.effect.nominal_effect > base.nominal_effect


def test_no_jam_stays_zero_for_every_radar_action() -> None:
    env = SingleRadarGameEnv("thesis_mdp")
    env.reset(seed=9)
    assert env.state is not None
    no_jam = env.action_catalog[0]
    base = env.effectiveness.evaluate(mode=env.state.mode, action=no_jam)
    for radar_action in range(len(RADAR_ACTIONS)):
        result = env.interaction.resolve(
            base_effect=base,
            jammer_action=no_jam,
            radar_action=radar_action,
        )
        assert result.effect.nominal_effect == 0.0
        assert result.effect.threat_delta == 0.0
        np.testing.assert_array_equal(
            result.effect.transition_delta,
            np.zeros(env.config.n_modes, dtype=np.float64),
        )


def test_every_game_reward_is_strictly_zero_sum() -> None:
    env = SingleRadarGameEnv("thesis_mdp")
    env.reset(seed=123)
    actions = [(1, 1), (5, 3), (9, 2), (0, 3), (4, 1), (7, 2)]
    for action in actions:
        _, reward, terminated, truncated, info = env.step(action)
        assert info["jammer_reward"] == reward
        assert info["radar_reward"] == -reward
        assert abs(info["jammer_reward"] + info["radar_reward"]) <= 1.0e-15
        if terminated or truncated:
            break


def test_joint_action_validation_is_deterministic() -> None:
    env = SingleRadarGameEnv("thesis_mdp")
    env.reset(seed=1)
    invalid = [(-1, 0), (10, 0), (0, -1), (0, 4), (0,), 1, (1, 2, 3)]
    for action in invalid:
        with pytest.raises(ValueError):
            env.step(action)  # type: ignore[arg-type]


def test_targeted_interaction_subgame_has_no_pure_saddle() -> None:
    targeted = EFFECT_MULTIPLIERS[1:, :]
    pure_maximin = float(np.max(np.min(targeted, axis=0)))
    pure_minimax = float(np.min(np.max(targeted, axis=1)))
    assert pure_maximin < pure_minimax


def test_uniform_targeted_mixed_value_is_eleven_twelfths() -> None:
    targeted = EFFECT_MULTIPLIERS[1:, :]
    uniform = np.full(3, 1.0 / 3.0, dtype=np.float64)
    value = float(uniform @ targeted @ uniform)
    assert value == pytest.approx(11.0 / 12.0, abs=1.0e-12)
    assert tuple(ACTIVE_JAMMER_PATTERNS) == (
        "GENERIC_SUPPRESSION",
        "GENERIC_DECEPTION",
        "GENERIC_COMPOSITE",
    )


def test_game_seed_and_joint_action_sequence_are_reproducible() -> None:
    left = SingleRadarGameEnv("thesis_mdp")
    right = SingleRadarGameEnv("thesis_mdp")
    left_obs, _ = left.reset(seed=515151)
    right_obs, _ = right.reset(seed=515151)
    _assert_observation_equal(left_obs, right_obs)
    sequence = [(1, 1), (5, 2), (9, 3), (0, 2), (7, 1), (2, 3)] * 5
    for joint_action in sequence:
        l_step = left.step(joint_action)
        r_step = right.step(joint_action)
        _assert_observation_equal(l_step[0], r_step[0])
        assert l_step[1:] == r_step[1:]
        if l_step[2] or l_step[3]:
            break

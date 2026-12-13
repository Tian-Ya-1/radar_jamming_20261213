"""Unit tests for the 2v1 DualRadarGameEnv zero-sum Markov game."""

from __future__ import annotations

import numpy as np
import pytest

from radar_jamming_env import DualJammerRadarEnv, DualRadarGameEnv
from radar_jamming_env.models import RADAR_ACTIONS


def _assert_observation_equal(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for key in left:
        np.testing.assert_allclose(left[key], right[key], rtol=0.0, atol=0.0)


def _find_action(env: DualRadarGameEnv, pattern: str, intensity: str) -> int:
    return next(
        spec.index
        for spec in env.action_catalog
        if spec.pattern == pattern and spec.intensity_name == intensity
    )


def test_normal_radar_degenerates_to_reward_aligned_dual_mdp() -> None:
    baseline = DualJammerRadarEnv("dual_jammer_mdp_v1", debug_truth=True)
    game = DualRadarGameEnv("dual_jammer_mdp_v1", debug_truth=True)
    baseline_obs, _ = baseline.reset(seed=424242)
    game_obs, _ = game.reset(seed=424242)
    _assert_observation_equal(baseline_obs, game_obs)

    sequence = [(0, 0), (1, 2), (5, 9), (9, 3), (4, 8), (2, 6)] * 4
    for a1, a2 in sequence:
        joint_action = baseline.encode_joint_action(a1, a2)
        b_obs, b_reward, b_terminated, b_truncated, b_info = baseline.step(joint_action)
        g_obs, g_reward, g_terminated, g_truncated, g_info = game.step((joint_action, 0))
        _assert_observation_equal(b_obs, g_obs)
        assert g_reward == pytest.approx(b_reward, abs=0.0)
        assert g_terminated is b_terminated
        assert g_truncated is b_truncated
        assert game.state is not None and baseline.state is not None
        assert game.state.mode == baseline.state.mode
        assert game.state.threat == baseline.state.threat
        assert game.state.resource_1 == baseline.state.resource_1
        assert game.state.resource_2 == baseline.state.resource_2
        assert game.state.step_index == baseline.state.step_index
        assert g_info["game_effect_multiplier_1"] == 1.0
        assert g_info["game_effect_multiplier_2"] == 1.0
        assert g_info["jammer_reward"] == b_reward
        assert g_info["radar_reward"] == -b_reward
        if b_terminated or b_truncated:
            break

    assert baseline.np_random.random() == game.np_random.random()
    baseline.close()
    game.close()


def test_heterogeneous_team_exploits_single_mode_eccm() -> None:
    env = DualRadarGameEnv("dual_jammer_mdp_v1")
    env.reset(seed=7)
    sup_med = _find_action(env, "GENERIC_SUPPRESSION", "MED")
    dec_med = _find_action(env, "GENERIC_DECEPTION", "MED")

    # Jammer 1 suppressed (0.60x), jammer 2 boosted (1.10x) under ANTI_SUPPRESSION (1)
    _, _, _, _, info_hetero = env.step((env.encode_joint_action(sup_med, dec_med), 1))
    assert info_hetero["game_effect_multiplier_1"] == 0.60
    assert info_hetero["game_effect_multiplier_2"] == 1.10

    # Homogeneous pair both suppressed (0.60x) under ANTI_SUPPRESSION (1)
    env.reset(seed=7)
    _, _, _, _, info_homo = env.step((env.encode_joint_action(sup_med, sup_med), 1))
    assert info_homo["game_effect_multiplier_1"] == 0.60
    assert info_homo["game_effect_multiplier_2"] == 0.60
    env.close()


def test_every_dual_game_reward_is_strictly_zero_sum() -> None:
    env = DualRadarGameEnv("dual_jammer_mdp_v1")
    env.reset(seed=123)
    assert len(RADAR_ACTIONS) == 4
    pairs = [(12, 1), (45, 3), (99, 2), (0, 3), (34, 1), (72, 2)]
    for joint_jammer, radar_action in pairs:
        _, reward, terminated, truncated, info = env.step((joint_jammer, radar_action))
        assert info["jammer_reward"] == reward
        assert info["radar_reward"] == -reward
        assert abs(info["jammer_reward"] + info["radar_reward"]) <= 1.0e-15
        if terminated or truncated:
            break
    env.close()


def test_dual_game_action_validation_and_reproducibility() -> None:
    env = DualRadarGameEnv("dual_jammer_mdp_v1")
    env.reset(seed=1)
    for bad in [(-1, 0), (100, 0), (0, -1), (0, 4), (0,), 1, (1, 2, 3)]:
        with pytest.raises(ValueError):
            env.step(bad)  # type: ignore[arg-type]

    left = DualRadarGameEnv("dual_jammer_mdp_v1")
    right = DualRadarGameEnv("dual_jammer_mdp_v1")
    l_obs, _ = left.reset(seed=515151)
    r_obs, _ = right.reset(seed=515151)
    _assert_observation_equal(l_obs, r_obs)
    for pair in [(11, 1), (52, 2), (93, 3), (0, 2), (71, 1)]:
        l_step = left.step(pair)
        r_step = right.step(pair)
        _assert_observation_equal(l_step[0], r_step[0])
        assert l_step[1:] == r_step[1:]
        if l_step[2] or l_step[3]:
            break
    left.close()
    right.close()

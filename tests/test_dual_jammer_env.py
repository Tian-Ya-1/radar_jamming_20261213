"""Tests for the centralized two-jammer V1 environment."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from radar_jamming_env.envs.dual_jammer_env import DualJammerRadarEnv
from radar_jamming_env.envs.single_radar_env import RadarJammingEnv
from radar_jamming_env.models import EffectResult


def test_dual_env_passes_gymnasium_checker() -> None:
    env = DualJammerRadarEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_joint_action_encoding_is_bijective() -> None:
    env = DualJammerRadarEnv()
    assert env.n_single_actions == 10
    assert env.action_space.n == 100
    for action_1 in range(env.n_single_actions):
        for action_2 in range(env.n_single_actions):
            joint = env.encode_joint_action(action_1, action_2)
            assert env.decode_joint_action(joint) == (action_1, action_2)
    env.close()


def test_observation_exposes_two_independent_resources() -> None:
    env = DualJammerRadarEnv()
    observation, _ = env.reset(seed=123)
    assert set(observation) == {"mode", "threat", "resource_1", "resource_2", "time"}
    total_resource = float(observation["resource_1"][0] + observation["resource_2"][0])
    assert 0.78 <= total_resource <= 1.0
    assert np.isclose(observation["resource_1"][0], observation["resource_2"][0])
    assert env.observation_space.contains(observation)
    env.close()


def test_initial_state_is_seed_paired_with_single_baseline() -> None:
    single = RadarJammingEnv("thesis_mdp")
    dual = DualJammerRadarEnv()
    for seed in (11, 1234, 20260829):
        single_observation, _ = single.reset(seed=seed)
        dual_observation, _ = dual.reset(seed=seed)
        assert np.array_equal(single_observation["mode"], dual_observation["mode"])
        assert np.isclose(single_observation["threat"][0], dual_observation["threat"][0])
        dual_total = float(
            dual_observation["resource_1"][0] + dual_observation["resource_2"][0]
        )
        assert np.isclose(float(single_observation["resource"][0]), dual_total)
    single.close()
    dual.close()


def test_double_no_jam_consumes_no_resource() -> None:
    env = DualJammerRadarEnv()
    observation, _ = env.reset(seed=7)
    before_1 = float(observation["resource_1"][0])
    before_2 = float(observation["resource_2"][0])
    joint_no_jam = env.encode_joint_action(0, 0)
    next_observation, _, _, _, info = env.step(joint_no_jam)
    assert np.isclose(float(next_observation["resource_1"][0]), before_1)
    assert np.isclose(float(next_observation["resource_2"][0]), before_2)
    assert np.isclose(float(info["resource_used"]), 0.0)
    assert np.isclose(float(info["joint_nominal_effect"]), 0.0)
    env.close()


def test_joint_effect_uses_bounded_diminishing_returns() -> None:
    env = DualJammerRadarEnv()
    zeros = np.zeros(env.config.n_modes, dtype=np.float64)
    effect_1 = EffectResult(zeros, threat_delta=0.0, nominal_effect=0.5)
    effect_2 = EffectResult(zeros, threat_delta=0.0, nominal_effect=0.5)
    joint = env._combine_effects(effect_1, effect_2)
    assert np.isclose(joint.nominal_effect, 0.75)
    assert 0.0 <= joint.threat_delta <= 1.0
    assert np.all(np.isfinite(joint.transition_delta))
    env.close()

"""2v2 组网雷达团队零和博弈环境 ``TeamRadarGameEnv`` 的核心动力学与不变量单元测试。"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from radar_jamming_env import TeamRadarGameEnv


def test_team_radar_game_env_registration_and_spaces() -> None:
    """校验 Gymnasium 注册、19×19 蓝方动作空间、4×4 红方动作空间与观测字典格式。"""

    env = gym.make("TeamRadarGame-v0")
    raw = env.unwrapped
    assert isinstance(raw, TeamRadarGameEnv)
    assert raw.n_single_jammer_actions == 19
    assert raw.n_single_radar_actions == 4
    assert raw.jammer_action_space.n == 361
    assert raw.radar_action_space.n == 16

    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert 0.78 <= float(obs["resource_1"][0]) <= 1.0
    assert 0.78 <= float(obs["resource_2"][0]) <= 1.0
    assert 0.0 <= float(obs["network_threat"][0]) <= 1.0
    assert info["radar_action_1"] == "NORMAL"
    assert info["radar_action_2"] == "NORMAL"
    env.close()


def test_team_action_encoding_and_tactic_classification() -> None:
    """校验 19 动作目标编码、集火/分兵/异构/单机/双休眠分类与严格零和回报。"""

    env = TeamRadarGameEnv("team_radar_mdp_v1")
    obs, _ = env.reset(seed=7)
    assert env.observation_space.contains(obs)

    # 1. 双休眠 + 双 NORMAL
    j_none = env.encode_jammer_joint_action(0, 0)
    r_none = env.encode_radar_joint_action(0, 0)
    assert env.decode_jammer_joint_action(j_none) == (0, 0)
    assert env.decode_radar_joint_action(r_none) == (0, 0)
    _, reward, _, _, info = env.step((j_none, r_none))
    assert info["jammer_tactic"] == "both_no_jam"
    assert info["radar_tactic"] == "radar_both_normal"
    assert reward == pytest.approx(info["jammer_reward"])
    assert info["jammer_reward"] == pytest.approx(-info["radar_reward"])
    assert info["resource_used"] == pytest.approx(0.0)

    # 2. 异构集火雷达 1（J1 用压制低档打 R1=索引 1，J2 用欺骗低档打 R1=索引 4）+ 红方异构 ECCM
    j_focus_hetero = env.encode_jammer_joint_action(1, 4)
    r_hetero = env.encode_radar_joint_action(1, 2)  # ANTI_SUPPRESSION + ANTI_DECEPTION
    _, _, _, _, info = env.step((j_focus_hetero, r_hetero))
    assert info["jammer_tactic"] == "focus_hetero"
    assert info["radar_tactic"] == "radar_hetero_eccm"
    assert info["target_1"] == 0 and info["target_2"] == 0
    # R1 执行 ANTI_SUPPRESSION：压制被克制(0.60)，欺骗错配增强(1.10)
    assert info["game_effect_multiplier_1"] == pytest.approx(0.60)
    assert info["game_effect_multiplier_2"] == pytest.approx(1.10)
    assert info["fused_effect_on_r1"] > 0.0
    assert info["fused_effect_on_r2"] == pytest.approx(0.0)

    # 3. 分兵牵制（J1 打 R1=索引 1，J2 打 R2=索引 10）+ 红方同构 ECCM
    j_split = env.encode_jammer_joint_action(1, 10)
    r_homo = env.encode_radar_joint_action(1, 1)
    _, _, _, _, info = env.step((j_split, r_homo))
    assert info["jammer_tactic"] == "split_target"
    assert info["radar_tactic"] == "radar_homo_eccm"
    assert info["target_1"] == 0 and info["target_2"] == 1
    assert info["fused_effect_on_r1"] > 0.0
    assert info["fused_effect_on_r2"] > 0.0
    assert info["jammer_reward"] == pytest.approx(-info["radar_reward"])


def test_team_networked_cueing_and_determinism() -> None:
    """校验组网引导机制非负有效、以及相同随机种子下的逐比特确定性复现。"""

    def _run_trace(seed: int) -> tuple[list[float], list[float]]:
        env = TeamRadarGameEnv("team_radar_mdp_v1")
        env.reset(seed=seed)
        rewards: list[float] = []
        cues: list[float] = []
        rng = np.random.default_rng(seed + 100)
        for _ in range(25):
            j_act = int(rng.integers(0, env.jammer_action_space.n))
            r_act = int(rng.integers(0, env.radar_action_space.n))
            _, r, terminated, truncated, info = env.step((j_act, r_act))
            assert r == pytest.approx(-info["radar_reward"])
            assert info["cue_to_1"] >= 0.0 and info["cue_to_2"] >= 0.0
            rewards.append(r)
            cues.append(float(info["cue_to_1"] + info["cue_to_2"]))
            if terminated or truncated:
                break
        return rewards, cues

    r1, c1 = _run_trace(12345)
    r2, c2 = _run_trace(12345)
    assert r1 == pytest.approx(r2)
    assert c1 == pytest.approx(c2)


def test_team_resource_fallback_clears_target_and_invalid_actions_raise() -> None:
    """校验资源耗尽时自动回退至 NO_JAM 并清空目标分配，以及非法动作抛出 ValueError。"""

    env = TeamRadarGameEnv("team_radar_mdp_v1")
    env.reset(seed=99)
    assert env.state is not None
    # 人为将 J1 剩余资源设为 0，请求高强度复合干扰 R2（索引 18）应强制回退至 NO_JAM
    env.state.resource_1 = 0.0
    j_act = env.encode_jammer_joint_action(18, 0)
    _, _, _, _, info = env.step((j_act, 0))
    assert info["action_fallback_1"] is True
    assert info["action_1"] == "NO_JAM"
    assert info["target_1"] == -1
    assert info["jammer_tactic"] == "both_no_jam"

    with pytest.raises(ValueError):
        env.step((999, 0))
    with pytest.raises(ValueError):
        env.step((0, 99))

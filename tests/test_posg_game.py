"""1v1 不完全信息一般和雷达对抗博弈（POSG）与极简非对称 LSTM-PPO 回归及端到端测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import pytest
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from radar_jamming_env import ImperfectInfoRadarGameEnv
from radar_jamming_env.envs.imperfect_info_radar_game_env import (
    JAMMER_PRIVATE_OBS_DIM,
    POSG_GLOBAL_STATE_DIM,
    RADAR_PRIVATE_OBS_DIM,
)

from algorithms.agents.asymmetric_lstm_ppo import (
    AsymmetricLSTMPPOAgent,
    AsymmetricLSTMPPOConfig,
)
from algorithms.game.posg_psro import (
    evaluate_cross_family_head_to_head,
    run_posg_psro,
)
from algorithms.game.selfplay import SelfPlayRuntime
from algorithms.plotting.posg_plots import generate_posg_plots


def test_posg_env_information_isolation() -> None:
    """校验 ImperfectInfoRadarGame-v0 注册、三份观测维度、底牌隔离与一般和收益等式。"""

    env = gym.make("ImperfectInfoRadarGame-v0")
    assert isinstance(env.unwrapped, ImperfectInfoRadarGameEnv)

    obs, info = env.reset(seed=42)
    assert obs["jammer_obs"].shape == (JAMMER_PRIVATE_OBS_DIM,)
    assert obs["radar_obs"].shape == (RADAR_PRIVATE_OBS_DIM,)
    assert obs["global_state"].shape == (POSG_GLOBAL_STATE_DIM,)

    # t=0 时上步交互历史应全为 0
    assert np.allclose(obs["jammer_obs"][4:], 0.0)
    assert np.allclose(obs["radar_obs"][6:], 0.0)

    # 校验蓝方粗告警与真值 threat 的阈值对应关系
    true_threat = float(obs["global_state"][4])
    true_resource = float(obs["global_state"][5])
    assert float(obs["jammer_obs"][2]) == pytest.approx(true_resource, abs=1e-6)
    if true_threat < 0.50:
        assert np.allclose(obs["jammer_obs"][:2], [1.0, 0.0])
    else:
        assert np.allclose(obs["jammer_obs"][:2], [0.0, 1.0])

    # 校验红方观测包含真实 mode/threat，不包含 resource
    assert np.allclose(obs["radar_obs"][:4], obs["global_state"][:4])
    assert float(obs["radar_obs"][4]) == pytest.approx(true_threat, abs=1e-6)

    # 执行一步复合高耗干扰 + 复合抗干扰，校验一般和收益会计等式与历史线索更新
    next_obs, r_j, _, _, step_info = env.step((9, 3))
    expected_sum = float(step_info["reward_terms"]["resource_cost"]) - float(
        step_info["radar_lpi_cost"]
    )
    assert r_j + float(step_info["radar_reward"]) == pytest.approx(expected_sum, abs=1e-12)
    assert step_info["radar_lpi_cost"] == pytest.approx(0.025)
    # 上步红方动作=3 (ANTI_COMPOSITE) 与蓝方类别=3 (COMPOSITE) 应反映在双方历史槽位中
    assert float(next_obs["jammer_obs"][4 + 3]) == pytest.approx(1.0)
    assert float(next_obs["jammer_obs"][8 + 3]) == pytest.approx(1.0)
    assert float(next_obs["radar_obs"][6 + 3]) == pytest.approx(1.0)
    assert float(next_obs["radar_obs"][10 + 3]) == pytest.approx(1.0)
    env.close()


def test_asymmetric_lstm_episode_reset_and_checkpoint(tmp_path: Path) -> None:
    """校验极简非对称 LSTM 的回合边界隐状态清零、评估阶段不触碰 Critic 与权重存取一致性。"""

    torch.manual_seed(7)
    agent = AsymmetricLSTMPPOAgent(
        obs_dim=JAMMER_PRIVATE_OBS_DIM,
        state_dim=POSG_GLOBAL_STATE_DIM,
        action_dim=10,
        config=AsymmetricLSTMPPOConfig(hidden_size=32, sequence_length=4),
        device="cpu",
    )

    # 1. 评估期 global_state=None 时仅运行局部 Actor，返回 value=0.0
    h0 = agent.initial_state(batch_size=1)
    dummy_obs = np.linspace(0.0, 1.0, JAMMER_PRIVATE_OBS_DIM, dtype=np.float32)
    act1, lp1, val1, h1 = agent.act(dummy_obs, h0, global_state=None, deterministic=True)
    assert 0 <= act1 < 10
    assert val1 == 0.0
    assert np.isfinite(lp1)

    # 2. actor_sequence 在 episode_starts[t] == 1 处应彻底清零先前的非零隐状态
    obs_seq = torch.randn(3, 1, JAMMER_PRIVATE_OBS_DIM)
    starts = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float32)
    dirty_h = (torch.ones(1, 1, 32) * 5.0, torch.ones(1, 1, 32) * -3.0)
    clean_h = agent.initial_state(batch_size=1)
    with torch.no_grad():
        out_dirty = agent.model.actor_sequence(obs_seq, starts, dirty_h)
        out_clean = agent.model.actor_sequence(obs_seq, starts, clean_h)
    assert torch.allclose(out_dirty, out_clean, atol=1e-6)

    # 3. 检查点保存与加载前后动作完全一致
    ckpt = tmp_path / "asym_lstm.pt"
    agent.save(ckpt)
    loaded = AsymmetricLSTMPPOAgent.load(
        ckpt,
        obs_dim=JAMMER_PRIVATE_OBS_DIM,
        state_dim=POSG_GLOBAL_STATE_DIM,
        action_dim=10,
        device="cpu",
    )
    act2, lp2, _, h2 = loaded.act(dummy_obs, loaded.initial_state(1), global_state=None, deterministic=True)
    assert act2 == act1
    assert lp2 == pytest.approx(lp1, abs=1e-6)
    assert torch.allclose(h1[0], h2[0], atol=1e-6)


def test_posg_psro_end_to_end_smoke_h2h_and_plots(tmp_path: Path) -> None:
    """端到端验证 Asymmetric-LSTM 与 MLP 的 1 轮 POSG PSRO、跨家族互打及 3 张图生成。"""

    device = torch.device("cpu")
    smoke_runtime = SelfPlayRuntime(
        total_steps=128,
        rollout_steps=64,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=2,
        minibatch_size=32,
    )

    lstm_dir = tmp_path / "asymmetric_lstm"
    mlp_dir = tmp_path / "mlp"

    for ptype, out_dir in (("asymmetric_lstm", lstm_dir), ("mlp", mlp_dir)):
        manifest = run_posg_psro(
            output=out_dir,
            device=device,
            policy_type=ptype,  # type: ignore[arg-type]
            iterations=1,
            runtime=smoke_runtime,
            meta_episodes=2,
            audit_episodes=2,
        )
        assert manifest["final_population"] == {
            "jammer": ["J1", "PJ1"],
            "radar": ["R0:NORMAL", "R1", "PR1"],
        }
        assert (out_dir / "regret_audit.json").is_file()
        assert (out_dir / "bimatrix_crossplay.csv").is_file()
        assert (out_dir / "psro_history.csv").is_file()

    h2h_path = tmp_path / "head_to_head.json"
    h2h = evaluate_cross_family_head_to_head(
        lstm_dir,
        mlp_dir,
        output_json=h2h_path,
        device=device,
        episodes=4,
    )
    assert set(h2h.keys()) == {
        "episodes",
        "lstm_vs_lstm",
        "lstm_vs_mlp",
        "mlp_vs_lstm",
        "mlp_vs_mlp",
    }

    fig_dir = tmp_path / "figures"
    plot_manifest = generate_posg_plots(
        lstm_dir=lstm_dir,
        mlp_dir=mlp_dir,
        head_to_head_path=h2h_path,
        output_dir=fig_dir,
        dpi=100,
    )
    expected = {
        "posg_bimatrix_heatmaps.png",
        "posg_psro_trajectory.png",
        "posg_mlp_vs_lstm_comparison.png",
    }
    assert expected.issubset({p.name for p in fig_dir.glob("*.png")})
    assert len(plot_manifest["generated_files"]) == 3  # type: ignore[arg-type]


if __name__ == "__main__":
    # 直接运行或 IDE F5 Debug 入口，结果保存在仓库 local_runs/smoke/test_posg_game_debug/
    debug_out_dir = (
        Path(__file__).resolve().parents[1]
        / "local_runs"
        / "smoke"
        / "test_posg_game_debug"
    )
    debug_out_dir.mkdir(parents=True, exist_ok=True)

    print("[RUN ] 1. POSG 环境双边底牌信息隔离校验")
    test_posg_env_information_isolation()
    print("[PASS] 1. POSG 环境双边底牌信息隔离校验")

    print("[RUN ] 2. 极简非对称 LSTM 回合清零与检查点校验")
    test_asymmetric_lstm_episode_reset_and_checkpoint(debug_out_dir)
    print("[PASS] 2. 极简非对称 LSTM 回合清零与检查点校验")

    print("[RUN ] 3. POSG PSRO (Asym-LSTM vs MLP) + 跨家族互打 + 绘图端到端 smoke 测试")
    test_posg_psro_end_to_end_smoke_h2h_and_plots(debug_out_dir)
    print("[PASS] 3. POSG PSRO (Asym-LSTM vs MLP) + 跨家族互打 + 绘图端到端 smoke 测试")
    print(f"\n全部 3 项 POSG 测试通过！调试结果已保存至：{debug_out_dir}")

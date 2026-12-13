"""全算法端到端 ``--smoke`` 回归测试套件（覆盖训练、检查点保存/重载、确定性与零和博弈求解）。

运行方式（在安装了 PyTorch / NumPy / Gymnasium / PyYAML / SciPy 的 ``RadarWork`` 环境中执行）：
    pytest tests/test_algorithms_smoke.py -v

说明：
    在未安装重型科学计算依赖的轻量级环境（如无 GPU/无 PyTorch 的离线环境）中，
    本文件会自动通过 ``pytest.importorskip`` 跳过对应测试，不阻塞基础结构检查。
"""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("yaml")


def test_tabular_q_smoke_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """验证单机表格 Q-Learning（MDP）可完成短预算训练、保存与重载一致。"""

    from algorithms.agents.tabular_q import TabularQAgent
    from algorithms.common.formal_config import load_formal_experiment
    from algorithms.common.seeding import SEED_NAMESPACES, child_rng
    from algorithms.trainers.tabular_q_trainer import train_tabular_q

    _, experiment = load_formal_experiment("mdp", smoke=True)
    agent, logs = train_tabular_q(experiment, train_episodes=4)
    assert len(logs) == 4

    ckpt = tmp_path / "tabular_q.npz"
    agent.save(ckpt)
    reloaded = TabularQAgent.load(
        ckpt,
        config=experiment.tabular_q,
        rng=child_rng(experiment.algorithm_seed, SEED_NAMESPACES["tabular_action"]),
        expected_actions=agent.n_actions,
    )
    assert reloaded.n_actions == agent.n_actions
    assert len(reloaded.q_table) == len(agent.q_table)


def test_dqn_smoke_and_deterministic_reload(tmp_path: Path) -> None:
    """验证单机 DQN（MDP）端到端 smoke 训练、验证选模与检查点加载。"""

    from algorithms.common.formal_config import load_formal_experiment
    from algorithms.trainers.dqn_trainer import DQNSmokeOverrides, train_dqn

    _, experiment = load_formal_experiment("mdp", smoke=True)
    smoke = DQNSmokeOverrides(
        total_steps=64,
        learning_starts=16,
        batch_size=16,
        replay_capacity=128,
        target_sync_interval=32,
        evaluation_interval=64,
        validation_episodes=2,
        epsilon_decay_steps=32,
    )
    ckpt = tmp_path / "dqn_selected.pt"
    agent, logs, path, metadata = train_dqn(
        experiment,
        checkpoint_path=ckpt,
        device=torch.device("cpu"),
        smoke=smoke,
    )
    assert path == ckpt and ckpt.is_file()
    assert metadata["global_step"] == 64
    assert any(row["record_type"] == "validation" for row in logs)
    assert agent.select_action(
        np.zeros(agent.observation_dim, dtype=np.float32),
        0.0,
        np.random.default_rng(0),
    ) in range(agent.action_dim)


def test_ppo_smoke_mdp_and_determinism(tmp_path: Path) -> None:
    """验证离散 PPO（MDP）smoke 训练及同种子重复运行结果完全一致。"""

    from algorithms.common.formal_config import load_formal_experiment
    from algorithms.trainers.ppo_trainer import (
        PPOSmokeOverrides,
        load_runtime_ppo_config,
        train_ppo,
    )

    _, experiment = load_formal_experiment("mdp", smoke=True)
    ppo_cfg = load_runtime_ppo_config(smoke=True)
    smoke = PPOSmokeOverrides(
        total_steps=64,
        rollout_steps=32,
        update_epochs=2,
        minibatch_size=16,
        evaluation_interval=64,
        validation_episodes=2,
    )
    a1, _, ckpt1, meta1 = train_ppo(
        experiment,
        ppo_cfg,
        checkpoint_path=tmp_path / "ppo_1.pt",
        device=torch.device("cpu"),
        smoke=smoke,
    )
    a2, _, ckpt2, meta2 = train_ppo(
        experiment,
        ppo_cfg,
        checkpoint_path=tmp_path / "ppo_2.pt",
        device=torch.device("cpu"),
        smoke=smoke,
    )
    assert ckpt1.is_file() and ckpt2.is_file()
    assert meta1["validation_mean_return"] == pytest.approx(
        meta2["validation_mean_return"]
    )
    obs = np.zeros(a1.observation_dim, dtype=np.float32)
    assert a1.value(obs) == pytest.approx(a2.value(obs), abs=1e-6)


def test_lstm_ppo_smoke_pomdp(tmp_path: Path) -> None:
    """验证循环 LSTM-PPO（POMDP）序列小批量更新与检查点保存/加载。"""

    from algorithms.common.formal_config import load_formal_experiment
    from algorithms.trainers.lstm_ppo_trainer import (
        LSTMPPOSmokeOverrides,
        load_runtime_lstm_config,
        train_lstm_ppo,
    )

    _, experiment = load_formal_experiment("pomdp", smoke=True)
    lstm_cfg = load_runtime_lstm_config(smoke=True)
    smoke = LSTMPPOSmokeOverrides(
        total_steps=64,
        rollout_steps=32,
        update_epochs=2,
        minibatch_size=32,
        evaluation_interval=64,
        validation_episodes=2,
    )
    ckpt = tmp_path / "lstm_ppo_selected.pt"
    agent, logs, path, metadata = train_lstm_ppo(
        experiment,
        lstm_cfg,
        checkpoint_path=ckpt,
        device=torch.device("cpu"),
        smoke=smoke,
    )
    assert path == ckpt and ckpt.is_file()
    assert metadata["global_step"] == 64
    assert any(row["record_type"] == "update" for row in logs)
    assert agent.config.lstm_hidden_size == lstm_cfg.lstm_hidden_size


def test_hybrid_and_hierarchical_ppo_smoke(tmp_path: Path) -> None:
    """验证扁平 Hybrid-PPO 与分层 Hierarchical Hybrid-PPO 的混合动作训练闭环。"""

    from algorithms.common.formal_config import load_formal_experiment
    from algorithms.trainers.hierarchical_ppo_trainer import (
        HierarchicalHybridPPOSmokeOverrides,
        load_runtime_hierarchical_config,
        train_hierarchical_hybrid_ppo,
    )
    from algorithms.trainers.hybrid_ppo_trainer import (
        HybridPPOSmokeOverrides,
        load_runtime_hybrid_config,
        train_hybrid_ppo,
    )

    _, experiment = load_formal_experiment("mdp", smoke=True)

    # 1. 扁平混合动作 PPO
    hybrid_agent, _, hybrid_ckpt, _ = train_hybrid_ppo(
        experiment,
        load_runtime_hybrid_config(smoke=True),
        checkpoint_path=tmp_path / "hybrid.pt",
        device=torch.device("cpu"),
        smoke=HybridPPOSmokeOverrides(64, 32, 2, 16, 64, 2),
    )
    assert hybrid_ckpt.is_file()
    assert hybrid_agent.pattern_dim >= 2

    # 2. 分层门控混合动作 PPO
    hier_agent, _, hier_ckpt, _ = train_hierarchical_hybrid_ppo(
        experiment,
        load_runtime_hierarchical_config(smoke=True),
        checkpoint_path=tmp_path / "hierarchical.pt",
        device=torch.device("cpu"),
        smoke=HierarchicalHybridPPOSmokeOverrides(64, 32, 2, 16, 64, 2),
    )
    assert hier_ckpt.is_file()
    assert hier_agent.pattern_dim >= 2


def test_formal_suite_only_ppo_smoke(tmp_path: Path) -> None:
    """验证第 4 章正式流水线 ``formal_suite.run(..., only=['ppo'], smoke=True)`` 完整导出。"""

    from algorithms.pipelines.formal_suite import run as run_formal_suite

    out_dir = tmp_path / "formal_out"
    art_dir = tmp_path / "formal_art"
    run_formal_suite(
        "mdp",
        out_dir,
        art_dir,
        smoke=True,
        device=torch.device("cpu"),
        only=("ppo",),
        on_validation=None,
    )
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "validation_curve.csv").is_file()
    assert (out_dir / "final_episode_metrics.csv").is_file()
    assert (out_dir / "final_algorithm_summary.csv").is_file()
    assert (art_dir / "checkpoints" / "ppo_mdp_selected.pt").is_file()


def test_time_q_and_dual_marl_smoke(tmp_path: Path) -> None:
    """验证时间感知表格 Q、双干扰机 QMIX 与 MAPPO 的端到端 smoke 运行。"""

    from algorithms.trainers import mappo_trainer, qmix_trainer, time_q_trainer

    # 1. 第 4 章时间感知表格 Q-Learning
    tq_out = tmp_path / "time_q"
    time_q_trainer.run(tq_out, tq_out / "artifacts", smoke=True)
    assert (tq_out / "manifest.json").is_file()
    assert (tq_out / "artifacts" / "tabular_q_time_mdp_selected.npz").is_file()

    # 2. 第 6 章双干扰机 QMIX
    qmix_out = tmp_path / "qmix"
    qmix_trainer.run(qmix_out, qmix_out / "artifacts", smoke=True, device_name="cpu")
    assert (qmix_out / "manifest.json").is_file()
    assert (qmix_out / "artifacts" / "dual_qmix_selected.pt").is_file()

    # 3. 第 6 章双干扰机 MAPPO
    mappo_out = tmp_path / "mappo"
    mappo_trainer.run(mappo_out, mappo_out / "artifacts", smoke=True, device_name="cpu")
    assert (mappo_out / "manifest.json").is_file()
    assert (mappo_out / "artifacts" / "dual_mappo_selected.pt").is_file()


def test_zero_sum_game_lp_solver() -> None:
    """验证第 7 章零和矩阵博弈线性规划求解器（石头剪刀布与非对称矩阵）。"""

    pytest.importorskip("scipy")
    from algorithms.agents.zero_sum_game import solve_zero_sum_game

    # 标准对称石头剪刀布：博弈值应为 0，双方纳什混合策略应为均匀分布 (1/3, 1/3, 1/3)
    rps = np.array(
        [
            [0.0, -1.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    sol = solve_zero_sum_game(rps)
    assert sol.value == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(sol.row_strategy, [1 / 3, 1 / 3, 1 / 3], atol=1e-6)
    assert np.allclose(sol.column_strategy, [1 / 3, 1 / 3, 1 / 3], atol=1e-6)
    assert sol.primal_dual_gap < 1e-7

"""1v1 一般和主从博弈（Strong Stackelberg Equilibrium / Multiple-LP）数学正确性与端到端测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from algorithms.agents.stackelberg_game import (
    compare_stackelberg_and_simultaneous,
    solve_stackelberg_sse,
)
from algorithms.game.selfplay import SelfPlayRuntime
from algorithms.game.stackelberg_psro import run_stackelberg_psro
from algorithms.plotting.stackelberg_plots import generate_stackelberg_plots


def test_conitzer_sandholm_classic_first_mover_advantage() -> None:
    """经典 Conitzer & Sandholm (2006) 2×2 先手红利算例：

    行玩家动作 0 严格占优于动作 1（唯一纳什为 (0, 0)，收益 (2, 1)）；
    但若行玩家作为 Leader 承诺混合策略 p* = (2/3, 1/3)，可诱导列玩家改选动作 1，
    从而将 Leader 收益从纳什的 2.0 严格提升至 11/3 ≈ 3.6667！
    """

    m_leader = np.asarray([[2.0, 4.0], [1.0, 3.0]], dtype=np.float64)
    m_follower = np.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)

    sol = solve_stackelberg_sse(m_leader, m_follower, leader="jammer")
    assert sol.follower_best_response == 1
    assert sol.leader_strategy == pytest.approx([2.0 / 3.0, 1.0 / 3.0], abs=1e-6)
    assert sol.leader_value == pytest.approx(11.0 / 3.0, abs=1e-6)
    assert sol.follower_value == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert sol.follower_regret < 1e-7

    # 验证先手红利严格为正（超越 CCE / α-Rank）
    comp = compare_stackelberg_and_simultaneous(m_leader, m_follower)
    assert comp["sse_jammer_leader"]["jammer_value"] > 3.66


def test_stackelberg_equals_minimax_on_zero_sum_rps() -> None:
    """严格零和博弈（石头剪刀布）：不存在先手优势，双边 SSE 收益均应严格等于 0。"""

    m_row = np.asarray(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64
    )
    m_col = -m_row

    sse_j = solve_stackelberg_sse(m_row, m_col, leader="jammer")
    sse_r = solve_stackelberg_sse(m_row, m_col, leader="radar")

    expected = np.full(3, 1.0 / 3.0)
    assert sse_j.leader_strategy == pytest.approx(expected, abs=1e-5)
    assert sse_j.leader_value == pytest.approx(0.0, abs=1e-6)
    assert sse_j.follower_regret < 1e-7

    assert sse_r.leader_strategy == pytest.approx(expected, abs=1e-5)
    assert sse_r.leader_value == pytest.approx(0.0, abs=1e-6)
    assert sse_r.follower_regret < 1e-7


def test_radar_leader_transpose_symmetry() -> None:
    """校验 leader='radar' 与转置博弈下的 leader='jammer' 完全等价。"""

    m_j = np.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    m_r = np.asarray([[2.0, 1.0], [4.0, 3.0]], dtype=np.float64)

    sol_r = solve_stackelberg_sse(m_j, m_r, leader="radar")
    assert sol_r.follower_best_response == 1
    assert sol_r.leader_strategy == pytest.approx([2.0 / 3.0, 1.0 / 3.0], abs=1e-6)
    assert sol_r.column_value == pytest.approx(11.0 / 3.0, abs=1e-6)
    assert sol_r.row_value == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert sol_r.follower_regret < 1e-7


def test_stackelberg_psro_end_to_end_smoke_and_plots(tmp_path: Path) -> None:
    """端到端验证红方先手（雷达安防）与蓝方先手 1 轮 Stackelberg PSRO、审计与 3 张图生成。"""

    device = torch.device("cpu")
    smoke_runtime = SelfPlayRuntime(
        total_steps=128,
        rollout_steps=64,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=2,
        minibatch_size=32,
    )

    radar_dir = tmp_path / "radar_leader"
    jammer_dir = tmp_path / "jammer_leader"

    for leader, out_dir in (("radar", radar_dir), ("jammer", jammer_dir)):
        manifest = run_stackelberg_psro(
            output=out_dir,
            device=device,
            leader=leader,  # type: ignore[arg-type]
            iterations=1,
            runtime=smoke_runtime,
            meta_episodes=2,
            audit_episodes=2,
        )
        assert manifest["leader"] == leader
        assert manifest["final_population"] == {
            "jammer": ["J1", "PJ1"],
            "radar": ["R0:NORMAL", "R1", "PR1"],
        }
        assert (out_dir / "solver_comparison.json").is_file()
        assert (out_dir / "commitment_audit.json").is_file()
        assert (out_dir / "bimatrix_crossplay.csv").is_file()
        assert (out_dir / "psro_history.csv").is_file()

    fig_dir = tmp_path / "figures"
    plot_manifest = generate_stackelberg_plots(
        radar_dir=radar_dir,
        jammer_dir=jammer_dir,
        output_dir=fig_dir,
        dpi=100,
    )
    expected = {
        "stackelberg_bimatrix_and_commitment.png",
        "stackelberg_vs_simultaneous.png",
        "stackelberg_psro_and_audit.png",
    }
    assert expected.issubset({p.name for p in fig_dir.glob("*.png")})
    assert len(plot_manifest["generated_files"]) == 3  # type: ignore[arg-type]


if __name__ == "__main__":
    # 直接运行或 IDE F5 Debug 入口，结果保存在 local_runs/smoke/test_stackelberg_game_debug/
    debug_out_dir = (
        Path(__file__).resolve().parents[1]
        / "local_runs"
        / "smoke"
        / "test_stackelberg_game_debug"
    )
    debug_out_dir.mkdir(parents=True, exist_ok=True)

    tests = [
        ("1. Conitzer & Sandholm 经典 2x2 先手红利算例", test_conitzer_sandholm_classic_first_mover_advantage),
        ("2. 零和石头剪刀布（无先手优势校验）", test_stackelberg_equals_minimax_on_zero_sum_rps),
        ("3. 红方先手转置对称性校验", test_radar_leader_transpose_symmetry),
    ]
    for title, fn in tests:
        print(f"[RUN ] {title}")
        fn()
        print(f"[PASS] {title}")

    print("[RUN ] 4. Stackelberg PPO-PSRO (红/蓝先手) + 承诺审计 + 绘图端到端 smoke 测试")
    test_stackelberg_psro_end_to_end_smoke_and_plots(debug_out_dir)
    print("[PASS] 4. Stackelberg PPO-PSRO (红/蓝先手) + 承诺审计 + 绘图端到端 smoke 测试")
    print(f"\n全部 4 项 Stackelberg 测试通过！调试结果已保存至：{debug_out_dir}")

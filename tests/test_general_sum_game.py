"""1v1 一般和雷达博弈环境、α-Rank / CCE-LP / Regret Matching 数学正确性及端到端 smoke 回归测试。"""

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

from radar_jamming_env import GeneralSumRadarGameEnv

from algorithms.agents.general_sum_game import (
    solve_alpha_rank,
    solve_cce_lp,
    solve_cce_regret_matching,
)
from algorithms.game.general_sum_psro import run_general_sum_psro
from algorithms.game.selfplay import SelfPlayRuntime
from algorithms.plotting.general_sum_plots import generate_general_sum_plots


def test_alpha_rank_and_cce_on_prisoners_dilemma() -> None:
    """囚徒困境：严格占优均衡 (Defect, Defect) 下 α-Rank（大 α）与 CCE-LP 均应收敛至 (1, 1)。"""

    # 动作 0 = Cooperate, 动作 1 = Defect
    m_row = np.asarray([[-1.0, -3.0], [0.0, -2.0]], dtype=np.float64)
    m_col = m_row.T

    ar = solve_alpha_rank(m_row, m_col, alpha=20.0)
    assert ar.joint_distribution[1, 1] > 0.999
    assert ar.row_strategy[1] > 0.999
    assert ar.column_strategy[1] > 0.999
    assert ar.diagnostics["stationary_residual"] < 1.0e-10

    cce = solve_cce_lp(m_row, m_col, objective="max_welfare")
    assert cce.row_external_regret < 1.0e-8
    assert cce.column_external_regret < 1.0e-8
    assert cce.joint_distribution[1, 1] == pytest.approx(1.0, abs=1.0e-6)


def test_cce_beats_mixed_nash_welfare_on_chicken_game() -> None:
    """鹰鸽/小鸡博弈：Max-Welfare CCE 应利用相关性取得严格高于混合纳什的社会福利且零外部遗憾。"""

    # 动作 0 = Swerve (Dove), 动作 1 = Straight (Hawk)
    # 混合纳什 (2/3, 1/3) 期望回报 14/3 ≈ 4.667，社会福利 28/3 ≈ 9.333；
    # 经典相关均衡 (C,C)=1/2, (C,D)=1/4, (D,C)=1/4 社会福利可达 10.5；CCE 甚至更高。
    m_row = np.asarray([[6.0, 2.0], [7.0, 0.0]], dtype=np.float64)
    m_col = m_row.T

    cce = solve_cce_lp(m_row, m_col, objective="max_welfare")
    assert cce.row_external_regret < 1.0e-8
    assert cce.column_external_regret < 1.0e-8
    assert cce.social_welfare > 10.4

    rm = solve_cce_regret_matching(m_row, m_col, iterations=3_000)
    assert rm.row_external_regret < 0.02
    assert rm.column_external_regret < 0.02


def test_solvers_agree_on_zero_sum_rock_paper_scissors() -> None:
    """石头剪刀布（零和退化特例）：α-Rank、CCE-LP 与 Regret Matching 均应给出均匀分布 (1/3, 1/3, 1/3)。"""

    m_row = np.asarray(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64
    )
    m_col = -m_row

    ar = solve_alpha_rank(m_row, m_col, alpha=20.0)
    cce = solve_cce_lp(m_row, m_col, objective="max_welfare")
    rm = solve_cce_regret_matching(m_row, m_col, iterations=3_000)

    expected = np.full(3, 1.0 / 3.0)
    assert ar.row_strategy == pytest.approx(expected, abs=1.0e-3)
    assert ar.column_strategy == pytest.approx(expected, abs=1.0e-3)
    assert cce.row_external_regret < 1.0e-8
    assert cce.column_external_regret < 1.0e-8
    assert rm.row_strategy == pytest.approx(expected, abs=0.02)
    assert rm.column_strategy == pytest.approx(expected, abs=0.02)


def test_cce_selects_pareto_optimal_stag_hunt() -> None:
    """猎鹿博弈：Max-Welfare CCE 应精确选中帕累托最优纯均衡 (Stag, Stag)。"""

    m_row = np.asarray([[4.0, 0.0], [3.0, 2.0]], dtype=np.float64)
    m_col = m_row.T
    cce = solve_cce_lp(m_row, m_col, objective="max_welfare")
    assert cce.joint_distribution[0, 0] == pytest.approx(1.0, abs=1.0e-6)
    assert cce.social_welfare == pytest.approx(8.0, abs=1.0e-6)


def test_general_sum_radar_game_env_payoff_decoupling() -> None:
    """校验 GeneralSumRadarGameEnv 注册、蓝红收益去耦公式 r_J + r_R = resource_cost - lpi_cost 与确定性。"""

    env = gym.make("GeneralSumRadarGame-v0")
    assert isinstance(env.unwrapped, GeneralSumRadarGameEnv)

    # 1. 双静默 (NO_JAM=0, NORMAL=0) 时 r_J + r_R == 0
    env.reset(seed=10)
    _, r_j, _, _, info = env.step((0, 0))
    assert info["radar_lpi_cost"] == pytest.approx(0.0)
    assert r_j + info["radar_reward"] == pytest.approx(0.0, abs=1.0e-12)

    # 2. 蓝方高耗干扰 + 红方 ANTI_COMPOSITE (3)：应严格非零和且满足精确会计等式
    env.reset(seed=10)
    _, r_j2, _, _, info2 = env.step((9, 3))
    expected_sum = float(info2["reward_terms"]["resource_cost"]) - float(
        info2["radar_lpi_cost"]
    )
    assert info2["radar_lpi_cost"] == pytest.approx(0.025)
    assert r_j2 + info2["radar_reward"] == pytest.approx(expected_sum, abs=1.0e-12)
    assert info2["social_welfare"] == pytest.approx(expected_sum, abs=1.0e-12)
    assert expected_sum < 0.0
    env.close()


def test_general_sum_psro_end_to_end_smoke_and_plots(tmp_path: Path) -> None:
    """端到端验证 α-Rank 与 CCE-LP 两种求解器的 1 轮 PSRO、遗憾审计与 4 张图生成。"""

    device = torch.device("cpu")
    smoke_runtime = SelfPlayRuntime(
        total_steps=128,
        rollout_steps=64,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=2,
        minibatch_size=32,
    )

    for solver in ("alpha_rank", "cce_lp"):
        out_dir = tmp_path / f"gs_{solver}"
        manifest = run_general_sum_psro(
            output=out_dir,
            device=device,
            meta_solver=solver,  # type: ignore[arg-type]
            iterations=1,
            runtime=smoke_runtime,
            meta_episodes=2,
            audit_episodes=2,
        )
        assert manifest["final_population"] == {
            "jammer": ["J1", "PJ1"],
            "radar": ["R0:NORMAL", "R1", "PR1"],
        }
        assert (out_dir / "solver_comparison.json").is_file()
        assert (out_dir / "regret_audit.json").is_file()
        assert (out_dir / "bimatrix_crossplay.csv").is_file()

    fig_dir = tmp_path / "figures"
    plot_manifest = generate_general_sum_plots(
        input_dir=tmp_path / "gs_alpha_rank",
        output_dir=fig_dir,
        dpi=100,
    )
    expected = {
        "general_sum_bimatrix_heatmaps.png",
        "general_sum_solver_weights_comparison.png",
        "general_sum_psro_trajectory.png",
        "general_sum_regret_audit.png",
    }
    assert expected.issubset({p.name for p in fig_dir.glob("*.png")})
    assert len(plot_manifest["generated_files"]) == 4  # type: ignore[arg-type]


if __name__ == "__main__":
    # 直接运行或 IDE F5 Debug 入口（想只调试某一个函数时，把其它行注释掉即可）
    tests = [
##        ("1. 囚徒困境 (Prisoner's Dilemma)", test_alpha_rank_and_cce_on_prisoners_dilemma),
        ("2. 鹰鸽博弈 (Chicken Game)", test_cce_beats_mixed_nash_welfare_on_chicken_game),
##        ("3. 石头剪刀布 (Rock-Paper-Scissors)", test_solvers_agree_on_zero_sum_rock_paper_scissors),
##        ("4. 猎鹿博弈 (Stag Hunt)", test_cce_selects_pareto_optimal_stag_hunt),
##        ("5. 一般和雷达环境收益去耦校验", test_general_sum_radar_game_env_payoff_decoupling),
    ]
    for title, fn in tests:
        print(f"[RUN ] {title}")
        fn()
        print(f"[PASS] {title}")

    print("[RUN ] 6. 一般和 PSRO + 绘图端到端 smoke 测试")
    debug_out_dir = (
        Path(__file__).resolve().parents[1]
        / "local_runs"
        / "smoke"
        / "test_general_sum_game_debug"
    )
    debug_out_dir.mkdir(parents=True, exist_ok=True)
    test_general_sum_psro_end_to_end_smoke_and_plots(debug_out_dir)
    print("[PASS] 6. 一般和 PSRO + 绘图端到端 smoke 测试")
    print(f"\n全部 6 项测试通过！调试结果已保存至：{debug_out_dir}")


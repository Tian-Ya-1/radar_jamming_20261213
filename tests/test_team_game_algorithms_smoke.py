"""2v2 组网雷达团队零和博弈（Self-Play -> MAPPO-PSRO -> 闭合审计 -> 8 张插图）端到端 smoke 回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from algorithms.game.team_psro import run_team_psro
from algorithms.game.team_psro_final_audit import run_team_final_closure_audit
from algorithms.game.team_selfplay import (
    TEAM_GAME_FINAL_AUDIT_START,
    TeamSelfPlayRuntime,
    run_team_selfplay,
)
from algorithms.plotting.team_game_plots import generate_team_game_plots


def test_team_game_end_to_end_smoke_and_plots(tmp_path: Path) -> None:
    """在极小预算下验证 2v2 全链路（自博弈 -> MAPPO-PSRO -> 闭合审计 -> 8 张图）零报错闭环。"""

    device = torch.device("cpu")
    smoke_runtime = TeamSelfPlayRuntime(
        total_steps=128,
        rollout_steps=64,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=2,
        minibatch_size=32,
    )

    formal_root = tmp_path / "formal"
    team_root = formal_root / "team_radar_game"
    selfplay_dir = team_root / "team_selfplay"
    psro_dir = team_root / "team_psro"
    audit_dir = team_root / "final_closure_audit"
    figures_dir = tmp_path / "figures"

    # 1. Phase-2 交替自博弈（J1 -> R1）
    sp_manifest = run_team_selfplay(
        output=selfplay_dir,
        device=device,
        runtime=smoke_runtime,
        stage_seeds=(("jammer", 1, 101001), ("radar", 1, 102001)),
        crossplay_episodes=2,
    )
    assert sp_manifest["jammer_ids"] == ["J1"]
    assert sp_manifest["radar_ids"] == ["R0:BOTH_NORMAL", "R1"]
    assert (selfplay_dir / "crossplay_matrix.csv").is_file()

    # 2. Phase-3 双侧 CTDE MAPPO-PSRO（1 轮扩充）
    psro_manifest = run_team_psro(
        initial_checkpoint_dir=selfplay_dir / "checkpoints",
        output=psro_dir,
        device=device,
        iterations=1,
        runtime=smoke_runtime,
        meta_episodes=2,
        probe_audit_episodes=2,
        full_crossplay_episodes=2,
        initial_jammer_ids=("J1",),
        initial_radar_ids=("R1",),
    )
    assert psro_manifest["final_population"] == {
        "jammer": ["J1", "PJ1"],
        "radar": ["R0:BOTH_NORMAL", "R1", "PR1"],
    }
    assert (psro_dir / "SHA256SUMS.txt").is_file()
    assert (psro_dir / "team_cooperation_analysis.json").is_file()
    assert (psro_dir / "final_crossplay_matrix.csv").is_file()

    # 3. 最终独立闭合审计（校验 SHA256 + 纳什复现 + 双侧外部探针）
    audit_report = run_team_final_closure_audit(
        frozen_root=psro_dir,
        output=audit_dir,
        device=device,
        runtime=smoke_runtime,
        audit_seeds=range(TEAM_GAME_FINAL_AUDIT_START, TEAM_GAME_FINAL_AUDIT_START + 2),
    )
    assert (audit_dir / "final_closure_audit.json").is_file()
    assert audit_report["epsilon_jammer"] >= 0.0  # type: ignore[operator]
    assert audit_report["epsilon_radar"] >= 0.0  # type: ignore[operator]
    assert isinstance(audit_report["closure_passed"], bool)

    # 4. 生成全部 8 张 2v2 出版级 PNG 插图
    plot_manifest = generate_team_game_plots(
        input_root=formal_root,
        output_dir=figures_dir,
        dpi=100,
        skip_missing=False,
    )
    expected_stems = {
        "team_selfplay_crossplay_heatmap.png",
        "team_selfplay_checkpoint_selection.png",
        "team_psro_restricted_game_value.png",
        "team_psro_br_checkpoint_selection.png",
        "team_psro_final_crossplay_heatmap.png",
        "team_psro_closure_progression.png",
        "team_cooperation_tactics_analysis.png",
        "team_vs_dual_single_comparison.png",
    }
    actual_pngs = {p.name for p in figures_dir.glob("*.png")}
    assert expected_stems.issubset(actual_pngs)
    assert len(plot_manifest["generated_files"]) == 8  # type: ignore[arg-type]
    manifest_disk = json.loads(
        (figures_dir / "team_figures_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest_disk["generated_files"]) == 8

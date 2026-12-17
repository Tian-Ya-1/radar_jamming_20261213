import tempfile
from pathlib import Path

from algorithms.plotting.result_plots import generate_all


ROOT = Path(__file__).resolve().parents[1]


def test_generate_all_plots_from_committed_formal_results() -> None:
    input_root = ROOT / "local_runs" / "formal"

    # Use a repository-local temporary directory instead of pytest's tmp_path.
    # Some Windows environments deny access to the default user TEMP directory.
    with tempfile.TemporaryDirectory(prefix="plots-test-", dir=ROOT) as temp_dir:
        output_dir = Path(temp_dir)
        generate_all(input_root=input_root, output_dir=output_dir, dpi=72)

        expected_stems = {
            "mdp_validation_return",
            "mdp_hybrid_validation_return",
            "mdp_final_return",
            "mdp_hybrid_final_return",
            "pomdp_validation_return",
            "pomdp_hybrid_validation_return",
            "pomdp_final_return",
            "pomdp_hybrid_final_return",
            "time_q_validation_return",
            "dual_qmix_mappo_validation_return",
            "dual_qmix_mappo_final_return",
            "dual_qmix_mappo_final_success",
            "selfplay_crossplay_heatmap",
            "psro_restricted_game_value",
            "psro_final_crossplay_heatmap",
            "psro_final_closure_audit",
        }

        for stem in expected_stems:
            assert (output_dir / f"{stem}.png").is_file()
            assert not (output_dir / f"{stem}.pdf").exists()

        assert (output_dir / "figures_manifest.json").is_file()


def test_generate_dual_game_plots_from_committed_formal_results() -> None:
    import pytest

    from algorithms.plotting.dual_game_plots import generate_all as generate_dual_all

    input_root = ROOT / "local_runs" / "formal"
    if not (input_root / "dual_radar_game").is_dir():
        pytest.skip("local_runs/formal/dual_radar_game not present")
    with tempfile.TemporaryDirectory(prefix="dual-plots-test-", dir=ROOT) as temp_dir:
        output_dir = Path(temp_dir)
        generate_dual_all(input_root=input_root, output_dir=output_dir, dpi=72)

        expected_stems = {
            "dual_selfplay_crossplay_heatmap",
            "dual_selfplay_checkpoint_selection",
            "dual_psro_restricted_game_value",
            "dual_psro_br_checkpoint_selection",
            "dual_psro_final_crossplay_heatmap",
            "dual_psro_closure_progression",
            "dual_cooperation_pattern_analysis",
            "dual_vs_single_game_comparison",
        }
        for stem in expected_stems:
            assert (output_dir / f"{stem}.png").is_file()

        assert (output_dir / "dual_figures_manifest.json").is_file()


def test_dual_game_plots_smoke_from_minimal_runs(tmp_path: Path) -> None:
    """用最小真实 smoke 产物校验 dual_game_plots 全部 8 张图的绘制路径与健壮性。"""

    import json
    import shutil

    from algorithms.game.dual_psro import (
        DUAL_PSRO_ITERATION_SEEDS,
        _make_smoke_initial_checkpoints,
        run_dual_psro,
    )
    from algorithms.game.dual_psro_final_audit import run_dual_final_closure_audit
    from algorithms.game.dual_selfplay import (
        CANONICAL_STAGE_SEEDS,
        DUAL_GAME_FINAL_AUDIT_START,
        DUAL_GAME_VALIDATION_START,
        DualSelfPlayRuntime,
        run_dual_selfplay,
    )
    from algorithms.plotting.dual_game_plots import generate_all as generate_dual_all

    import torch

    runtime = DualSelfPlayRuntime(
        total_steps=64,
        rollout_steps=32,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=1,
        minibatch_size=16,
    )
    dual_root = tmp_path / "formal" / "dual_radar_game"
    run_dual_selfplay(
        output_dir=dual_root / "dual_selfplay",
        device=torch.device("cpu"),
        runtime=runtime,
        stage_seeds=CANONICAL_STAGE_SEEDS[:2],
        crossplay_seeds=range(
            DUAL_GAME_VALIDATION_START, DUAL_GAME_VALIDATION_START + 2
        ),
    )
    init_dir = _make_smoke_initial_checkpoints(tmp_path / "phase2_ckpts", runtime)
    run_dual_psro(
        initial_checkpoint_dir=init_dir,
        output_dir=dual_root / "dual_psro",
        device=torch.device("cpu"),
        runtime=runtime,
        iteration_seeds=DUAL_PSRO_ITERATION_SEEDS[:1],
        meta_game_seeds=range(2_100_200, 2_100_202),
        probe_audit_seeds=range(2_100_400, 2_100_402),
        full_report_seeds=range(2_100_600, 2_100_602),
    )
    run_dual_final_closure_audit(
        frozen_root=dual_root / "dual_psro",
        output=dual_root / "final_closure_audit",
        device=torch.device("cpu"),
        runtime=runtime,
        audit_seeds=range(
            DUAL_GAME_FINAL_AUDIT_START, DUAL_GAME_FINAL_AUDIT_START + 2
        ),
    )
    single_audit_dst = (
        tmp_path
        / "formal"
        / "single_radar_game"
        / "final_closure_audit"
        / "final_closure_audit.json"
    )
    single_audit_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        ROOT
        / "local_runs"
        / "formal"
        / "single_radar_game"
        / "final_closure_audit"
        / "final_closure_audit.json",
        single_audit_dst,
    )

    out_dir = tmp_path / "figures"
    generated = generate_dual_all(
        input_root=tmp_path / "formal", output_dir=out_dir, dpi=72
    )
    expected_stems = {
        "dual_selfplay_crossplay_heatmap",
        "dual_selfplay_checkpoint_selection",
        "dual_psro_restricted_game_value",
        "dual_psro_br_checkpoint_selection",
        "dual_psro_final_crossplay_heatmap",
        "dual_psro_closure_progression",
        "dual_cooperation_pattern_analysis",
        "dual_vs_single_game_comparison",
    }
    assert len(generated) == len(expected_stems)
    for stem in expected_stems:
        assert (out_dir / f"{stem}.png").is_file()
    manifest = json.loads((out_dir / "dual_figures_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["generated_files"]) == 8

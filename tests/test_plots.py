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

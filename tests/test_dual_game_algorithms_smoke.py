"""End-to-end smoke tests for 2v1 MAPPO Self-Play, MAPPO-PSRO, and final closure audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("scipy")


def test_dual_selfplay_smoke_end_to_end(tmp_path: Path) -> None:
    """验证 2v1 交替自博弈（MAPPO vs PPO）的端到端 smoke 运行与协同指标导出。"""

    from algorithms.game.dual_selfplay import (
        CANONICAL_STAGE_SEEDS,
        DUAL_GAME_VALIDATION_START,
        DualSelfPlayRuntime,
        run_dual_selfplay,
    )

    runtime = DualSelfPlayRuntime(
        total_steps=64,
        rollout_steps=32,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=1,
        minibatch_size=16,
    )
    out = tmp_path / "dual_selfplay"
    manifest = run_dual_selfplay(
        output_dir=out,
        device=torch.device("cpu"),
        runtime=runtime,
        stage_seeds=CANONICAL_STAGE_SEEDS[:2],
        crossplay_seeds=range(
            DUAL_GAME_VALIDATION_START, DUAL_GAME_VALIDATION_START + 2
        ),
    )
    assert manifest["jammer_ids"] == ["J1"]
    assert manifest["radar_ids"] == ["R0", "R1"]
    assert (out / "manifest.json").is_file()
    assert (out / "game_val_crossplay.csv").is_file()
    assert (out / "checkpoints" / "J1.pt").is_file()
    assert (out / "checkpoints" / "R1.pt").is_file()
    for row in manifest["crossplay"]:
        total_rate = (
            row["heterogeneous_active_rate"]
            + row["homogeneous_active_rate"]
            + row["single_active_rate"]
            + row["both_no_jam_rate"]
        )
        assert total_rate == pytest.approx(1.0, abs=1e-9)


def test_dual_psro_and_final_closure_audit_smoke(tmp_path: Path) -> None:
    """验证 2v1 MAPPO-PSRO 与独立最终闭合审计的端到端 smoke 闭环。"""

    from algorithms.game.dual_psro import (
        DUAL_PSRO_ITERATION_SEEDS,
        _make_smoke_initial_checkpoints,
        run_dual_psro,
    )
    from algorithms.game.dual_psro_final_audit import run_dual_final_closure_audit
    from algorithms.game.dual_selfplay import (
        DUAL_GAME_FINAL_AUDIT_START,
        DualSelfPlayRuntime,
    )

    runtime = DualSelfPlayRuntime(
        total_steps=64,
        rollout_steps=32,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=1,
        minibatch_size=16,
    )
    init_dir = _make_smoke_initial_checkpoints(tmp_path / "phase2_ckpts", runtime)
    psro_out = tmp_path / "dual_psro"
    manifest = run_dual_psro(
        initial_checkpoint_dir=init_dir,
        output_dir=psro_out,
        device=torch.device("cpu"),
        runtime=runtime,
        iteration_seeds=DUAL_PSRO_ITERATION_SEEDS[:1],
        meta_game_seeds=range(2_100_200, 2_100_202),
        probe_audit_seeds=range(2_100_400, 2_100_402),
        full_report_seeds=range(2_100_600, 2_100_602),
    )
    assert manifest["final_population"]["jammer"] == ["J1", "J2", "J3", "PJ1"]
    assert manifest["final_population"]["radar"] == [
        "R0:NORMAL",
        "R1",
        "R2",
        "R3",
        "PR1",
    ]
    assert (psro_out / "manifest.json").is_file()
    assert (psro_out / "exploitability.json").is_file()
    assert (psro_out / "cooperation_analysis.json").is_file()
    assert (psro_out / "full_game_val_crossplay.csv").is_file()
    assert (psro_out / "checkpoints" / "PJ1.pt").is_file()
    assert (psro_out / "checkpoints" / "PR1.pt").is_file()
    assert manifest["exploitability"]["probe_policies_added_to_population"] is False
    assert manifest["exploitability"]["epsilon_total"] >= 0.0

    # 独立闭合审计（复用冻结的 PSRO 输出目录，独立探针训练与评估）
    audit_out = tmp_path / "dual_audit"
    report = run_dual_final_closure_audit(
        frozen_root=psro_out,
        output=audit_out,
        device=torch.device("cpu"),
        runtime=runtime,
        audit_seeds=range(
            DUAL_GAME_FINAL_AUDIT_START, DUAL_GAME_FINAL_AUDIT_START + 2
        ),
    )
    assert (audit_out / "final_closure_audit.json").is_file()
    loaded = json.loads((audit_out / "final_closure_audit.json").read_text(encoding="utf-8"))
    assert loaded["epsilon_total"] == pytest.approx(report["epsilon_total"])
    assert (audit_out / "checkpoints" / "J_PROBE_FINAL.pt").is_file()
    assert (audit_out / "checkpoints" / "R_PROBE_FINAL.pt").is_file()

    # Phase-3.1 续训（晋升 J_PROBE_FINAL -> J_EXT1 + 续训 1 轮）+ 独立新鲜种子重审计
    from algorithms.game.dual_psro_continuation import (
        DUAL_CONTINUATION_ITERATION_SEEDS,
        run_dual_psro_continuation,
    )

    cont_out = tmp_path / "dual_cont"
    cont_manifest = run_dual_psro_continuation(
        psro_root=psro_out,
        audit_root=audit_out,
        output_dir=cont_out,
        device=torch.device("cpu"),
        runtime=runtime,
        iteration_seeds=DUAL_CONTINUATION_ITERATION_SEEDS[:1],
        meta_game_seeds=range(2_100_200, 2_100_202),
        full_report_seeds=range(2_100_600, 2_100_602),
    )
    assert cont_manifest["final_population"]["jammer"] == [
        "J1",
        "J2",
        "J3",
        "PJ1",
        "J_EXT1",
        "PJ9",
    ]
    assert cont_manifest["final_population"]["radar"] == [
        "R0:NORMAL",
        "R1",
        "R2",
        "R3",
        "PR1",
        "PR9",
    ]
    assert (cont_out / "promotion.json").is_file()
    assert (cont_out / "cooperation_analysis.json").is_file()

    cont_audit_out = tmp_path / "dual_cont_audit"
    cont_report = run_dual_final_closure_audit(
        frozen_root=cont_out,
        output=cont_audit_out,
        device=torch.device("cpu"),
        runtime=runtime,
        audit_seeds=range(
            DUAL_GAME_FINAL_AUDIT_START, DUAL_GAME_FINAL_AUDIT_START + 2
        ),
        jammer_probe_seed=97999,
        radar_probe_seed=98999,
    )
    assert (cont_audit_out / "final_closure_audit.json").is_file()
    assert cont_report["epsilon_total"] >= 0.0

    # Phase-3.2 接续续训（晋升 cont_audit 的 J_PROBE_FINAL -> J_EXT2 + 重估支付矩阵 + 第 11 轮）
    from algorithms.game.dual_psro_continuation import (
        DUAL_PHASE32_ITERATION_SEEDS,
        PHASE32_PROMOTED_JAMMER_ID,
    )

    cont2_out = tmp_path / "dual_cont_v2"
    cont2_manifest = run_dual_psro_continuation(
        psro_root=cont_out,
        audit_root=cont_audit_out,
        output_dir=cont2_out,
        device=torch.device("cpu"),
        runtime=runtime,
        iteration_seeds=DUAL_PHASE32_ITERATION_SEEDS[:1],
        meta_game_seeds=range(2_100_200, 2_100_204),
        full_report_seeds=range(2_100_600, 2_100_602),
        promoted_policy_id=PHASE32_PROMOTED_JAMMER_ID,
        recompute_payoff=True,
    )
    assert cont2_manifest["recomputed_payoff"] is True
    assert cont2_manifest["final_population"]["jammer"][-2:] == ["J_EXT2", "PJ11"]
    assert cont2_manifest["final_population"]["radar"][-1] == "PR11"

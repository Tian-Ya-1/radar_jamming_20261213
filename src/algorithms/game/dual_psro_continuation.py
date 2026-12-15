"""拓展研究：2v1 MAPPO-PSRO Phase-3.1 / Phase-3.2 有界续训模块。

支持两阶段接续（不改动博弈环境或 MAPPO/PPO 核心）：
- ``phase31``：从 8 轮 ``psro`` 起步，晋升 ``J_PROBE_FINAL -> J_EXT1``，以 50k 步续训第 9、10 轮；
- ``phase32``（当前 ``--canonical`` 默认）：从 ``continuation`` 起步，晋升
  ``continuation_closure_audit/J_PROBE_FINAL -> J_EXT2``，将经验支付矩阵评估回合数从
  200 提升至 **1000 回合**（消除 LP 元策略采样方差过拟合），并以 **100,000 步**预算
  续训第 11、12 轮（``PJ11/PR11``、``PJ12/PR12``），输出至 ``continuation_v2``。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试）：
    python src/algorithms/game/dual_psro_continuation.py
正式 Phase-3.2 运行：
    python src/algorithms/game/dual_psro_continuation.py --canonical --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.dual_mappo import DualMAPPOAgent
from algorithms.agents.ppo import PPOAgent
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import canonical_digest, file_sha256, write_json
from algorithms.game.dual_psro import (
    DUAL_FULL_GAME_VAL_START,
    DUAL_FULL_GAME_VAL_STOP,
    DUAL_META_GAME_START,
    DUAL_META_GAME_STOP,
    DualEmpiricalGame,
    dual_payoff_snapshot,
    dual_population_crossplay,
    evaluate_dual_meta_mixture,
    train_dual_br_against_meta,
)
from algorithms.game.dual_psro_final_audit import (
    _load_dual_population,
    _resolve_checkpoint_path,
)
from algorithms.game.dual_selfplay import (
    ENVIRONMENT_ID,
    SCENARIO_NAME,
    DualSelfPlayRuntime,
    FrozenDualMAPPOPolicy,
    FrozenDualRadarPPOPolicy,
    dual_summary_dict,
    frozen_dual_policy_from_checkpoint,
    write_dual_crossplay_csv,
)
from algorithms.game.population import (
    PolicyPopulation,
    PolicyPopulationView,
    solution_record,
    strategy_from_solution,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试）| "formal"（正式 2v1 Phase-3.2 续训）
DEVICE = "cpu"      # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "dual_radar_mappo_psro_continuation_v0.2"
CONTINUATION_TOTAL_STEPS = 50_000
PHASE32_TOTAL_STEPS = 100_000
PROMOTED_JAMMER_ID = "J_EXT1"
PROMOTED_SOURCE_ID = "J_PROBE_FINAL"
PHASE32_PROMOTED_JAMMER_ID = "J_EXT2"

# 与 DUAL_PROBE_AUDIT(2_111_000) / FULL_VAL(2_111_200) / FINAL_AUDIT(2_120_000) 严格隔离的 1000 回合元博弈区间
DUAL_META_GAME_1000_START = 2_100_200
DUAL_META_GAME_1000_STOP = 2_101_200

# Phase-3.1（第 9、10 轮）与 Phase-3.2（第 11、12 轮）预冻结种子
DUAL_CONTINUATION_ITERATION_SEEDS: tuple[tuple[int, int, int], ...] = (
    (9, 93109, 94109),
    (10, 93110, 94110),
)
DUAL_PHASE32_ITERATION_SEEDS: tuple[tuple[int, int, int], ...] = (
    (11, 93111, 94111),
    (12, 93112, 94112),
)


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="dual_psro_continuation.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--psro-root",
            str(DEFAULT_DEBUG_ROOT / "dual_psro"),
            "--audit-root",
            str(DEFAULT_DEBUG_ROOT / "dual_psro_final_audit"),
            "--output",
            str(DEFAULT_DEBUG_ROOT / "dual_psro_continuation"),
        )
    return (
        "--canonical",
        "--stage",
        "phase32",
        "--device",
        DEVICE,
    )


def import_dual_empirical_game(
    payoff_record: Mapping[str, object],
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
) -> tuple[DualEmpiricalGame, str]:
    """无损导入冻结的历史经验支付矩阵，严格校验行列顺序、形状与有限性。"""

    jammer_ids = tuple(str(v) for v in payoff_record.get("jammer_ids", ()))  # type: ignore[union-attr]
    radar_ids = tuple(str(v) for v in payoff_record.get("radar_ids", ()))  # type: ignore[union-attr]
    if jammer_ids != jammer_population.ids:
        raise ValueError("historical jammer payoff order does not match population")
    if radar_ids != radar_population.ids:
        raise ValueError("historical radar payoff order does not match population")

    matrix = np.asarray(payoff_record.get("matrix"), dtype=np.float64)
    expected_shape = (len(jammer_population), len(radar_population))
    if matrix.shape != expected_shape:
        raise ValueError("historical payoff matrix shape mismatch")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("historical payoff matrix contains non-finite values")

    game = DualEmpiricalGame()
    for i, jammer_id in enumerate(jammer_population.ids):
        for j, radar_id in enumerate(radar_population.ids):
            game.set_payoff(jammer_id, radar_id, float(matrix[i, j]))
    return game, canonical_digest(dict(payoff_record))


def _promote_jammer_probe(
    *,
    audit_root: Path,
    source_solution_record: dict[str, object],
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    checkpoints: dict[str, str],
    game: DualEmpiricalGame,
    inherited_matrix: np.ndarray,
    checkpoint_dir: Path,
    output: Path,
    meta_game_seeds: Sequence[int] | range,
    device: torch.device,
    promoted_policy_id: str = PROMOTED_JAMMER_ID,
    source_policy_id: str = PROMOTED_SOURCE_ID,
) -> dict[str, object]:
    """将冻结审计产出的强干扰机探针无损晋升为正式种群成员。"""

    source_probe_path = audit_root / "checkpoints" / f"{source_policy_id}.pt"
    if not source_probe_path.is_file():
        raise FileNotFoundError(source_probe_path)

    source_sha = file_sha256(source_probe_path)
    source_probe = frozen_dual_policy_from_checkpoint(
        source_probe_path, policy_id=source_policy_id, role="jammer", device=device
    )
    promoted_path = checkpoint_dir / f"{promoted_policy_id}.pt"
    shutil.copyfile(source_probe_path, promoted_path)
    promoted_sha = file_sha256(promoted_path)
    if promoted_sha != source_sha:
        raise RuntimeError(
            f"promoted {promoted_policy_id} checkpoint bytes differ from source"
        )

    promoted = frozen_dual_policy_from_checkpoint(
        promoted_path, policy_id=promoted_policy_id, role="jammer", device=device
    )
    if promoted.checksum() != source_probe.checksum():
        raise RuntimeError(
            f"promoted {promoted_policy_id} model checksum differs from source"
        )

    jammer_population.add(promoted)  # type: ignore[arg-type]
    checkpoints[promoted_policy_id] = str(promoted_path)

    new_cells = game.complete(jammer_population, radar_population, meta_game_seeds)
    if new_cells != len(radar_population):
        raise RuntimeError(
            f"promotion should evaluate only the new {promoted_policy_id} row"
        )
    if not np.array_equal(
        inherited_matrix,
        game.matrix(jammer_population, radar_population)[:-1, :],
    ):
        raise RuntimeError("historical 2v1 payoff cells changed during promotion")

    post_solution = solve_zero_sum_game(
        game.matrix(jammer_population, radar_population)
    )
    promotion_record = {
        "source_policy_id": source_policy_id,
        "promoted_policy_id": promoted_policy_id,
        "source_checkpoint": str(source_probe_path),
        "promoted_checkpoint": str(promoted_path),
        "source_checkpoint_sha256": source_sha,
        "promoted_checkpoint_sha256": promoted_sha,
        "model_checksum": promoted.checksum(),
        "new_payoff_cells": int(new_cells),
        "historical_payoff_unchanged": True,
        "pre_promotion_solution": source_solution_record,
        "post_promotion_solution": solution_record(
            post_solution, jammer_population, radar_population
        ),
        "post_promotion_payoff": dual_payoff_snapshot(
            game, jammer_population, radar_population
        ),
    }
    write_json(output / "promotion.json", promotion_record, sort_keys=True)
    return promotion_record


def run_dual_psro_continuation(
    *,
    psro_root: str | Path,
    audit_root: str | Path,
    output_dir: str | Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
    iteration_seeds: Sequence[tuple[int, int, int]] = DUAL_CONTINUATION_ITERATION_SEEDS,
    meta_game_seeds: Sequence[int] | range = range(
        DUAL_META_GAME_START, DUAL_META_GAME_STOP
    ),
    full_report_seeds: Sequence[int] | range = range(
        DUAL_FULL_GAME_VAL_START, DUAL_FULL_GAME_VAL_STOP
    ),
    promoted_policy_id: str = PROMOTED_JAMMER_ID,
    source_policy_id: str = PROMOTED_SOURCE_ID,
    recompute_payoff: bool = False,
) -> dict[str, object]:
    """执行 2v1 MAPPO-PSRO 有界续训，支持强探针接续晋升与高精度支付矩阵重估。"""

    runtime = runtime or DualSelfPlayRuntime(total_steps=CONTINUATION_TOTAL_STEPS)
    psro_path = Path(psro_root).resolve()
    audit_path = Path(audit_root).resolve()
    output = Path(output_dir).resolve()
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    source_manifest = json.loads(
        (psro_path / "manifest.json").read_text(encoding="utf-8")
    )
    jammer_population, radar_population = _load_dual_population(
        psro_path, source_manifest, device=device
    )

    # 统一将历史已有策略路径解析为当前平台可读的绝对路径，确保新输出目录可独立被审计脚本加载
    checkpoints: dict[str, str] = {}
    source_ckpt_map = {
        str(k): str(v) for k, v in dict(source_manifest.get("checkpoints", {})).items()
    }
    for policy_id in tuple(jammer_population.ids) + tuple(radar_population.ids):
        if policy_id == "R0:NORMAL":
            continue
        checkpoints[policy_id] = str(
            _resolve_checkpoint_path(psro_path, policy_id, source_ckpt_map)
        )

    if recompute_payoff:
        print(
            f"[DUAL-PSRO-CONT] recomputing {len(jammer_population)}x{len(radar_population)} "
            f"payoff matrix on {len(list(meta_game_seeds))} episodes...",
            flush=True,
        )
        game = DualEmpiricalGame()
        game.complete(jammer_population, radar_population, meta_game_seeds)
        inherited_matrix = game.matrix(jammer_population, radar_population).copy()
        recomputed_sol = solve_zero_sum_game(inherited_matrix)
        pre_promotion_record = solution_record(
            recomputed_sol, jammer_population, radar_population
        )
        payoff_digest = canonical_digest(
            dual_payoff_snapshot(game, jammer_population, radar_population)
        )
    else:
        game, payoff_digest = import_dual_empirical_game(
            dict(source_manifest["final_payoff"]), jammer_population, radar_population
        )
        inherited_matrix = game.matrix(jammer_population, radar_population).copy()
        pre_promotion_record = dict(source_manifest["final_solution"])

    promotion_record = _promote_jammer_probe(
        audit_root=audit_path,
        source_solution_record=pre_promotion_record,
        jammer_population=jammer_population,
        radar_population=radar_population,
        checkpoints=checkpoints,
        game=game,
        inherited_matrix=inherited_matrix,
        checkpoint_dir=checkpoint_dir,
        output=output,
        meta_game_seeds=meta_game_seeds,
        device=device,
        promoted_policy_id=promoted_policy_id,
        source_policy_id=source_policy_id,
    )
    print(
        f"[DUAL-PSRO-CONT] promoted {source_policy_id} -> {promoted_policy_id}: "
        f"v* {pre_promotion_record['value']:.6f} -> "
        f"{promotion_record['post_promotion_solution']['value']:.6f}",
        flush=True,
    )

    iteration_records: list[dict[str, object]] = []
    for iteration_index, jammer_seed, radar_seed in iteration_seeds:
        pre_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        jammer_meta = strategy_from_solution(
            jammer_population, pre_solution.row_strategy
        )
        radar_meta = strategy_from_solution(
            radar_population, pre_solution.column_strategy
        )
        common_pre_digest = hashlib.sha256(
            (jammer_meta.digest() + radar_meta.digest()).encode("ascii")
        ).hexdigest()

        jammer_id = f"PJ{iteration_index}"
        radar_id = f"PR{iteration_index}"
        jammer_agent, jammer_path, jammer_metadata, _ = train_dual_br_against_meta(
            role="jammer",
            policy_id=jammer_id,
            algorithm_seed=int(jammer_seed),
            opponent_population=radar_population,
            opponent_strategy=radar_meta,
            checkpoint_path=checkpoint_dir / f"{jammer_id}.pt",
            device=device,
            runtime=runtime,
        )
        radar_agent, radar_path, radar_metadata, _ = train_dual_br_against_meta(
            role="radar",
            policy_id=radar_id,
            algorithm_seed=int(radar_seed),
            opponent_population=jammer_population,
            opponent_strategy=jammer_meta,
            checkpoint_path=checkpoint_dir / f"{radar_id}.pt",
            device=device,
            runtime=runtime,
        )
        assert isinstance(jammer_agent, DualMAPPOAgent)
        assert isinstance(radar_agent, PPOAgent)
        jammer_metadata["pre_expansion_solution_digest"] = common_pre_digest
        radar_metadata["pre_expansion_solution_digest"] = common_pre_digest

        jammer_population.add(
            FrozenDualMAPPOPolicy(  # type: ignore[arg-type]
                jammer_id,
                jammer_agent,
                resource_capacity=runtime.resource_capacity,
            )
        )
        radar_population.add(
            FrozenDualRadarPPOPolicy(  # type: ignore[arg-type]
                radar_id,
                radar_agent,
                resource_capacity=runtime.resource_capacity,
            )
        )
        checkpoints[jammer_id] = str(jammer_path)
        checkpoints[radar_id] = str(radar_path)

        new_cells = game.complete(
            jammer_population, radar_population, meta_game_seeds
        )
        post_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        record = {
            "iteration": int(iteration_index),
            "jammer_policy": jammer_id,
            "radar_policy": radar_id,
            "jammer_seed": int(jammer_seed),
            "radar_seed": int(radar_seed),
            "pre_expansion_solution_digest": common_pre_digest,
            "pre_solution": solution_record(
                pre_solution,
                PolicyPopulationView(jammer_population, exclude_last=1),
                PolicyPopulationView(radar_population, exclude_last=1),
            ),
            "jammer_br_metadata": jammer_metadata,
            "radar_br_metadata": radar_metadata,
            "new_payoff_cells": int(new_cells),
            "post_solution": solution_record(
                post_solution, jammer_population, radar_population
            ),
            "post_payoff": dual_payoff_snapshot(
                game, jammer_population, radar_population
            ),
        }
        iteration_records.append(record)
        write_json(
            output / f"iteration_{iteration_index}.json", record, sort_keys=True
        )

    final_solution = solve_zero_sum_game(
        game.matrix(jammer_population, radar_population)
    )
    final_jammer_meta = strategy_from_solution(
        jammer_population, final_solution.row_strategy
    )
    final_radar_meta = strategy_from_solution(
        radar_population, final_solution.column_strategy
    )

    full_crossplay = dual_population_crossplay(
        jammer_population=jammer_population,
        radar_population=radar_population,
        episode_seeds=full_report_seeds,
    )
    full_meta_summary = evaluate_dual_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=final_jammer_meta,
        radar_population=radar_population,
        radar_strategy=final_radar_meta,
        episode_seeds=full_report_seeds,
    )
    cooperation_analysis = {
        "restricted_game_value": float(final_solution.value),
        "jammer_support_size": int(final_solution.row_support_size),
        "radar_support_size": int(final_solution.column_support_size),
        "jammer_meta": final_jammer_meta.as_dict(),
        "radar_meta": final_radar_meta.as_dict(),
        "nash_mixture_summary": dual_summary_dict(full_meta_summary),
    }

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "psro_source_root": str(psro_path),
        "audit_source_root": str(audit_path),
        "inherited_payoff_digest": payoff_digest,
        "meta_game_episode_count": len(list(meta_game_seeds)),
        "recomputed_payoff": bool(recompute_payoff),
        "runtime": asdict(runtime),
        "promotion": promotion_record,
        "final_population": {
            "jammer": list(jammer_population.ids),
            "radar": list(radar_population.ids),
        },
        "checkpoints": checkpoints,
        "iterations": iteration_records,
        "final_solution": solution_record(
            final_solution, jammer_population, radar_population
        ),
        "final_payoff": dual_payoff_snapshot(
            game, jammer_population, radar_population
        ),
        "cooperation_analysis": cooperation_analysis,
        "full_game_val_meta_summary": dual_summary_dict(full_meta_summary),
        "full_game_val_crossplay": full_crossplay,
    }
    write_json(output / "manifest.json", manifest, sort_keys=True)
    write_json(
        output / "cooperation_analysis.json", cooperation_analysis, sort_keys=True
    )
    write_json(output / "final_nash.json", manifest["final_solution"], sort_keys=True)
    write_dual_crossplay_csv(
        output / "full_game_val_crossplay.csv", full_crossplay
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="dual_psro_continuation.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="2v1 MAPPO-PSRO 强探针晋升与有界续训运行器。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("phase31", "phase32"),
        default="phase32",
        help="phase31: 从 8 轮 psro 晋升 J_EXT1 续训第 9-10 轮；phase32: 从 continuation 晋升 J_EXT2 + 1000 回合矩阵 + 100k 步续训第 11-12 轮。",
    )
    parser.add_argument("--psro-root", type=Path, default=None)
    parser.add_argument("--audit-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    device = torch.device(args.device)

    if args.smoke:
        psro_root = args.psro_root or (DEFAULT_DEBUG_ROOT / "dual_psro")
        audit_root = args.audit_root or (DEFAULT_DEBUG_ROOT / "dual_psro_final_audit")
        output = args.output or (DEFAULT_DEBUG_ROOT / "dual_psro_continuation")
        output.mkdir(parents=True, exist_ok=True)
        runtime = DualSelfPlayRuntime(
            total_steps=64,
            rollout_steps=32,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=1,
            minibatch_size=16,
        )
        manifest = run_dual_psro_continuation(
            psro_root=psro_root,
            audit_root=audit_root,
            output_dir=output,
            device=device,
            runtime=runtime,
            iteration_seeds=DUAL_CONTINUATION_ITERATION_SEEDS[:1],
            meta_game_seeds=range(2_100_200, 2_100_202),
            full_report_seeds=range(2_100_600, 2_100_602),
        )
        print(
            "[DUAL-PSRO-CONT] smoke complete "
            f"value={float(manifest['final_solution']['value']):.6f}",
            flush=True,
        )
        return

    if args.stage == "phase31":
        psro_root = args.psro_root or Path(
            "local_runs/formal/dual_radar_game/phase3_source/psro"
        )
        audit_root = args.audit_root or Path(
            "local_runs/formal/dual_radar_game/final_closure_audit"
        )
        output = args.output or Path("local_runs/formal/dual_radar_game/continuation")
        output.mkdir(parents=True, exist_ok=True)
        manifest = run_dual_psro_continuation(
            psro_root=psro_root,
            audit_root=audit_root,
            output_dir=output,
            device=device,
            runtime=DualSelfPlayRuntime(total_steps=CONTINUATION_TOTAL_STEPS),
            iteration_seeds=DUAL_CONTINUATION_ITERATION_SEEDS,
            promoted_policy_id=PROMOTED_JAMMER_ID,
            recompute_payoff=False,
        )
    else:
        psro_root = args.psro_root or Path(
            "local_runs/formal/dual_radar_game/continuation"
        )
        audit_root = args.audit_root or Path(
            "local_runs/formal/dual_radar_game/continuation_closure_audit"
        )
        output = args.output or Path(
            "local_runs/formal/dual_radar_game/continuation_v2"
        )
        output.mkdir(parents=True, exist_ok=True)
        manifest = run_dual_psro_continuation(
            psro_root=psro_root,
            audit_root=audit_root,
            output_dir=output,
            device=device,
            runtime=DualSelfPlayRuntime(total_steps=PHASE32_TOTAL_STEPS),
            iteration_seeds=DUAL_PHASE32_ITERATION_SEEDS,
            meta_game_seeds=range(
                DUAL_META_GAME_1000_START, DUAL_META_GAME_1000_STOP
            ),
            promoted_policy_id=PHASE32_PROMOTED_JAMMER_ID,
            recompute_payoff=True,
        )

    print(
        "[DUAL-PSRO-CONT] complete "
        f"stage={args.stage} "
        f"value={float(manifest['final_solution']['value']):.6f} "
        f"hetero_rate={float(manifest['cooperation_analysis']['nash_mixture_summary']['heterogeneous_active_rate']):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

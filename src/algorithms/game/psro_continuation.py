"""第7章 Phase-3.1 有界 PSRO 续训模块（晋升强探针 + 2 轮扩充 + 新鲜探针闭合验证）。

不改动博弈环境或 PPO 核心：加载冻结的 Phase-3 产物，精确导入历史经验支付矩阵，
将 Phase-3 发现的强雷达探针 ``R_PROBE`` 字节无损晋升为正式成员 ``R_EXT1``，
再执行两轮 PSRO 扩充并由全新未曝光种子审计双边可利用度是否闭合。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试）：
    python src/algorithms/game/psro_continuation.py
正式运行：
    python src/algorithms/game/psro_continuation.py --canonical --phase3-source-root <dir> --device cuda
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

from radar_jamming_env import FlatObservationWrapper, SingleRadarGameEnv

from algorithms.agents.ppo import PPOAgent
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import (
    canonical_digest,
    write_crossplay_csv,
    write_json,
)
from algorithms.game.population import (
    EmpiricalGame,
    MetaStrategy,
    PolicyPopulation,
    PolicyPopulationView,
    evaluate_candidate_against_meta,
    evaluate_meta_mixture,
    payoff_snapshot,
    population_crossplay,
    solution_record,
    strategy_from_solution,
)
from algorithms.game.psro import (
    FULL_GAME_VAL_START,
    FULL_GAME_VAL_STOP,
    META_GAME_START,
    META_GAME_STOP,
    train_best_response_against_meta,
)
from algorithms.game.selfplay import (
    FixedNormalRadarPolicy,
    FrozenPPOPolicy,
    SelfPlayRuntime,
    action_dim,
    checkpoint_sha256,
    frozen_policy_from_checkpoint,
    save_selfplay_checkpoint,
    seed_selfplay,
    selfplay_ppo_config,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试）| "formal"（正式 Phase-3.1 受限续训）
DEVICE = "cpu"      # "cpu" | "cuda"
# ==============================================================================


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="psro_continuation.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "psro_continuation"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--phase3-source-root",
        "local_runs/formal/single_radar_game/phase3_source",
        "--output",
        "local_runs/formal/single_radar_game/continuation",
    )

PROTOCOL_ID = "single_radar_psro_continuation_v0.1"
PHASE3_SOURCE_RUN_ID = 33301656934
PHASE3_SOURCE_COMMIT = "d2ac4b4976738f1f8da8a9ff612074fbc5502589"
PHASE3_SOURCE_ARTIFACT_ID = 9729362189
PHASE3_SOURCE_ARTIFACT_NAME = (
    "single-radar-psro-canonical-v0.1-"
    "d2ac4b4976738f1f8da8a9ff612074fbc5502589"
)
PHASE3_SOURCE_ARTIFACT_DIGEST = (
    "sha256:ead189aff1b3b81d69efffb34b8d065600047db71eb8d34e5c46eb400a4e6ce7"
)

EXPECTED_SOURCE_JAMMERS = ("J1", "J2", "J3", "PJ1", "PJ2", "PJ3")
EXPECTED_SOURCE_RADARS = (
    "R0:NORMAL",
    "R1",
    "R2",
    "R3",
    "PR1",
    "PR2",
    "PR3",
)
PROMOTED_RADAR_ID = "R_EXT1"
PROMOTED_SOURCE_ID = "R_PROBE"

# Phase-3.1 预冻结的两轮续训编号与种子：(轮次, 干扰机BR种子, 雷达BR种子)
CONTINUATION_ITERATION_SEEDS: tuple[tuple[int, int, int], ...] = (
    (4, 73104, 74104),
    (5, 73105, 74105),
)
JAMMER_PROBE2_SEED = 73998
RADAR_PROBE2_SEED = 74998

OLD_PHASE3_PROBE_AUDIT_START = 1_100_400
OLD_PHASE3_PROBE_AUDIT_STOP = 1_100_600
FRESH_PROBE_AUDIT_START = 1_100_600
FRESH_PROBE_AUDIT_STOP = 1_100_800
GAME_FINAL_A_START = 1_200_000
HISTORICAL_FINAL_C_START = 900_000

CLOSURE_TOTAL_TARGET = 0.20
CLOSURE_SIDE_TARGET = 0.15


def _source_checkpoint_path(source_root: Path, policy_id: str) -> Path:
    """根据策略 ID 定位其在冻结 Phase-3 产物目录中的 checkpoint 路径。"""

    if policy_id in {"J1", "J2", "J3", "R1", "R2", "R3"}:
        return source_root / "phase2_source" / "checkpoints" / f"{policy_id}.pt"
    return source_root / "psro" / "checkpoints" / f"{policy_id}.pt"


def _validate_source_manifest(manifest: Mapping[str, object]) -> None:
    """校验源 Phase-3 清单的种群顺序且确认从未开启 Game-Final-A 或历史 Final-C。"""

    final_population = dict(manifest.get("final_population", {}))
    if tuple(final_population.get("jammer", ())) != EXPECTED_SOURCE_JAMMERS:
        raise ValueError("unexpected Phase-3 jammer population/order")
    if tuple(final_population.get("radar", ())) != EXPECTED_SOURCE_RADARS:
        raise ValueError("unexpected Phase-3 radar population/order")
    if bool(manifest.get("game_final_a_opened", True)):
        raise ValueError("Phase-3 source indicates Game-Final-A was opened")
    if bool(manifest.get("historical_final_c_used", True)):
        raise ValueError("Phase-3 source indicates historical Final-C was used")


def _load_source_populations(
    source_root: Path,
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation, dict[str, str]]:
    """加载冻结 Phase-3 产出的 6 个干扰机策略与 7 个雷达策略种群。"""

    jammer = PolicyPopulation("jammer")
    radar = PolicyPopulation("radar")
    checkpoints: dict[str, str] = {}

    for policy_id in EXPECTED_SOURCE_JAMMERS:
        path = _source_checkpoint_path(source_root, policy_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        jammer.add(
            frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="jammer", device=device
            )
        )
        checkpoints[policy_id] = str(path)

    radar.add(FixedNormalRadarPolicy())
    for policy_id in EXPECTED_SOURCE_RADARS[1:]:
        path = _source_checkpoint_path(source_root, policy_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        radar.add(
            frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="radar", device=device
            )
        )
        checkpoints[policy_id] = str(path)

    return jammer, radar, checkpoints


def import_empirical_game(
    payoff_record: Mapping[str, object],
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
) -> tuple[EmpiricalGame, str]:
    """无损导入历史经验支付矩阵，并严格核验行列 ID 顺序、形状与有限性。"""

    jammer_ids = tuple(str(value) for value in payoff_record.get("jammer_ids", ()))
    radar_ids = tuple(str(value) for value in payoff_record.get("radar_ids", ()))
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

    game = EmpiricalGame()
    for i, jammer_id in enumerate(jammer_population.ids):
        for j, radar_id in enumerate(radar_population.ids):
            game.set_payoff(jammer_id, radar_id, float(matrix[i, j]))
    return game, canonical_digest(dict(payoff_record))


def _solution_digest(jammer_meta: MetaStrategy, radar_meta: MetaStrategy) -> str:
    """合并双方元策略摘要生成当轮受限博弈解的唯一指纹。"""

    return hashlib.sha256(
        (jammer_meta.digest() + radar_meta.digest()).encode("ascii")
    ).hexdigest()


def _resave_continuation_checkpoint(
    path: Path,
    *,
    agent,
    metadata: dict[str, object],
    phase31_policy_id: str,
    source_stage: str,
) -> dict[str, object]:
    """为续训阶段产出的最优响应 checkpoint 附加 Phase-3.1 溯源标签并重新落盘。"""

    metadata = dict(metadata)
    metadata["phase31_protocol_id"] = PROTOCOL_ID
    metadata["phase31_policy_id"] = phase31_policy_id
    metadata["phase31_source_stage"] = source_stage
    save_selfplay_checkpoint(path, agent=agent, metadata=metadata)
    return metadata


def _train_continuation_br(
    *,
    role: str,
    policy_id: str,
    algorithm_seed: int,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    checkpoint_path: Path,
    device: torch.device,
    runtime: SelfPlayRuntime,
    source_stage: str,
):
    """训练续训阶段或外部探针的 PPO 近似最优响应并写入 Phase-3.1 元数据。"""

    agent, selected_path, metadata, logs = train_best_response_against_meta(
        role=role,
        policy_id=policy_id,
        algorithm_seed=algorithm_seed,
        opponent_population=opponent_population,
        opponent_strategy=opponent_strategy,
        checkpoint_path=checkpoint_path,
        device=device,
        runtime=runtime,
    )
    metadata = _resave_continuation_checkpoint(
        Path(selected_path),
        agent=agent,
        metadata=metadata,
        phase31_policy_id=policy_id,
        source_stage=source_stage,
    )
    return agent, Path(selected_path), metadata, logs


def _pure_worst_case(
    rows: Sequence[Mapping[str, object]],
    jammer_ids: Sequence[str],
) -> dict[str, dict[str, object]]:
    """计算每个纯干扰机策略在全雷达种群下的最坏收益及对应克星雷达 ID。"""

    result: dict[str, dict[str, object]] = {}
    for jammer_id in jammer_ids:
        candidates = [row for row in rows if str(row["jammer"]) == jammer_id]
        if not candidates:
            raise ValueError(f"missing full-report rows for {jammer_id}")
        worst = min(candidates, key=lambda row: float(row["jammer_mean_return"]))
        result[jammer_id] = {
            "worst_case_jammer_mean_return": float(worst["jammer_mean_return"]),
            "worst_case_radar": str(worst["radar"]),
        }
    return result


def _promote_phase3_probe(
    *,
    source_root: Path,
    source_manifest: Mapping[str, object],
    source_solution_record: dict[str, object],
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    checkpoints: dict[str, str],
    game: EmpiricalGame,
    inherited_matrix: np.ndarray,
    checkpoint_dir: Path,
    output: Path,
    meta_game_seeds: Sequence[int] | range,
    device: torch.device,
) -> dict[str, object]:
    """将冻结的 Phase-3 外部雷达探针 ``R_PROBE`` 按字节一致方式晋升为种群成员 ``R_EXT1``。"""

    source_probe_path = source_root / "psro" / "checkpoints" / "R_PROBE.pt"
    if not source_probe_path.is_file():
        raise FileNotFoundError(source_probe_path)
    source_probe_sha = checkpoint_sha256(source_probe_path)
    source_probe = frozen_policy_from_checkpoint(
        source_probe_path,
        policy_id=PROMOTED_SOURCE_ID,
        role="radar",
        device=device,
    )
    promoted_path = checkpoint_dir / f"{PROMOTED_RADAR_ID}.pt"
    shutil.copyfile(source_probe_path, promoted_path)
    promoted_sha = checkpoint_sha256(promoted_path)
    if promoted_sha != source_probe_sha:
        raise RuntimeError("promoted R_EXT1 checkpoint bytes differ from source R_PROBE")
    promoted = frozen_policy_from_checkpoint(
        promoted_path,
        policy_id=PROMOTED_RADAR_ID,
        role="radar",
        device=device,
    )
    if promoted.checksum() != source_probe.checksum():
        raise RuntimeError("promoted R_EXT1 model checksum differs from source R_PROBE")
    radar_population.add(promoted)
    checkpoints[PROMOTED_RADAR_ID] = str(promoted_path)

    # 仅补充评估新增的 R_EXT1 支付列，并断言历史 Phase-3 支付单元字节级不变
    promotion_new_cells = game.complete(
        jammer_population, radar_population, meta_game_seeds
    )
    if promotion_new_cells != len(jammer_population):
        raise RuntimeError("promotion should evaluate only the new R_EXT1 payoff column")
    if not np.array_equal(
        inherited_matrix,
        game.matrix(jammer_population, radar_population)[:, :-1],
    ):
        raise RuntimeError("historical Phase-3 payoff cells changed during promotion")

    promoted_solution = solve_zero_sum_game(
        game.matrix(jammer_population, radar_population)
    )
    promotion_record = {
        "source_policy_id": PROMOTED_SOURCE_ID,
        "promoted_policy_id": PROMOTED_RADAR_ID,
        "source_checkpoint": str(source_probe_path),
        "promoted_checkpoint": str(promoted_path),
        "source_checkpoint_sha256": source_probe_sha,
        "promoted_checkpoint_sha256": promoted_sha,
        "model_checksum": promoted.checksum(),
        "source_probe_metadata": dict(source_manifest.get("probe_metadata", {})).get(
            "R_PROBE", {}
        ),
        "new_payoff_cells": int(promotion_new_cells),
        "historical_payoff_unchanged": True,
        "pre_promotion_solution": source_solution_record,
        "post_promotion_solution": solution_record(
            promoted_solution, jammer_population, radar_population
        ),
        "post_promotion_payoff": payoff_snapshot(
            game, jammer_population, radar_population
        ),
    }
    write_json(output / "promotion.json", promotion_record, sort_keys=True)
    return promotion_record


def _audit_continuation_probes(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    final_jammer_meta: MetaStrategy,
    final_radar_meta: MetaStrategy,
    final_value: float,
    checkpoint_dir: Path,
    device: torch.device,
    runtime: SelfPlayRuntime,
    fresh_probe_audit_seeds: Sequence[int] | range,
) -> tuple[dict[str, str], dict[str, dict[str, object]], dict[str, object]]:
    """训练全新的第二轮外部探针 ``J_PROBE2`` / ``R_PROBE2``，并在独立种子分区上审计收口达标情况。"""

    probe_jammer_agent, probe_jammer_path, probe_jammer_metadata, _ = (
        _train_continuation_br(
            role="jammer",
            policy_id="J_PROBE2",
            algorithm_seed=JAMMER_PROBE2_SEED,
            opponent_population=radar_population,
            opponent_strategy=final_radar_meta,
            checkpoint_path=checkpoint_dir / "J_PROBE2.pt",
            device=device,
            runtime=runtime,
            source_stage="fresh_external_probe",
        )
    )
    probe_radar_agent, probe_radar_path, probe_radar_metadata, _ = (
        _train_continuation_br(
            role="radar",
            policy_id="R_PROBE2",
            algorithm_seed=RADAR_PROBE2_SEED,
            opponent_population=jammer_population,
            opponent_strategy=final_jammer_meta,
            checkpoint_path=checkpoint_dir / "R_PROBE2.pt",
            device=device,
            runtime=runtime,
            source_stage="fresh_external_probe",
        )
    )
    probe_jammer = FrozenPPOPolicy("J_PROBE2", "jammer", probe_jammer_agent)
    probe_radar = FrozenPPOPolicy("R_PROBE2", "radar", probe_radar_agent)

    jammer_probe_eval = evaluate_candidate_against_meta(
        role="jammer",
        candidate=probe_jammer,
        opponent_population=radar_population,
        opponent_strategy=final_radar_meta,
        episode_seeds=fresh_probe_audit_seeds,
        mixture_seed=JAMMER_PROBE2_SEED + 920_000,
    )
    radar_probe_eval = evaluate_candidate_against_meta(
        role="radar",
        candidate=probe_radar,
        opponent_population=jammer_population,
        opponent_strategy=final_jammer_meta,
        episode_seeds=fresh_probe_audit_seeds,
        mixture_seed=RADAR_PROBE2_SEED + 920_000,
    )
    epsilon_j = max(0.0, jammer_probe_eval.jammer_mean_return - final_value)
    epsilon_r = max(0.0, final_value - radar_probe_eval.jammer_mean_return)
    epsilon_total = epsilon_j + epsilon_r
    exploitability = {
        "epsilon_jammer": float(epsilon_j),
        "epsilon_radar": float(epsilon_r),
        "epsilon_total": float(epsilon_total),
        "restricted_game_value": float(final_value),
        "jammer_probe2_vs_radar_meta": asdict(jammer_probe_eval),
        "jammer_meta_vs_radar_probe2": asdict(radar_probe_eval),
        "fresh_probe_audit_seed_start": FRESH_PROBE_AUDIT_START,
        "fresh_probe_audit_seed_stop": FRESH_PROBE_AUDIT_STOP,
        "old_phase3_probe_audit_reused": False,
        "probe_policies_added_to_population": False,
        "closure_target": {
            "epsilon_total_max": CLOSURE_TOTAL_TARGET,
            "side_epsilon_max": CLOSURE_SIDE_TARGET,
        },
        "closure_target_met": bool(
            epsilon_total <= CLOSURE_TOTAL_TARGET
            and epsilon_j <= CLOSURE_SIDE_TARGET
            and epsilon_r <= CLOSURE_SIDE_TARGET
        ),
    }
    return (
        {"J_PROBE2": str(probe_jammer_path), "R_PROBE2": str(probe_radar_path)},
        {"J_PROBE2": probe_jammer_metadata, "R_PROBE2": probe_radar_metadata},
        exploitability,
    )


def run_psro_continuation(
    *,
    phase3_source_root: str | Path,
    output_dir: str | Path,
    device: torch.device,
    runtime: SelfPlayRuntime | None = None,
    iteration_seeds: Sequence[tuple[int, int, int]] = CONTINUATION_ITERATION_SEEDS,
    meta_game_seeds: Sequence[int] | range = range(META_GAME_START, META_GAME_STOP),
    fresh_probe_audit_seeds: Sequence[int] | range = range(
        FRESH_PROBE_AUDIT_START, FRESH_PROBE_AUDIT_STOP
    ),
    full_report_seeds: Sequence[int] | range = range(
        FULL_GAME_VAL_START, FULL_GAME_VAL_STOP
    ),
) -> dict[str, object]:
    """执行 Phase-3.1 受限续训：晋升 Phase-3 雷达探针、运行受限迭代并审计全新外部探针。"""

    # 第 1 步：加载冻结的 Phase-3 策略种群并严格校验继承的经验支付矩阵
    runtime = runtime or SelfPlayRuntime()
    source_root = Path(phase3_source_root)
    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    source_manifest_path = source_root / "psro" / "manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(source_manifest_path)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    _validate_source_manifest(source_manifest)

    jammer_population, radar_population, checkpoints = _load_source_populations(
        source_root, device=device
    )
    source_population_checksums = {
        "jammer": jammer_population.checksums(),
        "radar": radar_population.checksums(),
    }

    payoff_record = dict(source_manifest["final_payoff"])
    game, inherited_payoff_digest = import_empirical_game(
        payoff_record, jammer_population, radar_population
    )
    inherited_matrix = game.matrix(jammer_population, radar_population).copy()
    source_solution = solve_zero_sum_game(inherited_matrix)
    source_value = float(dict(source_manifest["final_solution"])["value"])
    if abs(float(source_solution.value) - source_value) > 1.0e-9:
        raise ValueError("imported Phase-3 payoff does not reproduce source game value")
    source_solution_record = solution_record(
        source_solution, jammer_population, radar_population
    )

    # 第 2 步：将冻结的 Phase-3 雷达外部探针按字节一致方式晋升为种群成员
    promotion_record = _promote_phase3_probe(
        source_root=source_root,
        source_manifest=source_manifest,
        source_solution_record=source_solution_record,
        jammer_population=jammer_population,
        radar_population=radar_population,
        checkpoints=checkpoints,
        game=game,
        inherited_matrix=inherited_matrix,
        checkpoint_dir=checkpoint_dir,
        output=output,
        meta_game_seeds=meta_game_seeds,
        device=device,
    )

    # 第 3 步：执行受限 Phase-3.1 PSRO 续训迭代
    continuation_records: list[dict[str, object]] = []
    for iteration_number, jammer_seed, radar_seed in iteration_seeds:
        game.complete(jammer_population, radar_population, meta_game_seeds)
        pre_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        jammer_meta = strategy_from_solution(
            jammer_population, pre_solution.row_strategy
        )
        radar_meta = strategy_from_solution(
            radar_population, pre_solution.column_strategy
        )
        pre_digest = _solution_digest(jammer_meta, radar_meta)
        population_checksums_before = {
            "jammer": jammer_population.checksums(),
            "radar": radar_population.checksums(),
        }

        jammer_id = f"PJ{int(iteration_number)}"
        radar_id = f"PR{int(iteration_number)}"
        if jammer_id in jammer_population or radar_id in radar_population:
            raise ValueError("continuation policy id already exists in population")

        jammer_agent, jammer_path, jammer_metadata, _ = _train_continuation_br(
            role="jammer",
            policy_id=jammer_id,
            algorithm_seed=int(jammer_seed),
            opponent_population=radar_population,
            opponent_strategy=radar_meta,
            checkpoint_path=checkpoint_dir / f"{jammer_id}.pt",
            device=device,
            runtime=runtime,
            source_stage=f"continuation_iteration_{iteration_number}",
        )
        radar_agent, radar_path, radar_metadata, _ = _train_continuation_br(
            role="radar",
            policy_id=radar_id,
            algorithm_seed=int(radar_seed),
            opponent_population=jammer_population,
            opponent_strategy=jammer_meta,
            checkpoint_path=checkpoint_dir / f"{radar_id}.pt",
            device=device,
            runtime=runtime,
            source_stage=f"continuation_iteration_{iteration_number}",
        )

        population_checksums_after_training = {
            "jammer": jammer_population.checksums(),
            "radar": radar_population.checksums(),
        }
        if population_checksums_after_training != population_checksums_before:
            raise RuntimeError("population changed during same-iteration BR training")

        jammer_metadata["pre_expansion_solution_digest"] = pre_digest
        radar_metadata["pre_expansion_solution_digest"] = pre_digest
        jammer_population.add(FrozenPPOPolicy(jammer_id, "jammer", jammer_agent))
        radar_population.add(FrozenPPOPolicy(radar_id, "radar", radar_agent))
        checkpoints[jammer_id] = str(jammer_path)
        checkpoints[radar_id] = str(radar_path)

        new_cells = game.complete(jammer_population, radar_population, meta_game_seeds)
        post_solution = solve_zero_sum_game(
            game.matrix(jammer_population, radar_population)
        )
        record = {
            "iteration": int(iteration_number),
            "jammer_policy": jammer_id,
            "radar_policy": radar_id,
            "jammer_seed": int(jammer_seed),
            "radar_seed": int(radar_seed),
            "pre_expansion_solution_digest": pre_digest,
            "same_pre_expansion_digest": (
                jammer_metadata["pre_expansion_solution_digest"]
                == radar_metadata["pre_expansion_solution_digest"]
            ),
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
            "post_payoff": payoff_snapshot(
                game, jammer_population, radar_population
            ),
        }
        continuation_records.append(record)
        write_json(
            output / f"continuation_iteration_{int(iteration_number)}.json",
            record,
            sort_keys=True,
        )

    # 第 4 步：求解最终受限博弈均衡、运行全新外部探针并校验历史种群不可变性
    final_matrix = game.matrix(jammer_population, radar_population)
    final_solution = solve_zero_sum_game(final_matrix)
    final_jammer_meta = strategy_from_solution(
        jammer_population, final_solution.row_strategy
    )
    final_radar_meta = strategy_from_solution(
        radar_population, final_solution.column_strategy
    )
    probe_checkpoints, probe_metadata, exploitability = _audit_continuation_probes(
        jammer_population=jammer_population,
        radar_population=radar_population,
        final_jammer_meta=final_jammer_meta,
        final_radar_meta=final_radar_meta,
        final_value=float(final_solution.value),
        checkpoint_dir=checkpoint_dir,
        device=device,
        runtime=runtime,
        fresh_probe_audit_seeds=fresh_probe_audit_seeds,
    )

    full_crossplay = population_crossplay(
        jammer_population=jammer_population,
        radar_population=radar_population,
        episode_seeds=full_report_seeds,
    )
    full_meta_summary = evaluate_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=final_jammer_meta,
        radar_population=radar_population,
        radar_strategy=final_radar_meta,
        episode_seeds=full_report_seeds,
        mixture_seed=99901,
    )
    pure_worst_case = _pure_worst_case(full_crossplay, jammer_population.ids)

    current_population_checksums = {
        "jammer": {
            policy_id: jammer_population[policy_id].checksum()
            for policy_id in EXPECTED_SOURCE_JAMMERS
        },
        "radar": {
            policy_id: radar_population[policy_id].checksum()
            for policy_id in EXPECTED_SOURCE_RADARS
        },
    }
    if current_population_checksums != source_population_checksums:
        raise RuntimeError("source Phase-3 population checkpoint checksum changed")

    # 第 5 步：导出最终续训审计清单与全量交叉对战表
    final_record = {
        "protocol_id": PROTOCOL_ID,
        "source_phase3": {
            "workflow_run_id": PHASE3_SOURCE_RUN_ID,
            "commit": PHASE3_SOURCE_COMMIT,
            "artifact_id": PHASE3_SOURCE_ARTIFACT_ID,
            "artifact_name": PHASE3_SOURCE_ARTIFACT_NAME,
            "artifact_digest": PHASE3_SOURCE_ARTIFACT_DIGEST,
            "source_restricted_value": source_value,
            "source_exploitability": source_manifest.get("exploitability", {}),
            "source_population": source_manifest["final_population"],
            "inherited_payoff_digest": inherited_payoff_digest,
        },
        "runtime": asdict(runtime),
        "promotion": promotion_record,
        "continuation_iterations": continuation_records,
        "final_population": {
            "jammer": list(jammer_population.ids),
            "radar": list(radar_population.ids),
        },
        "checkpoints": checkpoints,
        "probe_checkpoints": probe_checkpoints,
        "probe_metadata": probe_metadata,
        "final_solution": solution_record(
            final_solution, jammer_population, radar_population
        ),
        "final_payoff": payoff_snapshot(
            game, jammer_population, radar_population
        ),
        "exploitability": exploitability,
        "pure_jammer_worst_case": pure_worst_case,
        "full_game_val_meta_summary": asdict(full_meta_summary),
        "full_game_val_crossplay": full_crossplay,
        "game_final_a_opened": False,
        "historical_final_c_used": False,
    }
    write_json(output / "manifest.json", final_record, sort_keys=True)
    write_json(output / "final_nash.json", final_record["final_solution"], sort_keys=True)
    write_json(output / "exploitability.json", exploitability, sort_keys=True)
    write_json(output / "pure_jammer_worst_case.json", pure_worst_case, sort_keys=True)
    write_json(output / "full_game_val_crossplay.json", full_crossplay, sort_keys=True)
    return final_record


def _save_random_policy(
    path: Path,
    *,
    policy_id: str,
    role: str,
    observation_dim: int,
    runtime: SelfPlayRuntime,
    seed: int,
) -> None:
    """仅用于 smoke 测试：生成并保存一个随机初始化的模拟策略 checkpoint。"""

    seed_selfplay(seed)
    agent = PPOAgent(
        observation_dim,
        action_dim(role),
        selfplay_ppo_config(runtime),
        torch.device("cpu"),
    )
    save_selfplay_checkpoint(
        path,
        agent=agent,
        metadata={
            "role": role,
            "policy_id": policy_id,
            "smoke_only": True,
        },
    )


def _make_smoke_phase3_source(root: Path, runtime: SelfPlayRuntime) -> Path:
    """构造最小规模的合成 Phase-3 产物目录，供续训流程 smoke 调试使用。"""

    phase2_dir = root / "phase2_source" / "checkpoints"
    psro_dir = root / "psro" / "checkpoints"
    phase2_dir.mkdir(parents=True, exist_ok=True)
    psro_dir.mkdir(parents=True, exist_ok=True)

    env = FlatObservationWrapper(SingleRadarGameEnv("thesis_mdp"))
    observation_dim = int(np.prod(env.observation_space.shape))
    env.close()

    layout = [
        ("J1", "jammer", phase2_dir),
        ("J2", "jammer", phase2_dir),
        ("J3", "jammer", phase2_dir),
        ("R1", "radar", phase2_dir),
        ("R2", "radar", phase2_dir),
        ("R3", "radar", phase2_dir),
        ("PJ1", "jammer", psro_dir),
        ("PJ2", "jammer", psro_dir),
        ("PJ3", "jammer", psro_dir),
        ("PR1", "radar", psro_dir),
        ("PR2", "radar", psro_dir),
        ("PR3", "radar", psro_dir),
        ("R_PROBE", "radar", psro_dir),
    ]
    for offset, (policy_id, role, directory) in enumerate(layout):
        _save_random_policy(
            directory / f"{policy_id}.pt",
            policy_id=policy_id,
            role=role,
            observation_dim=observation_dim,
            runtime=runtime,
            seed=89100 + offset,
        )

    jammer, radar, _ = _load_source_populations(root, device=torch.device("cpu"))
    game = EmpiricalGame()
    game.complete(jammer, radar, range(1_100_200, 1_100_202))
    solution = solve_zero_sum_game(game.matrix(jammer, radar))
    payoff = {
        "jammer_ids": list(jammer.ids),
        "radar_ids": list(radar.ids),
        "matrix": game.matrix(jammer, radar).tolist(),
    }
    manifest = {
        "final_population": {
            "jammer": list(EXPECTED_SOURCE_JAMMERS),
            "radar": list(EXPECTED_SOURCE_RADARS),
        },
        "final_solution": solution_record(solution, jammer, radar),
        "final_payoff": payoff,
        "probe_metadata": {
            "R_PROBE": {
                "policy_id": "R_PROBE",
                "role": "radar",
                "smoke_only": True,
            }
        },
        "exploitability": {"epsilon_total": 1.0, "smoke_only": True},
        "game_final_a_opened": False,
        "historical_final_c_used": False,
    }
    write_json(root / "psro" / "manifest.json", manifest, sort_keys=True)
    return root


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="psro_continuation.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="第 7 章 Phase-3.1 受限 PPO-PSRO 续训与晋升审计独立运行器。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--phase3-source-root", type=Path)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_DEBUG_ROOT / "psro_continuation"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.smoke:
        runtime = SelfPlayRuntime(
            total_steps=64,
            rollout_steps=32,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=1,
            minibatch_size=16,
        )
        source_root = _make_smoke_phase3_source(
            args.output / "smoke_phase3_source", runtime
        )
        print(f"[CONTINUATION] start iterations=1 device={device}", flush=True)
        manifest = run_psro_continuation(
            phase3_source_root=source_root,
            output_dir=args.output / "continuation",
            device=device,
            runtime=runtime,
            iteration_seeds=CONTINUATION_ITERATION_SEEDS[:1],
            meta_game_seeds=range(1_100_200, 1_100_202),
            fresh_probe_audit_seeds=range(1_100_600, 1_100_602),
            full_report_seeds=range(1_100_800, 1_100_802),
        )
        summary = {
            "status": "ok",
            "promotion_new_payoff_cells": manifest["promotion"]["new_payoff_cells"],
            "promotion_checksum_equal": (
                manifest["promotion"]["source_checkpoint_sha256"]
                == manifest["promotion"]["promoted_checkpoint_sha256"]
            ),
            "final_population": manifest["final_population"],
            "probe_policies_added_to_population": manifest["exploitability"][
                "probe_policies_added_to_population"
            ],
            "old_phase3_probe_audit_reused": manifest["exploitability"][
                "old_phase3_probe_audit_reused"
            ],
            "game_final_a_opened": manifest["game_final_a_opened"],
            "historical_final_c_used": manifest["historical_final_c_used"],
        }
        (args.output / "smoke_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        return

    if args.phase3_source_root is None:
        parser.error("--canonical requires --phase3-source-root")
    print(
        f"[CONTINUATION] start iterations={len(CONTINUATION_ITERATION_SEEDS)} device={device}",
        flush=True,
    )
    manifest = run_psro_continuation(
        phase3_source_root=args.phase3_source_root,
        output_dir=args.output,
        device=device,
    )
    write_crossplay_csv(
        args.output / "full_game_val_crossplay.csv",
        list(manifest["full_game_val_crossplay"]),
    )


if __name__ == "__main__":
    main()

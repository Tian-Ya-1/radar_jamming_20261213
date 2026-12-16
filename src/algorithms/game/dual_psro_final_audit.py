"""拓展研究：2v1 MAPPO-PSRO 冻结种群的最终一次性新鲜闭合审计脚本。

流程说明：
1. 加载冻结目录中的 ``manifest.json``，核验种群检查点完整性并复现纳什均衡解（误差 ``<= 1e-9``）；
2. 使用独立未曝光随机种子（95999 / 96999）分别训练新鲜的外部近似最优响应探针
   ``J_PROBE_FINAL``（``DualMAPPOAgent``）与 ``R_PROBE_FINAL``（``PPOAgent``），不加入种群；
3. 在全新未接触的 1000 回合审计区间（2120000..2120999）评估双边可利用度
   ``ε_J``、``ε_R`` 与 ``ε_total``，并导出纳什均衡协同行为与闭合判定结果。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试）：
    python src/algorithms/game/dual_psro_final_audit.py
正式运行：
    python src/algorithms/game/dual_psro_final_audit.py --canonical --frozen-root <dir> --output <dir> --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.dual_mappo import DualMAPPOAgent
from algorithms.agents.ppo import PPOAgent
from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.budgets import GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_json
from algorithms.game.dual_psro import (
    evaluate_dual_candidate_against_meta,
    evaluate_dual_meta_mixture,
    train_dual_br_against_meta,
)
from algorithms.game.dual_selfplay import (
    DUAL_GAME_FINAL_AUDIT_START,
    DUAL_GAME_FINAL_AUDIT_STOP,
    DualSelfPlayRuntime,
    FixedDualNormalRadarPolicy,
    FrozenDualMAPPOPolicy,
    FrozenDualRadarPPOPolicy,
    dual_summary_dict,
    frozen_dual_policy_from_checkpoint,
)
from algorithms.game.population import MetaStrategy, PolicyPopulation

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke" | "formal"
FROZEN_ROOT = Path("local_runs/formal/dual_radar_game/dual_psro")
OUTPUT_DIR = Path("local_runs/formal/dual_radar_game/final_closure_audit")
PROBE_TOTAL_STEPS = GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS
DEVICE = "cpu"      # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "dual_radar_mappo_psro_final_closure_audit_v0.1"
JAMMER_PROBE_SEED = 95999
RADAR_PROBE_SEED = 96999

SIDE_EPSILON_MAX = 0.15
TOTAL_EPSILON_MAX = 0.20


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="dual_psro_final_audit.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--frozen-root",
            str(DEFAULT_DEBUG_ROOT / "dual_psro"),
            "--output",
            str(DEFAULT_DEBUG_ROOT / "dual_psro_final_audit"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--frozen-root",
        str(FROZEN_ROOT),
        "--output",
        str(OUTPUT_DIR),
    )


def _verify_sha256_manifest(root: Path) -> None:
    manifest_path = root / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        return
    for raw in manifest_path.read_text(encoding="ascii").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        expected, relative = raw.split(" *", 1)
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != expected.lower():
            raise RuntimeError(f"SHA256 mismatch: {relative}")


def _resolve_checkpoint_path(
    frozen_root: Path, policy_id: str, manifest_checkpoints: dict[str, str]
) -> Path:
    recorded = manifest_checkpoints.get(policy_id)
    if recorded:
        recorded_path = Path(recorded)
        if not recorded_path.is_absolute():
            candidate = Path.cwd() / recorded_path
            if candidate.is_file():
                return candidate
        if recorded_path.is_file():
            return recorded_path

    candidates = (
        frozen_root / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "dual_psro" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "dual_selfplay" / "checkpoints" / f"{policy_id}.pt",
        frozen_root / "phase2_source" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "phase2_source" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "phase3_source" / "psro" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "phase3_source" / "phase2_source" / "checkpoints" / f"{policy_id}.pt",
        frozen_root / "smoke_phase2_checkpoints" / f"{policy_id}.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"未找到 2v1 检查点 {policy_id}.pt，已查找: {[str(p) for p in candidates]}"
    )


def _load_dual_population(
    frozen_root: Path,
    manifest: dict[str, object],
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation]:
    final_population = dict(manifest["final_population"])  # type: ignore[arg-type]
    jammer_ids = [str(x) for x in final_population["jammer"]]
    radar_ids = [str(x) for x in final_population["radar"]]
    ckpt_map = {
        str(k): str(v) for k, v in dict(manifest.get("checkpoints", {})).items()  # type: ignore[arg-type]
    }

    jammer = PolicyPopulation("jammer")
    radar = PolicyPopulation("radar")

    for policy_id in jammer_ids:
        path = _resolve_checkpoint_path(frozen_root, policy_id, ckpt_map)
        jammer.add(
            frozen_dual_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="jammer", device=device
            )
        )

    for policy_id in radar_ids:
        if policy_id == "R0:NORMAL":
            radar.add(FixedDualNormalRadarPolicy())  # type: ignore[arg-type]
            continue
        path = _resolve_checkpoint_path(frozen_root, policy_id, ckpt_map)
        radar.add(
            frozen_dual_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="radar", device=device
            )
        )
    return jammer, radar


def run_dual_final_closure_audit(
    *,
    frozen_root: Path,
    output: Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
    audit_seeds: Sequence[int] | range = range(
        DUAL_GAME_FINAL_AUDIT_START, DUAL_GAME_FINAL_AUDIT_STOP
    ),
    jammer_probe_seed: int = JAMMER_PROBE_SEED,
    radar_probe_seed: int = RADAR_PROBE_SEED,
) -> dict[str, object]:
    """执行 2v1 冻结种群的独立双边外部探针可利用度审计。"""

    runtime = runtime or DualSelfPlayRuntime(total_steps=int(PROBE_TOTAL_STEPS))
    frozen_root = frozen_root.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    _verify_sha256_manifest(frozen_root)
    source_manifest = json.loads(
        (frozen_root / "manifest.json").read_text(encoding="utf-8")
    )
    jammer_population, radar_population = _load_dual_population(
        frozen_root, source_manifest, device=device
    )

    payoff = dict(source_manifest["final_payoff"])
    if tuple(str(x) for x in payoff["jammer_ids"]) != jammer_population.ids:
        raise RuntimeError("frozen jammer population/order mismatch")
    if tuple(str(x) for x in payoff["radar_ids"]) != radar_population.ids:
        raise RuntimeError("frozen radar population/order mismatch")

    matrix = np.asarray(payoff["matrix"], dtype=np.float64)
    solution = solve_zero_sum_game(matrix)
    source_value = float(dict(source_manifest["final_solution"])["value"])
    if abs(float(solution.value) - source_value) > 1.0e-9:
        raise RuntimeError("frozen payoff no longer reproduces Nash value")

    jammer_meta = MetaStrategy(
        jammer_population.ids,
        np.asarray(solution.row_strategy, dtype=np.float64),
    )
    radar_meta = MetaStrategy(
        radar_population.ids,
        np.asarray(solution.column_strategy, dtype=np.float64),
    )

    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    jammer_agent, jammer_path, jammer_metadata, _ = train_dual_br_against_meta(
        role="jammer",
        policy_id="J_PROBE_FINAL",
        algorithm_seed=int(jammer_probe_seed),
        opponent_population=radar_population,
        opponent_strategy=radar_meta,
        checkpoint_path=checkpoint_dir / "J_PROBE_FINAL.pt",
        device=device,
        runtime=runtime,
    )
    radar_agent, radar_path, radar_metadata, _ = train_dual_br_against_meta(
        role="radar",
        policy_id="R_PROBE_FINAL",
        algorithm_seed=int(radar_probe_seed),
        opponent_population=jammer_population,
        opponent_strategy=jammer_meta,
        checkpoint_path=checkpoint_dir / "R_PROBE_FINAL.pt",
        device=device,
        runtime=runtime,
    )
    assert isinstance(jammer_agent, DualMAPPOAgent)
    assert isinstance(radar_agent, PPOAgent)

    jammer_probe = FrozenDualMAPPOPolicy(
        "J_PROBE_FINAL",
        jammer_agent,
        resource_capacity=runtime.resource_capacity,
    )
    radar_probe = FrozenDualRadarPPOPolicy(
        "R_PROBE_FINAL",
        radar_agent,
        resource_capacity=runtime.resource_capacity,
    )

    meta_eval = evaluate_dual_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=jammer_meta,
        radar_population=radar_population,
        radar_strategy=radar_meta,
        episode_seeds=audit_seeds,
    )
    jammer_eval = evaluate_dual_candidate_against_meta(
        role="jammer",
        candidate=jammer_probe,
        opponent_population=radar_population,
        opponent_strategy=radar_meta,
        episode_seeds=audit_seeds,
        mixture_seed=int(jammer_probe_seed) + 910_000,
    )
    radar_eval = evaluate_dual_candidate_against_meta(
        role="radar",
        candidate=radar_probe,
        opponent_population=jammer_population,
        opponent_strategy=jammer_meta,
        episode_seeds=audit_seeds,
        mixture_seed=int(radar_probe_seed) + 910_000,
    )

    epsilon_j = max(0.0, jammer_eval.jammer_mean_return - float(solution.value))
    epsilon_r = max(0.0, float(solution.value) - radar_eval.jammer_mean_return)
    epsilon_total = float(epsilon_j + epsilon_r)
    closure_passed = bool(
        epsilon_j <= SIDE_EPSILON_MAX
        and epsilon_r <= SIDE_EPSILON_MAX
        and epsilon_total <= TOTAL_EPSILON_MAX
    )

    report = {
        "protocol_id": PROTOCOL_ID,
        "frozen_root": str(frozen_root),
        "runtime": asdict(runtime),
        "audit_seed_count": len(list(audit_seeds)),
        "restricted_game_value": float(solution.value),
        "jammer_meta": jammer_meta.as_dict(),
        "radar_meta": radar_meta.as_dict(),
        "nash_mixture_audit": dual_summary_dict(meta_eval),
        "jammer_probe_vs_radar_meta": asdict(jammer_eval),
        "jammer_meta_vs_radar_probe": asdict(radar_eval),
        "epsilon_jammer": float(epsilon_j),
        "epsilon_radar": float(epsilon_r),
        "epsilon_total": epsilon_total,
        "closure_thresholds": {
            "side_max": SIDE_EPSILON_MAX,
            "total_max": TOTAL_EPSILON_MAX,
        },
        "closure_passed": closure_passed,
        "probe_checkpoints": {
            "J_PROBE_FINAL": str(jammer_path),
            "R_PROBE_FINAL": str(radar_path),
        },
        "probe_metadata": {
            "J_PROBE_FINAL": jammer_metadata,
            "R_PROBE_FINAL": radar_metadata,
        },
    }
    write_json(output / "final_closure_audit.json", report, sort_keys=True)
    return report


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="dual_psro_final_audit.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="2v1 MAPPO-PSRO 冻结种群独立闭合审计脚本。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--frozen-root", type=Path, default=FROZEN_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jammer-probe-seed", type=int, default=JAMMER_PROBE_SEED)
    parser.add_argument("--radar-probe-seed", type=int, default=RADAR_PROBE_SEED)
    args = parser.parse_args(effective_argv)

    device = torch.device(args.device)
    if args.smoke:
        runtime = DualSelfPlayRuntime(
            total_steps=64,
            rollout_steps=32,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=1,
            minibatch_size=16,
        )
        report = run_dual_final_closure_audit(
            frozen_root=args.frozen_root,
            output=args.output,
            device=device,
            runtime=runtime,
            audit_seeds=range(
                DUAL_GAME_FINAL_AUDIT_START, DUAL_GAME_FINAL_AUDIT_START + 2
            ),
            jammer_probe_seed=args.jammer_probe_seed,
            radar_probe_seed=args.radar_probe_seed,
        )
        print(
            "[DUAL-FINAL-CLOSURE] smoke "
            f"epsilon_total={report['epsilon_total']:.6f} passed={report['closure_passed']}",
            flush=True,
        )
        return

    report = run_dual_final_closure_audit(
        frozen_root=args.frozen_root,
        output=args.output,
        device=device,
        jammer_probe_seed=args.jammer_probe_seed,
        radar_probe_seed=args.radar_probe_seed,
    )
    print(
        "[DUAL-FINAL-CLOSURE] "
        f"epsilon_total={report['epsilon_total']:.6f} passed={report['closure_passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

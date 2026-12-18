"""拓展研究：2v2 组网雷达团队 MAPPO-PSRO 冻结种群的最终一次性新鲜闭合审计脚本。

流程说明：
1. 加载冻结目录中的 ``manifest.json``，核验 ``SHA256SUMS.txt`` 完整性并精确复现受限纳什均衡解（误差 ``<= 1e-9``）；
2. 使用完全未曝光随机种子（105999 / 106999）分别训练新鲜的 100k 步双侧 CTDE MAPPO 外部探针
   ``J_PROBE_FINAL``（蓝方干扰机团队）与 ``R_PROBE_FINAL``（红方组网雷达团队），不入池；
3. 在隔离终审测试区间（3120000..3120999，1000 回合）上评估双边可利用度 ``ε_J``、``ε_R``、
   ``ε_total`` 以及纳什均衡下 2v2 双边战术协同涌现指标，输出 ``final_closure_audit.json``。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试）：
    python src/algorithms/game/team_psro_final_audit.py
正式运行：
    python src/algorithms/game/team_psro_final_audit.py --canonical --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.budgets import TEAM_GAME_AUDIT_PROBE_TOTAL_STEPS
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_json
from algorithms.game.population import (
    MetaStrategy,
    PolicyPopulation,
    PolicyPopulationView,
)
from algorithms.game.team_psro import (
    evaluate_team_candidate_against_meta,
    evaluate_team_meta_mixture,
    run_team_psro,
    train_team_br_against_meta,
)
from algorithms.game.team_selfplay import (
    TEAM_GAME_FINAL_AUDIT_START,
    TEAM_GAME_FINAL_AUDIT_STOP,
    FixedTeamNormalRadarPolicy,
    TeamSelfPlayRuntime,
    frozen_team_policy_from_checkpoint,
    run_team_selfplay,
    team_summary_dict,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke" | "formal"
FROZEN_ROOT = Path("local_runs/formal/team_radar_game/team_psro")
OUTPUT_DIR = Path("local_runs/formal/team_radar_game/final_closure_audit")
PROBE_TOTAL_STEPS = TEAM_GAME_AUDIT_PROBE_TOTAL_STEPS
DEVICE = "cpu"      # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "team_radar_mappo_psro_final_closure_audit_v0.1"
JAMMER_PROBE_SEED = 105999
RADAR_PROBE_SEED = 106999

SIDE_EPSILON_MAX = 0.15
TOTAL_EPSILON_MAX = 0.20


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="team_psro_final_audit.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--frozen-root",
            str(DEFAULT_DEBUG_ROOT / "team_psro"),
            "--output",
            str(DEFAULT_DEBUG_ROOT / "team_psro_final_audit"),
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
        frozen_root.parent / "team_psro" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "team_selfplay" / "checkpoints" / f"{policy_id}.pt",
        frozen_root / "smoke_phase2_source" / "checkpoints" / f"{policy_id}.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"未找到 2v2 检查点 {policy_id}.pt，已查找: {[str(p) for p in candidates]}"
    )


def _load_team_population(
    frozen_root: Path,
    manifest: dict[str, object],
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation]:
    final_population = dict(manifest["final_population"])  # type: ignore[arg-type]
    jammer_ids = [str(x) for x in final_population["jammer"]]
    radar_ids = [str(x) for x in final_population["radar"]]
    ckpt_map = {
        str(k): str(v)
        for k, v in dict(manifest.get("checkpoints", {})).items()  # type: ignore[arg-type]
    }

    jammer_pop = PolicyPopulation("jammer")
    radar_pop = PolicyPopulation("radar")

    for policy_id in jammer_ids:
        path = _resolve_checkpoint_path(frozen_root, policy_id, ckpt_map)
        jammer_pop.add(
            frozen_team_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="jammer", device=device
            )
        )

    for policy_id in radar_ids:
        if policy_id == FixedTeamNormalRadarPolicy.policy_id:
            radar_pop.add(FixedTeamNormalRadarPolicy())  # type: ignore[arg-type]
            continue
        path = _resolve_checkpoint_path(frozen_root, policy_id, ckpt_map)
        radar_pop.add(
            frozen_team_policy_from_checkpoint(  # type: ignore[arg-type]
                path, policy_id=policy_id, role="radar", device=device
            )
        )
    return jammer_pop, radar_pop


def run_team_final_closure_audit(
    *,
    frozen_root: Path,
    output: Path,
    device: torch.device,
    runtime: TeamSelfPlayRuntime | None = None,
    audit_seeds: Sequence[int] | range = range(
        TEAM_GAME_FINAL_AUDIT_START, TEAM_GAME_FINAL_AUDIT_STOP
    ),
    jammer_probe_seed: int = JAMMER_PROBE_SEED,
    radar_probe_seed: int = RADAR_PROBE_SEED,
) -> dict[str, object]:
    """执行 2v2 冻结种群的独立双边 CTDE MAPPO 外部探针可利用度审计。"""

    t0 = time.monotonic()
    runtime = runtime or TeamSelfPlayRuntime(total_steps=int(PROBE_TOTAL_STEPS))
    frozen_root = frozen_root.resolve()
    output = output.resolve()
    ckpt_dir = output / "checkpoints"
    logs_dir = output / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _verify_sha256_manifest(frozen_root)
    source_manifest = json.loads(
        (frozen_root / "manifest.json").read_text(encoding="utf-8")
    )
    jammer_pop, radar_pop = _load_team_population(
        frozen_root, source_manifest, device=device
    )

    payoff = dict(source_manifest["final_payoff"])
    if tuple(str(x) for x in payoff["jammer_ids"]) != jammer_pop.ids:
        raise RuntimeError("frozen jammer population/order mismatch")
    if tuple(str(x) for x in payoff["radar_ids"]) != radar_pop.ids:
        raise RuntimeError("frozen radar population/order mismatch")

    matrix = np.asarray(payoff["matrix"], dtype=np.float64)
    solution = solve_zero_sum_game(matrix)
    source_value = float(dict(source_manifest["final_solution"])["value"])
    if abs(float(solution.value) - source_value) > 1.0e-9:
        raise RuntimeError("frozen payoff no longer reproduces Nash value")

    jammer_meta = MetaStrategy(
        policy_ids=jammer_pop.ids,
        weights=np.asarray(solution.row_strategy, dtype=np.float64),
    )
    radar_meta = MetaStrategy(
        policy_ids=radar_pop.ids,
        weights=np.asarray(solution.column_strategy, dtype=np.float64),
    )

    print(
        f"[TEAM-FINAL-CLOSURE] start frozen_pop={len(jammer_pop.ids)}x{len(radar_pop.ids)} "
        f"value={solution.value:+.6f} probe_steps={runtime.total_steps} "
        f"audit_eps={len(audit_seeds)} device={device}",
        flush=True,
    )

    # 1. 独立终审区间评估双侧受限纳什混合策略基准与 2v2 双边战术协同统计
    nash_audit_summary = evaluate_team_meta_mixture(
        jammer_population=jammer_pop,
        radar_population=radar_pop,
        jammer_meta=jammer_meta,
        radar_meta=radar_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )

    # 2. 训练新鲜 100k 步双侧外部探针（与训练/开发探针种子完全隔离）
    j_probe_ckpt = ckpt_dir / "J_PROBE_FINAL.pt"
    r_probe_ckpt = ckpt_dir / "R_PROBE_FINAL.pt"

    j_probe_pol, j_probe_report, j_probe_logs = train_team_br_against_meta(
        role="jammer",
        policy_id="J_PROBE_FINAL",
        opponent_population=PolicyPopulationView(radar_pop, exclude_last=0),
        opponent_meta=radar_meta,
        seed=int(jammer_probe_seed),
        runtime=runtime,
        device=device,
        checkpoint_path=j_probe_ckpt,
        progress_family="TEAM_FINAL_AUDIT",
    )
    r_probe_pol, r_probe_report, r_probe_logs = train_team_br_against_meta(
        role="radar",
        policy_id="R_PROBE_FINAL",
        opponent_population=PolicyPopulationView(jammer_pop, exclude_last=0),
        opponent_meta=jammer_meta,
        seed=int(radar_probe_seed),
        runtime=runtime,
        device=device,
        checkpoint_path=r_probe_ckpt,
        progress_family="TEAM_FINAL_AUDIT",
    )
    write_json(
        logs_dir / "J_PROBE_FINAL.json",
        {"policy_id": "J_PROBE_FINAL", "logs": j_probe_logs},
    )
    write_json(
        logs_dir / "R_PROBE_FINAL.json",
        {"policy_id": "R_PROBE_FINAL", "logs": r_probe_logs},
    )

    # 3. 在 1000 回合隔离终审种子上计算最终双边近似外部可利用度
    j_probe_audit = evaluate_team_candidate_against_meta(
        role="jammer",
        candidate=j_probe_pol,
        opponent_population=radar_pop,
        opponent_meta=radar_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )
    r_probe_audit = evaluate_team_candidate_against_meta(
        role="radar",
        candidate=r_probe_pol,
        opponent_population=jammer_pop,
        opponent_meta=jammer_meta,
        episode_seeds=audit_seeds,
        deterministic=True,
    )

    eps_jammer = max(0.0, float(j_probe_audit.jammer_mean_return - solution.value))
    eps_radar = max(0.0, float(solution.value - r_probe_audit.jammer_mean_return))
    eps_total = float(eps_jammer + eps_radar)
    closure_passed = bool(
        eps_jammer <= SIDE_EPSILON_MAX
        and eps_radar <= SIDE_EPSILON_MAX
        and eps_total <= TOTAL_EPSILON_MAX
    )

    report: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "frozen_root": str(frozen_root),
        "restricted_game_value": float(solution.value),
        "population_size": {
            "jammer": len(jammer_pop.ids),
            "radar": len(radar_pop.ids),
        },
        "support_size": {
            "jammer": int(np.sum(solution.row_strategy > 1e-6)),
            "radar": int(np.sum(solution.column_strategy > 1e-6)),
        },
        "runtime": asdict(runtime),
        "audit_episodes": len(audit_seeds),
        "audit_seed_range": [int(audit_seeds[0]), int(audit_seeds[-1]) + 1],
        "thresholds": {
            "side_epsilon_max": SIDE_EPSILON_MAX,
            "total_epsilon_max": TOTAL_EPSILON_MAX,
        },
        "nash_mixture_audit": team_summary_dict(nash_audit_summary),
        "jammer_probe_vs_radar_meta": asdict(j_probe_audit),
        "jammer_meta_vs_radar_probe": asdict(r_probe_audit),
        "jammer_probe_training": j_probe_report,
        "radar_probe_training": r_probe_report,
        "epsilon_jammer": float(eps_jammer),
        "epsilon_radar": float(eps_radar),
        "epsilon_total": float(eps_total),
        "closure_passed": closure_passed,
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    write_json(output / "final_closure_audit.json", report)
    print(
        f"[TEAM-FINAL-CLOSURE] eps_J={eps_jammer:.6f} eps_R={eps_radar:.6f} "
        f"epsilon_total={eps_total:.6f} passed={closure_passed}",
        flush=True,
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2v2 组网雷达团队 MAPPO-PSRO 冻结种群最终独立闭合审计"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="快速 CPU smoke 审计")
    mode.add_argument("--canonical", action="store_true", help="正式 100k 步 + 1000 回合审计")
    parser.add_argument("--device", type=str, default=DEVICE, help="设备（cpu | cuda）")
    parser.add_argument("--frozen-root", type=Path, default=FROZEN_ROOT, help="冻结 PSRO 目录")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="审计输出目录")
    parser.add_argument("--probe-steps", type=int, default=None, help="覆盖探针训练步数")
    parser.add_argument("--audit-episodes", type=int, default=None, help="覆盖审计测试回合数")
    return parser.parse_args(
        resolve_cli_argv(
            argv,
            default_args=_default_cli_args(),
            script_name="team_psro_final_audit.py",
            mode=RUN_MODE,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.smoke:
        smoke_runtime = TeamSelfPlayRuntime(
            total_steps=int(args.probe_steps or 128),
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=4,
            update_epochs=2,
            minibatch_size=32,
        )
        # 若 smoke 冻结目录尚未生成，自动快速构造一次以支持独立一键运行
        if not (args.frozen_root / "manifest.json").is_file():
            phase2_dir = args.frozen_root / "smoke_phase2_source"
            run_team_selfplay(
                output=phase2_dir,
                device=device,
                runtime=smoke_runtime,
                stage_seeds=(("jammer", 1, 101001), ("radar", 1, 102001)),
                crossplay_episodes=4,
            )
            run_team_psro(
                initial_checkpoint_dir=phase2_dir / "checkpoints",
                output=args.frozen_root,
                device=device,
                iterations=1,
                runtime=smoke_runtime,
                meta_episodes=4,
                probe_audit_episodes=4,
                full_crossplay_episodes=4,
                initial_jammer_ids=("J1",),
                initial_radar_ids=("R1",),
            )
        audit_eps = int(args.audit_episodes or 4)
        run_team_final_closure_audit(
            frozen_root=args.frozen_root,
            output=args.output,
            device=device,
            runtime=smoke_runtime,
            audit_seeds=range(
                TEAM_GAME_FINAL_AUDIT_START, TEAM_GAME_FINAL_AUDIT_START + audit_eps
            ),
        )
        return

    runtime = TeamSelfPlayRuntime(
        total_steps=int(args.probe_steps or PROBE_TOTAL_STEPS),
    )
    audit_eps = int(args.audit_episodes or (TEAM_GAME_FINAL_AUDIT_STOP - TEAM_GAME_FINAL_AUDIT_START))
    run_team_final_closure_audit(
        frozen_root=args.frozen_root,
        output=args.output,
        device=device,
        runtime=runtime,
        audit_seeds=range(
            TEAM_GAME_FINAL_AUDIT_START, TEAM_GAME_FINAL_AUDIT_START + audit_eps
        ),
    )


if __name__ == "__main__":
    main()

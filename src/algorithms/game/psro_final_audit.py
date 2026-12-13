"""第7章 Windows/CUDA PSRO v0.2 冻结种群的最终一次性新鲜闭合审计脚本。

流程说明：
1. 依据冻结目录中的 ``SHA256SUMS.txt`` 逐文件校验所有种群权重与清单防篡改；
2. 重新求解冻结支付矩阵的纳什元策略，核验博弈值误差 ``<= 1e-9``；
3. 使用独立未曝光随机种子（85999 / 86999）分别训练新鲜的外部近似最优响应探针
   ``J_PROBE_FINAL`` 与 ``R_PROBE_FINAL``（不加入种群）；
4. 在全新未接触的 1000 回合审计区间（1120000..1120999）评估双边可利用度 ``ε_J``、``ε_R`` 与
   ``ε_total``，并判定是否满足闭合目标（单边 ``<= 0.15`` 且总和 ``<= 0.20``）。

直接运行：
    python src/algorithms/game/psro_final_audit.py --frozen-root <dir> --output <dir> --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from algorithms.agents.zero_sum_game import solve_zero_sum_game
from algorithms.common.budgets import GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS
from algorithms.common.cli import resolve_cli_argv
from algorithms.common.reporting import write_json
from algorithms.game.population import (
    MetaStrategy,
    PolicyPopulation,
    evaluate_candidate_against_meta,
    evaluate_meta_mixture,
)
from algorithms.game.psro import train_best_response_against_meta
from algorithms.game.selfplay import (
    FixedNormalRadarPolicy,
    FrozenPPOPolicy,
    SelfPlayRuntime,
    checkpoint_sha256,
    frozen_policy_from_checkpoint,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
FROZEN_ROOT = Path("local_runs/formal/single_radar_game/phase3_source/psro")  # 第 7 步 8 轮 PSRO 产物目录（也兼容旧 psro_v0_2_frozen）
OUTPUT_DIR = Path("local_runs/formal/single_radar_game/final_closure_audit")  # 闭合审计报告输出目录（与第 9 步 result_plots.py 对齐）
PROBE_TOTAL_STEPS = GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS  # 外部审计探针训练总步数（放宽至 100,000 步确保充分收敛）
DEVICE = "cuda"  # "cuda" | "cpu"
# ==============================================================================

PROTOCOL_ID = "windows_cuda_psro_v0.2_final_closure_audit_v0.1"

# 新鲜外部探针专用算法种子（与训练/开发阶段完全隔离）
JAMMER_PROBE_SEED = 85999
RADAR_PROBE_SEED = 86999

# 一次性最终闭合审计种子区间（1000 回合）
FINAL_AUDIT_START = 1_120_000
FINAL_AUDIT_STOP = 1_121_000

# 论文预冻结的近似纳什均衡闭合判定阈值
SIDE_EPSILON_MAX = 0.15
TOTAL_EPSILON_MAX = 0.20


def _verify_sha256_manifest(root: Path) -> None:
    """若冻结目录含 ``SHA256SUMS.txt`` 则逐行核验完整性；新鲜跑完的 PSRO 目录无此清单时给出提示。"""

    manifest_path = root / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        print(
            f"[FINAL-CLOSURE] 未检测到 {manifest_path.name}，按新鲜 PSRO 输出目录继续审计。",
            flush=True,
        )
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


def _phase2_checkpoint_path(frozen_root: Path, policy_id: str) -> Path:
    """定位第 6 步 Self-Play 权重（兼容 ``<root>/phase2_source`` 与 ``<root>/../phase2_source`` 两种布局）。"""

    candidates = (
        frozen_root / "phase2_source" / "checkpoints" / f"{policy_id}.pt",
        frozen_root.parent / "phase2_source" / "checkpoints" / f"{policy_id}.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"未找到 Self-Play 检查点 {policy_id}.pt，已查找: {[str(p) for p in candidates]}"
    )


def _load_population(
    frozen_root: Path,
    manifest: dict[str, object],
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation]:
    """按 manifest 中冻结的策略顺序加载全部干扰机与雷达策略种群。"""

    final_population = dict(manifest["final_population"])
    jammer_ids = [str(x) for x in final_population["jammer"]]
    radar_ids = [str(x) for x in final_population["radar"]]

    jammer = PolicyPopulation("jammer")
    radar = PolicyPopulation("radar")

    for policy_id in jammer_ids:
        if policy_id in {"J1", "J2", "J3"}:
            path = _phase2_checkpoint_path(frozen_root, policy_id)
        else:
            path = frozen_root / "checkpoints" / f"{policy_id}.pt"

        jammer.add(
            frozen_policy_from_checkpoint(
                path,
                policy_id=policy_id,
                role="jammer",
                device=device,
            )
        )

    for policy_id in radar_ids:
        if policy_id == "R0:NORMAL":
            radar.add(FixedNormalRadarPolicy())
            continue

        if policy_id in {"R1", "R2", "R3"}:
            path = _phase2_checkpoint_path(frozen_root, policy_id)
        else:
            path = frozen_root / "checkpoints" / f"{policy_id}.pt"

        radar.add(
            frozen_policy_from_checkpoint(
                path,
                policy_id=policy_id,
                role="radar",
                device=device,
            )
        )

    return jammer, radar


def run_final_closure_audit(
    *,
    frozen_root: Path,
    output: Path,
    device: torch.device,
    probe_total_steps: int = PROBE_TOTAL_STEPS,
) -> dict[str, object]:
    """执行完整的冻结种群校验、双边外部探针训练、新鲜 1000 回合评估与审计报告落盘。"""

    if int(probe_total_steps) <= 0:
        raise ValueError("probe_total_steps must be positive")

    frozen_root = frozen_root.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # 1. 核验冻结种群 SHA-256 清单并加载种群与支付矩阵
    print("[FINAL-CLOSURE] verifying frozen population SHA256", flush=True)
    _verify_sha256_manifest(frozen_root)

    source_manifest_path = frozen_root / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    jammer_population, radar_population = _load_population(
        frozen_root, source_manifest, device=device
    )

    # 2. 复现冻结支付矩阵的纳什均衡解，确认博弈值与元策略零漂移
    payoff = dict(source_manifest["final_payoff"])
    jammer_ids = tuple(str(x) for x in payoff["jammer_ids"])
    radar_ids = tuple(str(x) for x in payoff["radar_ids"])
    if jammer_ids != jammer_population.ids:
        raise RuntimeError("frozen jammer population/order mismatch")
    if radar_ids != radar_population.ids:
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

    # 3. 分别训练干扰机与雷达的新鲜外部最优响应探针（不加入原种群）
    runtime = SelfPlayRuntime(total_steps=int(probe_total_steps))
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[FINAL-CLOSURE] training fresh J_PROBE_FINAL "
        f"seed={JAMMER_PROBE_SEED} total_steps={runtime.total_steps}",
        flush=True,
    )
    jammer_agent, jammer_path, jammer_metadata, _ = train_best_response_against_meta(
        role="jammer",
        policy_id="J_PROBE_FINAL",
        algorithm_seed=JAMMER_PROBE_SEED,
        opponent_population=radar_population,
        opponent_strategy=radar_meta,
        checkpoint_path=checkpoint_dir / "J_PROBE_FINAL.pt",
        device=device,
        runtime=runtime,
    )

    print(
        f"[FINAL-CLOSURE] training fresh R_PROBE_FINAL "
        f"seed={RADAR_PROBE_SEED} total_steps={runtime.total_steps}",
        flush=True,
    )
    radar_agent, radar_path, radar_metadata, _ = train_best_response_against_meta(
        role="radar",
        policy_id="R_PROBE_FINAL",
        algorithm_seed=RADAR_PROBE_SEED,
        opponent_population=jammer_population,
        opponent_strategy=jammer_meta,
        checkpoint_path=checkpoint_dir / "R_PROBE_FINAL.pt",
        device=device,
        runtime=runtime,
    )

    jammer_probe = FrozenPPOPolicy("J_PROBE_FINAL", "jammer", jammer_agent)
    radar_probe = FrozenPPOPolicy("R_PROBE_FINAL", "radar", radar_agent)

    # 4. 在全新 1000 回合审计区间计算双边可利用度并判定闭合结果
    audit_seeds = range(FINAL_AUDIT_START, FINAL_AUDIT_STOP)
    print(
        f"[FINAL-CLOSURE] opening fresh audit "
        f"{FINAL_AUDIT_START}..{FINAL_AUDIT_STOP - 1}",
        flush=True,
    )
    meta_eval = evaluate_meta_mixture(
        jammer_population=jammer_population,
        jammer_strategy=jammer_meta,
        radar_population=radar_population,
        radar_strategy=radar_meta,
        episode_seeds=audit_seeds,
    )
    jammer_eval = evaluate_candidate_against_meta(
        role="jammer",
        candidate=jammer_probe,
        opponent_population=radar_population,
        opponent_strategy=radar_meta,
        episode_seeds=audit_seeds,
        mixture_seed=JAMMER_PROBE_SEED + 910_000,
    )
    radar_eval = evaluate_candidate_against_meta(
        role="radar",
        candidate=radar_probe,
        opponent_population=jammer_population,
        opponent_strategy=jammer_meta,
        episode_seeds=audit_seeds,
        mixture_seed=RADAR_PROBE_SEED + 910_000,
    )

    value = float(solution.value)
    epsilon_jammer = max(0.0, float(jammer_eval.jammer_mean_return) - value)
    epsilon_radar = max(0.0, value - float(radar_eval.jammer_mean_return))
    epsilon_total = epsilon_jammer + epsilon_radar
    closure = bool(
        epsilon_jammer <= SIDE_EPSILON_MAX
        and epsilon_radar <= SIDE_EPSILON_MAX
        and epsilon_total <= TOTAL_EPSILON_MAX
    )

    # 5. 写出最终闭合审计报告 JSON
    result = {
        "protocol_id": PROTOCOL_ID,
        "frozen_population_root": str(frozen_root),
        "frozen_manifest_sha256": hashlib.sha256(
            source_manifest_path.read_bytes()
        ).hexdigest(),
        "population_training_permitted": False,
        "population_expansion_permitted": False,
        "final_audit_opened": True,
        "final_audit_seed_start": FINAL_AUDIT_START,
        "final_audit_seed_stop": FINAL_AUDIT_STOP,
        "final_audit_episodes": FINAL_AUDIT_STOP - FINAL_AUDIT_START,
        "probe_runtime": asdict(runtime),
        "jammer_probe_seed": JAMMER_PROBE_SEED,
        "radar_probe_seed": RADAR_PROBE_SEED,
        "jammer_probe_checkpoint": str(jammer_path),
        "radar_probe_checkpoint": str(radar_path),
        "jammer_probe_checkpoint_sha256": checkpoint_sha256(jammer_path),
        "radar_probe_checkpoint_sha256": checkpoint_sha256(radar_path),
        "jammer_probe_metadata": jammer_metadata,
        "radar_probe_metadata": radar_metadata,
        "restricted_game_value": value,
        "audit_meta_vs_meta": asdict(meta_eval),
        "jammer_probe_vs_radar_meta": asdict(jammer_eval),
        "jammer_meta_vs_radar_probe": asdict(radar_eval),
        "epsilon_jammer": epsilon_jammer,
        "epsilon_radar": epsilon_radar,
        "epsilon_total": epsilon_total,
        "closure_target": {
            "side_epsilon_max": SIDE_EPSILON_MAX,
            "epsilon_total_max": TOTAL_EPSILON_MAX,
        },
        "closure_target_met": closure,
        "if_failed_population_retuning_permitted": False,
    }

    write_json(output / "final_closure_audit.json", result, sort_keys=True)
    print(
        f"[FINAL-CLOSURE] epsilon_jammer={epsilon_jammer:.6f} "
        f"epsilon_radar={epsilon_radar:.6f} "
        f"epsilon_total={epsilon_total:.6f} "
        f"closure={closure}",
        flush=True,
    )
    return result


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口：按文件顶部配置或命令行参数启动最终闭合审计。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=(
            "--frozen-root",
            str(FROZEN_ROOT),
            "--output",
            str(OUTPUT_DIR),
            "--probe-total-steps",
            str(PROBE_TOTAL_STEPS),
            "--device",
            DEVICE,
        ),
        script_name="psro_final_audit.py",
        mode="formal",
    )
    parser = argparse.ArgumentParser(
        description="第 7 章冻结 PSRO v0.2 种群的最终一次性新鲜闭合审计。"
    )
    parser.add_argument("--frozen-root", type=Path, default=FROZEN_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--probe-total-steps", type=int, default=PROBE_TOTAL_STEPS
    )
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args(effective_argv)
    run_final_closure_audit(
        frozen_root=args.frozen_root,
        output=args.output,
        device=torch.device(args.device),
        probe_total_steps=args.probe_total_steps,
    )


if __name__ == "__main__":
    main()
"""第7章一次性留出测试集 Game-Final-A 的最终评估器（纯评估模块，不含任何训练）。

在严格对齐的随机种子与共同对手调度下，对比评估三类冻结干扰机策略：
1. ``fixed_radar_ppo``（J1，固定常规雷达训练基线）；
2. ``latest_selfplay_ppo``（J3，交替自博弈终端策略）；
3. ``ppo_psro``（最终 PPO-PSRO 混合纳什元策略）；
并针对雷达纳什混合策略、全雷达种群最坏情况与外部强探针 ``R_PROBE2`` 计算配对 Bootstrap 95% 置信区间。

VS Code 直接运行（无参数 -> CPU 快速 4 回合开发集 smoke 调试，绝不打开 Game-Final-A）：
    python src/algorithms/game/final_a.py
正式运行（一次性打开 Game-Final-A 1000 回合）：
    python src/algorithms/game/final_a.py --canonical --source-root <dir> --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, SingleRadarGameEnv

from algorithms.agents.ppo import PPOAgent
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import SINGLE_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import (
    canonical_digest,
    write_crossplay_csv,
    write_json,
)
from algorithms.game.population import MetaStrategy, PolicyPopulation
from algorithms.game.selfplay import (
    FixedNormalRadarPolicy,
    FrozenPolicy,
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
RUN_MODE = "smoke"  # "smoke"（快速调试）| "formal"（正式 Game-Final-A 一次性评估）
DEVICE = "cpu"      # "cpu" | "cuda"
# ==============================================================================


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="final_a.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "final_a"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--source-root",
        "local_runs/formal/single_radar_game",
        "--output",
        "local_runs/formal/single_radar_game/final_a",
    )

PROTOCOL_ID = "single_radar_game_final_a_v0.1"
ENVIRONMENT_ID = SINGLE_RADAR_GAME_ENV_ID

PHASE31_SOURCE_RUN_ID = 33303255506
PHASE31_SOURCE_COMMIT = "353c6f9b05a5f494805a47e85f7f66b7005e85e6"
PHASE31_SOURCE_ARTIFACT_ID = 9729865524
PHASE31_SOURCE_ARTIFACT_NAME = (
    "single-radar-psro-cont-canonical-v0.1-"
    "353c6f9b05a5f494805a47e85f7f66b7005e85e6"
)
PHASE31_SOURCE_ARTIFACT_DIGEST = (
    "sha256:14db17b6b28daba26adbb44283217268b6028028230de2c6e43f7106c4f5beb7"
)

EXPECTED_JAMMERS = ("J1", "J2", "J3", "PJ1", "PJ2", "PJ3", "PJ4", "PJ5")
EXPECTED_RADARS = (
    "R0:NORMAL",
    "R1",
    "R2",
    "R3",
    "PR1",
    "PR2",
    "PR3",
    "R_EXT1",
    "PR4",
    "PR5",
)

METHOD_FIXED = "fixed_radar_ppo"
METHOD_SELFPLAY = "latest_selfplay_ppo"
METHOD_PSRO = "ppo_psro"
METHOD_ORDER = (METHOD_FIXED, METHOD_SELFPLAY, METHOD_PSRO)

FIXED_POLICY_ID = "J1"
SELFPLAY_POLICY_ID = "J3"
EXTERNAL_RADAR_ID = "R_PROBE2"

GAME_FINAL_A_START = 1_200_000
GAME_FINAL_A_STOP = 1_201_000
GAME_VAL_START = 1_100_000
GAME_VAL_STOP = 1_101_000

# 预冻结的对手抽样调度、动作随机流与 10000 次配对 Bootstrap 种子
RADAR_META_SCHEDULE_SEED = 125_001
PSRO_JAMMER_SCHEDULE_SEED = 125_002
ACTION_RNG_SEED = 125_003
BOOTSTRAP_SEED = 125_004
BOOTSTRAP_RESAMPLES = 10_000


@dataclass(frozen=True)
class EvaluationSummary:
    """一种方法在指定对手调度与种子集上的聚合评估指标。"""

    jammer_mean_return: float
    radar_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    jammer_action_frequencies: dict[str, float]
    radar_action_frequencies: dict[str, float]


@dataclass(frozen=True)
class EpisodeOutcome:
    """单回合对战的明细结果（用于配对 Bootstrap 逐回合差值分析）。"""

    seed: int
    jammer_policy_id: str
    radar_policy_id: str
    jammer_return: float
    success: float
    episode_length: int
    resource_used: float


def _policy_rng(seed: int, namespace: int) -> np.random.Generator:
    """按 ``[seed, namespace]`` 派生独立的 NumPy 随机数生成器。"""

    return np.random.default_rng(np.random.SeedSequence([int(seed), int(namespace)]))


def _checkpoint_path(source_root: Path, policy_id: str) -> Path:
    """根据策略所属阶段定位其在冻结 Phase-3.1 目录中的权重文件路径。"""

    if policy_id in {"J1", "J2", "J3", "R1", "R2", "R3"}:
        return source_root / "phase3_source" / "phase2_source" / "checkpoints" / f"{policy_id}.pt"
    if policy_id in {"PJ1", "PJ2", "PJ3", "PR1", "PR2", "PR3"}:
        return source_root / "phase3_source" / "psro" / "checkpoints" / f"{policy_id}.pt"
    if policy_id in {"PJ4", "PJ5", "PR4", "PR5", "R_EXT1", "R_PROBE2"}:
        return source_root / "continuation" / "checkpoints" / f"{policy_id}.pt"
    raise ValueError(f"unsupported source policy id: {policy_id}")


def validate_source_manifest(manifest: Mapping[str, object]) -> None:
    """严格校验源 Phase-3.1 清单满足闭合目标、种群顺序一致且尚未打开 Final-A。"""

    if str(manifest.get("protocol_id")) != "single_radar_psro_continuation_v0.1":
        raise ValueError("unexpected Phase-3.1 protocol id")
    final_population = dict(manifest.get("final_population", {}))
    if tuple(final_population.get("jammer", ())) != EXPECTED_JAMMERS:
        raise ValueError("unexpected Phase-3.1 jammer population/order")
    if tuple(final_population.get("radar", ())) != EXPECTED_RADARS:
        raise ValueError("unexpected Phase-3.1 radar population/order")
    if bool(manifest.get("game_final_a_opened", True)):
        raise ValueError("Phase-3.1 source indicates Game-Final-A was already opened")
    if bool(manifest.get("historical_final_c_used", True)):
        raise ValueError("Phase-3.1 source indicates historical Final-C was used")
    exploitability = dict(manifest.get("exploitability", {}))
    if exploitability.get("closure_target_met") is not True:
        raise ValueError("Phase-3.1 closure target was not met")


def load_frozen_source(
    source_root: str | Path,
    *,
    device: torch.device,
) -> tuple[
    dict[str, object],
    PolicyPopulation,
    PolicyPopulation,
    FrozenPolicy,
    MetaStrategy,
    MetaStrategy,
    dict[str, str],
]:
    """加载冻结的干扰机/雷达种群、外部探针 ``R_PROBE2``、纳什元策略与全部权重 SHA-256。"""

    root = Path(source_root)
    manifest_path = root / "continuation" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_source_manifest(manifest)

    jammer_population = PolicyPopulation("jammer")
    radar_population = PolicyPopulation("radar")
    checkpoint_shas: dict[str, str] = {}

    for policy_id in EXPECTED_JAMMERS:
        path = _checkpoint_path(root, policy_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        jammer_population.add(
            frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="jammer", device=device
            )
        )
        checkpoint_shas[policy_id] = checkpoint_sha256(path)

    radar_population.add(FixedNormalRadarPolicy())
    for policy_id in EXPECTED_RADARS[1:]:
        path = _checkpoint_path(root, policy_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        radar_population.add(
            frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="radar", device=device
            )
        )
        checkpoint_shas[policy_id] = checkpoint_sha256(path)
    checkpoint_shas["R0:NORMAL"] = radar_population["R0:NORMAL"].checksum()

    external_path = _checkpoint_path(root, EXTERNAL_RADAR_ID)
    if not external_path.is_file():
        raise FileNotFoundError(external_path)
    external_radar = frozen_policy_from_checkpoint(
        external_path,
        policy_id=EXTERNAL_RADAR_ID,
        role="radar",
        device=device,
    )
    checkpoint_shas[EXTERNAL_RADAR_ID] = checkpoint_sha256(external_path)

    final_solution = dict(manifest["final_solution"])
    jammer_weights_map = dict(final_solution["jammer_meta"])
    radar_weights_map = dict(final_solution["radar_meta"])
    jammer_meta = MetaStrategy(
        jammer_population.ids,
        np.asarray([jammer_weights_map[pid] for pid in jammer_population.ids], dtype=np.float64),
    )
    radar_meta = MetaStrategy(
        radar_population.ids,
        np.asarray([radar_weights_map[pid] for pid in radar_population.ids], dtype=np.float64),
    )
    return (
        manifest,
        jammer_population,
        radar_population,
        external_radar,
        jammer_meta,
        radar_meta,
        checkpoint_shas,
    )


def frozen_identity_schedule(
    strategy: MetaStrategy,
    episode_count: int,
    *,
    seed: int,
) -> tuple[str, ...]:
    """按固定随机种子预先抽样出 ``episode_count`` 回合的混合元策略身份序列（供共同随机对照）。"""

    if episode_count <= 0:
        raise ValueError("episode_count must be positive")
    rng = _policy_rng(seed, 1)
    return tuple(strategy.sample_id(rng) for _ in range(int(episode_count)))


def method_jammer_schedule(
    method_id: str,
    episode_count: int,
    *,
    jammer_meta: MetaStrategy,
) -> tuple[str, ...]:
    """返回指定方法在各测试回合中上场的干扰机策略 ID 调度序列。"""

    if method_id == METHOD_FIXED:
        return (FIXED_POLICY_ID,) * int(episode_count)
    if method_id == METHOD_SELFPLAY:
        return (SELFPLAY_POLICY_ID,) * int(episode_count)
    if method_id == METHOD_PSRO:
        return frozen_identity_schedule(
            jammer_meta,
            int(episode_count),
            seed=PSRO_JAMMER_SCHEDULE_SEED,
        )
    raise ValueError(f"unknown method id: {method_id}")


def _validate_schedules(
    episode_seeds: Sequence[int] | range,
    jammer_ids: Sequence[str],
    radar_ids: Sequence[str],
) -> tuple[int, ...]:
    """校验回合种子、干扰机调度与雷达调度三者长度严格对齐。"""

    seeds = tuple(int(seed) for seed in episode_seeds)
    if not seeds:
        raise ValueError("at least one episode seed is required")
    if len(jammer_ids) != len(seeds) or len(radar_ids) != len(seeds):
        raise ValueError("schedule length must match episode seeds")
    return seeds


def evaluate_identity_schedules(
    *,
    jammer_policies: Mapping[str, FrozenPolicy],
    radar_policies: Mapping[str, FrozenPolicy],
    jammer_ids: Sequence[str],
    radar_ids: Sequence[str],
    episode_seeds: Sequence[int] | range,
) -> tuple[EvaluationSummary, list[EpisodeOutcome]]:
    """按给定的逐回合 ``(seed, jammer_id, radar_id)`` 调度执行确定性对战评估。"""

    seeds = _validate_schedules(episode_seeds, jammer_ids, radar_ids)
    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    jammer_rng = _policy_rng(ACTION_RNG_SEED, 11)
    radar_rng = _policy_rng(ACTION_RNG_SEED, 12)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    jammer_counts: dict[str, int] = {}
    radar_counts: dict[str, int] = {}
    total_actions = 0
    outcomes: list[EpisodeOutcome] = []

    for seed, jammer_id, radar_id in zip(seeds, jammer_ids, radar_ids, strict=True):
        if jammer_id not in jammer_policies:
            raise KeyError(jammer_id)
        if radar_id not in radar_policies:
            raise KeyError(radar_id)
        jammer = jammer_policies[jammer_id]
        radar = radar_policies[radar_id]
        observation, _ = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        resource_used = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            jammer_action = jammer.act(
                np.asarray(observation), jammer_rng, deterministic=True
            )
            radar_action = radar.act(
                np.asarray(observation), radar_rng, deterministic=True
            )
            observation, reward, terminated, truncated, info = env.step(
                (int(jammer_action), int(radar_action))
            )
            episode_return += float(reward)
            resource_used += float(info.get("resource_used", 0.0))
            jammer_name = str(info["jammer_action"])
            radar_name = str(info["radar_action"])
            jammer_counts[jammer_name] = jammer_counts.get(jammer_name, 0) + 1
            radar_counts[radar_name] = radar_counts.get(radar_name, 0) + 1
            total_actions += 1
            final_info = info
            done = bool(terminated or truncated)
        episode_length = int(base_env.state.step_index if base_env.state is not None else 0)
        success = float(final_info.get("terminal_reason") == "success")
        returns.append(float(episode_return))
        successes.append(success)
        lengths.append(float(episode_length))
        resources.append(float(resource_used))
        outcomes.append(
            EpisodeOutcome(
                seed=int(seed),
                jammer_policy_id=str(jammer_id),
                radar_policy_id=str(radar_id),
                jammer_return=float(episode_return),
                success=success,
                episode_length=episode_length,
                resource_used=float(resource_used),
            )
        )

    env.close()
    denom = max(total_actions, 1)
    mean_return = float(np.mean(returns))
    summary = EvaluationSummary(
        jammer_mean_return=mean_return,
        radar_mean_return=-mean_return,
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
        jammer_action_frequencies={
            key: float(value / denom) for key, value in sorted(jammer_counts.items())
        },
        radar_action_frequencies={
            key: float(value / denom) for key, value in sorted(radar_counts.items())
        },
    )
    return summary, outcomes


def paired_bootstrap_difference(
    a: Sequence[float],
    b: Sequence[float],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, float | int]:
    """对同种子逐回合配对向量 ``a - b`` 执行分块 Bootstrap，返回均值差与 95% 置信区间。"""

    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("paired arrays must be non-empty one-dimensional arrays of equal size")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    diff = x - y
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(resamples), dtype=np.float64)
    chunk = 500
    written = 0
    while written < int(resamples):
        count = min(chunk, int(resamples) - written)
        indices = rng.integers(0, diff.size, size=(count, diff.size))
        means[written : written + count] = diff[indices].mean(axis=1)
        written += count
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "difference": float(diff.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "resamples": int(resamples),
        "paired_n": int(diff.size),
        "bootstrap_seed": int(seed),
    }


def _outcome_vectors(outcomes: Sequence[EpisodeOutcome]) -> tuple[np.ndarray, np.ndarray]:
    """从回合明细列表中提取干扰机收益向量与成功率向量。"""

    returns = np.asarray([row.jammer_return for row in outcomes], dtype=np.float64)
    success = np.asarray([row.success for row in outcomes], dtype=np.float64)
    return returns, success


def paired_contrasts(
    primary_outcomes: Mapping[str, Sequence[EpisodeOutcome]],
) -> dict[str, object]:
    """计算 PSRO vs Self-Play、PSRO vs Fixed、Self-Play vs Fixed 三组两两配对显著性检验。"""

    contrasts = (
        ("psro_minus_selfplay", METHOD_PSRO, METHOD_SELFPLAY),
        ("psro_minus_fixed", METHOD_PSRO, METHOD_FIXED),
        ("selfplay_minus_fixed", METHOD_SELFPLAY, METHOD_FIXED),
    )
    result: dict[str, object] = {}
    for index, (label, left, right) in enumerate(contrasts):
        left_returns, left_success = _outcome_vectors(primary_outcomes[left])
        right_returns, right_success = _outcome_vectors(primary_outcomes[right])
        result[label] = {
            "mean_return": paired_bootstrap_difference(
                left_returns,
                right_returns,
                seed=BOOTSTRAP_SEED + 10 * index + 1,
            ),
            "success_rate": paired_bootstrap_difference(
                left_success,
                right_success,
                seed=BOOTSTRAP_SEED + 10 * index + 2,
            ),
        }
    return result


def _policies_map(population: PolicyPopulation) -> dict[str, FrozenPolicy]:
    """将 ``PolicyPopulation`` 展开为 ``{policy_id: FrozenPolicy}`` 查找字典。"""

    return {policy_id: population[policy_id] for policy_id in population.ids}


def _population_robustness(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """汇总各方法面对全雷达种群时的最坏情况收益、平均收益与常规雷达 R0 表现。"""

    result: dict[str, object] = {}
    for method_id in METHOD_ORDER:
        method_rows = [row for row in rows if str(row["method"]) == method_id]
        if len(method_rows) != len(EXPECTED_RADARS):
            raise ValueError(f"incomplete population rows for {method_id}")
        worst = min(method_rows, key=lambda row: float(row["jammer_mean_return"]))
        fixed = next(row for row in method_rows if str(row["radar"]) == "R0:NORMAL")
        result[method_id] = {
            "population_worst_case_jammer_mean_return": float(worst["jammer_mean_return"]),
            "population_worst_case_radar": str(worst["radar"]),
            "population_mean_jammer_return": float(
                np.mean([float(row["jammer_mean_return"]) for row in method_rows])
            ),
            "fixed_radar_R0_jammer_mean_return": float(fixed["jammer_mean_return"]),
            "fixed_radar_R0_success_rate": float(fixed["success_rate"]),
        }
    return result


def run_final_evaluation(
    *,
    source_root: str | Path,
    output_dir: str | Path,
    device: torch.device,
    episode_seeds: Sequence[int] | range,
    open_final_a: bool,
) -> dict[str, object]:
    """执行主对照（vs 雷达纳什混合）、全种群鲁棒性与外部强探针评估并导出审计清单。"""

    # 1. 严格守卫 Final-A 种子边界，禁止开发 smoke 误开 1200000..1200999 区间
    seeds = tuple(int(seed) for seed in episode_seeds)
    if open_final_a:
        expected = tuple(range(GAME_FINAL_A_START, GAME_FINAL_A_STOP))
        if seeds != expected:
            raise ValueError("canonical Final-A must use the exact frozen 1000-seed range")
    else:
        if any(GAME_FINAL_A_START <= seed < GAME_FINAL_A_STOP for seed in seeds):
            raise ValueError("development/smoke evaluation must not open Game-Final-A")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (
        source_manifest,
        jammer_population,
        radar_population,
        external_radar,
        jammer_meta,
        radar_meta,
        checkpoint_shas,
    ) = load_frozen_source(source_root, device=device)

    jammer_map = _policies_map(jammer_population)
    radar_map = _policies_map(radar_population)
    external_radar_map = dict(radar_map)
    external_radar_map[EXTERNAL_RADAR_ID] = external_radar

    # 2. 构造三种方法共享的雷达混合调度与各自的干扰机调度
    count = len(seeds)
    radar_meta_schedule = frozen_identity_schedule(
        radar_meta, count, seed=RADAR_META_SCHEDULE_SEED
    )
    method_schedules = {
        method_id: method_jammer_schedule(method_id, count, jammer_meta=jammer_meta)
        for method_id in METHOD_ORDER
    }

    # 3. 主评估：对抗雷达纳什混合策略
    primary: dict[str, object] = {}
    primary_outcomes: dict[str, list[EpisodeOutcome]] = {}
    for method_id in METHOD_ORDER:
        summary, outcomes = evaluate_identity_schedules(
            jammer_policies=jammer_map,
            radar_policies=radar_map,
            jammer_ids=method_schedules[method_id],
            radar_ids=radar_meta_schedule,
            episode_seeds=seeds,
        )
        primary[method_id] = {
            "summary": asdict(summary),
            "episodes": [asdict(row) for row in outcomes],
        }
        primary_outcomes[method_id] = outcomes

    # 4. 全雷达种群交叉鲁棒性评估与外部强探针 R_PROBE2 评估
    population_rows: list[dict[str, object]] = []
    for method_id in METHOD_ORDER:
        jammer_schedule = method_schedules[method_id]
        for radar_id in radar_population.ids:
            radar_schedule = (radar_id,) * count
            summary, _ = evaluate_identity_schedules(
                jammer_policies=jammer_map,
                radar_policies=radar_map,
                jammer_ids=jammer_schedule,
                radar_ids=radar_schedule,
                episode_seeds=seeds,
            )
            population_rows.append(
                {"method": method_id, "radar": radar_id, **asdict(summary)}
            )

    external_rows: list[dict[str, object]] = []
    external_schedule = (EXTERNAL_RADAR_ID,) * count
    for method_id in METHOD_ORDER:
        summary, _ = evaluate_identity_schedules(
            jammer_policies=jammer_map,
            radar_policies=external_radar_map,
            jammer_ids=method_schedules[method_id],
            radar_ids=external_schedule,
            episode_seeds=seeds,
        )
        external_rows.append(
            {"method": method_id, "radar": EXTERNAL_RADAR_ID, **asdict(summary)}
        )

    # 5. 统计配对 Bootstrap 置信区间并写出全部审计 JSON/CSV 文件
    robustness = _population_robustness(population_rows)
    bootstrap = paired_contrasts(primary_outcomes)
    schedules = {
        "radar_meta_schedule_seed": RADAR_META_SCHEDULE_SEED,
        "radar_meta_schedule": list(radar_meta_schedule),
        "psro_jammer_schedule_seed": PSRO_JAMMER_SCHEDULE_SEED,
        "psro_jammer_schedule": list(method_schedules[METHOD_PSRO]),
        "fixed_jammer_schedule_policy": FIXED_POLICY_ID,
        "selfplay_jammer_schedule_policy": SELFPLAY_POLICY_ID,
    }

    source_provenance = {
        "workflow_run_id": PHASE31_SOURCE_RUN_ID,
        "commit": PHASE31_SOURCE_COMMIT,
        "artifact_id": PHASE31_SOURCE_ARTIFACT_ID,
        "artifact_name": PHASE31_SOURCE_ARTIFACT_NAME,
        "artifact_digest": PHASE31_SOURCE_ARTIFACT_DIGEST,
        "source_manifest_digest": canonical_digest(source_manifest),
        "checkpoint_sha256": checkpoint_shas,
        "source_final_solution": dict(source_manifest["final_solution"]),
        "source_exploitability": dict(source_manifest["exploitability"]),
    }

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "source": source_provenance,
        "methods": {
            METHOD_FIXED: {"type": "pure", "policy_id": FIXED_POLICY_ID},
            METHOD_SELFPLAY: {"type": "pure", "policy_id": SELFPLAY_POLICY_ID},
            METHOD_PSRO: {
                "type": "episode_frozen_nash_mixture",
                "weights": jammer_meta.as_dict(),
            },
        },
        "radar_primary": {
            "type": "episode_frozen_nash_mixture",
            "weights": radar_meta.as_dict(),
        },
        "radar_population": list(radar_population.ids),
        "external_radar": EXTERNAL_RADAR_ID,
        "episode_seed_start": min(seeds),
        "episode_seed_stop_exclusive": max(seeds) + 1,
        "episode_count": count,
        "pure_policy_action_mode": "deterministic",
        "training_performed": False,
        "checkpoint_selection_performed": False,
        "game_final_a_opened": bool(open_final_a),
        "post_final_tuning_permitted": False if open_final_a else True,
        "primary": primary,
        "population_crossplay": population_rows,
        "population_robustness": robustness,
        "external_probe2": external_rows,
        "paired_bootstrap": bootstrap,
        "identity_schedules": schedules,
    }

    write_json(output / "manifest.json", manifest, sort_keys=True)
    write_json(output / "final_a_primary.json", primary, sort_keys=True)
    write_json(output / "final_a_population_crossplay.json", population_rows, sort_keys=True)
    write_crossplay_csv(output / "final_a_population_crossplay.csv", population_rows, left_key="method")
    write_json(output / "final_a_population_robustness.json", robustness, sort_keys=True)
    write_json(output / "final_a_external_probe2.json", external_rows, sort_keys=True)
    write_json(output / "final_a_paired_bootstrap.json", bootstrap, sort_keys=True)
    write_json(output / "final_a_identity_schedules.json", schedules, sort_keys=True)
    return manifest


def _make_checkpoint(
    path: Path,
    *,
    policy_id: str,
    role: str,
    observation_dim: int,
    runtime: SelfPlayRuntime,
    seed: int,
) -> None:
    """仅用于 smoke 测试：生成随机初始化的模拟策略权重文件。"""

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
        metadata={"role": role, "policy_id": policy_id, "smoke_only": True},
    )


def _make_smoke_source(root: Path) -> Path:
    """构造最小规模的合成 Phase-3.1 目录，供 Final-A 纯评估流水线做 smoke 调试。"""
    runtime = SelfPlayRuntime(
        total_steps=64,
        rollout_steps=32,
        evaluation_interval=64,
        validation_episodes=2,
        update_epochs=1,
        minibatch_size=16,
    )
    env = FlatObservationWrapper(SingleRadarGameEnv("thesis_mdp"))
    observation_dim = int(np.prod(env.observation_space.shape))
    env.close()

    phase2 = root / "phase3_source" / "phase2_source" / "checkpoints"
    phase3 = root / "phase3_source" / "psro" / "checkpoints"
    cont = root / "continuation" / "checkpoints"
    for directory in (phase2, phase3, cont):
        directory.mkdir(parents=True, exist_ok=True)

    path_map: dict[str, tuple[Path, str]] = {}
    for pid in ("J1", "J2", "J3"):
        path_map[pid] = (phase2 / f"{pid}.pt", "jammer")
    for pid in ("R1", "R2", "R3"):
        path_map[pid] = (phase2 / f"{pid}.pt", "radar")
    for pid in ("PJ1", "PJ2", "PJ3"):
        path_map[pid] = (phase3 / f"{pid}.pt", "jammer")
    for pid in ("PR1", "PR2", "PR3"):
        path_map[pid] = (phase3 / f"{pid}.pt", "radar")
    for pid in ("PJ4", "PJ5"):
        path_map[pid] = (cont / f"{pid}.pt", "jammer")
    for pid in ("PR4", "PR5", "R_EXT1", "R_PROBE2"):
        path_map[pid] = (cont / f"{pid}.pt", "radar")

    for offset, (pid, (path, role)) in enumerate(path_map.items()):
        _make_checkpoint(
            path,
            policy_id=pid,
            role=role,
            observation_dim=observation_dim,
            runtime=runtime,
            seed=89001 + offset,
        )

    jammer_weights = {pid: 0.0 for pid in EXPECTED_JAMMERS}
    jammer_weights.update({"J1": 0.20, "J3": 0.30, "PJ4": 0.50})
    radar_weights = {pid: 0.0 for pid in EXPECTED_RADARS}
    radar_weights.update({"R2": 0.30, "R3": 0.20, "R_EXT1": 0.50})
    manifest = {
        "protocol_id": "single_radar_psro_continuation_v0.1",
        "final_population": {
            "jammer": list(EXPECTED_JAMMERS),
            "radar": list(EXPECTED_RADARS),
        },
        "final_solution": {
            "value": 0.1,
            "jammer_meta": jammer_weights,
            "radar_meta": radar_weights,
        },
        "exploitability": {
            "closure_target_met": True,
            "epsilon_total": 0.1,
            "epsilon_jammer": 0.05,
            "epsilon_radar": 0.05,
        },
        "game_final_a_opened": False,
        "historical_final_c_used": False,
    }
    (root / "continuation" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return root


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="final_a.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="第 7 章单雷达零和博弈冻结 Game-Final-A 独立评估器。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_DEBUG_ROOT / "final_a")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.smoke:
        source_root = _make_smoke_source(args.output / "smoke_source")
        print("[FINAL-A] start mode=smoke episodes=4", flush=True)
        manifest = run_final_evaluation(
            source_root=source_root,
            output_dir=args.output / "evaluation",
            device=device,
            episode_seeds=range(1_100_800, 1_100_804),
            open_final_a=False,
        )
        print(
            f"[FINAL-A] complete game_final_a_opened={manifest.get('game_final_a_opened')}",
            flush=True,
        )
        summary = {
            "status": "ok",
            "methods": list(manifest["methods"]),
            "population_cells": len(manifest["population_crossplay"]),
            "external_cells": len(manifest["external_probe2"]),
            "game_final_a_opened": manifest["game_final_a_opened"],
            "training_performed": manifest["training_performed"],
        }
        (args.output / "smoke_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        return

    if args.source_root is None:
        parser.error("--canonical requires --source-root")
    print(
        f"[FINAL-A] start mode=Game-Final-A episodes={GAME_FINAL_A_STOP - GAME_FINAL_A_START}",
        flush=True,
    )
    manifest = run_final_evaluation(
        source_root=args.source_root,
        output_dir=args.output,
        device=device,
        episode_seeds=range(GAME_FINAL_A_START, GAME_FINAL_A_STOP),
        open_final_a=True,
    )
    print(
        f"[FINAL-A] complete game_final_a_opened={manifest.get('game_final_a_opened')}",
        flush=True,
    )


if __name__ == "__main__":
    main()

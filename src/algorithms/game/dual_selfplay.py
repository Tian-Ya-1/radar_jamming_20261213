"""拓展研究：2v1 双干扰机协同对抗自适应雷达的交替自博弈（MAPPO vs PPO，Phase-2 基线）。

将第 6 章的双干扰机 CTDE ``DualMAPPOAgent`` 与第 7 章的零和自适应雷达对抗结合，
构建 ``DualRadarGameEnv`` 上的交替最优响应基线（``J1 vs R0 -> R1 vs J1 -> ...``），
并额外统计双干扰机的同构/异构干扰协同频率，用于分析非传递对抗下的协同演化与策略循环。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试，仅跑 J1 -> R1）：
    python src/algorithms/game/dual_selfplay.py
正式运行：
    python src/algorithms/game/dual_selfplay.py --canonical --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Literal, Mapping, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import DualRadarGameEnv

from algorithms.agents.dual_action_mask import feasible_action_mask
from algorithms.agents.dual_mappo import (
    DualMAPPOAgent,
    DualMAPPOBatch,
    DualMAPPOConfig,
    compute_gae as compute_dual_gae,
    encode_mappo_observation,
)
from algorithms.agents.ppo import (
    PPOAgent,
    PPOConfig,
    RolloutBatch,
    compute_gae as compute_single_gae,
    load_ppo_config,
)
from algorithms.common.budgets import (
    GAME_SELFPLAY_EVALUATION_INTERVAL,
    GAME_SELFPLAY_TOTAL_STEPS,
)
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import DUAL_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import file_sha256, write_csv, write_json
from algorithms.game.selfplay import (
    _better_own_return,
    _own_reward,
    load_selfplay_checkpoint,
    model_checksum,
    save_selfplay_checkpoint,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/dual_selfplay）| "formal"（正式 6 阶段 -> local_runs/formal/dual_radar_game/...）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

Role = Literal["jammer", "radar"]

PROTOCOL_ID = "dual_radar_selfplay_v0.1"
ENVIRONMENT_ID = DUAL_RADAR_GAME_ENV_ID
SCENARIO_NAME = "dual_jammer_mdp_v1"
RESOURCE_CAPACITY = 0.5

# 与第 4~7 章完全隔离的 2v1 博弈种子分区
DUAL_GAME_TRAIN_START = 2_000_000
DUAL_GAME_TRAIN_STOP = 2_100_000
DUAL_GAME_VALIDATION_START = 2_100_000
DUAL_GAME_VALIDATION_CHECKPOINT_STOP = 2_100_200
DUAL_GAME_VALIDATION_STOP = 2_101_000
DUAL_GAME_FINAL_AUDIT_START = 2_120_000
DUAL_GAME_FINAL_AUDIT_STOP = 2_121_000

JAMMER_LOCAL_OBS_DIM = 7
JAMMER_SINGLE_ACTION_DIM = 10
RADAR_STATE_DIM = 8
RADAR_ACTION_DIM = 4

CANONICAL_STAGE_SEEDS: tuple[tuple[Role, int, int], ...] = (
    ("jammer", 1, 91001),
    ("radar", 1, 92001),
    ("jammer", 2, 91002),
    ("radar", 2, 92002),
    ("jammer", 3, 91003),
    ("radar", 3, 92003),
)


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="dual_selfplay.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "dual_selfplay"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--output",
        "local_runs/formal/dual_radar_game/phase3_source/phase2_source",
    )


@dataclass(frozen=True)
class DualSelfPlayRuntime:
    """2v1 博弈阶段单次近似最优响应（MAPPO/PPO）训练的步数与验证预算配置。"""

    total_steps: int = GAME_SELFPLAY_TOTAL_STEPS
    rollout_steps: int = 1_024
    evaluation_interval: int = GAME_SELFPLAY_EVALUATION_INTERVAL
    validation_episodes: int = 200
    update_epochs: int = 10
    minibatch_size: int = 256
    resource_capacity: float = RESOURCE_CAPACITY

    def __post_init__(self) -> None:
        for field_name in (
            "total_steps",
            "rollout_steps",
            "evaluation_interval",
            "validation_episodes",
            "update_epochs",
            "minibatch_size",
        ):
            if int(getattr(self, field_name)) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if not 0.0 < float(self.resource_capacity) <= 1.0:
            raise ValueError("resource_capacity must be in (0, 1]")
        if (
            self.validation_episodes
            > DUAL_GAME_VALIDATION_CHECKPOINT_STOP - DUAL_GAME_VALIDATION_START
        ):
            raise ValueError(
                "validation_episodes exceeds the frozen checkpoint subset"
            )


@dataclass(frozen=True)
class DualMatchSummary:
    """2v1 干扰机团队与自适应雷达策略在指定测试种子集上的对战与协同统计汇总。"""

    jammer_mean_return: float
    radar_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    jammer_1_action_frequencies: dict[str, float]
    jammer_2_action_frequencies: dict[str, float]
    radar_action_frequencies: dict[str, float]
    pattern_pair_frequencies: dict[str, float]
    heterogeneous_active_rate: float
    homogeneous_active_rate: float
    single_active_rate: float
    both_no_jam_rate: float


class FrozenDualPolicy(Protocol):
    """2v1 冻结策略统一接口（兼容规则雷达 R0、PPO 雷达与 MAPPO 双干扰机团队）。"""

    policy_id: str
    role: Role

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: DualRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int: ...

    def checksum(self) -> str: ...


class FixedDualNormalRadarPolicy:
    """初始固定规则雷达基线 ``R0:NORMAL``：始终执行动作 0（不采取抗干扰措施）。"""

    policy_id = "R0:NORMAL"
    role: Role = "radar"

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: DualRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        del observation, env, rng, deterministic
        return 0

    def checksum(self) -> str:
        return hashlib.sha256(self.policy_id.encode("utf-8")).hexdigest()


class FrozenDualMAPPOPolicy:
    """将已训练的双干扰机 ``DualMAPPOAgent`` 封装为只读冻结团队策略。"""

    def __init__(
        self,
        policy_id: str,
        agent: DualMAPPOAgent,
        *,
        resource_capacity: float = RESOURCE_CAPACITY,
    ) -> None:
        self.policy_id = str(policy_id)
        self.role: Role = "jammer"
        self.agent = agent
        self.resource_capacity = float(resource_capacity)

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: DualRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        global_state, local_obs = encode_mappo_observation(
            observation, resource_capacity=self.resource_capacity
        )
        masks = feasible_action_mask(env, observation)
        actions, _, _ = self.agent.select_actions(
            local_obs,
            masks,
            global_state,
            rng=rng,
            deterministic=deterministic,
        )
        return env.encode_joint_action(int(actions[0]), int(actions[1]))

    def checksum(self) -> str:
        return dual_mappo_checksum(self.agent)


class FrozenDualRadarPPOPolicy:
    """将 2v1 雷达侧 ``PPOAgent`` 封装为只读冻结策略。"""

    def __init__(
        self,
        policy_id: str,
        agent: PPOAgent,
        *,
        resource_capacity: float = RESOURCE_CAPACITY,
    ) -> None:
        self.policy_id = str(policy_id)
        self.role: Role = "radar"
        self.agent = agent
        self.resource_capacity = float(resource_capacity)

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: DualRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        del env
        global_state, _ = encode_mappo_observation(
            observation, resource_capacity=self.resource_capacity
        )
        action, _, _ = self.agent.act(
            global_state, rng, deterministic=deterministic
        )
        return int(action)

    def checksum(self) -> str:
        return model_checksum(self.agent)


def dual_mappo_checksum(agent: DualMAPPOAgent) -> str:
    """对 ``DualMAPPOAgent`` 全部 Actor 与 CentralCritic 参数计算确定性 SHA-256 摘要。"""

    digest = hashlib.sha256()
    for prefix, module in (("actors", agent.actors), ("critic", agent.critic)):
        for name, tensor in sorted(module.state_dict().items()):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(f"{prefix}.{name}".encode("utf-8"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def dual_selfplay_ppo_config(runtime: DualSelfPlayRuntime) -> PPOConfig:
    """构建 2v1 博弈雷达侧 ``PPOConfig``。"""

    base = load_ppo_config()
    return replace(
        base,
        total_steps=runtime.total_steps,
        rollout_steps=runtime.rollout_steps,
        evaluation_interval=runtime.evaluation_interval,
        validation_episodes=runtime.validation_episodes,
        update_epochs=runtime.update_epochs,
        minibatch_size=runtime.minibatch_size,
    )


def dual_selfplay_mappo_config(runtime: DualSelfPlayRuntime) -> DualMAPPOConfig:
    """构建 2v1 博弈干扰机团队 ``DualMAPPOConfig``（超参数与第 6 章保持一致）。"""

    return DualMAPPOConfig(
        update_epochs=runtime.update_epochs,
        minibatch_size=runtime.minibatch_size,
    )


def _rng(seed: int, namespace: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(namespace)]))


def _training_seed(episode_index: int) -> int:
    size = DUAL_GAME_TRAIN_STOP - DUAL_GAME_TRAIN_START
    return DUAL_GAME_TRAIN_START + (int(episode_index) % size)


def seed_dual_game(seed: int, *, deterministic_torch: bool = True) -> None:
    """设置 2v1 博弈算法独立随机种子。"""

    seed = int(seed)
    if seed <= 0:
        raise ValueError("dual game algorithm seed must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)


def save_dual_jammer_checkpoint(
    path: str | Path,
    *,
    agent: DualMAPPOAgent,
    metadata: Mapping[str, object],
) -> Path:
    destination = Path(path)
    agent.save_checkpoint(destination, metadata=metadata)
    return destination


def load_dual_jammer_checkpoint(
    path: str | Path,
    *,
    device: torch.device,
) -> tuple[DualMAPPOAgent, dict[str, object]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    config = DualMAPPOConfig(**dict(payload["config"]))
    agent, metadata = DualMAPPOAgent.load_checkpoint(
        path, config=config, device=device
    )
    return agent, dict(metadata)


def frozen_dual_policy_from_checkpoint(
    path: str | Path,
    *,
    policy_id: str,
    role: Role,
    device: torch.device,
) -> FrozenDualPolicy:
    """按角色从 checkpoint 重载 2v1 冻结策略（``jammer`` -> MAPPO, ``radar`` -> PPO）。"""

    if role == "jammer":
        agent, metadata = load_dual_jammer_checkpoint(path, device=device)
        if str(metadata.get("role")) != "jammer":
            raise ValueError("checkpoint role does not match jammer")
        capacity = float(metadata.get("resource_capacity", RESOURCE_CAPACITY))
        return FrozenDualMAPPOPolicy(policy_id, agent, resource_capacity=capacity)
    if role == "radar":
        agent, metadata = load_selfplay_checkpoint(path, device=device)
        if str(metadata.get("role")) != "radar":
            raise ValueError("checkpoint role does not match radar")
        if agent.action_dim != RADAR_ACTION_DIM:
            raise ValueError("checkpoint action dimension does not match radar")
        capacity = float(metadata.get("resource_capacity", RESOURCE_CAPACITY))
        return FrozenDualRadarPPOPolicy(policy_id, agent, resource_capacity=capacity)
    raise ValueError(f"unsupported role: {role}")


def _pattern_of(action_name: str) -> str:
    if action_name == "NO_JAM":
        return "NO_JAM"
    return action_name.rsplit("_", 1)[0]


def _summarize_match_records(
    *,
    returns: Sequence[float],
    successes: Sequence[float],
    lengths: Sequence[float],
    resources: Sequence[float],
    j1_counts: Mapping[str, int],
    j2_counts: Mapping[str, int],
    radar_counts: Mapping[str, int],
    pair_counts: Mapping[str, int],
    hetero_steps: int,
    homo_steps: int,
    single_steps: int,
    no_jam_steps: int,
    total_steps: int,
) -> DualMatchSummary:
    denom = max(total_steps, 1)
    mean_return = float(np.mean(returns))
    return DualMatchSummary(
        jammer_mean_return=mean_return,
        radar_mean_return=-mean_return,
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
        jammer_1_action_frequencies={
            k: float(v / denom) for k, v in sorted(j1_counts.items())
        },
        jammer_2_action_frequencies={
            k: float(v / denom) for k, v in sorted(j2_counts.items())
        },
        radar_action_frequencies={
            k: float(v / denom) for k, v in sorted(radar_counts.items())
        },
        pattern_pair_frequencies={
            k: float(v / denom) for k, v in sorted(pair_counts.items())
        },
        heterogeneous_active_rate=float(hetero_steps / denom),
        homogeneous_active_rate=float(homo_steps / denom),
        single_active_rate=float(single_steps / denom),
        both_no_jam_rate=float(no_jam_steps / denom),
    )


def evaluate_dual_match(
    jammer: FrozenDualPolicy,
    radar: FrozenDualPolicy,
    episode_seeds: Sequence[int] | range,
    *,
    deterministic: bool = True,
    policy_seed: int = 99001,
) -> DualMatchSummary:
    """在指定种子集上评估冻结的 2v1 干扰机团队与雷达策略，返回收益与协同分布。"""

    if jammer.role != "jammer" or radar.role != "radar":
        raise ValueError("evaluate_dual_match requires jammer and radar policies")

    env = DualRadarGameEnv(SCENARIO_NAME, debug_truth=False)
    jammer_rng = _rng(policy_seed, 1)
    radar_rng = _rng(policy_seed, 2)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    j1_counts: dict[str, int] = {}
    j2_counts: dict[str, int] = {}
    radar_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    hetero_steps = 0
    homo_steps = 0
    single_steps = 0
    no_jam_steps = 0
    total_steps = 0

    for seed in episode_seeds:
        observation, _ = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        episode_resource = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            jammer_joint = jammer.act(
                observation, env, jammer_rng, deterministic=deterministic
            )
            radar_action = radar.act(
                observation, env, radar_rng, deterministic=deterministic
            )
            observation, reward, terminated, truncated, info = env.step(
                (jammer_joint, radar_action)
            )
            episode_return += float(reward)
            episode_resource += float(info.get("resource_used", 0.0))

            a1_name = str(info["action_1"])
            a2_name = str(info["action_2"])
            r_name = str(info["radar_action"])
            j1_counts[a1_name] = j1_counts.get(a1_name, 0) + 1
            j2_counts[a2_name] = j2_counts.get(a2_name, 0) + 1
            radar_counts[r_name] = radar_counts.get(r_name, 0) + 1

            p1, p2 = _pattern_of(a1_name), _pattern_of(a2_name)
            pair_key = f"{p1}|{p2}"
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
            if p1 == "NO_JAM" and p2 == "NO_JAM":
                no_jam_steps += 1
            elif p1 == "NO_JAM" or p2 == "NO_JAM":
                single_steps += 1
            elif p1 != p2:
                hetero_steps += 1
            else:
                homo_steps += 1
            total_steps += 1
            final_info = info
            done = bool(terminated or truncated)

        returns.append(episode_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(float(env.state.step_index if env.state is not None else 0))
        resources.append(episode_resource)

    env.close()
    return _summarize_match_records(
        returns=returns,
        successes=successes,
        lengths=lengths,
        resources=resources,
        j1_counts=j1_counts,
        j2_counts=j2_counts,
        radar_counts=radar_counts,
        pair_counts=pair_counts,
        hetero_steps=hetero_steps,
        homo_steps=homo_steps,
        single_steps=single_steps,
        no_jam_steps=no_jam_steps,
        total_steps=total_steps,
    )


def dual_summary_dict(summary: DualMatchSummary) -> dict[str, object]:
    """将 ``DualMatchSummary`` 展开为适合写入 JSON / CSV 的扁平字典。"""

    return {
        "jammer_mean_return": summary.jammer_mean_return,
        "radar_mean_return": summary.radar_mean_return,
        "success_rate": summary.success_rate,
        "mean_episode_length": summary.mean_episode_length,
        "mean_resource_used": summary.mean_resource_used,
        "heterogeneous_active_rate": summary.heterogeneous_active_rate,
        "homogeneous_active_rate": summary.homogeneous_active_rate,
        "single_active_rate": summary.single_active_rate,
        "both_no_jam_rate": summary.both_no_jam_rate,
        "jammer_1_action_frequencies": summary.jammer_1_action_frequencies,
        "jammer_2_action_frequencies": summary.jammer_2_action_frequencies,
        "radar_action_frequencies": summary.radar_action_frequencies,
        "pattern_pair_frequencies": summary.pattern_pair_frequencies,
    }


def write_dual_crossplay_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    """将 2v1 交叉对战及协同频率统计导出为 CSV。"""

    encoded_rows: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        for key in (
            "jammer_1_action_frequencies",
            "jammer_2_action_frequencies",
            "radar_action_frequencies",
            "pattern_pair_frequencies",
        ):
            if key in item:
                item[key] = json.dumps(item[key], sort_keys=True)
        encoded_rows.append(item)
    write_csv(path, encoded_rows)


def _validation_summary(
    role: Role,
    learner: DualMAPPOAgent | PPOAgent,
    opponent: FrozenDualPolicy,
    *,
    policy_id: str,
    runtime: DualSelfPlayRuntime,
) -> DualMatchSummary:
    seeds = range(
        DUAL_GAME_VALIDATION_START,
        DUAL_GAME_VALIDATION_START + runtime.validation_episodes,
    )
    if role == "jammer":
        assert isinstance(learner, DualMAPPOAgent)
        candidate: FrozenDualPolicy = FrozenDualMAPPOPolicy(
            policy_id, learner, resource_capacity=runtime.resource_capacity
        )
        return evaluate_dual_match(candidate, opponent, seeds, deterministic=True)
    assert isinstance(learner, PPOAgent)
    candidate = FrozenDualRadarPPOPolicy(
        policy_id, learner, resource_capacity=runtime.resource_capacity
    )
    return evaluate_dual_match(opponent, candidate, seeds, deterministic=True)


def _collect_jammer_rollout(
    *,
    learner: DualMAPPOAgent,
    opponent: FrozenDualPolicy,
    env: DualRadarGameEnv,
    state_cursor: dict[str, object],
    learner_rng: np.random.Generator,
    opponent_rng: np.random.Generator,
    rollout_end: int,
    runtime: DualSelfPlayRuntime,
    config: DualMAPPOConfig,
) -> DualMAPPOBatch:
    states: list[np.ndarray] = []
    locals_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    log_probs_list: list[np.ndarray] = []
    values: list[float] = []
    rewards: list[float] = []
    dones: list[float] = []

    obs = state_cursor["obs"]
    assert isinstance(obs, Mapping)
    while int(state_cursor["global_step"]) < rollout_end:
        global_state, local_obs = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        masks = feasible_action_mask(env, obs)
        actions, log_probs, value = learner.select_actions(
            local_obs, masks, global_state, rng=learner_rng, deterministic=False
        )
        joint_jammer = env.encode_joint_action(int(actions[0]), int(actions[1]))
        radar_action = opponent.act(obs, env, opponent_rng, deterministic=False)
        next_obs, jammer_reward, terminated, truncated, info = env.step(
            (joint_jammer, radar_action)
        )
        if info["action_fallback_1"] or info["action_fallback_2"]:
            raise RuntimeError("MAPPO game training selected an infeasible action")
        done = bool(terminated or truncated)

        states.append(global_state)
        locals_list.append(local_obs)
        masks_list.append(masks)
        actions_list.append(actions)
        log_probs_list.append(log_probs)
        values.append(float(value))
        rewards.append(float(jammer_reward))
        dones.append(float(done))

        state_cursor["global_step"] = int(state_cursor["global_step"]) + 1
        obs = next_obs
        if done and int(state_cursor["global_step"]) < runtime.total_steps:
            state_cursor["episode_index"] = int(state_cursor["episode_index"]) + 1
            obs, _ = env.reset(
                seed=_training_seed(int(state_cursor["episode_index"]))
            )
    state_cursor["obs"] = obs

    if bool(dones[-1]):
        next_value = 0.0
    else:
        next_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        next_value = learner.value(next_state)

    advantages, returns = compute_dual_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    return DualMAPPOBatch(
        global_states=np.asarray(states, dtype=np.float32),
        agent_observations=np.asarray(locals_list, dtype=np.float32),
        action_masks=np.asarray(masks_list, dtype=np.bool_),
        actions=np.asarray(actions_list, dtype=np.int64),
        log_probs=np.asarray(log_probs_list, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )


def _collect_radar_rollout(
    *,
    learner: PPOAgent,
    opponent: FrozenDualPolicy,
    env: DualRadarGameEnv,
    state_cursor: dict[str, object],
    learner_rng: np.random.Generator,
    opponent_rng: np.random.Generator,
    rollout_end: int,
    runtime: DualSelfPlayRuntime,
    config: PPOConfig,
) -> RolloutBatch:
    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []

    obs = state_cursor["obs"]
    assert isinstance(obs, Mapping)
    while int(state_cursor["global_step"]) < rollout_end:
        global_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        radar_action, log_prob, value = learner.act(
            global_state, learner_rng, deterministic=False
        )
        jammer_joint = opponent.act(obs, env, opponent_rng, deterministic=False)
        next_obs, jammer_reward, terminated, truncated, _ = env.step(
            (jammer_joint, radar_action)
        )
        done = bool(terminated or truncated)

        observations.append(global_state.copy())
        actions.append(int(radar_action))
        rewards.append(_own_reward("radar", float(jammer_reward)))
        dones.append(float(done))
        log_probs.append(float(log_prob))
        values.append(float(value))

        state_cursor["global_step"] = int(state_cursor["global_step"]) + 1
        obs = next_obs
        if done and int(state_cursor["global_step"]) < runtime.total_steps:
            state_cursor["episode_index"] = int(state_cursor["episode_index"]) + 1
            obs, _ = env.reset(
                seed=_training_seed(int(state_cursor["episode_index"]))
            )
    state_cursor["obs"] = obs

    if bool(dones[-1]):
        next_value = 0.0
    else:
        next_state, _ = encode_mappo_observation(
            obs, resource_capacity=runtime.resource_capacity
        )
        next_value = learner.value(next_state)

    advantages, returns = compute_single_gae(
        np.asarray(rewards, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        next_value=next_value,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    return RolloutBatch(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        advantages=advantages,
        returns=returns,
    )


def train_dual_best_response(
    *,
    role: Role,
    generation: int,
    algorithm_seed: int,
    opponent: FrozenDualPolicy,
    opponent_identity: str,
    checkpoint_path: str | Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
) -> tuple[DualMAPPOAgent | PPOAgent, Path, dict[str, object], list[dict[str, object]]]:
    """针对单个冻结对手训练 2v1 近似最优响应（干扰机侧为 MAPPO，雷达侧为 PPO）。"""

    if generation <= 0:
        raise ValueError("generation must be positive")
    expected_opponent: Role = "radar" if role == "jammer" else "jammer"
    if opponent.role != expected_opponent:
        raise ValueError("learner/opponent role mismatch")

    runtime = runtime or DualSelfPlayRuntime()
    seed_dual_game(int(algorithm_seed))
    env = DualRadarGameEnv(SCENARIO_NAME, debug_truth=False)
    policy_id = f"{role[0].upper()}{generation}"

    first_obs, _ = env.reset(seed=_training_seed(0))
    initial_state, initial_locals = encode_mappo_observation(
        first_obs, resource_capacity=runtime.resource_capacity
    )

    if role == "jammer":
        mappo_cfg = dual_selfplay_mappo_config(runtime)
        learner: DualMAPPOAgent | PPOAgent = DualMAPPOAgent(
            n_agents=2,
            agent_observation_dim=int(initial_locals.shape[1]),
            action_dim=env.n_single_actions,
            state_dim=int(initial_state.size),
            config=mappo_cfg,
            device=device,
        )
    else:
        ppo_cfg = dual_selfplay_ppo_config(runtime)
        learner = PPOAgent(
            int(initial_state.size), RADAR_ACTION_DIM, ppo_cfg, device
        )

    learner_rng = _rng(algorithm_seed, 101)
    opponent_rng = _rng(algorithm_seed, 102)
    minibatch_rng = _rng(algorithm_seed, 103)
    opponent_before = opponent.checksum()

    cursor: dict[str, object] = {
        "obs": first_obs,
        "episode_index": 0,
        "global_step": 0,
    }
    logs: list[dict[str, object]] = []
    best: tuple[float, int] | None = None
    destination = Path(checkpoint_path)

    while int(cursor["global_step"]) < runtime.total_steps:
        current_step = int(cursor["global_step"])
        next_val = (
            (current_step // runtime.evaluation_interval) + 1
        ) * runtime.evaluation_interval
        rollout_end = min(
            current_step + runtime.rollout_steps, next_val, runtime.total_steps
        )
        if role == "jammer":
            assert isinstance(learner, DualMAPPOAgent)
            batch = _collect_jammer_rollout(
                learner=learner,
                opponent=opponent,
                env=env,
                state_cursor=cursor,
                learner_rng=learner_rng,
                opponent_rng=opponent_rng,
                rollout_end=rollout_end,
                runtime=runtime,
                config=mappo_cfg,
            )
            learner.anneal_learning_rate(
                int(cursor["global_step"]) / max(runtime.total_steps, 1)
            )
            metrics = learner.update(batch, minibatch_rng)
        else:
            assert isinstance(learner, PPOAgent)
            batch_single = _collect_radar_rollout(
                learner=learner,
                opponent=opponent,
                env=env,
                state_cursor=cursor,
                learner_rng=learner_rng,
                opponent_rng=opponent_rng,
                rollout_end=rollout_end,
                runtime=runtime,
                config=ppo_cfg,
            )
            learner.anneal_learning_rate(
                int(cursor["global_step"]) / max(runtime.total_steps, 1)
            )
            metrics = learner.update(batch_single, minibatch_rng)

        updated_step = int(cursor["global_step"])
        logs.append(
            {
                "record_type": "update",
                "policy_id": policy_id,
                "role": role,
                "global_step": updated_step,
                **metrics,
            }
        )

        if (
            updated_step % runtime.evaluation_interval == 0
            or updated_step == runtime.total_steps
        ):
            summary = _validation_summary(
                role, learner, opponent, policy_id=policy_id, runtime=runtime
            )
            own_return = _own_reward(role, summary.jammer_mean_return)
            print_validation_progress(
                ValidationEvent(
                    family="DUAL_SELFPLAY",
                    algorithm=f"{policy_id}_vs_{opponent.policy_id}",
                    step=updated_step,
                    total_steps=runtime.total_steps,
                    mean_return=float(own_return),
                    success_rate=float(summary.success_rate),
                    train_metrics=interval_log_means(
                        logs,
                        record_type="update",
                        keys=("loss", "policy_loss", "value_loss", "entropy"),
                    ),
                )
            )
            logs.append(
                {
                    "record_type": "validation",
                    "policy_id": policy_id,
                    "role": role,
                    "global_step": updated_step,
                    "validation_own_mean_return": own_return,
                    "validation_jammer_mean_return": summary.jammer_mean_return,
                    "validation_success_rate": summary.success_rate,
                    "heterogeneous_active_rate": summary.heterogeneous_active_rate,
                }
            )
            candidate = (float(own_return), updated_step)
            if _better_own_return(candidate, best):
                best = candidate
                metadata: dict[str, object] = {
                    "protocol_id": PROTOCOL_ID,
                    "environment_id": ENVIRONMENT_ID,
                    "policy_id": policy_id,
                    "role": role,
                    "generation": int(generation),
                    "algorithm_seed": int(algorithm_seed),
                    "global_step": updated_step,
                    "resource_capacity": runtime.resource_capacity,
                    "opponent_policy_id": opponent.policy_id,
                    "opponent_identity": opponent_identity,
                    "opponent_checksum": opponent_before,
                    "validation_own_mean_return": float(own_return),
                    "validation_jammer_mean_return": float(summary.jammer_mean_return),
                    "validation_success_rate": float(summary.success_rate),
                    "heterogeneous_active_rate": float(
                        summary.heterogeneous_active_rate
                    ),
                    "fresh_policy_initialization": True,
                }
                if role == "jammer":
                    assert isinstance(learner, DualMAPPOAgent)
                    save_dual_jammer_checkpoint(
                        destination, agent=learner, metadata=metadata
                    )
                else:
                    assert isinstance(learner, PPOAgent)
                    save_selfplay_checkpoint(
                        destination, agent=learner, metadata=metadata
                    )

    env.close()
    if opponent.checksum() != opponent_before:
        raise RuntimeError("frozen opponent checksum changed during training")
    if best is None or not destination.is_file():
        raise RuntimeError("no 2v1 self-play checkpoint selected")

    if role == "jammer":
        selected, metadata = load_dual_jammer_checkpoint(destination, device=device)
        return selected, destination, metadata, logs
    selected_ppo, metadata = load_selfplay_checkpoint(destination, device=device)
    return selected_ppo, destination, metadata, logs


def run_dual_selfplay(
    *,
    output_dir: str | Path,
    device: torch.device,
    runtime: DualSelfPlayRuntime | None = None,
    stage_seeds: Sequence[tuple[Role, int, int]] = CANONICAL_STAGE_SEEDS,
    crossplay_seeds: Sequence[int] | range = range(
        DUAL_GAME_VALIDATION_START, DUAL_GAME_VALIDATION_STOP
    ),
) -> dict[str, object]:
    """执行 2v1 交替自博弈并输出冻结策略池、交叉对战表与协同分布。"""

    runtime = runtime or DualSelfPlayRuntime()
    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    jammer_policies: dict[str, FrozenDualPolicy] = {}
    radar_policies: dict[str, FrozenDualPolicy] = {
        "R0": FixedDualNormalRadarPolicy()
    }
    latest_jammer = ""
    latest_radar = "R0"
    stage_records: list[dict[str, object]] = []
    checkpoint_paths: dict[str, str] = {}

    for role, generation, algo_seed in stage_seeds:
        if role == "jammer":
            opponent_id = latest_radar
            opponent = radar_policies[opponent_id]
        else:
            opponent_id = latest_jammer
            opponent = jammer_policies[opponent_id]

        policy_id = f"{role[0].upper()}{generation}"
        agent, ckpt_path, metadata, _ = train_dual_best_response(
            role=role,
            generation=generation,
            algorithm_seed=int(algo_seed),
            opponent=opponent,
            opponent_identity=opponent_id,
            checkpoint_path=checkpoint_dir / f"{policy_id}.pt",
            device=device,
            runtime=runtime,
        )
        if role == "jammer":
            assert isinstance(agent, DualMAPPOAgent)
            frozen: FrozenDualPolicy = FrozenDualMAPPOPolicy(
                policy_id, agent, resource_capacity=runtime.resource_capacity
            )
            jammer_policies[policy_id] = frozen
            latest_jammer = policy_id
        else:
            assert isinstance(agent, PPOAgent)
            frozen = FrozenDualRadarPPOPolicy(
                policy_id, agent, resource_capacity=runtime.resource_capacity
            )
            radar_policies[policy_id] = frozen
            latest_radar = policy_id

        checkpoint_paths[policy_id] = str(ckpt_path)
        stage_records.append(
            {
                "policy_id": policy_id,
                "role": role,
                "generation": int(generation),
                "algorithm_seed": int(algo_seed),
                "opponent_id": opponent_id,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": file_sha256(ckpt_path),
                "selected_step": int(metadata["global_step"]),
                "validation_own_mean_return": float(
                    metadata["validation_own_mean_return"]
                ),
            }
        )

    crossplay_rows: list[dict[str, object]] = []
    for jammer_id, jammer in jammer_policies.items():
        for radar_id, radar in radar_policies.items():
            summary = evaluate_dual_match(
                jammer, radar, crossplay_seeds, deterministic=True
            )
            crossplay_rows.append(
                {"jammer": jammer_id, "radar": radar_id, **dual_summary_dict(summary)}
            )

    write_dual_crossplay_csv(output / "game_val_crossplay.csv", crossplay_rows)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "runtime": asdict(runtime),
        "stages": stage_records,
        "checkpoints": checkpoint_paths,
        "jammer_ids": list(jammer_policies),
        "radar_ids": list(radar_policies),
        "crossplay": crossplay_rows,
    }
    write_json(output / "manifest.json", manifest, sort_keys=True)
    return manifest


def main(argv: Iterable[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="dual_selfplay.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="2v1 双干扰机协同对抗自适应雷达交替自博弈（MAPPO vs PPO）。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(effective_argv)

    if args.output is None:
        args.output = (
            DEFAULT_DEBUG_ROOT / "dual_selfplay"
            if args.smoke
            else Path("local_runs/formal/dual_radar_game/phase3_source/phase2_source")
        )
    args.output.mkdir(parents=True, exist_ok=True)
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
        manifest = run_dual_selfplay(
            output_dir=args.output,
            device=device,
            runtime=runtime,
            stage_seeds=CANONICAL_STAGE_SEEDS[:2],
            crossplay_seeds=range(
                DUAL_GAME_VALIDATION_START, DUAL_GAME_VALIDATION_START + 2
            ),
        )
        write_json(
            args.output / "smoke_summary.json",
            {
                "status": "ok",
                "jammer_ids": manifest["jammer_ids"],
                "radar_ids": manifest["radar_ids"],
                "crossplay_cells": len(manifest["crossplay"]),
            },
            sort_keys=True,
        )
        return

    run_dual_selfplay(output_dir=args.output, device=device)


if __name__ == "__main__":
    main()

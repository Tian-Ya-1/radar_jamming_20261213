"""第7章单干扰机-单雷达零和马尔可夫博弈的交替 PPO 自博弈（Phase-2 基线）。

Phase-2 实现“最新对抗最新（latest-vs-latest）”交替最优响应基线：
每轮从随机初始化出发，针对上一轮冻结的单一对手训练一个近似最优响应 PPO 策略
（顺序：J1 vs R0 -> R1 vs J1 -> J2 vs R1 -> R2 vs J2 -> J3 vs R2 -> R3 vs J3）。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试，仅跑 J1 -> R1）：
    python src/algorithms/game/selfplay.py
正式运行：
    python src/algorithms/game/selfplay.py --canonical --device cuda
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

from radar_jamming_env import FlatObservationWrapper, SingleRadarGameEnv

from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.agents.ppo import (
    PPOAgent,
    PPOConfig,
    RolloutBatch,
    compute_gae,
    load_ppo_config,
)
from algorithms.common.budgets import (
    GAME_SELFPLAY_EVALUATION_INTERVAL,
    GAME_SELFPLAY_TOTAL_STEPS,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import SINGLE_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import (
    file_sha256,
    write_crossplay_csv,
    write_json,
)

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/selfplay）| "formal"（正式 6 阶段 -> local_runs/formal/single_radar_game/...）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

Role = Literal["jammer", "radar"]


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="selfplay.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "selfplay"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--output",
        "local_runs/formal/single_radar_game/phase3_source/phase2_source",
    )

PROTOCOL_ID = "single_radar_selfplay_v0.1"
ENVIRONMENT_ID = SINGLE_RADAR_GAME_ENV_ID
# 第7章博弈专用随机种子分区（与第4~6章 Final-C 完全隔离）
GAME_TRAIN_START = 1_000_000
GAME_TRAIN_STOP = 1_100_000
GAME_VALIDATION_START = 1_100_000
GAME_VALIDATION_CHECKPOINT_STOP = 1_100_200  # checkpoint 选择用 200 回合验证子集
GAME_VALIDATION_STOP = 1_101_000             # 完整 Game-Val 1000 回合交叉对战集
GAME_FINAL_A_START = 1_200_000               # 一次性留出测试集 Game-Final-A
GAME_FINAL_A_STOP = 1_201_000

JAMMER_ACTION_DIM = 10  # 干扰机 10 维离散动作
RADAR_ACTION_DIM = 4    # 雷达 4 维抗干扰动作（含 NORMAL）

# 冻结的 6 阶段交替训练序列：(训练方角色, 代数编号, 独立算法种子)
CANONICAL_STAGE_SEEDS: tuple[tuple[Role, int, int], ...] = (
    ("jammer", 1, 71001),
    ("radar", 1, 72001),
    ("jammer", 2, 71002),
    ("radar", 2, 72002),
    ("jammer", 3, 71003),
    ("radar", 3, 72003),
)


@dataclass(frozen=True)
class SelfPlayRuntime:
    """博弈阶段单次近似最优响应（BR）PPO 训练的步数与验证预算配置。"""

    total_steps: int = GAME_SELFPLAY_TOTAL_STEPS
    rollout_steps: int = 1_024
    evaluation_interval: int = GAME_SELFPLAY_EVALUATION_INTERVAL
    validation_episodes: int = 200
    update_epochs: int = 10
    minibatch_size: int = 256

    def __post_init__(self) -> None:
        values = asdict(self)
        if any(int(value) <= 0 for value in values.values()):
            raise ValueError("all self-play runtime values must be positive")
        if (
            self.validation_episodes
            > GAME_VALIDATION_CHECKPOINT_STOP - GAME_VALIDATION_START
        ):
            raise ValueError(
                "validation_episodes exceeds the frozen checkpoint subset"
            )


@dataclass(frozen=True)
class MatchSummary:
    """一对干扰机与雷达策略在指定测试种子集上的零和对战统计汇总。"""

    jammer_mean_return: float
    radar_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    jammer_action_frequencies: dict[str, float]
    radar_action_frequencies: dict[str, float]


class FrozenPolicy(Protocol):
    """冻结策略统一协议接口（兼容固定规则雷达 R0 与冻结 PPO 策略）。"""

    policy_id: str
    role: Role

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int: ...

    def checksum(self) -> str: ...


class FixedNormalRadarPolicy:
    """初始固定规则雷达基线 ``R0:NORMAL``：始终执行动作 0（不采取抗干扰措施）。"""

    policy_id = "R0:NORMAL"
    role: Role = "radar"

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        """忽略观测，恒定返回常规工作模式动作索引 0。"""

        del observation, rng, deterministic
        return 0

    def checksum(self) -> str:
        """返回策略标识的 SHA-256 哈希，用于验证冻结对手未被修改。"""

        return hashlib.sha256(self.policy_id.encode("utf-8")).hexdigest()


class FrozenPPOPolicy:
    """将已训练好的 ``PPOAgent`` 封装为只读冻结策略，供对手采样与交叉对战使用。"""

    def __init__(self, policy_id: str, role: Role, agent: PPOAgent) -> None:
        self.policy_id = str(policy_id)
        self.role = role
        self.agent = agent

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        """调用底层 PPO 策略网络输出离散动作索引。"""

        action, _log_prob, _value = self.agent.act(
            np.asarray(observation, dtype=np.float32),
            rng,
            deterministic=deterministic,
        )
        return int(action)

    def checksum(self) -> str:
        """计算当前模型参数的确定性 SHA-256 摘要，用于断言冻结对手权重不变。"""

        return model_checksum(self.agent)


def action_dim(role: Role) -> int:
    """返回指定博弈角色（``jammer`` 或 ``radar``）的离散动作空间维度。"""

    if role == "jammer":
        return JAMMER_ACTION_DIM
    if role == "radar":
        return RADAR_ACTION_DIM
    raise ValueError(f"unsupported role: {role}")


def opponent_role(role: Role) -> Role:
    """返回博弈对手角色名称。"""

    return "radar" if role == "jammer" else "jammer"


def seed_selfplay(seed: int, *, deterministic_torch: bool = True) -> None:
    """设置第7章博弈算法的独立随机种子（不放宽单干扰机 61001 基准守卫）。"""

    seed = int(seed)
    if seed <= 0:
        raise ValueError("self-play algorithm seed must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)


def model_checksum(agent: PPOAgent) -> str:
    """对 PPO 网络全部参数张量的名称、类型、形状与字节流计算 SHA-256 摘要。"""

    digest = hashlib.sha256()
    for name, tensor in sorted(agent.model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def checkpoint_sha256(path: str | Path) -> str:
    """计算 checkpoint 文件的 SHA-256 哈希（委托至 ``common.reporting.file_sha256``）。"""

    return file_sha256(path)


def selfplay_ppo_config(runtime: SelfPlayRuntime) -> PPOConfig:
    """复用冻结 PPO 核心超参数，仅覆盖第7章博弈阶段的步数与验证预算。"""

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


def _rng(seed: int, namespace: int) -> np.random.Generator:
    """按 ``[seed, namespace]`` 派生独立的 NumPy 随机数生成器。"""

    return np.random.default_rng(np.random.SeedSequence([int(seed), int(namespace)]))


def _training_seed(step_episode_index: int) -> int:
    """将回合计数映射至博弈训练种子区间 ``[1000000, 1099999]``。"""

    size = GAME_TRAIN_STOP - GAME_TRAIN_START
    return GAME_TRAIN_START + (int(step_episode_index) % size)


def _joint_action(
    role: Role, learner_action: int, opponent_action: int
) -> tuple[int, int]:
    """按环境约定顺序 ``(jammer_action, radar_action)`` 组装联合动作元组。"""

    if role == "jammer":
        return int(learner_action), int(opponent_action)
    return int(opponent_action), int(learner_action)


def _own_reward(role: Role, jammer_reward: float) -> float:
    """严格零和收益转换：干扰机取 ``+r``，雷达取 ``-r``。"""

    return float(jammer_reward if role == "jammer" else -jammer_reward)


def _better_own_return(
    candidate: tuple[float, int], incumbent: tuple[float, int] | None
) -> bool:
    """纯收益比较规则：更高自身平均收益胜出，完全相等时保留更早步数的 checkpoint。"""

    if incumbent is None:
        return True
    if candidate[0] > incumbent[0]:
        return True
    return False


def save_selfplay_checkpoint(
    path: str | Path,
    *,
    agent: PPOAgent,
    metadata: Mapping[str, object],
) -> Path:
    """保存第7章博弈 PPO 策略权重、优化器状态及阶段元数据。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": agent.model.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "observation_dim": agent.observation_dim,
            "action_dim": agent.action_dim,
            "ppo_config": asdict(agent.config),
            "metadata": dict(metadata),
        },
        destination,
    )
    return destination


def load_selfplay_checkpoint(
    path: str | Path,
    *,
    device: torch.device,
) -> tuple[PPOAgent, dict[str, object]]:
    """加载第7章博弈 PPO 策略 checkpoint 并返回 ``(PPOAgent, metadata)``。"""

    payload = torch.load(Path(path), map_location=device, weights_only=False)
    config_raw = dict(payload["ppo_config"])
    config_raw["hidden_sizes"] = tuple(config_raw["hidden_sizes"])
    config = PPOConfig(**config_raw)
    agent = PPOAgent(
        int(payload["observation_dim"]),
        int(payload["action_dim"]),
        config,
        device,
    )
    agent.model.load_state_dict(payload["model_state_dict"])
    agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
    return agent, dict(payload["metadata"])


def frozen_policy_from_checkpoint(
    path: str | Path,
    *,
    policy_id: str,
    role: Role,
    device: torch.device,
) -> FrozenPPOPolicy:
    """从 checkpoint 文件加载并校验角色与动作维度，封装为 ``FrozenPPOPolicy``。"""

    agent, metadata = load_selfplay_checkpoint(path, device=device)
    if str(metadata.get("role")) != role:
        raise ValueError(
            "checkpoint role does not match requested frozen policy role"
        )
    if agent.action_dim != action_dim(role):
        raise ValueError("checkpoint action dimension does not match role")
    return FrozenPPOPolicy(policy_id, role, agent)


def evaluate_match(
    jammer: FrozenPolicy,
    radar: FrozenPolicy,
    episode_seeds: Sequence[int] | range,
    *,
    deterministic: bool = True,
    policy_seed: int = 99001,
) -> MatchSummary:
    """在指定种子集上评估一对冻结的干扰机与雷达策略，返回收益、成功率与动作频率。"""

    if jammer.role != "jammer" or radar.role != "radar":
        raise ValueError("evaluate_match requires jammer and radar policies")

    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    jammer_rng = _rng(policy_seed, 1)
    radar_rng = _rng(policy_seed, 2)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    jammer_counts: dict[str, int] = {}
    radar_counts: dict[str, int] = {}
    total_actions = 0

    for seed in episode_seeds:
        observation, _ = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        episode_resource = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            jammer_action = jammer.act(
                np.asarray(observation), jammer_rng, deterministic=deterministic
            )
            radar_action = radar.act(
                np.asarray(observation), radar_rng, deterministic=deterministic
            )
            observation, reward, terminated, truncated, info = env.step(
                (jammer_action, radar_action)
            )
            episode_return += float(reward)
            episode_resource += float(info.get("resource_used", 0.0))
            jammer_name = str(info["jammer_action"])
            radar_name = str(info["radar_action"])
            jammer_counts[jammer_name] = jammer_counts.get(jammer_name, 0) + 1
            radar_counts[radar_name] = radar_counts.get(radar_name, 0) + 1
            total_actions += 1
            final_info = info
            done = bool(terminated or truncated)

        returns.append(episode_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(
            float(base_env.state.step_index if base_env.state is not None else 0)
        )
        resources.append(episode_resource)

    env.close()
    denom = max(total_actions, 1)
    return MatchSummary(
        jammer_mean_return=float(np.mean(returns)),
        radar_mean_return=float(-np.mean(returns)),
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
        jammer_action_frequencies={
            key: float(value / denom)
            for key, value in sorted(jammer_counts.items())
        },
        radar_action_frequencies={
            key: float(value / denom) for key, value in sorted(radar_counts.items())
        },
    )


def _validation_summary(
    role: Role,
    learner: PPOAgent,
    opponent: FrozenPolicy,
    *,
    generation: int,
) -> MatchSummary:
    """在 200 回合验证子集上以确定性方式评估当前学习者对抗冻结对手的表现。"""

    learner_policy = FrozenPPOPolicy(
        f"{role[0].upper()}{generation}:candidate",
        role,
        learner,
    )
    seeds = range(GAME_VALIDATION_START, GAME_VALIDATION_CHECKPOINT_STOP)
    if role == "jammer":
        return evaluate_match(learner_policy, opponent, seeds, deterministic=True)
    return evaluate_match(opponent, learner_policy, seeds, deterministic=True)


@dataclass
class _SelfPlayCursor:
    """跨 rollout 采样块维护的环境游标（当前观测、回合序号与全局步数）。"""

    observation: np.ndarray
    episode_index: int = 0
    global_step: int = 0


def _collect_selfplay_rollout(
    *,
    role: Role,
    learner: PPOAgent,
    opponent: FrozenPolicy,
    env,
    cursor: _SelfPlayCursor,
    learner_rng: np.random.Generator,
    opponent_rng: np.random.Generator,
    rollout_end: int,
    config: PPOConfig,
) -> RolloutBatch:
    """对抗单个冻结对手采集一段 on-policy 轨迹并计算学习者视角的 GAE 优势。"""

    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []
    log_probs: list[float] = []
    values: list[float] = []

    while cursor.global_step < rollout_end:
        learner_action, log_probability, value = learner.act(
            np.asarray(cursor.observation), learner_rng, deterministic=False
        )
        opponent_action = opponent.act(
            np.asarray(cursor.observation), opponent_rng, deterministic=False
        )
        next_observation, jammer_reward, terminated, truncated, _info = env.step(
            _joint_action(role, learner_action, opponent_action)
        )
        done = bool(terminated or truncated)
        observations.append(np.asarray(cursor.observation, dtype=np.float32).copy())
        actions.append(int(learner_action))
        rewards.append(_own_reward(role, float(jammer_reward)))
        dones.append(float(done))
        log_probs.append(float(log_probability))
        values.append(float(value))
        cursor.global_step += 1
        cursor.observation = next_observation

        if done and cursor.global_step < config.total_steps:
            cursor.episode_index += 1
            cursor.observation, _ = env.reset(
                seed=_training_seed(cursor.episode_index)
            )

    next_value = (
        0.0 if bool(dones[-1]) else learner.value(np.asarray(cursor.observation))
    )
    advantages, returns = compute_gae(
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


def train_best_response(
    *,
    role: Role,
    generation: int,
    algorithm_seed: int,
    opponent: FrozenPolicy,
    opponent_identity: str,
    checkpoint_path: str | Path,
    device: torch.device,
    runtime: SelfPlayRuntime | None = None,
) -> tuple[PPOAgent, Path, dict[str, object], list[dict[str, object]]]:
    """从零随机初始化训练一个针对单个冻结对手的 PPO 近似最优响应（BR）。"""

    # 1. 校验输入角色并初始化学习者与 3 条独立随机流（学习者/对手/小批量）
    if generation <= 0:
        raise ValueError("generation must be positive")
    expected_opponent = opponent_role(role)
    if opponent.role != expected_opponent:
        raise ValueError("learner/opponent role mismatch")

    runtime = runtime or SelfPlayRuntime()
    config = selfplay_ppo_config(runtime)
    seed_selfplay(int(algorithm_seed))

    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    observation_dim = int(np.prod(env.observation_space.shape))
    learner = PPOAgent(observation_dim, action_dim(role), config, device)

    learner_rng = _rng(algorithm_seed, 101)
    opponent_rng = _rng(algorithm_seed, 102)
    minibatch_rng = _rng(algorithm_seed, 103)
    opponent_before = opponent.checksum()

    first_observation, _ = env.reset(seed=_training_seed(0))
    cursor = _SelfPlayCursor(observation=first_observation)
    logs: list[dict[str, object]] = []
    best: tuple[float, int] | None = None
    destination = Path(checkpoint_path)

    # 2. 交替执行轨迹采样、PPO 更新与定期确定性验证
    while cursor.global_step < config.total_steps:
        next_validation = (
            ((cursor.global_step // config.evaluation_interval) + 1)
            * config.evaluation_interval
        )
        rollout_end = min(
            cursor.global_step + config.rollout_steps,
            next_validation,
            config.total_steps,
        )
        batch = _collect_selfplay_rollout(
            role=role,
            learner=learner,
            opponent=opponent,
            env=env,
            cursor=cursor,
            learner_rng=learner_rng,
            opponent_rng=opponent_rng,
            rollout_end=rollout_end,
            config=config,
        )
        learner.anneal_learning_rate(cursor.global_step / max(config.total_steps, 1))
        metrics = learner.update(batch, minibatch_rng)
        logs.append(
            {
                "record_type": "update",
                "role": role,
                "generation": generation,
                "global_step": cursor.global_step,
                **metrics,
            }
        )

        if (
            cursor.global_step % config.evaluation_interval == 0
            or cursor.global_step == config.total_steps
        ):
            summary = _validation_summary(
                role,
                learner,
                opponent,
                generation=generation,
            )
            own_mean = (
                summary.jammer_mean_return
                if role == "jammer"
                else summary.radar_mean_return
            )
            # 终端打印本阶段验证进度与本验证区间的平均 PPO 训练损失
            print_validation_progress(
                ValidationEvent(
                    family="SELFPLAY",
                    algorithm=f"{'J' if role == 'jammer' else 'R'}{generation}",
                    step=cursor.global_step,
                    total_steps=config.total_steps,
                    mean_return=float(own_mean),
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
                    "role": role,
                    "generation": generation,
                    "global_step": cursor.global_step,
                    "validation_own_mean_return": own_mean,
                    "validation_jammer_mean_return": summary.jammer_mean_return,
                    "validation_success_rate": summary.success_rate,
                }
            )
            candidate = (float(own_mean), int(cursor.global_step))
            if _better_own_return(candidate, best):
                best = candidate
                metadata: dict[str, object] = {
                    "protocol_id": PROTOCOL_ID,
                    "environment_id": ENVIRONMENT_ID,
                    "role": role,
                    "generation": int(generation),
                    "algorithm_seed": int(algorithm_seed),
                    "global_step": int(cursor.global_step),
                    "opponent_id": str(opponent_identity),
                    "opponent_checksum": str(opponent_before),
                    "validation_own_mean_return": float(own_mean),
                    "validation_jammer_mean_return": float(
                        summary.jammer_mean_return
                    ),
                    "validation_success_rate": float(summary.success_rate),
                    "training_opponent_action_mode": "stochastic_frozen_policy",
                    "validation_opponent_action_mode": "deterministic_frozen_policy",
                    "fresh_policy_initialization": True,
                }
                save_selfplay_checkpoint(
                    destination, agent=learner, metadata=metadata
                )

    # 3. 断言冻结对手参数全程未被修改，并重新加载验证最优 checkpoint
    env.close()
    opponent_after = opponent.checksum()
    if opponent_after != opponent_before:
        raise RuntimeError(
            "frozen opponent parameters changed during best-response training"
        )
    if best is None or not destination.exists():
        raise RuntimeError("no self-play checkpoint was selected")

    selected, metadata = load_selfplay_checkpoint(destination, device=device)
    return selected, destination, metadata, logs


def run_alternating_selfplay(
    *,
    output_dir: str | Path,
    device: torch.device,
    runtime: SelfPlayRuntime | None = None,
    stages: Sequence[tuple[Role, int, int]] = CANONICAL_STAGE_SEEDS,
) -> dict[str, object]:
    """按冻结顺序依次运行交替自博弈各阶段，并写出 ``manifest.json``。"""

    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    runtime = runtime or SelfPlayRuntime()

    latest_jammer: FrozenPolicy | None = None
    latest_radar: FrozenPolicy = FixedNormalRadarPolicy()
    checkpoints: dict[str, str] = {}
    stage_metadata: list[dict[str, object]] = []

    for role, generation, seed in stages:
        policy_id = f"{'J' if role == 'jammer' else 'R'}{generation}"
        if role == "jammer":
            opponent = latest_radar
        else:
            if latest_jammer is None:
                raise RuntimeError("radar stage requires a frozen jammer opponent")
            opponent = latest_jammer

        path = checkpoint_dir / f"{policy_id}.pt"
        selected, selected_path, metadata, _logs = train_best_response(
            role=role,
            generation=generation,
            algorithm_seed=seed,
            opponent=opponent,
            opponent_identity=opponent.policy_id,
            checkpoint_path=path,
            device=device,
            runtime=runtime,
        )
        frozen = FrozenPPOPolicy(policy_id, role, selected)
        checkpoints[policy_id] = str(selected_path)
        stage_metadata.append(dict(metadata))
        if role == "jammer":
            latest_jammer = frozen
        else:
            latest_radar = frozen

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "runtime": asdict(runtime),
        "stages": [
            {"role": role, "generation": generation, "seed": seed}
            for role, generation, seed in stages
        ],
        "checkpoints": checkpoints,
        "stage_metadata": stage_metadata,
        "game_final_a_opened": False,
        "historical_final_c_used": False,
    }
    write_json(output / "manifest.json", manifest, sort_keys=True)
    return manifest


def development_crossplay(
    *,
    checkpoint_paths: Mapping[str, str | Path],
    device: torch.device,
    episode_seeds: Iterable[int] = range(
        GAME_VALIDATION_START, GAME_VALIDATION_STOP
    ),
) -> list[dict[str, object]]:
    """在开发验证集 Game-Val 上评估 J1/J2/J3 × R0/R1/R2/R3 完整交叉对战矩阵。"""

    seeds = tuple(int(seed) for seed in episode_seeds)
    radar_policies: dict[str, FrozenPolicy] = {"R0": FixedNormalRadarPolicy()}
    jammer_policies: dict[str, FrozenPolicy] = {}
    for policy_id, path in checkpoint_paths.items():
        if policy_id.startswith("J"):
            jammer_policies[policy_id] = frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="jammer", device=device
            )
        elif policy_id.startswith("R"):
            radar_policies[policy_id] = frozen_policy_from_checkpoint(
                path, policy_id=policy_id, role="radar", device=device
            )

    required_jammers = {"J1", "J2", "J3"}
    required_radars = {"R0", "R1", "R2", "R3"}
    if (
        set(jammer_policies) != required_jammers
        or set(radar_policies) != required_radars
    ):
        raise ValueError(
            "development cross-play requires exactly J1-J3 and R0-R3"
        )

    rows: list[dict[str, object]] = []
    for jammer_id in sorted(jammer_policies):
        for radar_id in sorted(radar_policies):
            summary = evaluate_match(
                jammer_policies[jammer_id],
                radar_policies[radar_id],
                seeds,
                deterministic=True,
                policy_seed=99500,
            )
            rows.append(
                {
                    "jammer": jammer_id,
                    "radar": radar_id,
                    **asdict(summary),
                }
            )
    return rows


def main(argv: list[str] | None = None) -> None:
    """命令行与 VS Code 直接运行入口；无参启动时按文件顶部 ``RUN_MODE / DEVICE`` 运行。"""

    effective_argv = resolve_cli_argv(
        argv,
        default_args=_default_cli_args(),
        script_name="selfplay.py",
        mode=RUN_MODE,
    )
    parser = argparse.ArgumentParser(
        description="第 7 章 Phase-2 单雷达零和博弈交替 PPO 自博弈独立运行器。"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--canonical", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_DEBUG_ROOT / "selfplay"
    )
    args = parser.parse_args(effective_argv)

    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        runtime = SelfPlayRuntime(
            total_steps=256,
            rollout_steps=64,
            evaluation_interval=128,
            validation_episodes=8,
            update_epochs=1,
            minibatch_size=32,
        )
        stages = CANONICAL_STAGE_SEEDS[:2]  # smoke 仅运行 J1 -> R1 两阶段
        manifest = run_alternating_selfplay(
            output_dir=args.output,
            device=device,
            runtime=runtime,
            stages=stages,
        )
        write_json(
            args.output / "smoke_summary.json",
            {
                "status": "ok",
                "runtime": asdict(runtime),
                "policies": sorted(manifest["checkpoints"]),
                "game_final_a_opened": False,
            },
            sort_keys=True,
        )
        return

    runtime = SelfPlayRuntime()
    manifest = run_alternating_selfplay(
        output_dir=args.output,
        device=device,
        runtime=runtime,
        stages=CANONICAL_STAGE_SEEDS,
    )
    rows = development_crossplay(
        checkpoint_paths=manifest["checkpoints"],
        device=device,
    )
    write_crossplay_csv(args.output / "game_val_crossplay.csv", rows)

    worst_case: dict[str, float] = {}
    for jammer in ("J1", "J2", "J3"):
        values = [
            float(row["jammer_mean_return"])
            for row in rows
            if row["jammer"] == jammer
        ]
        worst_case[jammer] = min(values)
    write_json(args.output / "game_val_worst_case.json", worst_case, sort_keys=True)


if __name__ == "__main__":
    main()

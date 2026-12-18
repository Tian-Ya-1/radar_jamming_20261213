"""拓展研究：2v2 组网雷达团队零和博弈交替自博弈（双侧 CTDE MAPPO vs MAPPO，Phase-2 基线）。

将双干扰机 CTDE 协同（``DualMAPPOAgent``, 19 维带目标分配动作空间）与双组网自适应雷达
CTDE 协同（``DualMAPPOAgent``, 4 维 ECCM 动作空间）同时引入 ``TeamRadarGameEnv``，
构建从 ``R0:BOTH_NORMAL`` 起步的 6 阶段交替最优响应基线（``J1 -> R1 -> J2 -> R2 -> J3 -> R3``），
并完整统计 2v2 双边战术涌现特征（蓝方集火/分兵/异构协同、红方组网异构 ECCM 与数据链引导强度）。

VS Code 直接运行（无参数 -> CPU 快速 smoke 调试，仅跑 J1 -> R1）：
    python src/algorithms/game/team_selfplay.py
正式运行：
    python src/algorithms/game/team_selfplay.py --canonical --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env import TeamRadarGameEnv
from radar_jamming_env.models.game_interaction import RADAR_ACTIONS

from algorithms.agents.dual_mappo import (
    DualMAPPOAgent,
    DualMAPPOBatch,
    DualMAPPOConfig,
    compute_gae as compute_team_gae,
)
from algorithms.common.budgets import (
    TEAM_GAME_EVALUATION_INTERVAL,
    TEAM_GAME_TOTAL_STEPS,
)
from algorithms.common.callbacks import (
    ValidationEvent,
    interval_log_means,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import TEAM_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import file_sha256, write_csv, write_json
from algorithms.game.selfplay import _better_own_return, _own_reward

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
# 命令行显式传参时，以下默认值会被命令行参数覆盖。
RUN_MODE = "smoke"  # "smoke"（快速调试 -> local_runs/debug/team_selfplay）| "formal"（正式 6 阶段 -> local_runs/formal/team_radar_game/team_selfplay）
DEVICE = "cpu"      # "cpu" | "cuda"（正式全量实验建议改为 "cuda"）
# ==============================================================================

Role = Literal["jammer", "radar"]

PROTOCOL_ID = "team_radar_selfplay_v0.1"
ENVIRONMENT_ID = TEAM_RADAR_GAME_ENV_ID
SCENARIO_NAME = "team_radar_mdp_v1"
RESOURCE_CAPACITY = 1.0  # 每架干扰机按 2 部雷达等比配给 [0.78, 1.0]

# 与第 4~7 章（1_xxx_xxx）及 2v1（2_xxx_xxx）严格隔离的 2v2 专属种子分区
TEAM_GAME_TRAIN_START = 3_000_000
TEAM_GAME_TRAIN_STOP = 3_100_000
TEAM_GAME_VALIDATION_START = 3_100_000
TEAM_GAME_VALIDATION_CHECKPOINT_STOP = 3_100_200
TEAM_GAME_VALIDATION_STOP = 3_101_000
TEAM_GAME_FINAL_AUDIT_START = 3_120_000
TEAM_GAME_FINAL_AUDIT_STOP = 3_121_000

TEAM_GLOBAL_STATE_DIM = 14
TEAM_JAMMER_LOCAL_OBS_DIM = 13
TEAM_JAMMER_SINGLE_ACTION_DIM = 19
TEAM_RADAR_LOCAL_OBS_DIM = 12
TEAM_RADAR_SINGLE_ACTION_DIM = 4

_RESOURCE_MARGIN = 1.0e-7

CANONICAL_STAGE_SEEDS: tuple[tuple[Role, int, int], ...] = (
    ("jammer", 1, 101001),
    ("radar", 1, 102001),
    ("jammer", 2, 101002),
    ("radar", 2, 102002),
    ("jammer", 3, 101003),
    ("radar", 3, 102003),
)


def _default_cli_args() -> tuple[str, ...]:
    """根据文件顶部 ``RUN_MODE / DEVICE`` 组装无参直跑参数。"""

    mode = validate_run_mode(RUN_MODE, script_name="team_selfplay.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / "team_selfplay"),
        )
    return (
        "--canonical",
        "--device",
        DEVICE,
        "--output",
        "local_runs/formal/team_radar_game/team_selfplay",
    )


@dataclass(frozen=True)
class TeamSelfPlayRuntime:
    """2v2 团队博弈单次近似最优响应（CTDE MAPPO）训练的步数与验证预算配置。"""

    total_steps: int = TEAM_GAME_TOTAL_STEPS
    rollout_steps: int = 1_024
    evaluation_interval: int = TEAM_GAME_EVALUATION_INTERVAL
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
            > TEAM_GAME_VALIDATION_CHECKPOINT_STOP - TEAM_GAME_VALIDATION_START
        ):
            raise ValueError(
                "validation_episodes exceeds the frozen checkpoint subset"
            )


@dataclass(frozen=True)
class TeamMatchSummary:
    """2v2 干扰机团队与组网雷达团队在指定测试种子集上的对战与双边战术协同统计。"""

    jammer_mean_return: float
    radar_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    # 蓝方 5 类战术协同占比
    focus_hetero_rate: float
    focus_homo_rate: float
    split_target_rate: float
    single_active_rate: float
    both_no_jam_rate: float
    # 红方 4 类组网 ECCM 协同占比 + 数据链引导平均强度
    radar_hetero_eccm_rate: float
    radar_homo_eccm_rate: float
    radar_partial_normal_rate: float
    radar_both_normal_rate: float
    mean_cue_strength: float
    # 动作与组合频次字典
    jammer_1_action_frequencies: dict[str, float]
    jammer_2_action_frequencies: dict[str, float]
    radar_1_action_frequencies: dict[str, float]
    radar_2_action_frequencies: dict[str, float]
    jammer_pattern_pair_frequencies: dict[str, float]
    radar_eccm_pair_frequencies: dict[str, float]


def encode_team_observation(
    observation: Mapping[str, np.ndarray],
    *,
    role: Role,
    resource_capacity: float = RESOURCE_CAPACITY,
) -> tuple[np.ndarray, np.ndarray]:
    """将 2v2 环境观测字典编码为 ``(global_state[14], agent_obs[2, local_dim])``。

    - 全局状态（14 维）：``[mode_1(4), threat_1(1), mode_2(4), threat_2(1), network_threat(1),
      res_1/cap(1), res_2/cap(1), time(1)]``，供双侧中心化 Critic 使用；
    - 蓝方干扰机局部观测（2×13 维）：各自感知两部雷达态势、组网融合威胁、自身归一化资源与时间；
    - 红方组网雷达局部观测（2×12 维）：各自以自身态势在前、组网同伴态势在后，外加融合威胁与时间
      （执行期不暴露蓝方剩余能量，严格符合真实侦察信息边界）。
    """

    mode_1 = np.asarray(observation["mode_1"], dtype=np.float32).reshape(-1)
    mode_2 = np.asarray(observation["mode_2"], dtype=np.float32).reshape(-1)
    threat_1 = np.asarray(observation["threat_1"], dtype=np.float32).reshape(1)
    threat_2 = np.asarray(observation["threat_2"], dtype=np.float32).reshape(1)
    net_threat = np.asarray(observation["network_threat"], dtype=np.float32).reshape(1)
    res_1 = np.asarray(observation["resource_1"], dtype=np.float32).reshape(1) / float(
        resource_capacity
    )
    res_2 = np.asarray(observation["resource_2"], dtype=np.float32).reshape(1) / float(
        resource_capacity
    )
    res_1 = np.clip(res_1, 0.0, 1.0)
    res_2 = np.clip(res_2, 0.0, 1.0)
    time_vec = np.asarray(observation["time"], dtype=np.float32).reshape(1)

    global_state = np.concatenate(
        [mode_1, threat_1, mode_2, threat_2, net_threat, res_1, res_2, time_vec],
        axis=0,
    ).astype(np.float32)

    if role == "jammer":
        obs_1 = np.concatenate(
            [mode_1, threat_1, mode_2, threat_2, net_threat, res_1, time_vec], axis=0
        )
        obs_2 = np.concatenate(
            [mode_1, threat_1, mode_2, threat_2, net_threat, res_2, time_vec], axis=0
        )
        local_obs = np.stack([obs_1, obs_2], axis=0).astype(np.float32)
        return global_state, local_obs

    obs_r1 = np.concatenate(
        [mode_1, threat_1, mode_2, threat_2, net_threat, time_vec], axis=0
    )
    obs_r2 = np.concatenate(
        [mode_2, threat_2, mode_1, threat_1, net_threat, time_vec], axis=0
    )
    local_obs = np.stack([obs_r1, obs_r2], axis=0).astype(np.float32)
    return global_state, local_obs


def team_action_mask(
    env: TeamRadarGameEnv,
    observation: Mapping[str, np.ndarray],
    *,
    role: Role,
) -> np.ndarray:
    """构造 2v2 指定阵营的可行动作布尔掩码（蓝方 ``(2, 19)`` / 红方 ``(2, 4)``）。"""

    if role == "radar":
        return np.ones((2, env.n_single_radar_actions), dtype=np.bool_)

    mask = np.zeros((2, env.n_single_jammer_actions), dtype=np.bool_)
    for jammer_index in (0, 1):
        key = "resource_1" if jammer_index == 0 else "resource_2"
        resource = float(np.asarray(observation[key]).reshape(-1)[0])
        budget = max(resource - _RESOURCE_MARGIN, 0.0)
        model = env.resource_model_1 if jammer_index == 0 else env.resource_model_2
        for spec in env.action_catalog:
            if spec.is_no_jam or model.cost(spec.base_action) <= budget:
                mask[jammer_index, spec.index] = True
        if not mask[jammer_index, 0]:
            raise RuntimeError("NO_JAM must always remain feasible in 2v2 game")
    return mask


class FrozenTeamPolicy(Protocol):
    """2v2 冻结团队策略统一接口（兼容规则基线 ``R0:BOTH_NORMAL`` 与双侧 MAPPO 团队）。"""

    policy_id: str
    role: Role

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: TeamRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int: ...

    def checksum(self) -> str: ...


class FixedTeamNormalRadarPolicy:
    """初始固定组网雷达基线 ``R0:BOTH_NORMAL``：两部雷达始终执行动作 0（无 ECCM）。"""

    policy_id = "R0:BOTH_NORMAL"
    role: Role = "radar"

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: TeamRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        del observation, env, rng, deterministic
        return 0

    def checksum(self) -> str:
        return hashlib.sha256(self.policy_id.encode("utf-8")).hexdigest()


def _team_model_checksum(agent: DualMAPPOAgent) -> str:
    digest = hashlib.sha256()
    for state_dict in (agent.actors.state_dict(), agent.critic.state_dict()):
        for key in sorted(state_dict):
            tensor = state_dict[key].detach().cpu().contiguous().numpy()
            digest.update(key.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tensor.shape).encode("ascii"))
            digest.update(tensor.tobytes())
    return digest.hexdigest()


class FrozenTeamMAPPOPolicy:
    """将已训练的蓝方干扰机团队或红方组网雷达团队 ``DualMAPPOAgent`` 封装为只读冻结策略。"""

    def __init__(
        self,
        *,
        policy_id: str,
        role: Role,
        agent: DualMAPPOAgent,
        resource_capacity: float = RESOURCE_CAPACITY,
    ) -> None:
        self.policy_id = policy_id
        self.role: Role = role
        self.agent = agent
        self.resource_capacity = float(resource_capacity)

    def act(
        self,
        observation: Mapping[str, np.ndarray],
        env: TeamRadarGameEnv,
        rng: np.random.Generator,
        *,
        deterministic: bool,
    ) -> int:
        global_state, local_obs = encode_team_observation(
            observation, role=self.role, resource_capacity=self.resource_capacity
        )
        masks = team_action_mask(env, observation, role=self.role)
        actions, _, _ = self.agent.select_actions(
            local_obs,
            masks,
            global_state,
            rng=rng,
            deterministic=deterministic,
        )
        if self.role == "jammer":
            return env.encode_jammer_joint_action(int(actions[0]), int(actions[1]))
        return env.encode_radar_joint_action(int(actions[0]), int(actions[1]))

    def checksum(self) -> str:
        return _team_model_checksum(self.agent)


def team_mappo_config(runtime: TeamSelfPlayRuntime) -> DualMAPPOConfig:
    """构造 2v2 双侧 CTDE MAPPO 默认超参数配置（复用第 6 章稳定配置）。"""

    return DualMAPPOConfig(
        hidden_size=128,
        learning_rate=3.0e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_coef=0.20,
        update_epochs=runtime.update_epochs,
        minibatch_size=runtime.minibatch_size,
        entropy_coef=0.01,
        value_coef=0.50,
        max_grad_norm=0.50,
        normalize_advantage=True,
    )


def seed_team_game(seed: int) -> None:
    """统一设定 Python、NumPy 与 PyTorch 的确定性随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng(base_seed: int, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{salt}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _training_seed(seed: int, episode_index: int) -> int:
    span = TEAM_GAME_TRAIN_STOP - TEAM_GAME_TRAIN_START
    offset = (int(seed) * 1_009 + int(episode_index) * 9_173) % span
    return TEAM_GAME_TRAIN_START + offset


def _action_dims_for(role: Role) -> tuple[int, int]:
    """返回 ``(agent_observation_dim, single_action_dim)``。"""
    if role == "jammer":
        return TEAM_JAMMER_LOCAL_OBS_DIM, TEAM_JAMMER_SINGLE_ACTION_DIM
    return TEAM_RADAR_LOCAL_OBS_DIM, TEAM_RADAR_SINGLE_ACTION_DIM


def make_team_mappo_agent(
    *,
    role: Role,
    config: DualMAPPOConfig,
    device: torch.device,
) -> DualMAPPOAgent:
    """创建 2v2 指定阵营的双智能体 CTDE MAPPO 实例。"""

    obs_dim, act_dim = _action_dims_for(role)
    return DualMAPPOAgent(
        n_agents=2,
        agent_observation_dim=obs_dim,
        action_dim=act_dim,
        state_dim=TEAM_GLOBAL_STATE_DIM,
        config=config,
        device=device,
    )


def save_team_checkpoint(
    path: Path,
    *,
    agent: DualMAPPOAgent,
    policy_id: str,
    role: Role,
    metadata: Mapping[str, object],
) -> None:
    """保存 2v2 团队 MAPPO 检查点与可复现审计元数据。"""

    payload_meta = {
        "policy_id": policy_id,
        "role": role,
        "algorithm": "team_mappo",
        "environment_id": ENVIRONMENT_ID,
        "protocol_id": PROTOCOL_ID,
        "scenario": SCENARIO_NAME,
        "checksum": _team_model_checksum(agent),
        **dict(metadata),
    }
    agent.save_checkpoint(path, metadata=payload_meta)


def load_team_checkpoint(
    path: Path,
    *,
    device: torch.device,
) -> tuple[DualMAPPOAgent, dict[str, object]]:
    """加载 2v2 团队 MAPPO 检查点并自动还原保存时的 ``DualMAPPOConfig``。"""

    raw = torch.load(Path(path), map_location=device, weights_only=False)
    config = DualMAPPOConfig(**dict(raw["config"]))
    agent, metadata = DualMAPPOAgent.load_checkpoint(
        path, config=config, device=device
    )
    return agent, dict(metadata)


def frozen_team_policy_from_checkpoint(
    path: Path,
    *,
    policy_id: str,
    role: Role,
    device: torch.device,
    resource_capacity: float = RESOURCE_CAPACITY,
) -> FrozenTeamPolicy:
    """从检查点磁盘路径恢复 2v2 冻结团队策略。"""

    agent, metadata = load_team_checkpoint(path, device=device)
    if metadata.get("role") != role:
        raise ValueError(
            f"checkpoint role mismatch for {policy_id}: expected {role}, got {metadata.get('role')}"
        )
    return FrozenTeamMAPPOPolicy(
        policy_id=policy_id,
        role=role,
        agent=agent,
        resource_capacity=resource_capacity,
    )


def _normalize_counts(counts: Mapping[str, int], total: int) -> dict[str, float]:
    denom = float(max(total, 1))
    return {key: float(count) / denom for key, count in sorted(counts.items())}


def _summarize_team_records(
    *,
    jammer_returns: Sequence[float],
    radar_returns: Sequence[float],
    successes: Sequence[float],
    lengths: Sequence[int],
    resources_used: Sequence[float],
    jammer_tactic_counts: Mapping[str, int],
    radar_tactic_counts: Mapping[str, int],
    cue_strength_sum: float,
    j1_counts: Mapping[str, int],
    j2_counts: Mapping[str, int],
    r1_counts: Mapping[str, int],
    r2_counts: Mapping[str, int],
    jammer_pattern_pair_counts: Mapping[str, int],
    radar_eccm_pair_counts: Mapping[str, int],
    total_steps: int,
) -> TeamMatchSummary:
    denom = float(max(total_steps, 1))
    return TeamMatchSummary(
        jammer_mean_return=float(np.mean(jammer_returns)),
        radar_mean_return=float(np.mean(radar_returns)),
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources_used)),
        focus_hetero_rate=float(jammer_tactic_counts.get("focus_hetero", 0)) / denom,
        focus_homo_rate=float(jammer_tactic_counts.get("focus_homo", 0)) / denom,
        split_target_rate=float(jammer_tactic_counts.get("split_target", 0)) / denom,
        single_active_rate=float(jammer_tactic_counts.get("single_active", 0)) / denom,
        both_no_jam_rate=float(jammer_tactic_counts.get("both_no_jam", 0)) / denom,
        radar_hetero_eccm_rate=float(radar_tactic_counts.get("radar_hetero_eccm", 0))
        / denom,
        radar_homo_eccm_rate=float(radar_tactic_counts.get("radar_homo_eccm", 0))
        / denom,
        radar_partial_normal_rate=float(
            radar_tactic_counts.get("radar_partial_normal", 0)
        )
        / denom,
        radar_both_normal_rate=float(radar_tactic_counts.get("radar_both_normal", 0))
        / denom,
        mean_cue_strength=float(cue_strength_sum) / denom,
        jammer_1_action_frequencies=_normalize_counts(j1_counts, total_steps),
        jammer_2_action_frequencies=_normalize_counts(j2_counts, total_steps),
        radar_1_action_frequencies=_normalize_counts(r1_counts, total_steps),
        radar_2_action_frequencies=_normalize_counts(r2_counts, total_steps),
        jammer_pattern_pair_frequencies=_normalize_counts(
            jammer_pattern_pair_counts, total_steps
        ),
        radar_eccm_pair_frequencies=_normalize_counts(
            radar_eccm_pair_counts, total_steps
        ),
    )


def evaluate_team_match(
    jammer_policy: FrozenTeamPolicy,
    radar_policy: FrozenTeamPolicy,
    episode_seeds: Iterable[int],
    *,
    deterministic: bool = True,
) -> TeamMatchSummary:
    """在指定随机种子集上评测 2v2 干扰机团队与组网雷达团队的对战与双边战术统计。"""

    env = TeamRadarGameEnv(SCENARIO_NAME)
    jammer_returns: list[float] = []
    radar_returns: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    resources_used: list[float] = []

    jammer_tactic_counts: dict[str, int] = {}
    radar_tactic_counts: dict[str, int] = {}
    j1_counts: dict[str, int] = {}
    j2_counts: dict[str, int] = {}
    r1_counts: dict[str, int] = {}
    r2_counts: dict[str, int] = {}
    jammer_pattern_pair_counts: dict[str, int] = {}
    radar_eccm_pair_counts: dict[str, int] = {}
    cue_strength_sum = 0.0
    total_steps = 0

    for seed in episode_seeds:
        seed_int = int(seed)
        obs, _ = env.reset(seed=seed_int)
        jammer_rng = _rng(seed_int, f"team_eval_j:{jammer_policy.policy_id}")
        radar_rng = _rng(seed_int, f"team_eval_r:{radar_policy.policy_id}")
        done = False
        ep_jammer = 0.0
        ep_radar = 0.0
        ep_len = 0
        ep_res = 0.0
        terminated = False

        while not done:
            j_action = jammer_policy.act(
                obs, env, jammer_rng, deterministic=deterministic
            )
            r_action = radar_policy.act(
                obs, env, radar_rng, deterministic=deterministic
            )
            obs, _, terminated, truncated, info = env.step((j_action, r_action))
            done = bool(terminated or truncated)
            ep_jammer += float(info["jammer_reward"])
            ep_radar += float(info["radar_reward"])
            ep_len += 1
            ep_res += float(info["resource_used"])
            total_steps += 1

            jt = str(info["jammer_tactic"])
            rt = str(info["radar_tactic"])
            jammer_tactic_counts[jt] = jammer_tactic_counts.get(jt, 0) + 1
            radar_tactic_counts[rt] = radar_tactic_counts.get(rt, 0) + 1
            cue_strength_sum += 0.5 * (float(info["cue_to_1"]) + float(info["cue_to_2"]))

            a1_name = str(info["action_1"])
            a2_name = str(info["action_2"])
            r1_name = str(info["radar_action_1"])
            r2_name = str(info["radar_action_2"])
            j1_counts[a1_name] = j1_counts.get(a1_name, 0) + 1
            j2_counts[a2_name] = j2_counts.get(a2_name, 0) + 1
            r1_counts[r1_name] = r1_counts.get(r1_name, 0) + 1
            r2_counts[r2_name] = r2_counts.get(r2_name, 0) + 1

            p1 = str(info["pattern_1"])
            p2 = str(info["pattern_2"])
            jp_key = f"{p1}|{p2}"
            jammer_pattern_pair_counts[jp_key] = (
                jammer_pattern_pair_counts.get(jp_key, 0) + 1
            )
            rp_key = f"{r1_name}|{r2_name}"
            radar_eccm_pair_counts[rp_key] = radar_eccm_pair_counts.get(rp_key, 0) + 1

        jammer_returns.append(ep_jammer)
        radar_returns.append(ep_radar)
        successes.append(1.0 if terminated else 0.0)
        lengths.append(ep_len)
        resources_used.append(ep_res)

    return _summarize_team_records(
        jammer_returns=jammer_returns,
        radar_returns=radar_returns,
        successes=successes,
        lengths=lengths,
        resources_used=resources_used,
        jammer_tactic_counts=jammer_tactic_counts,
        radar_tactic_counts=radar_tactic_counts,
        cue_strength_sum=cue_strength_sum,
        j1_counts=j1_counts,
        j2_counts=j2_counts,
        r1_counts=r1_counts,
        r2_counts=r2_counts,
        jammer_pattern_pair_counts=jammer_pattern_pair_counts,
        radar_eccm_pair_counts=radar_eccm_pair_counts,
        total_steps=total_steps,
    )


def team_summary_dict(summary: TeamMatchSummary) -> dict[str, object]:
    """将 ``TeamMatchSummary`` 转为可 JSON 序列化的字典。"""

    return asdict(summary)


def write_team_crossplay_csv(
    path: Path, rows: Sequence[Mapping[str, object]]
) -> None:
    """将 2v2 交叉对战矩阵与协同指标写出为 UTF-8 CSV。"""

    fieldnames = [
        "jammer",
        "radar",
        "jammer_mean_return",
        "radar_mean_return",
        "success_rate",
        "mean_episode_length",
        "mean_resource_used",
        "focus_hetero_rate",
        "focus_homo_rate",
        "split_target_rate",
        "single_active_rate",
        "both_no_jam_rate",
        "radar_hetero_eccm_rate",
        "radar_homo_eccm_rate",
        "radar_partial_normal_rate",
        "radar_both_normal_rate",
        "mean_cue_strength",
        "jammer_pattern_pair_frequencies",
        "radar_eccm_pair_frequencies",
    ]
    formatted: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        for json_col in (
            "jammer_pattern_pair_frequencies",
            "radar_eccm_pair_frequencies",
        ):
            if isinstance(item.get(json_col), Mapping):
                item[json_col] = json.dumps(
                    item[json_col], sort_keys=True, ensure_ascii=False
                )
        formatted.append({k: item.get(k, "") for k in fieldnames})
    write_csv(path, formatted)


def train_team_br_against_fixed_opponent(
    *,
    role: Role,
    policy_id: str,
    opponent: FrozenTeamPolicy,
    seed: int,
    runtime: TeamSelfPlayRuntime,
    device: torch.device,
    checkpoint_path: Path,
    progress_family: str = "TEAM_SELFPLAY",
) -> tuple[FrozenTeamPolicy, dict[str, object], list[dict[str, object]]]:
    """在 2v2 环境中对抗固定冻结对手团队，从零训练 CTDE ``DualMAPPOAgent`` 最优响应。"""

    seed_team_game(seed)
    config = team_mappo_config(runtime)
    agent = make_team_mappo_agent(role=role, config=config, device=device)

    env = TeamRadarGameEnv(SCENARIO_NAME)
    action_rng = _rng(seed, f"train_act:{policy_id}")
    opp_rng = _rng(seed, f"train_opp:{policy_id}")
    minibatch_rng = _rng(seed, f"train_mb:{policy_id}")
    val_seeds = range(
        TEAM_GAME_VALIDATION_START,
        TEAM_GAME_VALIDATION_START + runtime.validation_episodes,
    )

    obs_dim, act_dim = _action_dims_for(role)
    episode_index = 0
    observation, _ = env.reset(seed=_training_seed(seed, episode_index))
    episode_index += 1

    logs: list[dict[str, object]] = []
    selection_history: list[dict[str, object]] = []
    best_step = 0
    best_summary: TeamMatchSummary | None = None
    best_own_return = float("-inf")

    steps_done = 0
    next_eval_step = runtime.evaluation_interval

    while steps_done < runtime.total_steps:
        rollout_len = min(runtime.rollout_steps, runtime.total_steps - steps_done)
        global_states = np.empty((rollout_len, TEAM_GLOBAL_STATE_DIM), dtype=np.float32)
        agent_obs = np.empty((rollout_len, 2, obs_dim), dtype=np.float32)
        action_masks = np.empty((rollout_len, 2, act_dim), dtype=np.bool_)
        actions_buf = np.empty((rollout_len, 2), dtype=np.int64)
        log_probs_buf = np.empty((rollout_len, 2), dtype=np.float32)
        rewards_buf = np.empty(rollout_len, dtype=np.float32)
        values_buf = np.empty(rollout_len, dtype=np.float32)
        dones_buf = np.empty(rollout_len, dtype=np.float32)

        for t in range(rollout_len):
            g_state, local_obs = encode_team_observation(
                observation, role=role, resource_capacity=runtime.resource_capacity
            )
            masks = team_action_mask(env, observation, role=role)
            acts, lps, value = agent.select_actions(
                local_obs, masks, g_state, rng=action_rng, deterministic=False
            )
            opp_joint = opponent.act(observation, env, opp_rng, deterministic=False)

            if role == "jammer":
                own_joint = env.encode_jammer_joint_action(int(acts[0]), int(acts[1]))
                joint_pair = (own_joint, opp_joint)
            else:
                own_joint = env.encode_radar_joint_action(int(acts[0]), int(acts[1]))
                joint_pair = (opp_joint, own_joint)

            next_obs, _, terminated, truncated, info = env.step(joint_pair)
            done = bool(terminated or truncated)
            reward = float(info["jammer_reward"] if role == "jammer" else info["radar_reward"])

            global_states[t] = g_state
            agent_obs[t] = local_obs
            action_masks[t] = masks
            actions_buf[t] = acts
            log_probs_buf[t] = lps
            rewards_buf[t] = reward
            values_buf[t] = value
            dones_buf[t] = 1.0 if done else 0.0

            observation = next_obs
            steps_done += 1
            if done:
                observation, _ = env.reset(seed=_training_seed(seed, episode_index))
                episode_index += 1

        if dones_buf[-1] > 0.5:
            next_value = 0.0
        else:
            last_g_state, _ = encode_team_observation(
                observation, role=role, resource_capacity=runtime.resource_capacity
            )
            next_value = agent.value(last_g_state)

        advantages, returns = compute_team_gae(
            rewards_buf,
            values_buf,
            dones_buf,
            next_value=next_value,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        progress = min(float(steps_done) / float(runtime.total_steps), 1.0)
        lr = agent.anneal_learning_rate(progress)
        update_metrics = agent.update(
            DualMAPPOBatch(
                global_states=global_states,
                agent_observations=agent_obs,
                action_masks=action_masks,
                actions=actions_buf,
                log_probs=log_probs_buf,
                advantages=advantages,
                returns=returns,
            ),
            minibatch_rng,
        )
        logs.append(
            {
                "record_type": "update",
                "step": int(steps_done),
                "lr": float(lr),
                **update_metrics,
            }
        )

        if steps_done >= next_eval_step or steps_done >= runtime.total_steps:
            candidate = FrozenTeamMAPPOPolicy(
                policy_id=policy_id,
                role=role,
                agent=agent,
                resource_capacity=runtime.resource_capacity,
            )
            if role == "jammer":
                summary = evaluate_team_match(
                    candidate, opponent, val_seeds, deterministic=True
                )
            else:
                summary = evaluate_team_match(
                    opponent, candidate, val_seeds, deterministic=True
                )
            own_return = _own_reward(role, summary.jammer_mean_return)
            val_metrics = interval_log_means(
                logs,
                record_type="update",
                keys=("loss", "policy_loss", "value_loss", "entropy"),
            )
            print_validation_progress(
                ValidationEvent(
                    family=progress_family,
                    algorithm=f"{policy_id}_vs_{opponent.policy_id}",
                    step=steps_done,
                    total_steps=runtime.total_steps,
                    mean_return=own_return,
                    success_rate=summary.success_rate,
                    train_metrics=val_metrics,
                )
            )
            logs.append(
                {
                    "record_type": "validation",
                    "step": int(steps_done),
                    "own_mean_return": float(own_return),
                    "jammer_mean_return": float(summary.jammer_mean_return),
                    "radar_mean_return": float(summary.radar_mean_return),
                    "success_rate": float(summary.success_rate),
                }
            )
            selection_history.append(
                {
                    "step": int(steps_done),
                    "own_mean_return": float(own_return),
                    "jammer_mean_return": float(summary.jammer_mean_return),
                    "radar_mean_return": float(summary.radar_mean_return),
                    "success_rate": float(summary.success_rate),
                    "mean_episode_length": float(summary.mean_episode_length),
                    "mean_resource_used": float(summary.mean_resource_used),
                    "focus_hetero_rate": float(summary.focus_hetero_rate),
                    "split_target_rate": float(summary.split_target_rate),
                    "radar_hetero_eccm_rate": float(summary.radar_hetero_eccm_rate),
                    "mean_cue_strength": float(summary.mean_cue_strength),
                }
            )
            incumbent = None if best_summary is None else (best_own_return, best_step)
            if _better_own_return((float(own_return), int(steps_done)), incumbent):
                best_own_return = float(own_return)
                best_step = int(steps_done)
                best_summary = summary
                save_team_checkpoint(
                    checkpoint_path,
                    agent=agent,
                    policy_id=policy_id,
                    role=role,
                    metadata={
                        "seed": int(seed),
                        "opponent_id": opponent.policy_id,
                        "selected_step": int(best_step),
                        "selected_own_return": float(best_own_return),
                    },
                )
            while next_eval_step <= steps_done:
                next_eval_step += runtime.evaluation_interval

    assert best_summary is not None
    selected_policy = frozen_team_policy_from_checkpoint(
        checkpoint_path,
        policy_id=policy_id,
        role=role,
        device=device,
        resource_capacity=runtime.resource_capacity,
    )
    stage_report = {
        "policy_id": policy_id,
        "role": role,
        "opponent_id": opponent.policy_id,
        "seed": int(seed),
        "selected_step": int(best_step),
        "selected_own_return": float(best_own_return),
        "selected_validation_summary": team_summary_dict(best_summary),
        "selection_history": selection_history,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "model_checksum": selected_policy.checksum(),
    }
    return selected_policy, stage_report, logs


def run_team_selfplay(
    *,
    output: Path,
    device: torch.device,
    runtime: TeamSelfPlayRuntime | None = None,
    stage_seeds: Sequence[tuple[Role, int, int]] = CANONICAL_STAGE_SEEDS,
    crossplay_episodes: int = 1_000,
) -> dict[str, object]:
    """运行 2v2 组网雷达交替自博弈（Phase-2）与全量历史策略交叉对战评测。"""

    runtime = runtime or TeamSelfPlayRuntime()
    output = output.resolve()
    ckpt_dir = output / "checkpoints"
    logs_dir = output / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    jammer_policies: list[FrozenTeamPolicy] = []
    radar_policies: list[FrozenTeamPolicy] = [FixedTeamNormalRadarPolicy()]
    stage_reports: list[dict[str, object]] = []
    checkpoint_map: dict[str, str] = {}

    t0 = time.monotonic()
    print(
        f"[TEAM-SELFPLAY] start stages={len(stage_seeds)} "
        f"steps={runtime.total_steps} device={device}",
        flush=True,
    )

    for role, gen, seed in stage_seeds:
        policy_id = f"{'J' if role == 'jammer' else 'R'}{gen}"
        opponent = radar_policies[-1] if role == "jammer" else jammer_policies[-1]
        ckpt_path = ckpt_dir / f"{policy_id}.pt"
        trained, report, logs = train_team_br_against_fixed_opponent(
            role=role,
            policy_id=policy_id,
            opponent=opponent,
            seed=seed,
            runtime=runtime,
            device=device,
            checkpoint_path=ckpt_path,
            progress_family="TEAM_SELFPLAY",
        )
        if role == "jammer":
            jammer_policies.append(trained)
        else:
            radar_policies.append(trained)
        stage_reports.append(report)
        checkpoint_map[policy_id] = str(ckpt_path)
        write_json(logs_dir / f"{policy_id}.json", {"policy_id": policy_id, "logs": logs})

    # 在隔离验证集（3_111_200..）执行全量历史策略交叉对战
    crossplay_seeds = range(3_111_200, 3_111_200 + int(crossplay_episodes))
    crossplay_rows: list[dict[str, object]] = []
    total_pairs = len(jammer_policies) * len(radar_policies)
    pair_idx = 0
    for j_pol in jammer_policies:
        for r_pol in radar_policies:
            pair_idx += 1
            summary = evaluate_team_match(j_pol, r_pol, crossplay_seeds, deterministic=True)
            row = {"jammer": j_pol.policy_id, "radar": r_pol.policy_id, **team_summary_dict(summary)}
            crossplay_rows.append(row)
            print(
                f"[TEAM-SELFPLAY][CROSSPLAY] {pair_idx}/{total_pairs} "
                f"{j_pol.policy_id} vs {r_pol.policy_id}: "
                f"J={summary.jammer_mean_return:+.4f} succ={summary.success_rate:.3f} "
                f"focus_h={summary.focus_hetero_rate:.3f} split={summary.split_target_rate:.3f}",
                flush=True,
            )

    write_team_crossplay_csv(output / "crossplay_matrix.csv", crossplay_rows)

    worst_case_by_jammer: dict[str, float] = {}
    for j_pol in jammer_policies:
        vals = [
            float(row["jammer_mean_return"])
            for row in crossplay_rows
            if row["jammer"] == j_pol.policy_id
        ]
        worst_case_by_jammer[j_pol.policy_id] = min(vals)

    manifest: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "runtime": asdict(runtime),
        "jammer_ids": [p.policy_id for p in jammer_policies],
        "radar_ids": [p.policy_id for p in radar_policies],
        "checkpoints": checkpoint_map,
        "stages": stage_reports,
        "crossplay_episodes": int(crossplay_episodes),
        "crossplay_seed_range": [3_111_200, 3_111_200 + int(crossplay_episodes)],
        "worst_case_return_by_jammer": worst_case_by_jammer,
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "crossplay_summary.json", {"rows": crossplay_rows})
    print(
        f"[TEAM-SELFPLAY] complete worst_case={worst_case_by_jammer} "
        f"elapsed={manifest['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2v2 组网雷达团队零和博弈交替自博弈（CTDE MAPPO vs CTDE MAPPO）"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="快速 CPU smoke 调试（J1 -> R1）")
    mode.add_argument("--canonical", action="store_true", help="正式 6 阶段全量预算运行")
    parser.add_argument("--device", type=str, default=DEVICE, help="训练设备（cpu | cuda）")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("local_runs/formal/team_radar_game/team_selfplay"),
        help="结果输出目录",
    )
    parser.add_argument("--total-steps", type=int, default=None, help="覆盖单阶段训练步数")
    parser.add_argument("--crossplay-episodes", type=int, default=None, help="覆盖交叉对战回合数")
    return parser.parse_args(
        resolve_cli_argv(
            argv,
            default_args=_default_cli_args(),
            script_name="team_selfplay.py",
            mode=RUN_MODE,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.smoke:
        runtime = TeamSelfPlayRuntime(
            total_steps=int(args.total_steps or 128),
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=4,
            update_epochs=2,
            minibatch_size=32,
        )
        stages = CANONICAL_STAGE_SEEDS[:2]  # J1 -> R1
        crossplay_eps = int(args.crossplay_episodes or 4)
    else:
        runtime = TeamSelfPlayRuntime(
            total_steps=int(args.total_steps or TEAM_GAME_TOTAL_STEPS),
        )
        stages = CANONICAL_STAGE_SEEDS
        crossplay_eps = int(args.crossplay_episodes or 1_000)

    run_team_selfplay(
        output=args.output,
        device=device,
        runtime=runtime,
        stage_seeds=stages,
        crossplay_episodes=crossplay_eps,
    )


if __name__ == "__main__":
    main()

"""拓展研究：1v1 不完全信息一般和雷达对抗博弈（POSG）CCE-LP PSRO。

基于 ``ImperfectInfoRadarGameEnv("thesis_mdp")``（零传感器噪声、双边原生底牌隔离）：
- 蓝方私密观测 ``jammer_obs``（12 维）：仅见粗告警 + 自身电量 + 上步交互，看不到雷达真实 ``mode`` 与精确 ``threat``；
- 红方私密观测 ``radar_obs``（14 维）：仅见自身 ``mode/threat`` + 上步交互，看不到蓝方剩余电量 ``resource``；
- 全局上帝状态 ``global_state``（15 维）：仅在训练 ``asymmetric_lstm`` 的 Critic 时使用，实战出招严禁触碰。

支持两种策略家族在同一 POSG + ``CCE-LP`` 协议下公平对照：
- ``--policy-type asymmetric_lstm``：极简非对称 LSTM-PPO（局部观测 LSTM Actor + 全局状态 MLP Critic）；
- ``--policy-type mlp``：无记忆前馈 MLP-PPO 基线（仅看当前单步局部观测）。

VS Code 直接运行（无参数 -> CPU 快速 1 轮 smoke 调试）：
    python src/algorithms/game/posg_psro.py
正式运行（分别跑两组后可做跨家族正面互打与绘图）：
    python src/algorithms/game/posg_psro.py --canonical --policy-type asymmetric_lstm --device cuda
    python src/algorithms/game/posg_psro.py --canonical --policy-type mlp --device cuda
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from radar_jamming_env.envs.imperfect_info_radar_game_env import (
    ImperfectInfoRadarGameEnv,
    JAMMER_PRIVATE_OBS_DIM,
    POSG_GLOBAL_STATE_DIM,
    RADAR_PRIVATE_OBS_DIM,
)

from algorithms.agents.asymmetric_lstm_ppo import (
    AsymmetricLSTMPPOAgent,
    AsymmetricLSTMPPOConfig,
    AsymmetricRecurrentRollout,
    HiddenState,
)
from algorithms.agents.general_sum_game import (
    GeneralSumSolution,
    solve_cce_lp,
)
from algorithms.agents.ppo import PPOAgent, RolloutBatch, compute_gae
from algorithms.common.budgets import (
    GAME_SELFPLAY_EVALUATION_INTERVAL,
    GAME_SELFPLAY_TOTAL_STEPS,
)
from algorithms.common.callbacks import (
    ValidationEvent,
    print_validation_progress,
)
from algorithms.common.cli import resolve_cli_argv, validate_run_mode
from algorithms.common.constants import IMPERFECT_INFO_RADAR_GAME_ENV_ID
from algorithms.common.paths import DEFAULT_DEBUG_ROOT
from algorithms.common.reporting import write_csv, write_json
from algorithms.game.selfplay import (
    JAMMER_ACTION_DIM,
    RADAR_ACTION_DIM,
    Role,
    SelfPlayRuntime,
    _better_own_return,
    selfplay_ppo_config,
)

PolicyType = Literal["asymmetric_lstm", "mlp"]

# ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
RUN_MODE = "smoke"                          # "smoke" | "formal"
POLICY_TYPE: PolicyType = "asymmetric_lstm" # "asymmetric_lstm" | "mlp"
DEVICE = "cpu"                              # "cpu" | "cuda"
# ==============================================================================

PROTOCOL_ID = "posg_radar_cce_psro_v0.1"
ENVIRONMENT_ID = IMPERFECT_INFO_RADAR_GAME_ENV_ID
SCENARIO_NAME = "thesis_mdp"

# 与 1v1(1_xxx)/2v1(2_xxx)/2v2(3_xxx)/GeneralSum(4_xxx) 完全隔离的 5_xxx_xxx 种子分区
POSG_TRAIN_START = 5_000_000
POSG_TRAIN_STOP = 5_100_000
POSG_VAL_START = 5_100_000
POSG_VAL_STOP = 5_100_200
POSG_META_START = 5_100_200
POSG_META_STOP = 5_100_400
POSG_AUDIT_START = 5_120_000
POSG_AUDIT_STOP = 5_121_000

POSG_INIT_SEEDS: tuple[int, int] = (211001, 212001)  # J1, R1
POSG_PSRO_SEEDS: tuple[tuple[int, int], ...] = (
    (213101, 214101),
    (213102, 214102),
    (213103, 214103),
    (213104, 214104),
    (213105, 214105),
    (213106, 214106),
    (213107, 214107),
    (213108, 214108),
)
POSG_JAMMER_PROBE_SEED = 215999
POSG_RADAR_PROBE_SEED = 216999


def _default_cli_args() -> tuple[str, ...]:
    mode = validate_run_mode(RUN_MODE, script_name="posg_psro.py")
    if mode == "smoke":
        return (
            "--smoke",
            "--policy-type",
            POLICY_TYPE,
            "--device",
            DEVICE,
            "--output",
            str(DEFAULT_DEBUG_ROOT / f"posg_psro_{POLICY_TYPE}"),
        )
    return (
        "--canonical",
        "--policy-type",
        POLICY_TYPE,
        "--device",
        DEVICE,
        "--output",
        f"local_runs/formal/posg_game/{POLICY_TYPE}",
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _role_obs_key(role: Role) -> str:
    return "jammer_obs" if role == "jammer" else "radar_obs"


def _role_obs_dim(role: Role) -> int:
    return JAMMER_PRIVATE_OBS_DIM if role == "jammer" else RADAR_PRIVATE_OBS_DIM


def _role_action_dim(role: Role) -> int:
    return JAMMER_ACTION_DIM if role == "jammer" else RADAR_ACTION_DIM


def _own_reward(role: Role, info: Mapping[str, object]) -> float:
    return float(info["jammer_reward"] if role == "jammer" else info["radar_reward"])


def _make_posg_env() -> ImperfectInfoRadarGameEnv:
    return ImperfectInfoRadarGameEnv(SCENARIO_NAME)


class POSGFrozenPolicy:
    """POSG 冻结策略统一接口：每回合重置隐状态，每步仅接收己方私密观测。"""

    def __init__(self, policy_id: str, role: Role, policy_type: str) -> None:
        self.policy_id = policy_id
        self.role: Role = role
        self.policy_type = policy_type

    def reset(self) -> None:
        return None

    def select_action(self, private_obs: np.ndarray) -> int:
        raise NotImplementedError


class POSGFixedNormalRadar(POSGFrozenPolicy):
    """固定常规隐蔽模式基准雷达 ``R0:NORMAL``。"""

    def __init__(self) -> None:
        super().__init__("R0:NORMAL", "radar", "fixed_normal")

    def select_action(self, private_obs: np.ndarray) -> int:
        del private_obs
        return 0


class POSGFrozenMLPPolicy(POSGFrozenPolicy):
    """冻结无记忆 MLP-PPO 策略封装。"""

    def __init__(self, policy_id: str, role: Role, agent: PPOAgent) -> None:
        super().__init__(policy_id, role, "mlp")
        self.agent = agent
        self.agent.model.eval()

    def select_action(self, private_obs: np.ndarray) -> int:
        action, _, _ = self.agent.act(private_obs, None, deterministic=True)
        return int(action)


class POSGFrozenAsymLSTMPolicy(POSGFrozenPolicy):
    """冻结非对称 LSTM-PPO 策略封装（部署时仅跑局部观测 LSTM Actor，严禁触碰 Critic）。"""

    def __init__(
        self, policy_id: str, role: Role, agent: AsymmetricLSTMPPOAgent
    ) -> None:
        super().__init__(policy_id, role, "asymmetric_lstm")
        self.agent = agent
        self.agent.model.eval()
        self._hidden: HiddenState = self.agent.initial_state(batch_size=1)

    def reset(self) -> None:
        self._hidden = self.agent.initial_state(batch_size=1)

    def select_action(self, private_obs: np.ndarray) -> int:
        action, _, _, next_hidden = self.agent.act(
            private_obs,
            self._hidden,
            global_state=None,
            deterministic=True,
        )
        self._hidden = next_hidden
        return int(action)


def save_posg_checkpoint(
    agent: PPOAgent | AsymmetricLSTMPPOAgent,
    path: Path,
    *,
    policy_id: str,
    role: Role,
    policy_type: PolicyType,
    seed: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {
        "policy_id": policy_id,
        "role": role,
        "policy_type": policy_type,
        "seed": int(seed),
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
    }
    if isinstance(agent, AsymmetricLSTMPPOAgent):
        return agent.save(path, extra=extra)
    # PPOAgent
    payload = {
        "agent_type": "mlp_ppo",
        "observation_dim": agent.observation_dim,
        "action_dim": agent.action_dim,
        "config": asdict(agent.config),
        "model_state_dict": agent.model.state_dict(),
        "extra": extra,
    }
    torch.save(payload, path)
    return path


def load_posg_policy(
    path: Path, *, policy_id: str, role: Role, device: torch.device
) -> POSGFrozenPolicy:
    payload = torch.load(path, map_location=device, weights_only=False)
    agent_type = str(payload.get("agent_type", "mlp_ppo"))
    obs_dim = _role_obs_dim(role)
    act_dim = _role_action_dim(role)
    if agent_type == "asymmetric_lstm_ppo":
        agent = AsymmetricLSTMPPOAgent.load(
            path,
            obs_dim=obs_dim,
            state_dim=POSG_GLOBAL_STATE_DIM,
            action_dim=act_dim,
            device=device,
        )
        return POSGFrozenAsymLSTMPolicy(policy_id, role, agent)
    # mlp_ppo
    cfg = selfplay_ppo_config(SelfPlayRuntime())
    mlp_agent = PPOAgent(obs_dim, act_dim, cfg, device)
    mlp_agent.model.load_state_dict(payload["model_state_dict"])
    mlp_agent.model.eval()
    return POSGFrozenMLPPolicy(policy_id, role, mlp_agent)


@dataclass(frozen=True)
class POSGMatchupSummary:
    """一次 POSG 对战评估的完整统计指标。"""

    jammer_return: float
    radar_return: float
    social_welfare: float
    jammer_success_rate: float
    mean_episode_length: float
    mean_resource_used: float
    mean_radar_lpi_cost: float
    jammer_no_jam_ratio: float
    radar_normal_ratio: float
    episodes: int


def evaluate_posg_matchup(
    jammer_policy: POSGFrozenPolicy,
    radar_policy: POSGFrozenPolicy,
    episode_seeds: Sequence[int],
) -> POSGMatchupSummary:
    """确定性评估固定干扰机策略 vs 固定雷达策略在 POSG 下的双方回报与行为分布。"""

    env = _make_posg_env()
    j_returns: list[float] = []
    r_returns: list[float] = []
    welfares: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    res_used_list: list[float] = []
    lpi_costs: list[float] = []
    j_no_jam_steps = 0
    r_normal_steps = 0
    total_steps = 0

    try:
        for seed in episode_seeds:
            obs, _ = env.reset(seed=int(seed))
            jammer_policy.reset()
            radar_policy.reset()
            done = False
            ep_j = 0.0
            ep_r = 0.0
            ep_res = 0.0
            ep_lpi = 0.0
            ep_len = 0
            last_info: dict[str, object] = {}

            while not done:
                ja = jammer_policy.select_action(obs["jammer_obs"])
                ra = radar_policy.select_action(obs["radar_obs"])
                obs, _, terminated, truncated, info = env.step((ja, ra))
                done = bool(terminated or truncated)
                ep_j += float(info["jammer_reward"])
                ep_r += float(info["radar_reward"])
                ep_res += float(info.get("resource_used", 0.0))
                ep_lpi += float(info.get("radar_lpi_cost", 0.0))
                ep_len += 1
                total_steps += 1
                if str(info.get("action_name", "")).startswith("NO_JAM"):
                    j_no_jam_steps += 1
                if str(info.get("radar_action", "")) == "NORMAL":
                    r_normal_steps += 1
                last_info = info

            j_returns.append(ep_j)
            r_returns.append(ep_r)
            welfares.append(ep_j + ep_r)
            successes.append(1.0 if last_info.get("terminal_reason") == "success" else 0.0)
            lengths.append(ep_len)
            res_used_list.append(ep_res)
            lpi_costs.append(ep_lpi)
    finally:
        env.close()

    denom = max(total_steps, 1)
    return POSGMatchupSummary(
        jammer_return=float(np.mean(j_returns)),
        radar_return=float(np.mean(r_returns)),
        social_welfare=float(np.mean(welfares)),
        jammer_success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(res_used_list)),
        mean_radar_lpi_cost=float(np.mean(lpi_costs)),
        jammer_no_jam_ratio=float(j_no_jam_steps / denom),
        radar_normal_ratio=float(r_normal_steps / denom),
        episodes=len(episode_seeds),
    )


def evaluate_posg_mixture_vs_mixture(
    jammer_policies: Sequence[POSGFrozenPolicy],
    jammer_weights: np.ndarray,
    radar_policies: Sequence[POSGFrozenPolicy],
    radar_weights: np.ndarray,
    episode_seeds: Sequence[int],
    *,
    sample_seed: int,
) -> POSGMatchupSummary:
    """在独立测试种子上按边际元策略分布抽样对战（支持同家族审计与跨家族正面互打）。"""

    env = _make_posg_env()
    rng = np.random.default_rng(sample_seed)
    p_j = np.asarray(jammer_weights, dtype=np.float64)
    p_j = p_j / float(p_j.sum())
    p_r = np.asarray(radar_weights, dtype=np.float64)
    p_r = p_r / float(p_r.sum())

    j_returns: list[float] = []
    r_returns: list[float] = []
    welfares: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    res_used_list: list[float] = []
    lpi_costs: list[float] = []
    j_no_jam_steps = 0
    r_normal_steps = 0
    total_steps = 0

    try:
        for seed in episode_seeds:
            j_pol = jammer_policies[int(rng.choice(len(jammer_policies), p=p_j))]
            r_pol = radar_policies[int(rng.choice(len(radar_policies), p=p_r))]
            obs, _ = env.reset(seed=int(seed))
            j_pol.reset()
            r_pol.reset()
            done = False
            ep_j = 0.0
            ep_r = 0.0
            ep_res = 0.0
            ep_lpi = 0.0
            ep_len = 0
            last_info: dict[str, object] = {}

            while not done:
                ja = j_pol.select_action(obs["jammer_obs"])
                ra = r_pol.select_action(obs["radar_obs"])
                obs, _, terminated, truncated, info = env.step((ja, ra))
                done = bool(terminated or truncated)
                ep_j += float(info["jammer_reward"])
                ep_r += float(info["radar_reward"])
                ep_res += float(info.get("resource_used", 0.0))
                ep_lpi += float(info.get("radar_lpi_cost", 0.0))
                ep_len += 1
                total_steps += 1
                if str(info.get("action_name", "")).startswith("NO_JAM"):
                    j_no_jam_steps += 1
                if str(info.get("radar_action", "")) == "NORMAL":
                    r_normal_steps += 1
                last_info = info

            j_returns.append(ep_j)
            r_returns.append(ep_r)
            welfares.append(ep_j + ep_r)
            successes.append(1.0 if last_info.get("terminal_reason") == "success" else 0.0)
            lengths.append(ep_len)
            res_used_list.append(ep_res)
            lpi_costs.append(ep_lpi)
    finally:
        env.close()

    denom = max(total_steps, 1)
    return POSGMatchupSummary(
        jammer_return=float(np.mean(j_returns)),
        radar_return=float(np.mean(r_returns)),
        social_welfare=float(np.mean(welfares)),
        jammer_success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(res_used_list)),
        mean_radar_lpi_cost=float(np.mean(lpi_costs)),
        jammer_no_jam_ratio=float(j_no_jam_steps / denom),
        radar_normal_ratio=float(r_normal_steps / denom),
        episodes=len(episode_seeds),
    )


def _evaluate_against_mixture(
    candidate: POSGFrozenPolicy,
    role: Role,
    opponents: Sequence[POSGFrozenPolicy],
    opponent_weights: np.ndarray,
    episode_seeds: Sequence[int],
    *,
    sample_seed: int,
) -> POSGMatchupSummary:
    if role == "jammer":
        return evaluate_posg_mixture_vs_mixture(
            [candidate],
            np.asarray([1.0], dtype=np.float64),
            opponents,
            opponent_weights,
            episode_seeds,
            sample_seed=sample_seed,
        )
    return evaluate_posg_mixture_vs_mixture(
        opponents,
        opponent_weights,
        [candidate],
        np.asarray([1.0], dtype=np.float64),
        episode_seeds,
        sample_seed=sample_seed,
    )


def train_posg_best_response(
    *,
    role: Role,
    policy_id: str,
    policy_type: PolicyType,
    opponents: Sequence[POSGFrozenPolicy],
    opponent_weights: np.ndarray,
    seed: int,
    runtime: SelfPlayRuntime,
    checkpoint_path: Path,
    device: torch.device,
    tag: str,
) -> tuple[POSGFrozenPolicy, dict[str, object]]:
    """在 POSG 环境下针对冻结对手混合分布训练最佳响应（支持 ``asymmetric_lstm`` 与 ``mlp``）。"""

    _set_seed(seed)
    obs_dim = _role_obs_dim(role)
    act_dim = _role_action_dim(role)
    obs_key = _role_obs_key(role)
    opp_obs_key = _role_obs_key("radar" if role == "jammer" else "jammer")

    weights = np.asarray(opponent_weights, dtype=np.float64)
    weights = weights / float(weights.sum())

    if policy_type == "asymmetric_lstm":
        lstm_cfg = AsymmetricLSTMPPOConfig(
            update_epochs=min(runtime.update_epochs, 8),
            minibatch_sequences=max(1, runtime.minibatch_size // 32),
        )
        agent: PPOAgent | AsymmetricLSTMPPOAgent = AsymmetricLSTMPPOAgent(
            obs_dim=obs_dim,
            state_dim=POSG_GLOBAL_STATE_DIM,
            action_dim=act_dim,
            config=lstm_cfg,
            device=device,
        )
        base_lr = lstm_cfg.learning_rate
        gamma = lstm_cfg.gamma
        gae_lambda = lstm_cfg.gae_lambda
    else:
        mlp_cfg = selfplay_ppo_config(runtime)
        agent = PPOAgent(obs_dim, act_dim, mlp_cfg, device)
        base_lr = mlp_cfg.learning_rate
        gamma = mlp_cfg.gamma
        gae_lambda = mlp_cfg.gae_lambda

    env = _make_posg_env()
    train_rng = np.random.default_rng(seed + 10_000)
    opp_rng = np.random.default_rng(seed + 20_000)
    val_seeds = tuple(range(POSG_VAL_START, POSG_VAL_START + runtime.validation_episodes))

    def _pick_opponent() -> POSGFrozenPolicy:
        opp = opponents[int(opp_rng.choice(len(opponents), p=weights))]
        opp.reset()
        return opp

    def _reset_episode() -> tuple[dict[str, np.ndarray], POSGFrozenPolicy]:
        ep_seed = int(train_rng.integers(POSG_TRAIN_START, POSG_TRAIN_STOP))
        obs_dict, _ = env.reset(seed=ep_seed)
        return obs_dict, _pick_opponent()

    obs_dict, active_opp = _reset_episode()
    hidden: HiddenState | None = (
        agent.initial_state(batch_size=1)
        if isinstance(agent, AsymmetricLSTMPPOAgent)
        else None
    )
    ep_start_flag = 1.0

    best_return: float | None = None
    best_success = 0.0
    best_step = 0
    total_collected = 0
    next_eval = runtime.evaluation_interval
    update_logs: list[dict[str, float]] = []

    try:
        while total_collected < runtime.total_steps:
            steps_this_rollout = min(runtime.rollout_steps, runtime.total_steps - total_collected)
            frac = 1.0 - (total_collected / max(float(runtime.total_steps), 1.0))
            lr_now = base_lr * max(frac, 0.05)
            for group in agent.optimizer.param_groups:
                group["lr"] = float(lr_now)

            obs_buf = np.zeros((steps_this_rollout, obs_dim), dtype=np.float32)
            state_buf = np.zeros((steps_this_rollout, POSG_GLOBAL_STATE_DIM), dtype=np.float32)
            act_buf = np.zeros(steps_this_rollout, dtype=np.int64)
            lp_buf = np.zeros(steps_this_rollout, dtype=np.float32)
            rew_buf = np.zeros(steps_this_rollout, dtype=np.float32)
            done_buf = np.zeros(steps_this_rollout, dtype=np.float32)
            val_buf = np.zeros(steps_this_rollout, dtype=np.float32)
            starts_buf = np.zeros(steps_this_rollout, dtype=np.float32)
            h_buf = np.zeros((steps_this_rollout, 128), dtype=np.float32)
            c_buf = np.zeros((steps_this_rollout, 128), dtype=np.float32)

            agent.model.eval()
            for t in range(steps_this_rollout):
                priv_obs = obs_dict[obs_key]
                g_state = obs_dict["global_state"]
                obs_buf[t] = priv_obs
                state_buf[t] = g_state
                starts_buf[t] = ep_start_flag

                if isinstance(agent, AsymmetricLSTMPPOAgent):
                    assert hidden is not None
                    h_buf[t] = hidden[0].squeeze(0).squeeze(0).detach().cpu().numpy()
                    c_buf[t] = hidden[1].squeeze(0).squeeze(0).detach().cpu().numpy()
                    action, lp, val, next_hidden = agent.act(
                        priv_obs,
                        hidden,
                        global_state=g_state,
                        deterministic=False,
                        rng=train_rng,
                    )
                    hidden = next_hidden
                else:
                    action, lp, val = agent.act(priv_obs, deterministic=False, rng=train_rng)

                opp_action = active_opp.select_action(obs_dict[opp_obs_key])
                joint_action = (action, opp_action) if role == "jammer" else (opp_action, action)
                next_obs_dict, _, terminated, truncated, info = env.step(joint_action)
                done = bool(terminated or truncated)

                act_buf[t] = action
                lp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = _own_reward(role, info)
                done_buf[t] = 1.0 if done else 0.0

                total_collected += 1
                if done:
                    obs_dict, active_opp = _reset_episode()
                    if isinstance(agent, AsymmetricLSTMPPOAgent):
                        hidden = agent.initial_state(batch_size=1)
                    ep_start_flag = 1.0
                else:
                    obs_dict = next_obs_dict
                    ep_start_flag = 0.0

            if done_buf[-1] > 0.5:
                next_val = 0.0
            elif isinstance(agent, AsymmetricLSTMPPOAgent):
                next_val = agent.value(obs_dict["global_state"])
            else:
                next_val = agent.value(obs_dict[obs_key])

            advantages, returns = compute_gae(
                rew_buf,
                val_buf,
                done_buf,
                next_value=next_val,
                gamma=gamma,
                gae_lambda=gae_lambda,
            )

            if isinstance(agent, AsymmetricLSTMPPOAgent):
                metrics = agent.update(
                    AsymmetricRecurrentRollout(
                        observations=obs_buf,
                        global_states=state_buf,
                        actions=act_buf,
                        log_probs=lp_buf,
                        advantages=advantages,
                        returns=returns,
                        episode_starts=starts_buf,
                        hidden_h=h_buf,
                        hidden_c=c_buf,
                    ),
                    rng=train_rng,
                )
            else:
                metrics = agent.update(
                    RolloutBatch(
                        observations=obs_buf,
                        actions=act_buf,
                        log_probs=lp_buf,
                        advantages=advantages,
                        returns=returns,
                    ),
                    minibatch_rng=train_rng,
                )
            update_logs.append(metrics)

            if total_collected >= next_eval or total_collected >= runtime.total_steps:
                cand: POSGFrozenPolicy = (
                    POSGFrozenAsymLSTMPolicy(policy_id, role, agent)
                    if isinstance(agent, AsymmetricLSTMPPOAgent)
                    else POSGFrozenMLPPolicy(policy_id, role, agent)
                )
                val_summary = _evaluate_against_mixture(
                    cand,
                    role,
                    opponents,
                    weights,
                    val_seeds,
                    sample_seed=seed + 30_000 + total_collected,
                )
                own_ret = (
                    val_summary.jammer_return
                    if role == "jammer"
                    else val_summary.radar_return
                )
                means = (
                    tuple(
                        (k, float(np.mean([entry[k] for entry in update_logs])))
                        for k in ("loss", "policy_loss", "value_loss", "entropy")
                    )
                    if update_logs
                    else ()
                )
                update_logs.clear()
                print_validation_progress(
                    ValidationEvent(
                        family=tag,
                        algorithm=policy_id,
                        step=total_collected,
                        total_steps=runtime.total_steps,
                        mean_return=own_ret,
                        success_rate=val_summary.jammer_success_rate,
                        train_metrics=means,
                    )
                )
                if best_return is None or _better_own_return(
                    (own_ret, val_summary.jammer_success_rate),
                    (best_return, best_success),
                ):
                    best_return = own_ret
                    best_success = val_summary.jammer_success_rate
                    best_step = total_collected
                    save_posg_checkpoint(
                        agent,
                        checkpoint_path,
                        policy_id=policy_id,
                        role=role,
                        policy_type=policy_type,
                        seed=seed,
                    )
                while next_eval <= total_collected:
                    next_eval += runtime.evaluation_interval
    finally:
        env.close()

    if not checkpoint_path.is_file():
        save_posg_checkpoint(
            agent,
            checkpoint_path,
            policy_id=policy_id,
            role=role,
            policy_type=policy_type,
            seed=seed,
        )

    frozen = load_posg_policy(checkpoint_path, policy_id=policy_id, role=role, device=device)
    return frozen, {
        "policy_id": policy_id,
        "role": role,
        "policy_type": policy_type,
        "best_val_return": float(best_return or 0.0),
        "best_step": int(best_step),
        "checkpoint": str(checkpoint_path),
    }


def run_posg_psro(
    *,
    output: Path,
    device: torch.device,
    policy_type: PolicyType = "asymmetric_lstm",
    iterations: int = 8,
    runtime: SelfPlayRuntime | None = None,
    meta_episodes: int = 200,
    audit_episodes: int = 1000,
) -> dict[str, object]:
    """运行完整的 POSG + CCE-LP PSRO 流程（初始化 -> N 轮双边扩充 -> 独立外部遗憾审计）。"""

    t0 = time.perf_counter()
    rt = runtime or SelfPlayRuntime(
        total_steps=GAME_SELFPLAY_TOTAL_STEPS,
        evaluation_interval=GAME_SELFPLAY_EVALUATION_INTERVAL,
    )
    output.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta_seeds = tuple(range(POSG_META_START, POSG_META_START + meta_episodes))
    audit_seeds = tuple(range(POSG_AUDIT_START, POSG_AUDIT_START + audit_episodes))

    print(
        f"[POSG-PSRO] start policy_type={policy_type} iterations={iterations} "
        f"steps={rt.total_steps} meta_eps={meta_episodes} device={device}",
        flush=True,
    )

    # 1. 初始化种群：R0:NORMAL -> J1 -> R1
    r0 = POSGFixedNormalRadar()
    j1, _ = train_posg_best_response(
        role="jammer",
        policy_id="J1",
        policy_type=policy_type,
        opponents=[r0],
        opponent_weights=np.asarray([1.0], dtype=np.float64),
        seed=POSG_INIT_SEEDS[0],
        runtime=rt,
        checkpoint_path=ckpt_dir / "J1.pt",
        device=device,
        tag=f"POSG_{policy_type.upper()}_INIT",
    )
    r1, _ = train_posg_best_response(
        role="radar",
        policy_id="R1",
        policy_type=policy_type,
        opponents=[j1],
        opponent_weights=np.asarray([1.0], dtype=np.float64),
        seed=POSG_INIT_SEEDS[1],
        runtime=rt,
        checkpoint_path=ckpt_dir / "R1.pt",
        device=device,
        tag=f"POSG_{policy_type.upper()}_INIT",
    )

    jammer_pool: list[POSGFrozenPolicy] = [j1]
    radar_pool: list[POSGFrozenPolicy] = [r0, r1]
    matchup_cache: dict[tuple[str, str], POSGMatchupSummary] = {}

    def _fill_bimatrix(stage_label: str) -> tuple[np.ndarray, np.ndarray]:
        missing = [
            (jp, rp)
            for jp in jammer_pool
            for rp in radar_pool
            if (jp.policy_id, rp.policy_id) not in matchup_cache
        ]
        for idx, (jp, rp) in enumerate(missing, start=1):
            t_cell = time.perf_counter()
            summary = evaluate_posg_matchup(jp, rp, meta_seeds)
            matchup_cache[(jp.policy_id, rp.policy_id)] = summary
            print(
                f"[POSG-PSRO][{stage_label}] {idx}/{len(missing)} "
                f"{jp.policy_id} vs {rp.policy_id} -> "
                f"J={summary.jammer_return:+.4f} R={summary.radar_return:+.4f} "
                f"W={summary.social_welfare:+.4f} LPI_norm={summary.radar_normal_ratio:.2f} "
                f"elapsed={time.perf_counter() - t_cell:.1f}s",
                flush=True,
            )
        m_j = np.zeros((len(jammer_pool), len(radar_pool)), dtype=np.float64)
        m_r = np.zeros((len(jammer_pool), len(radar_pool)), dtype=np.float64)
        for i, jp in enumerate(jammer_pool):
            for j, rp in enumerate(radar_pool):
                s = matchup_cache[(jp.policy_id, rp.policy_id)]
                m_j[i, j] = s.jammer_return
                m_r[i, j] = s.radar_return
        return m_j, m_r

    m_j, m_r = _fill_bimatrix("INIT_BIMATRIX")
    sol: GeneralSumSolution = solve_cce_lp(m_j, m_r, objective="max_welfare")
    history: list[dict[str, object]] = [
        {
            "iteration": 0,
            "jammer_count": len(jammer_pool),
            "radar_count": len(radar_pool),
            "jammer_value": float(sol.row_value),
            "radar_value": float(sol.column_value),
            "social_welfare": float(sol.social_welfare),
            "in_matrix_regret_total": float(sol.total_external_regret),
            "jammer_support": int(sol.row_support_size),
            "radar_support": int(sol.column_support_size),
        }
    ]

    # 2. N 轮 PSRO 扩充
    for it in range(1, iterations + 1):
        j_seed, r_seed = POSG_PSRO_SEEDS[(it - 1) % len(POSG_PSRO_SEEDS)]
        j_id = f"PJ{it}"
        r_id = f"PR{it}"
        new_j, _ = train_posg_best_response(
            role="jammer",
            policy_id=j_id,
            policy_type=policy_type,
            opponents=radar_pool,
            opponent_weights=sol.column_strategy,
            seed=j_seed,
            runtime=rt,
            checkpoint_path=ckpt_dir / f"{j_id}.pt",
            device=device,
            tag=f"POSG_{policy_type.upper()}_PSRO",
        )
        new_r, _ = train_posg_best_response(
            role="radar",
            policy_id=r_id,
            policy_type=policy_type,
            opponents=jammer_pool,
            opponent_weights=sol.row_strategy,
            seed=r_seed,
            runtime=rt,
            checkpoint_path=ckpt_dir / f"{r_id}.pt",
            device=device,
            tag=f"POSG_{policy_type.upper()}_PSRO",
        )
        jammer_pool.append(new_j)
        radar_pool.append(new_r)

        m_j, m_r = _fill_bimatrix(f"ITER{it}_BIMATRIX")
        sol = solve_cce_lp(m_j, m_r, objective="max_welfare")
        print(
            f"[POSG-PSRO][ITER {it:02d}/{iterations:02d}] "
            f"J={sol.row_value:+.4f} R={sol.column_value:+.4f} "
            f"W={sol.social_welfare:+.4f} sup={sol.row_support_size}x{sol.column_support_size}",
            flush=True,
        )
        history.append(
            {
                "iteration": it,
                "jammer_count": len(jammer_pool),
                "radar_count": len(radar_pool),
                "jammer_value": float(sol.row_value),
                "radar_value": float(sol.column_value),
                "social_welfare": float(sol.social_welfare),
                "in_matrix_regret_total": float(sol.total_external_regret),
                "jammer_support": int(sol.row_support_size),
                "radar_support": int(sol.column_support_size),
            }
        )

    # 3. 独立 1000 回合审计 + 外部探针遗憾验收
    meta_audit = evaluate_posg_mixture_vs_mixture(
        jammer_pool,
        sol.row_strategy,
        radar_pool,
        sol.column_strategy,
        audit_seeds,
        sample_seed=POSG_AUDIT_START + 777,
    )
    probe_j, _ = train_posg_best_response(
        role="jammer",
        policy_id="J_PROBE_FINAL",
        policy_type=policy_type,
        opponents=radar_pool,
        opponent_weights=sol.column_strategy,
        seed=POSG_JAMMER_PROBE_SEED,
        runtime=rt,
        checkpoint_path=ckpt_dir / "J_PROBE_FINAL.pt",
        device=device,
        tag=f"POSG_{policy_type.upper()}_AUDIT",
    )
    probe_r, _ = train_posg_best_response(
        role="radar",
        policy_id="R_PROBE_FINAL",
        policy_type=policy_type,
        opponents=jammer_pool,
        opponent_weights=sol.row_strategy,
        seed=POSG_RADAR_PROBE_SEED,
        runtime=rt,
        checkpoint_path=ckpt_dir / "R_PROBE_FINAL.pt",
        device=device,
        tag=f"POSG_{policy_type.upper()}_AUDIT",
    )
    probe_j_eval = _evaluate_against_mixture(
        probe_j,
        "jammer",
        radar_pool,
        sol.column_strategy,
        audit_seeds,
        sample_seed=POSG_AUDIT_START + 888,
    )
    probe_r_eval = _evaluate_against_mixture(
        probe_r,
        "radar",
        jammer_pool,
        sol.row_strategy,
        audit_seeds,
        sample_seed=POSG_AUDIT_START + 999,
    )
    ext_regret_j = max(0.0, probe_j_eval.jammer_return - meta_audit.jammer_return)
    ext_regret_r = max(0.0, probe_r_eval.radar_return - meta_audit.radar_return)
    ext_regret_total = float(ext_regret_j + ext_regret_r)

    # 4. 落盘所有结构化工件
    bimatrix_rows = []
    for jp in jammer_pool:
        for rp in radar_pool:
            s = matchup_cache[(jp.policy_id, rp.policy_id)]
            bimatrix_rows.append(
                {
                    "jammer_id": jp.policy_id,
                    "radar_id": rp.policy_id,
                    **asdict(s),
                }
            )
    write_csv(output / "bimatrix_crossplay.csv", bimatrix_rows)
    write_csv(output / "psro_history.csv", history)

    regret_audit = {
        "policy_type": policy_type,
        "audit_episodes": audit_episodes,
        "meta_vs_meta": asdict(meta_audit),
        "jammer_probe_vs_meta_radar": asdict(probe_j_eval),
        "meta_jammer_vs_radar_probe": asdict(probe_r_eval),
        "external_regret_jammer": float(ext_regret_j),
        "external_regret_radar": float(ext_regret_r),
        "external_regret_total": float(ext_regret_total),
    }
    write_json(output / "regret_audit.json", regret_audit)

    manifest: dict[str, object] = {
        "protocol_id": PROTOCOL_ID,
        "environment_id": ENVIRONMENT_ID,
        "scenario": SCENARIO_NAME,
        "policy_type": policy_type,
        "meta_solver": "cce_lp",
        "iterations": iterations,
        "runtime": asdict(rt),
        "meta_episodes": meta_episodes,
        "audit_episodes": audit_episodes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "final_population": {
            "jammer": [p.policy_id for p in jammer_pool],
            "radar": [p.policy_id for p in radar_pool],
        },
        "final_meta_strategy": {
            "jammer_weights": {
                jp.policy_id: float(w) for jp, w in zip(jammer_pool, sol.row_strategy)
            },
            "radar_weights": {
                rp.policy_id: float(w) for rp, w in zip(radar_pool, sol.column_strategy)
            },
            "jammer_value": float(sol.row_value),
            "radar_value": float(sol.column_value),
            "social_welfare": float(sol.social_welfare),
            "jammer_support": int(sol.row_support_size),
            "radar_support": int(sol.column_support_size),
            "in_matrix_regret_total": float(sol.total_external_regret),
        },
        "external_regret_total": float(ext_regret_total),
    }
    write_json(output / "manifest.json", manifest)

    print(
        f"[POSG-PSRO] complete policy_type={policy_type} "
        f"J={meta_audit.jammer_return:+.4f} R={meta_audit.radar_return:+.4f} "
        f"W={meta_audit.social_welfare:+.4f} LPI_norm={meta_audit.radar_normal_ratio:.3f} "
        f"ext_regret={ext_regret_total:.4f} elapsed={manifest['elapsed_seconds']}s",
        flush=True,
    )
    return manifest


def _load_population_from_run(
    run_dir: Path, device: torch.device
) -> tuple[list[POSGFrozenPolicy], np.ndarray, list[POSGFrozenPolicy], np.ndarray]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = manifest["final_meta_strategy"]
    ckpt_dir = run_dir / "checkpoints"

    j_ids: list[str] = list(manifest["final_population"]["jammer"])
    r_ids: list[str] = list(manifest["final_population"]["radar"])
    j_weights = np.asarray([float(meta["jammer_weights"][pid]) for pid in j_ids], dtype=np.float64)
    r_weights = np.asarray([float(meta["radar_weights"][pid]) for pid in r_ids], dtype=np.float64)

    j_pool = [
        load_posg_policy(ckpt_dir / f"{pid}.pt", policy_id=pid, role="jammer", device=device)
        for pid in j_ids
    ]
    r_pool: list[POSGFrozenPolicy] = []
    for pid in r_ids:
        if pid == "R0:NORMAL":
            r_pool.append(POSGFixedNormalRadar())
        else:
            r_pool.append(
                load_posg_policy(ckpt_dir / f"{pid}.pt", policy_id=pid, role="radar", device=device)
            )
    return j_pool, j_weights, r_pool, r_weights


def evaluate_cross_family_head_to_head(
    lstm_dir: Path,
    mlp_dir: Path,
    *,
    output_json: Path,
    device: torch.device,
    episodes: int = 1000,
) -> dict[str, object]:
    """跨家族正面硬刚：评估 ``Asym-LSTM`` 与 ``MLP`` 元策略的 4 组交叉对战。"""

    lstm_j, lstm_jw, lstm_r, lstm_rw = _load_population_from_run(lstm_dir, device)
    mlp_j, mlp_jw, mlp_r, mlp_rw = _load_population_from_run(mlp_dir, device)
    seeds = tuple(range(POSG_AUDIT_START, POSG_AUDIT_START + episodes))

    results = {
        "episodes": episodes,
        "lstm_vs_lstm": asdict(
            evaluate_posg_mixture_vs_mixture(lstm_j, lstm_jw, lstm_r, lstm_rw, seeds, sample_seed=5120001)
        ),
        "lstm_vs_mlp": asdict(
            evaluate_posg_mixture_vs_mixture(lstm_j, lstm_jw, mlp_r, mlp_rw, seeds, sample_seed=5120002)
        ),
        "mlp_vs_lstm": asdict(
            evaluate_posg_mixture_vs_mixture(mlp_j, mlp_jw, lstm_r, lstm_rw, seeds, sample_seed=5120003)
        ),
        "mlp_vs_mlp": asdict(
            evaluate_posg_mixture_vs_mixture(mlp_j, mlp_jw, mlp_r, mlp_rw, seeds, sample_seed=5120004)
        ),
    }
    write_json(output_json, results)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1v1 POSG（双边原生底牌隔离）CCE-LP PSRO 训练与跨家族对抗脚本"
    )
    parser.add_argument(
        "--policy-type",
        choices=("asymmetric_lstm", "mlp"),
        default="asymmetric_lstm",
        help="策略家族：极简非对称 LSTM-PPO 或无记忆 MLP-PPO 基线",
    )
    parser.add_argument("--canonical", action="store_true", help="使用 8 轮 50k 步正式协议")
    parser.add_argument("--smoke", action="store_true", help="使用 1 轮 128 步快速调试协议")
    parser.add_argument("--iterations", type=int, default=None, help="覆盖 PSRO 扩充轮数")
    parser.add_argument("--total-steps", type=int, default=None, help="覆盖每轮 BR 训练步数")
    parser.add_argument("--meta-episodes", type=int, default=None, help="覆盖双矩阵每格评估回合数")
    parser.add_argument("--audit-episodes", type=int, default=None, help="覆盖最终独立审计回合数")
    parser.add_argument("--device", type=str, default="cpu", help="训练设备（cpu 或 cuda）")
    parser.add_argument("--output", type=Path, default=None, help="输出目录")
    parser.add_argument(
        "--head-to-head",
        action="store_true",
        help="不训练，直接加载 asymmetric_lstm 与 mlp 冻结目录做 1000 回合跨家族正面互打",
    )
    parser.add_argument(
        "--lstm-dir",
        type=Path,
        default=Path("local_runs/formal/posg_game/asymmetric_lstm"),
    )
    parser.add_argument(
        "--mlp-dir",
        type=Path,
        default=Path("local_runs/formal/posg_game/mlp"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    resolved = resolve_cli_argv(
        list(argv) if argv is not None else None,
        default_args=_default_cli_args(),
        script_name="posg_psro.py",
        mode=RUN_MODE,
    )
    args = parser.parse_args(resolved)
    device = torch.device(args.device)

    if args.head_to_head:
        episodes = args.audit_episodes or 1000
        out_json = (args.output or Path("local_runs/formal/posg_game")) / "head_to_head.json"
        res = evaluate_cross_family_head_to_head(
            args.lstm_dir,
            args.mlp_dir,
            output_json=out_json,
            device=device,
            episodes=episodes,
        )
        print(
            f"[POSG-H2H] wrote {out_json} | "
            f"LSTM_J vs MLP_R: J={res['lstm_vs_mlp']['jammer_return']:+.4f} | "
            f"MLP_J vs LSTM_R: J={res['mlp_vs_lstm']['jammer_return']:+.4f}",
            flush=True,
        )
        return

    is_smoke = bool(args.smoke or not args.canonical)
    if is_smoke:
        iterations = args.iterations or 1
        rt = SelfPlayRuntime(
            total_steps=args.total_steps or 128,
            rollout_steps=64,
            evaluation_interval=64,
            validation_episodes=2,
            update_epochs=2,
            minibatch_size=32,
        )
        meta_eps = args.meta_episodes or 2
        audit_eps = args.audit_episodes or 2
        out_dir = args.output or (DEFAULT_DEBUG_ROOT / f"posg_psro_{args.policy_type}")
    else:
        iterations = args.iterations or 8
        rt = SelfPlayRuntime(
            total_steps=args.total_steps or GAME_SELFPLAY_TOTAL_STEPS,
            evaluation_interval=GAME_SELFPLAY_EVALUATION_INTERVAL,
        )
        meta_eps = args.meta_episodes or 200
        audit_eps = args.audit_episodes or 1000
        out_dir = args.output or Path(f"local_runs/formal/posg_game/{args.policy_type}")

    run_posg_psro(
        output=out_dir,
        device=device,
        policy_type=args.policy_type,
        iterations=iterations,
        runtime=rt,
        meta_episodes=meta_eps,
        audit_episodes=audit_eps,
    )


if __name__ == "__main__":
    main()

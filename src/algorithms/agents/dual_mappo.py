"""双干扰机协同 MAPPO 核心算法（论文第6章：分散独立策略 + 中心化价值函数 CTDE 架构）。

核心设计：
- **分散独立 Actor（不共享参数）**：两部干扰机各自拥有独立的 ``ActorNetwork``，执行时仅输入
  自身局部观测与资源可行动作掩码（不可行动作 logit 置 ``-1e9``）；
- **中心化 Critic（``CentralCritic``）**：训练阶段输入包含双方资源的 8 维全局状态 ``s``，
  提供低方差的团队共享状态价值估计 ``V(s)``；
- **多智能体 PPO-Clip 更新**：对两个智能体各自的策略比率独立截断并取平均，同时回归中心化
  价值目标与平均策略熵正则项。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from algorithms.common.config import linear_lr_schedule

from algorithms.agents.dual_qmix import encode_qmix_observation
from algorithms.agents.ppo import compute_gae as _shared_compute_gae


@dataclass(frozen=True)
class DualMAPPOConfig:
    """双干扰机 MAPPO 超参数配置。"""

    hidden_size: int = 128          # Actor 与 CentralCritic 隐层宽度
    learning_rate: float = 3.0e-4   # Adam 学习率
    gamma: float = 0.99             # 折扣因子 γ
    gae_lambda: float = 0.95        # GAE 系数 λ
    clip_coef: float = 0.20         # PPO 截断阈值 ε
    update_epochs: int = 10         # 每批轨迹更新轮数
    minibatch_size: int = 256       # 小批量大小
    entropy_coef: float = 0.01      # 策略熵正则系数
    value_coef: float = 0.50        # 中心化价值损失权重
    max_grad_norm: float = 0.50     # 梯度范数裁剪上限
    normalize_advantage: bool = True  # 是否对优势做标准化


def encode_mappo_observation(
    observation: Mapping[str, np.ndarray], *, resource_capacity: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """复用与 QMIX 完全一致的 CTDE 全局状态（8 维）与局部观测（2×7 维）编码规则。"""

    return encode_qmix_observation(
        observation, resource_capacity=resource_capacity
    )


class ActorNetwork(nn.Module):
    """单个干扰机的分散策略网络：``local_obs_dim -> 128(Tanh) -> 128(Tanh) -> action_dim``。"""

    def __init__(
        self, observation_dim: int, action_dim: int, hidden_size: int = 128
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """前向传播：输入 ``(B, local_obs_dim)``，输出未掩码动作 logits ``(B, action_dim)``。"""

        return self.network(observation)


class CentralCritic(nn.Module):
    """中心化团队价值网络：输入全局状态 ``(B, state_dim)``，输出标量价值 ``(B,)``。"""

    def __init__(self, state_dim: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """前向传播：输入 ``(B, state_dim)``，输出中心化状态价值 ``V(s): (B,)``。"""

        return self.network(state).squeeze(-1)


@dataclass(frozen=True)
class DualMAPPOBatch:
    """双干扰机 MAPPO 的一次 on-policy 轨迹批次。"""

    global_states: np.ndarray       # (N, state_dim)
    agent_observations: np.ndarray  # (N, 2, local_obs_dim)
    action_masks: np.ndarray        # (N, 2, action_dim) 布尔可行掩码
    actions: np.ndarray             # (N, 2) 联合动作
    log_probs: np.ndarray           # (N, 2) 两智能体各自的旧策略对数概率
    advantages: np.ndarray          # (N,) 团队共享 GAE 优势
    returns: np.ndarray             # (N,) 中心化价值目标回报


class DualMAPPOAgent:
    """双干扰机 MAPPO 智能体（两个独立 Actor + 中心化 Critic + 可行动作掩码）。"""

    def __init__(
        self,
        *,
        n_agents: int,
        agent_observation_dim: int,
        action_dim: int,
        state_dim: int,
        config: DualMAPPOConfig,
        device: torch.device,
    ) -> None:
        """初始化双独立 Actor、中心化 Critic 及联合 Adam 优化器。"""

        if n_agents != 2:
            raise ValueError("dual MAPPO requires exactly two agents")
        self.n_agents = n_agents
        self.agent_observation_dim = agent_observation_dim
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.config = config
        self.device = device
        self.actors = nn.ModuleList(
            [
                ActorNetwork(agent_observation_dim, action_dim, config.hidden_size)
                for _ in range(n_agents)
            ]
        ).to(device)
        self.critic = CentralCritic(state_dim, config.hidden_size).to(device)
        self.optimizer = torch.optim.Adam(
            chain(self.actors.parameters(), self.critic.parameters()),
            lr=config.learning_rate,
        )

    @staticmethod
    def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """将不可行动作的 logit 替换为 ``-1e9``，使其 softmax 概率归零。"""

        if not torch.all(mask.any(dim=-1)):
            raise ValueError("each MAPPO actor must have at least one feasible action")
        return logits.masked_fill(~mask, -1.0e9)

    def value(self, global_state: np.ndarray) -> float:
        """用中心化 Critic 评估全局状态价值 ``V(s)``，用于 rollout 末端 GAE 引导。"""

        state = torch.as_tensor(
            global_state, dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        with torch.no_grad():
            return float(self.critic(state).item())

    def select_actions(
        self,
        agent_observations: np.ndarray,
        action_masks: np.ndarray,
        global_state: np.ndarray,
        *,
        rng: np.random.Generator,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """分散选动作并同步计算中心化价值，返回 ``(actions[2], log_probs[2], V(s))``。"""

        obs = np.asarray(agent_observations, dtype=np.float32)
        masks = np.asarray(action_masks, dtype=np.bool_)
        if obs.shape != (self.n_agents, self.agent_observation_dim):
            raise ValueError("MAPPO local observation shape mismatch")
        if masks.shape != (self.n_agents, self.action_dim):
            raise ValueError("MAPPO action mask shape mismatch")

        actions = np.empty(self.n_agents, dtype=np.int64)
        log_probs = np.empty(self.n_agents, dtype=np.float32)
        with torch.no_grad():
            for i in range(self.n_agents):
                local = torch.from_numpy(obs[i]).to(self.device).unsqueeze(0)
                mask = torch.from_numpy(masks[i]).to(self.device).unsqueeze(0)
                logits = self._masked_logits(self.actors[i](local), mask)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                feasible = np.flatnonzero(masks[i])
                if deterministic:
                    # 仅在可行动作集合内取最大概率（平局随机打破）
                    best_value = probs[feasible].max()
                    best = feasible[np.isclose(probs[feasible], best_value)]
                    action = int(rng.choice(best))
                else:
                    action = int(rng.choice(self.action_dim, p=probs))
                actions[i] = action
                log_probs[i] = float(
                    torch.log_softmax(logits, dim=-1)[0, action].item()
                )
            state = torch.as_tensor(
                global_state, dtype=torch.float32, device=self.device
            ).reshape(1, -1)
            value = float(self.critic(state).item())
        return actions, log_probs, value

    def anneal_learning_rate(
        self, progress: float, *, min_ratio: float = 0.5
    ) -> float:
        """按训练进度 ``[0, 1]`` 线性衰减 Adam 学习率，抑制中后期策略在最优解附近震荡。"""

        lr = linear_lr_schedule(
            self.config.learning_rate, progress, min_ratio=min_ratio
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def update(
        self, batch: DualMAPPOBatch, minibatch_rng: np.random.Generator
    ) -> dict[str, float]:
        """对整批轨迹执行多轮小批量带掩码 MAPPO-Clip 优化并返回平均诊断指标。"""

        states = torch.as_tensor(
            batch.global_states, dtype=torch.float32, device=self.device
        )  # (N, state_dim)
        observations = torch.as_tensor(
            batch.agent_observations, dtype=torch.float32, device=self.device
        )  # (N, 2, local_obs_dim)
        masks = torch.as_tensor(
            batch.action_masks, dtype=torch.bool, device=self.device
        )  # (N, 2, action_dim)
        actions = torch.as_tensor(
            batch.actions, dtype=torch.int64, device=self.device
        )  # (N, 2)
        old_log_probs = torch.as_tensor(
            batch.log_probs, dtype=torch.float32, device=self.device
        )  # (N, 2)
        advantages = torch.as_tensor(
            batch.advantages, dtype=torch.float32, device=self.device
        )  # (N,)
        returns = torch.as_tensor(
            batch.returns, dtype=torch.float32, device=self.device
        )  # (N,)
        if self.config.normalize_advantage and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        metrics: dict[str, list[float]] = {
            k: []
            for k in [
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "approx_kl",
                "clip_fraction",
            ]
        }
        count = states.shape[0]
        for _ in range(self.config.update_epochs):
            permutation = minibatch_rng.permutation(count)
            for start in range(0, count, self.config.minibatch_size):
                idx_np = permutation[start : start + self.config.minibatch_size]
                idx = torch.as_tensor(idx_np, dtype=torch.int64, device=self.device)

                # 1. 分别计算两部干扰机在可行掩码下的新策略对数概率与熵
                new_log_probs = []
                entropies = []
                for i in range(self.n_agents):
                    logits = self.actors[i](observations[idx, i, :])
                    masked = self._masked_logits(logits, masks[idx, i, :])
                    dist = Categorical(logits=masked)
                    new_log_probs.append(dist.log_prob(actions[idx, i]))
                    entropies.append(dist.entropy())

                # 2. 对 (B, 2) 的逐智能体重要性比率分别截断，共享团队优势 adv: (B, 1)
                new_lp = torch.stack(new_log_probs, dim=1)  # (B, 2)
                entropy = torch.stack(entropies, dim=1).mean()
                log_ratio = new_lp - old_log_probs[idx]
                ratio = log_ratio.exp()
                adv = advantages[idx].unsqueeze(1)
                loss_unclipped = -adv * ratio
                loss_clipped = -adv * torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                )
                policy_loss = torch.maximum(loss_unclipped, loss_clipped).mean()

                # 3. 中心化 Critic 价值损失 + 联合目标反向传播
                values = self.critic(states[idx])
                value_loss = 0.5 * torch.mean((values - returns[idx]) ** 2)
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actors.parameters()) + list(self.critic.parameters()),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.config.clip_coef)
                        .float()
                        .mean()
                    )
                values_to_check = [
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approx_kl,
                    clip_fraction,
                ]
                if not all(torch.isfinite(v) for v in values_to_check):
                    raise FloatingPointError("non-finite MAPPO optimization result")
                for key, value in zip(metrics, values_to_check):
                    metrics[key].append(float(value.item()))
        return {key: float(np.mean(values)) for key, values in metrics.items()}

    def save_checkpoint(
        self, path: str | Path, *, metadata: Mapping[str, Any]
    ) -> None:
        """保存双干扰机 MAPPO 全部 Actor/Critic 权重、优化器状态与协议审计元数据。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actors.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "n_agents": self.n_agents,
                "agent_observation_dim": self.agent_observation_dim,
                "action_dim": self.action_dim,
                "state_dim": self.state_dim,
                "config": self.config.__dict__,
                "metadata": dict(metadata),
            },
            destination,
        )

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, *, config: DualMAPPOConfig, device: torch.device
    ) -> tuple["DualMAPPOAgent", Mapping[str, Any]]:
        """加载双干扰机 MAPPO checkpoint 并校验超参数配置一致。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if dict(payload["config"]) != config.__dict__:
            raise ValueError("MAPPO checkpoint config mismatch")
        agent = cls(
            n_agents=int(payload["n_agents"]),
            agent_observation_dim=int(payload["agent_observation_dim"]),
            action_dim=int(payload["action_dim"]),
            state_dim=int(payload["state_dim"]),
            config=config,
            device=device,
        )
        agent.actors.load_state_dict(payload["actor_state_dict"])
        agent.critic.load_state_dict(payload["critic_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload["metadata"]


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """计算团队共享 GAE 优势与回报（复用 ``algorithms.agents.ppo.compute_gae``）。"""

    return _shared_compute_gae(
        rewards,
        values,
        dones,
        next_value=next_value,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

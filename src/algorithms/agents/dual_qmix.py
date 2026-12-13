"""双干扰机协同 QMIX 核心算法（论文第6章：集中训练、分散执行 CTDE 架构）。

核心设计：
- **分散个体网络（不共享参数）**：两部干扰机各自拥有独立的 ``AgentQNetwork``，执行时仅输入
  自身可见的局部观测 ``[mode(4), threat, r_i/capacity, time]``，不窥探另一部干扰机的私有剩余资源；
- **单调超网络混合器（``QMixMixer``）**：训练阶段输入全局状态 ``s``（含两部干扰机资源），
  通过 ``torch.abs(...)`` 约束混合权重非负，严格满足个体-全局单调性（IGM）：
  ``∂Q_tot / ∂Q_i >= 0``，从而保证分散贪心决策与联合最优一致；
- **Double-DQN 目标估计 + 可行动作掩码**：在线网络在可行动作集合内选下一最优动作，
  目标网络 + 目标混合器评估其联合 Q 值，缓解过估计偏差。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from algorithms.agents.dual_qmix_replay import DualQMixBatch


@dataclass(frozen=True)
class DualQMixConfig:
    """双干扰机 QMIX 网络与优化超参数配置。"""

    hidden_size: int = 128          # 个体 Q 网络隐层宽度
    mixer_embed_dim: int = 32       # QMIX 超网络混合隐层维度
    learning_rate: float = 3.0e-4   # Adam 学习率
    gamma: float = 0.99             # 折扣因子 γ
    gradient_clip_norm: float = 10.0  # 梯度范数裁剪上限


def encode_qmix_observation(
    observation: Mapping[str, np.ndarray],
    *,
    resource_capacity: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """将双干扰机环境观测编码为 ``(全局状态, 两个干扰机的局部观测)``。

    编码定义（严格遵循 CTDE 信息边界）：
    - 全局状态 ``s``（8 维）：``[mode(4), threat, r1/capacity, r2/capacity, time]``；
    - 干扰机 i 局部观测 ``o_i``（7 维）：``[mode(4), threat, r_i/capacity, time]``，
      隐藏对方私有资源，保证分散执行时无需通信共享资源状态。
    """

    if "mode" not in observation or "mode_belief" in observation:
        raise KeyError("dual-jammer QMIX V0.1 is MDP-only")
    if not 0.0 < float(resource_capacity) <= 1.0:
        raise ValueError("resource_capacity must be in (0, 1]")
    required = {"threat", "resource_1", "resource_2", "time"}
    missing = required - set(observation)
    if missing:
        raise KeyError(f"missing QMIX observation fields: {sorted(missing)}")

    mode = np.asarray(observation["mode"], dtype=np.float32).reshape(-1)
    threat = float(np.asarray(observation["threat"]).reshape(-1)[0])
    resource_1 = float(np.asarray(observation["resource_1"]).reshape(-1)[0])
    resource_2 = float(np.asarray(observation["resource_2"]).reshape(-1)[0])
    time = float(np.asarray(observation["time"]).reshape(-1)[0])
    # 将每部干扰机剩余资源按各自容量归一化至 [0, 1]
    normalized_1 = float(np.clip(resource_1 / resource_capacity, 0.0, 1.0))
    normalized_2 = float(np.clip(resource_2 / resource_capacity, 0.0, 1.0))

    global_state = np.concatenate(
        [
            mode,
            np.asarray([threat, normalized_1, normalized_2, time], dtype=np.float32),
        ]
    ).astype(np.float32, copy=False)
    local_1 = np.concatenate(
        [mode, np.asarray([threat, normalized_1, time], dtype=np.float32)]
    )
    local_2 = np.concatenate(
        [mode, np.asarray([threat, normalized_2, time], dtype=np.float32)]
    )
    return global_state, np.stack([local_1, local_2]).astype(np.float32, copy=False)


class AgentQNetwork(nn.Module):
    """单个干扰机的个体 Q 值网络：``local_obs_dim -> 128(ReLU) -> 128(ReLU) -> action_dim``。"""

    def __init__(
        self, observation_dim: int, action_dim: int, hidden_size: int = 128
    ) -> None:
        super().__init__()
        if min(observation_dim, action_dim, hidden_size) <= 0:
            raise ValueError("agent Q-network dimensions must be positive")
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """前向传播：输入 ``(B, local_obs_dim)``，输出个体动作 Q 值 ``(B, action_dim)``。"""

        return self.network(observation)


class QMixMixer(nn.Module):
    """状态条件单调混合超网络：将个体 ``(Q_1, Q_2)`` 非线性单调混合为团队总价值 ``Q_tot``。"""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32) -> None:
        super().__init__()
        if min(n_agents, state_dim, embed_dim) <= 0:
            raise ValueError("QMIX mixer dimensions must be positive")
        self.n_agents = int(n_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(embed_dim)
        # 由全局状态生成混合层权重 W1/W2（前向时取 abs 保证非负单调）与偏置 b1、状态值 V(s)
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.value = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """前向混合：输入 ``agent_qs: (B, n_agents)`` 与 ``states: (B, state_dim)``，输出 ``Q_tot: (B,)``。"""

        if agent_qs.ndim != 2 or agent_qs.shape[1] != self.n_agents:
            raise ValueError("QMIX agent-Q shape mismatch")
        if states.ndim != 2 or states.shape[1] != self.state_dim:
            raise ValueError("QMIX global-state shape mismatch")
        batch = agent_qs.shape[0]

        # 第一层单调混合：ELU(agent_qs @ |W1(s)| + b1(s))，形状 (B, embed_dim)
        w1 = torch.abs(self.hyper_w1(states)).view(
            batch, self.n_agents, self.embed_dim
        )
        b1 = self.hyper_b1(states)
        hidden = torch.nn.functional.elu(
            torch.bmm(agent_qs.unsqueeze(1), w1).squeeze(1) + b1
        )
        # 第二层单调混合：hidden @ |W2(s)| + V(s)，形状 (B,)
        w2 = torch.abs(self.hyper_w2(states)).view(batch, self.embed_dim, 1)
        mixed = torch.bmm(hidden.unsqueeze(1), w2).reshape(batch)
        return mixed + self.value(states).reshape(batch)


class DualQMixAgent:
    """双干扰机 QMIX 智能体（两个独立个体 Q 网络 + 中心化单调混合器 + 目标网络副本）。"""

    def __init__(
        self,
        *,
        n_agents: int,
        agent_observation_dim: int,
        action_dim: int,
        state_dim: int,
        config: DualQMixConfig,
        device: torch.device,
    ) -> None:
        """初始化在线/目标双套个体 Q 网络与混合超网络，以及联合 Adam 优化器。"""

        if n_agents != 2:
            raise ValueError("dual-jammer QMIX requires exactly two agents")
        self.n_agents = int(n_agents)
        self.agent_observation_dim = int(agent_observation_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.config = config
        self.device = device

        def make_agents() -> nn.ModuleList:
            return nn.ModuleList(
                [
                    AgentQNetwork(
                        agent_observation_dim,
                        action_dim,
                        config.hidden_size,
                    )
                    for _ in range(n_agents)
                ]
            )

        self.agents = make_agents().to(device)
        self.target_agents = make_agents().to(device)
        self.mixer = QMixMixer(n_agents, state_dim, config.mixer_embed_dim).to(
            device
        )
        self.target_mixer = QMixMixer(
            n_agents, state_dim, config.mixer_embed_dim
        ).to(device)
        self.sync_targets()
        self.target_agents.eval()
        self.target_mixer.eval()
        for parameter in chain(
            self.target_agents.parameters(), self.target_mixer.parameters()
        ):
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            chain(self.agents.parameters(), self.mixer.parameters()),
            lr=config.learning_rate,
        )

    def select_actions(
        self,
        agent_observations: np.ndarray,
        action_masks: np.ndarray,
        *,
        epsilon: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """分散执行：每部干扰机仅用自身局部观测与资源可行掩码做 ε-贪心选动作。"""

        observations = np.asarray(agent_observations, dtype=np.float32)
        masks = np.asarray(action_masks, dtype=np.bool_)
        if observations.shape != (self.n_agents, self.agent_observation_dim):
            raise ValueError("QMIX local observation shape mismatch")
        if masks.shape != (self.n_agents, self.action_dim) or np.any(
            ~masks.any(axis=1)
        ):
            raise ValueError("QMIX action mask shape/content mismatch")

        output = np.empty(self.n_agents, dtype=np.int64)
        with torch.no_grad():
            for agent_index in range(self.n_agents):
                feasible = np.flatnonzero(masks[agent_index])
                if rng.random() < epsilon:
                    output[agent_index] = int(rng.choice(feasible))
                    continue
                q_values = (
                    self.agents[agent_index](
                        torch.from_numpy(observations[agent_index])
                        .to(self.device)
                        .unsqueeze(0)
                    )
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
                feasible_values = q_values[feasible]
                best = feasible[
                    np.flatnonzero(np.isclose(feasible_values, feasible_values.max()))
                ]
                output[agent_index] = int(rng.choice(best))
        return output

    def greedy_actions(
        self,
        agent_observations: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """评估阶段纯贪心分散选动作（等价于 ``epsilon=0.0``）。"""

        return self.select_actions(
            agent_observations,
            action_masks,
            epsilon=0.0,
            rng=rng,
        )

    def optimize(self, batch: DualQMixBatch) -> tuple[float, float]:
        """执行一步 Double-QMIX Smooth-L1 中心化梯度更新，返回 ``(loss, mean_abs_td)``。"""

        states = torch.as_tensor(
            batch.global_states, dtype=torch.float32, device=self.device
        )  # (B, state_dim)
        observations = torch.as_tensor(
            batch.agent_observations, dtype=torch.float32, device=self.device
        )  # (B, 2, local_obs_dim)
        actions = torch.as_tensor(
            batch.actions, dtype=torch.int64, device=self.device
        )  # (B, 2)
        rewards = torch.as_tensor(
            batch.rewards, dtype=torch.float32, device=self.device
        )  # (B,)
        next_states = torch.as_tensor(
            batch.next_global_states, dtype=torch.float32, device=self.device
        )  # (B, state_dim)
        next_observations = torch.as_tensor(
            batch.next_agent_observations, dtype=torch.float32, device=self.device
        )  # (B, 2, local_obs_dim)
        dones = torch.as_tensor(
            batch.dones, dtype=torch.float32, device=self.device
        )  # (B,)
        next_masks = torch.as_tensor(
            batch.next_action_masks, dtype=torch.bool, device=self.device
        )  # (B, 2, action_dim)

        # 1. 计算当前执行动作对应的个体 Q_i(o_i, a_i)，再经混合器得到 Q_tot(s, u)
        selected_values: list[torch.Tensor] = []
        for agent_index in range(self.n_agents):
            values = self.agents[agent_index](observations[:, agent_index, :])
            selected_values.append(
                values.gather(1, actions[:, agent_index].unsqueeze(1)).squeeze(1)
            )
        selected_agent_qs = torch.stack(selected_values, dim=1)  # (B, 2)
        predicted_total = self.mixer(selected_agent_qs, states)  # (B,)

        # 2. Double-QMIX 目标值：在线网络在可行掩码内选 a'_i*，目标网络 + 目标混合器估值
        with torch.no_grad():
            target_values: list[torch.Tensor] = []
            for agent_index in range(self.n_agents):
                online_next = self.agents[agent_index](
                    next_observations[:, agent_index, :]
                )
                masked_online = online_next.masked_fill(
                    ~next_masks[:, agent_index, :], -torch.inf
                )
                next_actions = torch.argmax(masked_online, dim=1)
                target_next = self.target_agents[agent_index](
                    next_observations[:, agent_index, :]
                )
                target_values.append(
                    target_next.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                )
            target_agent_qs = torch.stack(target_values, dim=1)  # (B, 2)
            target_total = self.target_mixer(target_agent_qs, next_states)  # (B,)
            td_target = rewards + self.config.gamma * (1.0 - dones) * target_total

        # 3. 反向传播、梯度裁剪并更新在线个体网络与混合超网络
        loss = nn.functional.smooth_l1_loss(predicted_total, td_target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.agents.parameters()) + list(self.mixer.parameters()),
            self.config.gradient_clip_norm,
        )
        self.optimizer.step()
        td_abs_mean = torch.mean(torch.abs(td_target - predicted_total.detach()))
        if not torch.isfinite(loss) or not torch.isfinite(td_abs_mean):
            raise FloatingPointError("non-finite QMIX optimization result")
        return float(loss.item()), float(td_abs_mean.item())

    def sync_targets(self) -> None:
        """硬同步：将在线个体网络与混合超网络参数完整拷贝至目标网络。"""

        self.target_agents.load_state_dict(self.agents.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def save_checkpoint(
        self, path: str | Path, *, metadata: Mapping[str, Any]
    ) -> None:
        """保存 QMIX 全部在线/目标权重、优化器状态与实验审计元数据。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_state_dict": self.agents.state_dict(),
                "target_agent_state_dict": self.target_agents.state_dict(),
                "mixer_state_dict": self.mixer.state_dict(),
                "target_mixer_state_dict": self.target_mixer.state_dict(),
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
        cls,
        path: str | Path,
        *,
        config: DualQMixConfig,
        device: torch.device,
    ) -> tuple["DualQMixAgent", Mapping[str, Any]]:
        """加载双干扰机 QMIX checkpoint 并校验超参数配置一致性。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if dict(payload["config"]) != config.__dict__:
            raise ValueError("QMIX checkpoint config mismatch")
        agent = cls(
            n_agents=int(payload["n_agents"]),
            agent_observation_dim=int(payload["agent_observation_dim"]),
            action_dim=int(payload["action_dim"]),
            state_dim=int(payload["state_dim"]),
            config=config,
            device=device,
        )
        agent.agents.load_state_dict(payload["agent_state_dict"])
        agent.target_agents.load_state_dict(payload["target_agent_state_dict"])
        agent.mixer.load_state_dict(payload["mixer_state_dict"])
        agent.target_mixer.load_state_dict(payload["target_mixer_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload["metadata"]

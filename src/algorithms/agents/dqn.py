"""原生 PyTorch 实现的标准深度 Q 网络（Vanilla DQN，论文第4/5章基线算法）。

核心组成：
- 在线 Q 网络 ``online`` 与硬同步目标 Q 网络 ``target``（固定两层 128 维 ReLU MLP）；
- Huber Loss（Smooth L1）抑制大 TD 误差导致的梯度爆炸；
- 线性衰减 ε-贪心探索与梯度范数裁剪。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from algorithms.agents.replay_buffer import ReplayBatch
from algorithms.common.config import (
    DQNConfig,
    ExperimentConfig,
    linear_epsilon_decay,
)


class QNetwork(nn.Module):
    """三层全连接 Q 值网络：``obs_dim -> 128 -> 128 -> action_dim``。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        if (
            observation_dim <= 0
            or action_dim <= 0
            or tuple(hidden_sizes) != (128, 128)
        ):
            raise ValueError(
                "DQN dimensions must be positive and hidden sizes exactly (128, 128)"
            )
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """前向传播：输入观测张量 ``(B, obs_dim)``，输出各离散动作 Q 值 ``(B, action_dim)``。"""

        return self.network(observation)


def linear_epsilon(
    step: int, *, start: float, end: float, decay_steps: int
) -> float:
    """按环境交互步数线性衰减探索率 ``epsilon``（委托至公共 ``linear_epsilon_decay``）。"""

    if decay_steps <= 0:
        raise ValueError("decay_steps must be positive")
    return linear_epsilon_decay(
        int(step), start=start, end=end, decay_horizon=decay_steps
    )


def terminal_td_target(
    rewards: torch.Tensor,
    next_q_max: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """计算标准 DQN TD 目标值 ``y = r + gamma * (1 - done) * max_a' Q_target(s', a')``。

    说明：将环境终止（terminated）与时间截断（truncated）统一按回合结束处理。
    """

    with torch.no_grad():
        return rewards + float(gamma) * (1.0 - dones) * next_q_max


class DQNAgent:
    """标准单干扰机 DQN 智能体（在线/目标双网络 + Adam 优化器 + 审计型 checkpoint）。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: DQNConfig,
        device: torch.device,
    ) -> None:
        """构建在线网络与冻结的目标网络，并初始化 Adam 优化器。"""

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = config
        self.device = device
        self.online = QNetwork(observation_dim, action_dim, config.hidden_sizes).to(
            device
        )
        self.target = QNetwork(observation_dim, action_dim, config.hidden_sizes).to(
            device
        )
        # 初始时目标网络权重与在线网络完全对齐，并关闭目标网络梯度
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=config.learning_rate
        )

    def select_action(
        self, observation: np.ndarray, epsilon: float, rng: np.random.Generator
    ) -> int:
        """按 ε-贪心策略选择离散动作（``epsilon=0.0`` 时即为纯贪心评估）。"""

        if rng.random() < epsilon:
            return int(rng.integers(self.action_dim))
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError("DQN observation dimension mismatch")
        with torch.no_grad():
            # 输入升维为 (1, obs_dim) -> Q 值输出 (1, action_dim)
            q_values = self.online(torch.from_numpy(array).to(self.device).unsqueeze(0))
        return int(torch.argmax(q_values, dim=1).item())

    def optimize(self, batch: ReplayBatch) -> tuple[float, float]:
        """利用经验回放批次执行一次 Huber Loss 梯度下降，返回 ``(loss, mean_abs_td)``。"""

        observations = torch.as_tensor(
            batch.observations, dtype=torch.float32, device=self.device
        )  # (B, obs_dim)
        actions = torch.as_tensor(
            batch.actions, dtype=torch.int64, device=self.device
        )  # (B,)
        rewards = torch.as_tensor(
            batch.rewards, dtype=torch.float32, device=self.device
        )  # (B,)
        next_observations = torch.as_tensor(
            batch.next_observations, dtype=torch.float32, device=self.device
        )  # (B, obs_dim)
        dones = torch.as_tensor(
            batch.dones, dtype=torch.float32, device=self.device
        )  # (B,)

        # 取出实际执行动作对应的 Q(s, a)，形状 (B,)
        selected = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # 使用冻结目标网络计算下一状态最大 Q 值 max_{a'} Q_target(s', a')，形状 (B,)
            next_max = self.target(next_observations).max(dim=1).values
        targets = terminal_td_target(rewards, next_max, dones, self.config.gamma)

        # 使用 Smooth L1（Huber）损失并进行全局梯度范数裁剪
        loss = nn.functional.smooth_l1_loss(selected, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online.parameters(), self.config.gradient_clip_norm
        )
        self.optimizer.step()

        td_abs_mean = torch.mean(torch.abs(targets - selected.detach()))
        if not torch.isfinite(loss) or not torch.isfinite(td_abs_mean):
            raise FloatingPointError("non-finite DQN optimization result")
        return float(loss.item()), float(td_abs_mean.item())

    def sync_target(self) -> None:
        """执行硬更新：将在线网络参数完整拷贝至目标网络。"""

        self.target.load_state_dict(self.online.state_dict())

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        global_step: int,
        experiment: ExperimentConfig,
        validation_mean_return: float,
        validation_success_rate: float,
    ) -> None:
        """保存网络权重、优化器状态及协议哈希/验证指标等完整溯源信息。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online.state_dict(),
                "target_state_dict": self.target.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": int(global_step),
                "algorithm_seed": experiment.algorithm_seed,
                "experiment_config_sha256": experiment.source_sha256,
                "frozen_environment_commit": experiment.frozen_environment_commit,
                "observation_dim": self.observation_dim,
                "action_dim": self.action_dim,
                "validation_mean_return": float(validation_mean_return),
                "validation_success_rate": float(validation_success_rate),
            },
            destination,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        observation_dim: int,
        action_dim: int,
        config: DQNConfig,
        experiment: ExperimentConfig,
        device: torch.device,
    ) -> tuple["DQNAgent", Mapping[str, Any]]:
        """加载 DQN checkpoint 并严格校验维度、随机种子、协议哈希与环境版本一致。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if (
            int(payload["observation_dim"]) != observation_dim
            or int(payload["action_dim"]) != action_dim
        ):
            raise ValueError("DQN checkpoint observation/action dimension mismatch")
        if int(payload["algorithm_seed"]) != experiment.algorithm_seed:
            raise ValueError("DQN checkpoint algorithm seed mismatch")
        if payload["experiment_config_sha256"] != experiment.source_sha256:
            raise ValueError("DQN checkpoint experiment config hash mismatch")
        if (
            payload["frozen_environment_commit"]
            != experiment.frozen_environment_commit
        ):
            raise ValueError("DQN checkpoint frozen environment mismatch")
        agent = cls(observation_dim, action_dim, config, device)
        agent.online.load_state_dict(payload["online_state_dict"])
        agent.target.load_state_dict(payload["target_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload

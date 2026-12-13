"""定长环形 NumPy 经验回放缓冲区（DQN 使用，绑定独立确定性随机流）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplayBatch:
    """从经验回放池中采样出的一批转移样本 ``(s, a, r, s', done)``。"""

    observations: np.ndarray       # 形状 (B, obs_dim), float32
    actions: np.ndarray            # 形状 (B,), int64
    rewards: np.ndarray            # 形状 (B,), float32
    next_observations: np.ndarray  # 形状 (B, obs_dim), float32
    dones: np.ndarray              # 形状 (B,), float32 (0.0 或 1.0)


class ReplayBuffer:
    """固定容量的环形 FIFO 经验回放池，预分配连续内存避免频繁扩容。"""

    def __init__(
        self, capacity: int, observation_dim: int, rng: np.random.Generator
    ) -> None:
        """初始化预分配数组与隔离的采样随机数生成器。"""

        if capacity <= 0 or observation_dim <= 0:
            raise ValueError("capacity and observation_dim must be positive")
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.rng = rng
        # 预分配环形存储区
        self.observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.next_observations = np.empty((capacity, observation_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.position = 0  # 下一次写入的环形槽位指针
        self.size = 0      # 当前有效样本数（不超过 capacity）

    def __len__(self) -> int:
        """返回缓冲区内当前已存储的有效转移条数。"""

        return self.size

    def add(
        self, observation, action: int, reward: float, next_observation, done: bool
    ) -> None:
        """写入一条单步转移；缓冲区满时覆盖最早写入的槽位。"""

        observation_array = np.asarray(observation, dtype=np.float32).reshape(-1)
        next_array = np.asarray(next_observation, dtype=np.float32).reshape(-1)
        if observation_array.shape != (
            self.observation_dim,
        ) or next_array.shape != (self.observation_dim,):
            raise ValueError("replay observation shape mismatch")
        index = self.position
        self.observations[index] = observation_array
        self.next_observations[index] = next_array
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.dones[index] = float(bool(done))
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        """使用独立 ``self.rng`` 无放回均匀采样 ``batch_size`` 条转移记录。"""

        if batch_size <= 0 or batch_size > self.size:
            raise ValueError(
                "batch_size must be positive and no greater than current replay size"
            )
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(
            observations=self.observations[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            dones=self.dones[indices].copy(),
        )

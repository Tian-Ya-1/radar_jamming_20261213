"""双干扰机 QMIX 专用定长环形经验回放缓冲区（支持中心化全局状态与下一时刻可行掩码）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DualQMixBatch:
    """双干扰机 QMIX 的一个训练小批量转移样本。"""

    global_states: np.ndarray            # 全局状态 s，形状 (B, state_dim)
    agent_observations: np.ndarray       # 各智能体局部观测 o_i，形状 (B, n_agents, local_obs_dim)
    actions: np.ndarray                  # 联合离散动作 (a_1, a_2)，形状 (B, n_agents)
    rewards: np.ndarray                  # 团队共享奖励 r，形状 (B,)
    next_global_states: np.ndarray       # 下一全局状态 s'，形状 (B, state_dim)
    next_agent_observations: np.ndarray  # 下一局部观测 o'_i，形状 (B, n_agents, local_obs_dim)
    dones: np.ndarray                    # 回合结束标志 0/1，形状 (B,)
    next_action_masks: np.ndarray        # 下一时刻各智能体可行动作掩码，形状 (B, n_agents, action_dim)


class DualQMixReplayBuffer:
    """双智能体 QMIX 环形经验回放池，预分配连续 NumPy 缓冲区并绑定独立采样随机流。"""

    def __init__(
        self,
        capacity: int,
        *,
        n_agents: int,
        state_dim: int,
        agent_observation_dim: int,
        action_dim: int,
        rng: np.random.Generator,
    ) -> None:
        """初始化双智能体回放存储数组与隔离随机流。"""

        if min(capacity, n_agents, state_dim, agent_observation_dim, action_dim) <= 0:
            raise ValueError("QMIX replay dimensions must be positive")
        self.capacity = int(capacity)
        self.n_agents = int(n_agents)
        self.state_dim = int(state_dim)
        self.agent_observation_dim = int(agent_observation_dim)
        self.action_dim = int(action_dim)
        self.rng = rng

        # 预分配环形存储区
        self.global_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.agent_observations = np.empty(
            (capacity, n_agents, agent_observation_dim), dtype=np.float32
        )
        self.actions = np.empty((capacity, n_agents), dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_global_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.next_agent_observations = np.empty(
            (capacity, n_agents, agent_observation_dim), dtype=np.float32
        )
        self.dones = np.empty(capacity, dtype=np.float32)
        self.next_action_masks = np.empty(
            (capacity, n_agents, action_dim), dtype=np.bool_
        )
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        """返回缓冲区当前已存储的有效转移条数。"""

        return self.size

    def add(
        self,
        global_state,
        agent_observations,
        actions,
        reward: float,
        next_global_state,
        next_agent_observations,
        done: bool,
        next_action_masks,
    ) -> None:
        """写入一条双智能体转移记录，并对状态维度、动作越界与掩码非空性做严格校验。"""

        state = np.asarray(global_state, dtype=np.float32).reshape(-1)
        observations = np.asarray(agent_observations, dtype=np.float32)
        action_array = np.asarray(actions, dtype=np.int64).reshape(-1)
        next_state = np.asarray(next_global_state, dtype=np.float32).reshape(-1)
        next_observations = np.asarray(next_agent_observations, dtype=np.float32)
        masks = np.asarray(next_action_masks, dtype=np.bool_)

        if state.shape != (self.state_dim,) or next_state.shape != (self.state_dim,):
            raise ValueError("QMIX global-state shape mismatch")
        expected_observation = (self.n_agents, self.agent_observation_dim)
        if (
            observations.shape != expected_observation
            or next_observations.shape != expected_observation
        ):
            raise ValueError("QMIX agent-observation shape mismatch")
        if action_array.shape != (self.n_agents,):
            raise ValueError("QMIX action shape mismatch")
        if np.any(action_array < 0) or np.any(action_array >= self.action_dim):
            raise ValueError("QMIX action index out of range")
        if masks.shape != (self.n_agents, self.action_dim):
            raise ValueError("QMIX next-action-mask shape mismatch")
        if np.any(~masks.any(axis=1)):
            raise ValueError("each QMIX agent must retain a feasible action")

        index = self.position
        self.global_states[index] = state
        self.agent_observations[index] = observations
        self.actions[index] = action_array
        self.rewards[index] = float(reward)
        self.next_global_states[index] = next_state
        self.next_agent_observations[index] = next_observations
        self.dones[index] = float(bool(done))
        self.next_action_masks[index] = masks
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> DualQMixBatch:
        """无放回随机采样一个长度为 ``batch_size`` 的双智能体 QMIX 训练批次。"""

        if batch_size <= 0 or batch_size > self.size:
            raise ValueError("invalid QMIX replay batch size")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return DualQMixBatch(
            global_states=self.global_states[indices].copy(),
            agent_observations=self.agent_observations[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_global_states=self.next_global_states[indices].copy(),
            next_agent_observations=self.next_agent_observations[indices].copy(),
            dones=self.dones[indices].copy(),
            next_action_masks=self.next_action_masks[indices].copy(),
        )

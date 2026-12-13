"""仅依赖公开观测的离散表格型 Q-learning 基线算法（论文第4/5章）。

状态离散化规则：将连续的威胁度 ``threat`` 与剩余干扰资源 ``resource`` 等宽分箱，
与当前雷达模式（MDP 为真实 ``mode``，POMDP 为信念分布最大项 ``argmax(mode_belief)``）
拼接为三元组 ``(mode, threat_bin, resource_bin)`` 作为 Q 表索引键。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from algorithms.common.config import TabularConfig, linear_epsilon_decay

# 离散状态键：(雷达模式索引, 威胁度分箱, 剩余资源分箱)
StateKey = tuple[int, int, int]


def _equal_width_bin(value: float, bins: int) -> int:
    """将 ``[0, 1]`` 归一化标量等宽离散化为整数箱号 ``0 .. bins-1``。"""

    bounded = float(np.clip(value, 0.0, 1.0))
    return min(int(bounded * bins), bins - 1)


def discretize_observation(
    observation: Mapping[str, np.ndarray],
    *,
    threat_bins: int = 5,
    resource_bins: int = 5,
) -> StateKey:
    """将环境字典观测映射为三维离散状态键 ``(mode, threat_bin, resource_bin)``。"""

    has_belief = "mode_belief" in observation
    has_mode = "mode" in observation
    if has_belief == has_mode:
        raise KeyError("observation must contain exactly one of mode_belief or mode")
    required = {"threat", "resource"}
    missing = required - set(observation)
    if missing:
        raise KeyError(f"missing observation fields: {sorted(missing)}")

    # POMDP 使用信念分布最大分量，MDP 使用真实 one-hot 模式的索引
    mode_key = "mode_belief" if has_belief else "mode"
    mode = int(np.argmax(np.asarray(observation[mode_key])))
    threat = _equal_width_bin(
        float(np.asarray(observation["threat"]).reshape(-1)[0]), threat_bins
    )
    resource = _equal_width_bin(
        float(np.asarray(observation["resource"]).reshape(-1)[0]), resource_bins
    )
    return mode, threat, resource


def linear_epsilon(
    step: int, *, start: float, end: float, decay_steps: int
) -> float:
    """线性衰减 ε-贪心探索率（委托至公共 ``linear_epsilon_decay`` 实现）。"""

    if decay_steps <= 0:
        raise ValueError("decay_steps must be positive")
    return linear_epsilon_decay(
        int(step), start=start, end=end, decay_horizon=decay_steps
    )


@dataclass
class TabularQAgent:
    """表格型 Q-learning 智能体：懒初始化稀疏字典 Q 表 + ε-贪心探索 + TD(0) 更新。"""

    n_actions: int           # 离散动作总数（默认 10 种干扰模式/强度组合）
    config: TabularConfig    # 学习率 alpha、折扣因子 gamma、分箱数等超参数
    rng: np.random.Generator  # 隔离的随机数流（用于探索及最大 Q 值并列打破）

    def __post_init__(self) -> None:
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        self.q_table: dict[StateKey, np.ndarray] = {}

    def state_key(self, observation: Mapping[str, np.ndarray]) -> StateKey:
        """提取当前观测对应的离散状态键。"""

        return discretize_observation(
            observation,
            threat_bins=self.config.threat_bins,
            resource_bins=self.config.resource_bins,
        )

    def values(self, state: StateKey) -> np.ndarray:
        """读取状态对应的动作价值向量 ``Q(s, ·)``，首次访问时按初始值懒创建。"""

        if state not in self.q_table:
            self.q_table[state] = np.full(
                self.n_actions, self.config.q_initialization, dtype=np.float64
            )
        return self.q_table[state]

    def select_action(
        self, observation: Mapping[str, np.ndarray], epsilon: float
    ) -> int:
        """训练阶段 ε-贪心选动作：以概率 ``epsilon`` 均匀探索，否则从最优动作中随机选一。"""

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        values = self.values(self.state_key(observation))
        # 对数值近似相等的最大 Q 值动作随机打破平局，避免固定偏向索引 0
        candidates = np.flatnonzero(np.isclose(values, values.max()))
        return int(self.rng.choice(candidates))

    def greedy_action(
        self, observation: Mapping[str, np.ndarray], rng: np.random.Generator
    ) -> int:
        """评估阶段纯贪心选动作（使用评估专用 RNG 打破平局，不消耗训练随机流）。"""

        values = self.values(self.state_key(observation))
        candidates = np.flatnonzero(np.isclose(values, values.max()))
        return int(rng.choice(candidates))

    def update(
        self,
        observation: Mapping[str, np.ndarray],
        action: int,
        reward: float,
        next_observation: Mapping[str, np.ndarray],
        done: bool,
    ) -> float:
        """执行一步经典 Q-learning TD(0) 更新并返回标量 TD 误差 ``delta``。

        公式：``Q(s, a) <- Q(s, a) + alpha * [r + gamma * (1 - done) * max_a' Q(s', a') - Q(s, a)]``
        """

        state = self.state_key(observation)
        next_state = self.state_key(next_observation)
        values = self.values(state)
        bootstrap = 0.0 if done else float(self.values(next_state).max())
        target = float(reward) + self.config.gamma * bootstrap
        td_error = target - float(values[action])
        values[action] += self.config.alpha * td_error
        return float(td_error)

    def save(self, path: str | Path) -> None:
        """将稀疏 Q 表及离散化元信息压缩保存为 ``.npz`` 文件（禁用 pickle 确保安全）。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        states = np.asarray(list(self.q_table), dtype=np.int64).reshape(-1, 3)
        q_values = (
            np.asarray(
                [self.q_table[tuple(state)] for state in states], dtype=np.float64
            )
            if len(states)
            else np.empty((0, self.n_actions), dtype=np.float64)
        )
        np.savez_compressed(
            destination,
            states=states,
            q_values=q_values,
            n_actions=np.asarray([self.n_actions], dtype=np.int64),
            threat_bins=np.asarray([self.config.threat_bins], dtype=np.int64),
            resource_bins=np.asarray([self.config.resource_bins], dtype=np.int64),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: TabularConfig,
        rng: np.random.Generator,
        expected_actions: int,
    ) -> "TabularQAgent":
        """从 ``.npz`` 恢复表格型 Q-learning 智能体，并校验动作维度与分箱配置一致。"""

        with np.load(Path(path), allow_pickle=False) as payload:
            n_actions = int(payload["n_actions"][0])
            if n_actions != expected_actions:
                raise ValueError("TABULAR_Q checkpoint action dimension mismatch")
            if (
                int(payload["threat_bins"][0]) != config.threat_bins
                or int(payload["resource_bins"][0]) != config.resource_bins
            ):
                raise ValueError("TABULAR_Q checkpoint discretizer mismatch")
            states = payload["states"]
            q_values = payload["q_values"]
        if states.shape != (len(states), 3) or q_values.shape != (
            len(states),
            n_actions,
        ):
            raise ValueError("invalid TABULAR_Q checkpoint shapes")
        agent = cls(n_actions=n_actions, config=config, rng=rng)
        for state, values in zip(states, q_values):
            agent.q_table[tuple(int(value) for value in state)] = values.astype(
                np.float64, copy=True
            )
        return agent

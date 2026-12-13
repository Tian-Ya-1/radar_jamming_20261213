"""面向有限时域 MDP 的时间感知表格型 Q-learning 算法（论文第4章 50k 回合补充实验）。

与基础 3 维表格 Q-learning 相比，额外引入归一化时间进度 ``time`` 分箱（默认 8 箱），
构成 4 维离散状态 ``(mode, threat_bin, resource_bin, time_bin)``（最多 4×5×5×8 = 800 个状态），
使智能体能够感知剩余决策步数并在有限时域内更合理地分配干扰资源。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from algorithms.common.config import linear_epsilon_decay, visit_count_lr_schedule

# 4 维离散状态键：(真实雷达模式, 威胁度分箱, 剩余资源分箱, 时间进度分箱)
StateKey = tuple[int, int, int, int]


def _bin01(value: float, bins: int) -> int:
    """将 ``[0, 1]`` 归一化标量等宽离散化为整数箱号 ``0 .. bins-1``。"""

    bounded = float(np.clip(value, 0.0, 1.0))
    return min(int(bounded * bins), bins - 1)


@dataclass(frozen=True)
class TimeAwareQConfig:
    """时间感知表格型 Q-learning 的超参数配置。"""

    alpha: float                # Q 表初始学习率
    gamma: float                # 奖励折扣因子
    epsilon_start: float        # 初始探索率
    epsilon_end: float          # 终值探索率
    epsilon_decay_episodes: int  # 线性衰减跨越的回合数
    threat_bins: int            # 威胁度分箱数
    resource_bins: int          # 剩余资源分箱数
    time_bins: int              # 归一化时间进度分箱数
    q_initialization: float = 0.0  # 未访问状态-动作对的初始 Q 值
    alpha_decay: float = 0.01      # 按 (s, a) 访问次数反比衰减系数：alpha / (1 + alpha_decay * (n - 1))
    min_alpha: float = 0.002       # 学习率下界，保留极小适应能力同时压制尾部随机震荡


def linear_epsilon(episode_index: int, config: TimeAwareQConfig) -> float:
    """按回合索引线性衰减探索率 ``epsilon``。"""

    return linear_epsilon_decay(
        episode_index,
        start=config.epsilon_start,
        end=config.epsilon_end,
        decay_horizon=config.epsilon_decay_episodes,
    )


class TimeAwareTabularQAgent:
    """时间感知表格型 Q-learning 智能体（仅适用于完全可观测 MDP 场景）。"""

    def __init__(
        self, n_actions: int, config: TimeAwareQConfig, rng: np.random.Generator
    ):
        """初始化空 Q 表、状态-动作访问计数表与独立动作采样随机流。"""

        self.n_actions = int(n_actions)
        self.config = config
        self.rng = rng
        self.q_table: dict[StateKey, np.ndarray] = {}
        self.visit_counts: dict[StateKey, np.ndarray] = {}

    def state_key(self, observation: Mapping[str, np.ndarray]) -> StateKey:
        """从 MDP 字典观测提取 4 维离散状态键 ``(mode, threat_bin, resource_bin, time_bin)``。"""

        if "mode" not in observation or "mode_belief" in observation:
            raise KeyError(
                "time-aware tabular Q-learning is MDP-only and requires true mode"
            )
        required = {"threat", "resource", "time"}
        missing = required - set(observation)
        if missing:
            raise KeyError(f"missing observation fields: {sorted(missing)}")
        mode = int(np.argmax(np.asarray(observation["mode"])))
        threat = _bin01(
            float(np.asarray(observation["threat"]).reshape(-1)[0]),
            self.config.threat_bins,
        )
        resource = _bin01(
            float(np.asarray(observation["resource"]).reshape(-1)[0]),
            self.config.resource_bins,
        )
        time = _bin01(
            float(np.asarray(observation["time"]).reshape(-1)[0]),
            self.config.time_bins,
        )
        return mode, threat, resource, time

    def values(self, state: StateKey) -> np.ndarray:
        """返回状态的 Q 值数组 ``(n_actions,)``，未访问时按 ``q_initialization`` 初始化。"""

        if state not in self.q_table:
            self.q_table[state] = np.full(
                self.n_actions, self.config.q_initialization, dtype=np.float64
            )
            self.visit_counts[state] = np.zeros(self.n_actions, dtype=np.int64)
        return self.q_table[state]

    def _counts(self, state: StateKey) -> np.ndarray:
        """返回给定状态各动作的访问次数数组 ``(n_actions,)``。"""

        self.values(state)
        return self.visit_counts[state]

    def select_action(
        self, observation: Mapping[str, np.ndarray], epsilon: float
    ) -> int:
        """训练阶段 ε-贪心选动作，最大值并列时随机打破平局。"""

        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        values = self.values(self.state_key(observation))
        candidates = np.flatnonzero(np.isclose(values, values.max()))
        return int(self.rng.choice(candidates))

    def greedy_action(
        self, observation: Mapping[str, np.ndarray], rng: np.random.Generator
    ) -> int:
        """评估阶段纯贪心选动作（使用外部传入的评估 RNG 打破平局）。"""

        values = self.values(self.state_key(observation))
        candidates = np.flatnonzero(np.isclose(values, values.max()))
        return int(rng.choice(candidates))

    def update(
        self, observation, action: int, reward: float, next_observation, done: bool
    ) -> float:
        """执行带访问次数学习率衰减的单步 TD(0) 更新，返回 TD 误差。"""

        state = self.state_key(observation)
        values = self.values(state)
        counts = self._counts(state)
        counts[action] += 1
        step_alpha = visit_count_lr_schedule(
            self.config.alpha,
            int(counts[action]),
            decay=self.config.alpha_decay,
            min_alpha=self.config.min_alpha,
        )
        bootstrap = (
            0.0 if done else float(self.values(self.state_key(next_observation)).max())
        )
        target = float(reward) + self.config.gamma * bootstrap
        td_error = target - float(values[action])
        values[action] += step_alpha * td_error
        return float(td_error)

    def policy_signature(self) -> dict[StateKey, int]:
        """导出已访问状态的贪心动作映射表，用于在验证点度量策略收敛变化率。"""

        return {
            state: int(np.argmax(values)) for state, values in self.q_table.items()
        }

    def save(self, path: str | Path) -> None:
        """压缩保存 4 维状态表、Q 值矩阵与访问计数表至 ``.npz`` 文件。"""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        states = np.asarray(list(self.q_table), dtype=np.int64).reshape(-1, 4)
        q_values = (
            np.asarray(
                [self.q_table[tuple(state)] for state in states], dtype=np.float64
            )
            if len(states)
            else np.empty((0, self.n_actions), dtype=np.float64)
        )
        visit_counts = (
            np.asarray(
                [self._counts(tuple(state)) for state in states], dtype=np.int64
            )
            if len(states)
            else np.empty((0, self.n_actions), dtype=np.int64)
        )
        np.savez_compressed(
            path,
            states=states,
            q_values=q_values,
            visit_counts=visit_counts,
            n_actions=np.asarray([self.n_actions]),
            threat_bins=np.asarray([self.config.threat_bins]),
            resource_bins=np.asarray([self.config.resource_bins]),
            time_bins=np.asarray([self.config.time_bins]),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: TimeAwareQConfig,
        rng: np.random.Generator,
        expected_actions: int,
    ):
        """加载并校验 4 维时间感知 Q 表 checkpoint（兼容不含 ``visit_counts`` 的旧版文件）。"""

        with np.load(Path(path), allow_pickle=False) as payload:
            states = payload["states"]
            q_values = payload["q_values"]
            has_counts = "visit_counts" in payload
            visit_counts = payload["visit_counts"] if has_counts else None
            n_actions = int(payload["n_actions"][0])
            if n_actions != expected_actions or states.shape[1:] != (4,):
                raise ValueError("time-aware Q checkpoint shape/action mismatch")
            if (
                int(payload["threat_bins"][0]) != config.threat_bins
                or int(payload["resource_bins"][0]) != config.resource_bins
                or int(payload["time_bins"][0]) != config.time_bins
            ):
                raise ValueError("time-aware Q checkpoint discretizer mismatch")
        agent = cls(n_actions, config, rng)
        for idx, (state, values) in enumerate(zip(states, q_values)):
            key = tuple(int(v) for v in state)
            agent.q_table[key] = values.astype(np.float64, copy=True)
            agent.visit_counts[key] = (
                visit_counts[idx].astype(np.int64, copy=True)
                if visit_counts is not None
                else np.zeros(n_actions, dtype=np.int64)
            )
        return agent

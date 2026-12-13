"""论文实验协议的数据结构定义及通用配置校验/调度工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# 论文单干扰机正式实验的固定算法随机种子
ALGORITHM_SEED = 61_001


def exact_keys(
    raw: Mapping[str, object],
    expected: set[str],
    context: str,
) -> None:
    """严格校验 YAML 配置字典的键集合必须与预期完全一致，防止多写或漏写超参数。"""

    actual = set(raw.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{context} keys mismatch: missing={missing}, extra={extra}")


def load_protocol_section(
    path: Path,
    *,
    section: str,
    expected_version: str,
    expected_values: Mapping[str, object],
    label: str,
) -> dict[str, object]:
    """加载并校验冻结 YAML 超参数协议文件，返回标准化后的字段字典。"""

    import yaml

    payload = yaml.safe_load(path.read_bytes())
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} config root must be a mapping")
    exact_keys(payload, {"version", section}, f"{label} config")
    if payload["version"] != expected_version:
        raise ValueError(f"unexpected {label} protocol version")
    raw = payload[section]
    if not isinstance(raw, Mapping):
        raise ValueError(f"{section} must be a mapping")
    exact_keys(raw, set(expected_values), section)

    for key, expected in expected_values.items():
        actual = raw[key]
        if isinstance(expected, list):
            matches = list(actual) == expected
        elif isinstance(expected, bool):
            matches = bool(actual) is expected
        elif isinstance(expected, int):
            matches = int(actual) == expected
        else:
            matches = float(actual) == float(expected)
        if not matches:
            raise ValueError(f"{section}.{key} changed from fixed protocol")

    values = dict(raw)
    if "hidden_sizes" in values:
        values["hidden_sizes"] = tuple(int(v) for v in values["hidden_sizes"])
    return values


def linear_epsilon_decay(
    progress: int,
    *,
    start: float,
    end: float,
    decay_horizon: int,
) -> float:
    """通用线性 ε-贪心探索率衰减函数：在 ``[0, decay_horizon]`` 内从 ``start`` 线性降至 ``end``。"""

    if progress <= 0:
        return float(start)
    if progress >= decay_horizon:
        return float(end)
    fraction = float(progress) / float(decay_horizon)
    return float(start + fraction * (end - start))


def linear_lr_schedule(
    base_lr: float,
    progress: float,
    *,
    min_ratio: float = 0.5,
) -> float:
    """通用线性学习率衰减函数：随训练进度 ``[0, 1]`` 从 ``base_lr`` 线性降至 ``base_lr * min_ratio``。"""

    if base_lr <= 0.0:
        raise ValueError("base_lr must be positive")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be in [0, 1]")
    clamped = min(max(float(progress), 0.0), 1.0)
    factor = min_ratio + (1.0 - min_ratio) * (1.0 - clamped)
    return float(base_lr * factor)


def visit_count_lr_schedule(
    base_alpha: float,
    visit_count: int,
    *,
    decay: float = 0.01,
    min_alpha: float = 0.002,
) -> float:
    """表格 Q-learning 按状态-动作访问次数反比衰减学习率：``max(min_alpha, base_alpha / (1 + decay * (n - 1)))``。"""

    if base_alpha <= 0.0:
        raise ValueError("base_alpha must be positive")
    if visit_count < 1:
        raise ValueError("visit_count must be >= 1")
    if decay < 0.0 or min_alpha < 0.0:
        raise ValueError("decay and min_alpha must be non-negative")
    decayed = float(base_alpha) / (1.0 + float(decay) * float(visit_count - 1))
    return float(max(min_alpha, decayed))


@dataclass(frozen=True)
class SeedPartition:
    """闭区间随机种子分区 ``[first, last]``，用于严格隔离训练、验证与最终测试集。"""

    first: int
    last: int

    def __post_init__(self) -> None:
        if self.first < 0 or self.last < self.first:
            raise ValueError("invalid inclusive seed partition")

    @property
    def size(self) -> int:
        """返回该分区包含的种子总数。"""

        return self.last - self.first + 1

    def values(self, count: int | None = None) -> tuple[int, ...]:
        """按顺序返回分区内前 ``count`` 个（或全部）整数种子。"""

        requested = self.size if count is None else int(count)
        if requested < 1 or requested > self.size:
            raise ValueError("requested seed count exceeds partition")
        return tuple(range(self.first, self.first + requested))


@dataclass(frozen=True)
class TabularConfig:
    """基础表格型 Q-learning（无时间维分箱）超参数配置。"""

    train_episodes: int
    alpha: float
    gamma: float
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_episodes: int
    threat_bins: int
    resource_bins: int
    q_initialization: float


@dataclass(frozen=True)
class DQNConfig:
    """深度 Q 网络（DQN）超参数配置。"""

    hidden_sizes: tuple[int, int]
    total_steps: int
    learning_rate: float
    gamma: float
    replay_capacity: int
    batch_size: int
    learning_starts: int
    train_frequency: int
    gradient_steps: int
    loss: str
    target_sync_interval: int
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_steps: int
    gradient_clip_norm: float
    evaluation_interval: int
    validation_episodes: int


@dataclass(frozen=True)
class ExperimentConfig:
    """单干扰机 MDP / POMDP 正式实验的完整协议配置快照。"""

    version: str
    frozen_environment_commit: str
    scenario: str
    algorithm_seed: int
    partitions: Mapping[str, SeedPartition]
    tabular_q: TabularConfig
    dqn: DQNConfig
    source_path: Path
    source_sha256: str

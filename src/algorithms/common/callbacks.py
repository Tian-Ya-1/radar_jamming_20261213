"""显式进度与验证回调接口。

用于替代旧版 ``run.py`` 中对私有函数的运行时 monkey-patch，使各训练器在独立运行时
也能以统一格式向终端汇报验证回报、成功率与阶段进度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

# 训练指标的终端显示名称（未列出的键按原名显示）
METRIC_DISPLAY_NAMES = {
    "loss": "loss",
    "policy_loss": "policy_loss",
    "value_loss": "value_loss",
    "entropy": "entropy",
    "td_abs_mean": "td_abs",
}


@dataclass(frozen=True, slots=True)
class ValidationEvent:
    """训练过程中触发一次定期验证时产生的结构化事件。"""

    family: str        # 所属实验族名称（如 MDP / POMDP / QMIX / MAPPO）
    algorithm: str     # 算法标识（如 DQN / PPO / LSTM_PPO）
    step: int          # 当前已完成步数或回合数
    total_steps: int   # 总训练预算
    mean_return: float  # 验证集平均回报
    success_rate: float  # 验证集任务成功率（0~1）
    # 自上次验证以来的区间平均训练指标（如 loss / policy_loss / value_loss），按显示顺序排列；
    # 表格型算法无神经网络损失，保持为空元组即可
    train_metrics: tuple[tuple[str, float], ...] = ()


ValidationCallback = Callable[[ValidationEvent], None]
StageCallback = Callable[[str], None]


def mean_metrics(
    rows: Iterable[Mapping[str, object]],
    keys: Sequence[str],
    *,
    skip_zero_key: str | None = None,
) -> tuple[tuple[str, float], ...]:
    """对若干训练日志行按指定键求平均，自动忽略非有限值；``skip_zero_key`` 为 0 的行视为未更新并跳过。"""

    sums = {key: 0.0 for key in keys}
    counts = {key: 0 for key in keys}
    for row in rows:
        if skip_zero_key is not None:
            try:
                if float(row.get(skip_zero_key, 0.0)) == 0.0:
                    continue
            except (TypeError, ValueError):
                continue
        for key in keys:
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                sums[key] += value
                counts[key] += 1
    return tuple(
        (key, sums[key] / counts[key]) for key in keys if counts[key] > 0
    )


def interval_log_means(
    logs: Sequence[Mapping[str, object]],
    *,
    record_type: str,
    keys: Sequence[str],
    skip_zero_key: str | None = None,
) -> tuple[tuple[str, float], ...]:
    """从训练日志末尾向前回溯到上一条 ``validation`` 记录，统计该区间内指定类型日志行的平均指标。"""

    selected: list[Mapping[str, object]] = []
    for row in reversed(logs):
        kind = row.get("record_type")
        if kind == "validation":
            break
        if kind == record_type:
            selected.append(row)
    return mean_metrics(selected, keys, skip_zero_key=skip_zero_key)


def _percent(step: int, total: int) -> float:
    """将当前进度换算为百分比（避免除零）。"""

    return 100.0 * float(step) / float(max(total, 1))


def format_train_metrics(metrics: Sequence[tuple[str, float]]) -> str:
    """把区间平均训练指标格式化为 ``loss=... value_loss=...`` 形式的终端字符串。"""

    return " ".join(
        f"{METRIC_DISPLAY_NAMES.get(key, key)}={float(value):.6f}"
        for key, value in metrics
    )


def print_validation_progress(event: ValidationEvent) -> None:
    """默认标准输出验证进度回调：进度、验证回报、成功率，以及本验证区间的平均训练损失。"""

    line = (
        f"[{event.family}][{event.algorithm}] {event.step}/{event.total_steps} "
        f"({_percent(event.step, event.total_steps):5.1f}%) "
        f"val_return={float(event.mean_return):.6f} "
        f"success={float(event.success_rate):.3f}"
    )
    if event.train_metrics:
        line += " | " + format_train_metrics(event.train_metrics)
    print(line, flush=True)


def print_stage_progress(message: str) -> None:
    """默认标准输出阶段日志回调。"""

    print(message, flush=True)

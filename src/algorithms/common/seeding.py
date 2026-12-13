"""确定性随机种子管理、独立子流派生与种子分区访问守卫。

通过 ``np.random.SeedSequence`` 的 ``spawn_key`` 为动作采样、经验回放、评估策略、
Bootstrap 重采样分配互不干扰的独立随机流，保证每次实验完全可复现。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from algorithms.common.config import ALGORITHM_SEED, ExperimentConfig, SeedPartition

# 冻结的随机数子流命名空间编号（严禁修改，否则会改变历史复现结果）
SEED_NAMESPACES = {
    "tabular_action": 10,
    "dqn_action": 20,
    "replay": 30,
    "evaluation_policy": 40,
    "evaluation_bootstrap": 50,
}


def seed_everything(
    seed: int = ALGORITHM_SEED, *, deterministic_torch: bool = True
) -> None:
    """统一固定 Python、NumPy 与 PyTorch 的全局随机种子，并开启确定性算子模式。"""

    if int(seed) != ALGORITHM_SEED:
        raise ValueError("full-run algorithm seed must be exactly 61001")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)


def child_rng(root_seed: int, *spawn_key: int) -> np.random.Generator:
    """基于主种子与层次化 ``spawn_key`` 派生相互统计独立的 NumPy 随机数生成器。"""

    coordinates = tuple(int(value) for value in spawn_key)
    if any(value < 0 or value > np.iinfo(np.uint32).max for value in coordinates):
        raise ValueError("spawn-key coordinates must fit uint32")
    return np.random.default_rng(
        np.random.SeedSequence(int(root_seed), spawn_key=coordinates)
    )


def partition_seeds(
    config: ExperimentConfig,
    name: str,
    *,
    count: int | None = None,
    final_test: bool = False,
) -> tuple[int, ...]:
    """受控读取指定种子分区；访问 ``*_test`` 最终测试区必须显式声明 ``final_test=True``。"""

    if name not in config.partitions:
        raise ValueError(f"unknown seed partition: {name}")
    if name.endswith("_test") and not final_test:
        raise PermissionError("final test partition requires explicit final_test=True")
    if final_test and not name.endswith("_test"):
        raise ValueError("final_test=True is valid only for a final test partition")
    return config.partitions[name].values(count)


@dataclass
class EnvironmentSeedStream:
    """按顺序单次消费训练环境种子流，防止种子回绕复用；耗尽时立即报错。"""

    partition: SeedPartition
    cursor: int = 0

    def next(self) -> int:
        """返回下一个未使用的训练环境种子并推进游标。"""

        if self.cursor >= self.partition.size:
            raise RuntimeError("training environment seed block exhausted")
        value = self.partition.first + self.cursor
        self.cursor += 1
        return value

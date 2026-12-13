"""冻结 Final-C 最终测试集分区保护协议。

Final-C（种子 900000..900999，共 1000 回合）是单向留出测试集：
严禁用于训练、超参数搜索、开发诊断或 checkpoint 选择，仅用于最终已冻结策略的一次性评估。
"""

from __future__ import annotations

FINAL_C_FIRST = 900_000
FINAL_C_LAST = 900_999
FINAL_C_EPISODES = FINAL_C_LAST - FINAL_C_FIRST + 1


def assert_final_c_partition(first: int, last: int) -> None:
    """校验传入的测试区间必须严格等于冻结的 ``[900000, 900999]``。"""

    actual = (int(first), int(last))
    expected = (FINAL_C_FIRST, FINAL_C_LAST)
    if actual != expected:
        raise ValueError(f"Final-C must be exactly {expected}, got {actual}")


def final_c_seeds(*, count: int | None = None) -> tuple[int, ...]:
    """返回冻结的 Final-C 测试种子序列；可选通过 ``count`` 截取前若干个种子。"""

    requested = FINAL_C_EPISODES if count is None else int(count)
    if requested <= 0 or requested > FINAL_C_EPISODES:
        raise ValueError(
            f"Final-C count must be in [1, {FINAL_C_EPISODES}], got {requested}"
        )
    return tuple(range(FINAL_C_FIRST, FINAL_C_FIRST + requested))


def assert_disjoint(
    *,
    training: tuple[int, int],
    validation: tuple[int, int],
) -> None:
    """确保训练集和验证集种子区间与冻结的 Final-C 严格无交集。"""

    final = set(range(FINAL_C_FIRST, FINAL_C_LAST + 1))
    train = set(range(int(training[0]), int(training[1]) + 1))
    valid = set(range(int(validation[0]), int(validation[1]) + 1))
    if final & train:
        raise ValueError("training partition overlaps frozen Final-C")
    if final & valid:
        raise ValueError("validation partition overlaps frozen Final-C")

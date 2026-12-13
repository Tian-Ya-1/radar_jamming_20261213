"""有限两人零和矩阵博弈的线性规划（LP）纳什均衡求解器（论文第7章 PSRO 元博弈求解）。

对于支付矩阵 ``M``（维度 ``n_jammer × n_radar``，以行玩家/干扰机收益为正）：
- 干扰机（行玩家）求解原问题：``max_{p, v} v  s.t. M^T p >= v, sum(p) = 1, p >= 0``；
- 雷达（列玩家）求解对偶问题：``min_{q, w} w  s.t. M q <= w, sum(q) = 1, q >= 0``；
利用 SciPy HiGHS 精确求解并严格校验强对偶间隙 ``|v - w| <= atol`` 与纳什偏离残差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class ZeroSumSolution:
    """有限零和矩阵博弈的混合策略纳什均衡解及数值精度诊断信息。"""

    row_strategy: np.ndarray     # 干扰机（行玩家）混合纳什元策略 p*
    column_strategy: np.ndarray  # 雷达（列玩家）混合纳什元策略 q*
    value: float                 # 博弈值 v* = 0.5 * (primal + dual)
    primal_value: float          # 行玩家原问题最优值 v
    dual_value: float            # 列玩家对偶问题最优值 w
    primal_dual_gap: float       # 强对偶间隙 |v - w|
    row_deviation_gain: float    # 受限博弈内干扰机单边偏离最大收益残差
    column_deviation_gain: float  # 受限博弈内雷达单边偏离最大收益残差

    @property
    def row_support_size(self) -> int:
        """干扰机元策略支撑集大小（权重 > 1e-10 的策略个数）。"""

        return int(np.count_nonzero(self.row_strategy > 1.0e-10))

    @property
    def column_support_size(self) -> int:
        """雷达元策略支撑集大小（权重 > 1e-10 的策略个数）。"""

        return int(np.count_nonzero(self.column_strategy > 1.0e-10))


def _normalize_probability(vector: np.ndarray, *, atol: float) -> np.ndarray:
    """清洗 LP 输出中的极小数值噪声并重新归一化为合法概率单纯形向量。"""

    probability = np.asarray(vector, dtype=np.float64).copy()
    probability[np.abs(probability) <= atol] = 0.0
    if np.any(probability < -atol):
        raise RuntimeError("linear program returned a negative probability")
    probability = np.maximum(probability, 0.0)
    total = float(probability.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise RuntimeError("linear program returned an invalid probability simplex")
    probability /= total
    return probability


def solve_zero_sum_game(
    payoff: np.ndarray,
    *,
    atol: float = 1.0e-8,
) -> ZeroSumSolution:
    """通过原/对偶线性规划精确求解 ``max_p min_q p^T M q`` 的混合纳什均衡。"""

    matrix = np.asarray(payoff, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("payoff matrix must be non-empty and two-dimensional")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("payoff matrix must contain only finite values")
    if atol <= 0.0:
        raise ValueError("atol must be positive")

    n_rows, n_columns = matrix.shape

    # 1. 行玩家（干扰机）原问题：最小化 -v，约束 -M^T p + v * 1 <= 0, sum(p) = 1, p >= 0
    row_objective = np.concatenate(
        [np.zeros(n_rows, dtype=np.float64), np.asarray([-1.0])]
    )
    row_A_ub = np.column_stack((-matrix.T, np.ones(n_columns)))
    row_b_ub = np.zeros(n_columns, dtype=np.float64)
    row_A_eq = np.concatenate(
        [np.ones(n_rows, dtype=np.float64), np.asarray([0.0])]
    )[None, :]
    row_bounds = [(0.0, None)] * n_rows + [(None, None)]
    row_result = linprog(
        row_objective,
        A_ub=row_A_ub,
        b_ub=row_b_ub,
        A_eq=row_A_eq,
        b_eq=np.asarray([1.0]),
        bounds=row_bounds,
        method="highs",
    )
    if not row_result.success:
        raise RuntimeError(f"row-player Nash LP failed: {row_result.message}")

    # 2. 列玩家（雷达）对偶问题：最小化 w，约束 M q - w * 1 <= 0, sum(q) = 1, q >= 0
    column_objective = np.concatenate(
        [np.zeros(n_columns, dtype=np.float64), np.asarray([1.0])]
    )
    column_A_ub = np.column_stack((matrix, -np.ones(n_rows)))
    column_b_ub = np.zeros(n_rows, dtype=np.float64)
    column_A_eq = np.concatenate(
        [np.ones(n_columns, dtype=np.float64), np.asarray([0.0])]
    )[None, :]
    column_bounds = [(0.0, None)] * n_columns + [(None, None)]
    column_result = linprog(
        column_objective,
        A_ub=column_A_ub,
        b_ub=column_b_ub,
        A_eq=column_A_eq,
        b_eq=np.asarray([1.0]),
        bounds=column_bounds,
        method="highs",
    )
    if not column_result.success:
        raise RuntimeError(
            f"column-player Nash LP failed: {column_result.message}"
        )

    # 3. 归一化混合策略并验证强对偶间隙与受限博弈内纳什残差
    row_strategy = _normalize_probability(row_result.x[:n_rows], atol=atol)
    column_strategy = _normalize_probability(
        column_result.x[:n_columns], atol=atol
    )
    primal_value = float(row_result.x[-1])
    dual_value = float(column_result.x[-1])
    gap = abs(primal_value - dual_value)
    if gap > atol:
        raise RuntimeError(
            f"zero-sum LP primal/dual gap {gap:.3e} exceeds tolerance {atol:.3e}"
        )

    value = 0.5 * (primal_value + dual_value)
    row_pure_values = matrix @ column_strategy
    column_pure_values = row_strategy @ matrix
    row_deviation_gain = float(max(0.0, float(row_pure_values.max()) - value))
    column_deviation_gain = float(max(0.0, value - float(column_pure_values.min())))

    residual_limit = max(10.0 * atol, 1.0e-7)
    if row_deviation_gain > residual_limit or column_deviation_gain > residual_limit:
        raise RuntimeError("restricted-game Nash residual exceeds tolerance")

    return ZeroSumSolution(
        row_strategy=row_strategy,
        column_strategy=column_strategy,
        value=float(value),
        primal_value=primal_value,
        dual_value=dual_value,
        primal_dual_gap=float(gap),
        row_deviation_gain=row_deviation_gain,
        column_deviation_gain=column_deviation_gain,
    )

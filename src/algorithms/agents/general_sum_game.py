"""有限两人一般和（非零和）双矩阵博弈元求解器：α-Rank、精确 CCE-LP 与无悔学习 Regret Matching。

当博弈不再满足严格零和（``M_row + M_col != 0``）时，传统零和线性规划失效且纳什均衡不唯一。
本模块提供工业界与博弈强化学习（General-Sum PSRO）最常用的三类多项式时间元求解器：

1. **``solve_alpha_rank``（DeepMind α-Rank）**：
   在双种群联合策略剖面 ``(i, j)`` 上构造单边突变费米演化马尔可夫链 ``C``，求解唯一平稳分布
   ``π^T C = π^T``，彻底规避一般和纳什均衡不唯一与计算困难问题；
2. **``solve_cce_lp``（精确线性规划求粗相关均衡 CCE）**：
   直接求解满足双边外部遗憾 ``<= 0`` 的联合分布 ``σ(i, j)``，并可最大化社会福利
   ``max Σ σ_ij (M_row[i,j] + M_col[i,j])``，在鹰鸽博弈/猎鹿博弈中可显著超越混合纳什福利；
3. **``solve_cce_regret_matching``（Hart & Mas-Colell 无悔学习）**：
   通过双边独立 Regret Matching 迭代逼近 CCE，提供无需 LP 求解器的可扩展迭代基线。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linprog

CCEObjective = Literal["max_welfare", "max_row", "max_col"]
MetaSolverName = Literal["alpha_rank", "cce_lp", "cce_rm"]


@dataclass(frozen=True)
class GeneralSumSolution:
    """两人一般和双矩阵博弈的统一元博弈解结构。"""

    solver: str
    joint_distribution: np.ndarray  # (m, n) 联合策略分布 σ(i, j) 或 α-Rank 平稳分布 π(i, j)
    row_strategy: np.ndarray        # (m,) 行玩家边际策略分布 p_J
    column_strategy: np.ndarray     # (n,) 列玩家边际策略分布 p_R
    row_value: float                # 联合分布下（或边际积下）行玩家期望收益
    column_value: float             # 联合分布下（或边际积下）列玩家期望收益
    social_welfare: float           # 社会总福利 row_value + column_value
    row_external_regret: float      # 行玩家相对联合分布的最大单边纯策略偏离遗憾
    column_external_regret: float   # 列玩家相对联合分布的最大单边纯策略偏离遗憾
    diagnostics: dict[str, float]   # 求解器专属诊断指标（如 alpha、平稳残差、迭代步数）

    @property
    def total_external_regret(self) -> float:
        return float(self.row_external_regret + self.column_external_regret)

    @property
    def row_support_size(self) -> int:
        return int(np.count_nonzero(self.row_strategy > 1.0e-8))

    @property
    def column_support_size(self) -> int:
        return int(np.count_nonzero(self.column_strategy > 1.0e-8))


def _validate_bimatrix(
    payoff_row: np.ndarray, payoff_col: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    m_row = np.asarray(payoff_row, dtype=np.float64)
    m_col = np.asarray(payoff_col, dtype=np.float64)
    if m_row.ndim != 2 or m_col.ndim != 2 or m_row.shape != m_col.shape:
        raise ValueError(
            f"payoff matrices must be 2D with identical shapes, got {m_row.shape} and {m_col.shape}"
        )
    if m_row.shape[0] < 1 or m_row.shape[1] < 1:
        raise ValueError("payoff matrices must be non-empty")
    if not (np.all(np.isfinite(m_row)) and np.all(np.isfinite(m_col))):
        raise ValueError("payoff matrices must contain only finite values")
    return m_row, m_col


def compute_external_regret(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    joint_distribution: np.ndarray,
) -> tuple[float, float]:
    """计算联合分布 ``σ(i, j)`` 下的双边最大外部遗憾 ``(regret_row, regret_col)``。

    - 行玩家若无视推荐始终改选纯策略 ``i'``，期望收益为 ``Σ_{i,j} σ_ij M_row[i', j]``；
    - 外部遗憾定义为 ``max(0, max_{i'} E[M_row[i', j]] - E_σ[M_row[i, j]])``。
    当 ``regret_row == 0`` 且 ``regret_col == 0`` 时，``σ`` 是精确的粗相关均衡（CCE）。
    """

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    sigma = np.asarray(joint_distribution, dtype=np.float64)
    if sigma.shape != m_row.shape:
        raise ValueError("joint_distribution shape mismatch")

    row_val = float(np.sum(sigma * m_row))
    col_val = float(np.sum(sigma * m_col))

    col_marginal = sigma.sum(axis=0)  # (n,)
    row_marginal = sigma.sum(axis=1)  # (m,)

    best_row_dev = float(np.max(m_row @ col_marginal))
    best_col_dev = float(np.max(row_marginal @ m_col))

    row_regret = max(0.0, best_row_dev - row_val)
    col_regret = max(0.0, best_col_dev - col_val)
    return float(row_regret), float(col_regret)


def _fermi_fixation_probability(
    delta_payoff: float, *, alpha: float, population_size: int
) -> float:
    """双种群 Moran/Fermi 过程下单个突变体入侵并固定（fixation）的精确解析概率。

    当 ``delta_payoff == 0`` 时退化为中性漂移 ``1 / m``；
    当 ``population_size -> ∞``（本实现默认使用大种群极限或有限种群 ``m`` 精确公式）时，
    对于 ``m`` 个体有限种群：
        ``ρ = (1 - exp(-α Δ)) / (1 - exp(-m α Δ))``。
    """

    m = int(population_size)
    x = float(alpha) * float(delta_payoff)
    if abs(x) < 1.0e-12:
        return 1.0 / float(m)
    # 数值稳定分段计算，防止 exp(±large) 溢出
    if x > 0.0:
        if x > 50.0:
            return 1.0
        num = 1.0 - np.exp(-x)
        den = 1.0 - np.exp(-m * x) if m * x < 700.0 else 1.0
        return float(num / den)
    # x < 0: 分子分母同乘 exp(m * x) -> exp(m*x)*(exp(-x) - 1) / (1 - exp(m*x))
    if -m * x > 700.0:
        return 0.0
    num = np.expm1(-x) * np.exp(m * x)
    den = -np.expm1(m * x)
    return float(max(0.0, num / den))


def _stationary_distribution(transition: np.ndarray) -> tuple[np.ndarray, float]:
    """求解遍历马尔可夫链 ``π^T C = π^T, Σ π = 1`` 的唯一平稳分布与 L1 残差。"""

    k = transition.shape[0]
    if k == 1:
        return np.asarray([1.0], dtype=np.float64), 0.0

    # 构造线性方程组 (C^T - I) π = 0，并将最后一行替换为 Σ π = 1
    a_mat = transition.T - np.eye(k, dtype=np.float64)
    a_mat[-1, :] = 1.0
    rhs = np.zeros(k, dtype=np.float64)
    rhs[-1] = 1.0
    try:
        pi = np.linalg.solve(a_mat, rhs)
    except np.linalg.LinAlgError:
        pi, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)

    pi = np.maximum(pi, 0.0)
    total = float(pi.sum())
    if not np.isfinite(total) or total <= 0.0:
        # 回退至阻尼幂迭代
        pi = np.full(k, 1.0 / float(k), dtype=np.float64)
        for _ in range(5_000):
            next_pi = pi @ transition
            if float(np.sum(np.abs(next_pi - pi))) < 1.0e-13:
                pi = next_pi
                break
            pi = next_pi
        pi = np.maximum(pi, 0.0)
        pi /= float(pi.sum())
    else:
        pi /= total

    # 精炼 20 步幂迭代确保高数值精度
    for _ in range(20):
        pi = pi @ transition
        pi = np.maximum(pi, 0.0)
        pi /= float(pi.sum())

    residual = float(np.sum(np.abs(pi @ transition - pi)))
    return pi, residual


def solve_alpha_rank(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    alpha: float = 50.0,
    population_size: int = 50,
    mutation_floor: float = 1.0e-12,
) -> GeneralSumSolution:
    """求解两人一般和双矩阵博弈的 DeepMind α-Rank 平稳分布与边际元策略。

    参数说明：
    - ``alpha``：选择强度（越大越趋向强优胜劣汰，推荐 20~200）；
    - ``population_size``：Moran/Fermi 有限种群规模 ``m``（默认 50，保证非对称博弈收敛到沉降分量）；
    - ``mutation_floor``：极小正突变下界，确保整个马尔可夫链不可约且存在唯一平稳分布。
    """

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if population_size < 2:
        raise ValueError("population_size must be >= 2")

    n_rows, n_cols = m_row.shape
    n_states = n_rows * n_cols
    if n_states == 1:
        joint = np.ones((1, 1), dtype=np.float64)
        r_val = float(m_row[0, 0])
        c_val = float(m_col[0, 0])
        return GeneralSumSolution(
            solver="alpha_rank",
            joint_distribution=joint,
            row_strategy=np.ones(1, dtype=np.float64),
            column_strategy=np.ones(1, dtype=np.float64),
            row_value=r_val,
            column_value=c_val,
            social_welfare=r_val + c_val,
            row_external_regret=0.0,
            column_external_regret=0.0,
            diagnostics={"alpha": float(alpha), "stationary_residual": 0.0},
        )

    # 有效单边突变邻居数 eta = (n_rows - 1) + (n_cols - 1)
    eta = float((n_rows - 1) + (n_cols - 1))
    transition = np.zeros((n_states, n_states), dtype=np.float64)

    for i in range(n_rows):
        for j in range(n_cols):
            src = i * n_cols + j
            off_diag_sum = 0.0
            # 行玩家发生单边突变 i -> i'
            for i_next in range(n_rows):
                if i_next == i:
                    continue
                delta = float(m_row[i_next, j] - m_row[i, j])
                rho = _fermi_fixation_probability(
                    delta, alpha=alpha, population_size=population_size
                )
                prob = max(rho, mutation_floor) / eta
                dst = i_next * n_cols + j
                transition[src, dst] = prob
                off_diag_sum += prob
            # 列玩家发生单边突变 j -> j'
            for j_next in range(n_cols):
                if j_next == j:
                    continue
                delta = float(m_col[i, j_next] - m_col[i, j])
                rho = _fermi_fixation_probability(
                    delta, alpha=alpha, population_size=population_size
                )
                prob = max(rho, mutation_floor) / eta
                dst = i * n_cols + j_next
                transition[src, dst] = prob
                off_diag_sum += prob
            transition[src, src] = max(0.0, 1.0 - off_diag_sum)
            row_sum = float(transition[src].sum())
            transition[src] /= row_sum

    pi, residual = _stationary_distribution(transition)
    joint = pi.reshape(n_rows, n_cols)
    row_marginal = joint.sum(axis=1)
    col_marginal = joint.sum(axis=0)
    row_marginal /= float(row_marginal.sum())
    col_marginal /= float(col_marginal.sum())

    row_val = float(np.sum(joint * m_row))
    col_val = float(np.sum(joint * m_col))
    row_regret, col_regret = compute_external_regret(m_row, m_col, joint)

    return GeneralSumSolution(
        solver="alpha_rank",
        joint_distribution=joint,
        row_strategy=row_marginal,
        column_strategy=col_marginal,
        row_value=row_val,
        column_value=col_val,
        social_welfare=row_val + col_val,
        row_external_regret=row_regret,
        column_external_regret=col_regret,
        diagnostics={
            "alpha": float(alpha),
            "population_size": float(population_size),
            "stationary_residual": float(residual),
        },
    )


def solve_cce_lp(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    objective: CCEObjective = "max_welfare",
    atol: float = 1.0e-8,
) -> GeneralSumSolution:
    """用 SciPy HiGHS 线性规划精确求解两人一般和博弈的粗相关均衡（CCE）。

    约束：
    - ``σ >= 0``, ``Σ_{i,j} σ_{i,j} = 1``；
    - 对所有 ``i'``：``Σ_{i,j} σ_{i,j} (M_row[i', j] - M_row[i, j]) <= 0``；
    - 对所有 ``j'``：``Σ_{i,j} σ_{i,j} (M_col[i, j'] - M_col[i, j]) <= 0``。
    默认目标为最大化社会总福利 ``max Σ σ_{i,j} (M_row[i,j] + M_col[i,j])``。
    """

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    n_rows, n_cols = m_row.shape
    n_vars = n_rows * n_cols

    if objective == "max_welfare":
        c_vec = -(m_row + m_col).reshape(-1)
    elif objective == "max_row":
        c_vec = -m_row.reshape(-1)
    elif objective == "max_col":
        c_vec = -m_col.reshape(-1)
    else:
        raise ValueError(f"unsupported CCE objective: {objective}")

    ub_rows: list[np.ndarray] = []
    # 行玩家无外部遗憾约束
    for i_dev in range(n_rows):
        diff = np.broadcast_to(m_row[i_dev : i_dev + 1, :], (n_rows, n_cols)) - m_row
        ub_rows.append(diff.reshape(-1))
    # 列玩家无外部遗憾约束
    for j_dev in range(n_cols):
        diff = np.broadcast_to(m_col[:, j_dev : j_dev + 1], (n_rows, n_cols)) - m_col
        ub_rows.append(diff.reshape(-1))

    a_ub = np.vstack(ub_rows)
    b_ub = np.zeros(a_ub.shape[0], dtype=np.float64)
    a_eq = np.ones((1, n_vars), dtype=np.float64)
    b_eq = np.asarray([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_vars

    result = linprog(
        c_vec,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"CCE linear program failed: {result.message}")

    sigma = np.asarray(result.x, dtype=np.float64).reshape(n_rows, n_cols)
    sigma[np.abs(sigma) <= atol] = 0.0
    sigma = np.maximum(sigma, 0.0)
    sigma /= float(sigma.sum())

    row_marginal = sigma.sum(axis=1)
    col_marginal = sigma.sum(axis=0)
    row_marginal /= float(row_marginal.sum())
    col_marginal /= float(col_marginal.sum())

    row_val = float(np.sum(sigma * m_row))
    col_val = float(np.sum(sigma * m_col))
    row_regret, col_regret = compute_external_regret(m_row, m_col, sigma)

    return GeneralSumSolution(
        solver=f"cce_lp:{objective}",
        joint_distribution=sigma,
        row_strategy=row_marginal,
        column_strategy=col_marginal,
        row_value=row_val,
        column_value=col_val,
        social_welfare=row_val + col_val,
        row_external_regret=row_regret,
        column_external_regret=col_regret,
        diagnostics={"lp_status": float(result.status)},
    )


def solve_cce_regret_matching(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    iterations: int = 4_000,
) -> GeneralSumSolution:
    """基于 Hart & Mas-Colell 无悔学习（Regret Matching）迭代求解经验粗相关均衡（CCE）。"""

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    n_rows, n_cols = m_row.shape

    regret_row = np.zeros(n_rows, dtype=np.float64)
    regret_col = np.zeros(n_cols, dtype=np.float64)
    joint_sum = np.zeros((n_rows, n_cols), dtype=np.float64)

    for _ in range(int(iterations)):
        pos_r = np.maximum(regret_row, 0.0)
        pos_c = np.maximum(regret_col, 0.0)
        p = pos_r / float(pos_r.sum()) if float(pos_r.sum()) > 1.0e-12 else np.full(
            n_rows, 1.0 / float(n_rows), dtype=np.float64
        )
        q = pos_c / float(pos_c.sum()) if float(pos_c.sum()) > 1.0e-12 else np.full(
            n_cols, 1.0 / float(n_cols), dtype=np.float64
        )

        # 累加当步联合策略乘积分布（无悔动态的经验联合分布收敛至 CCE）
        joint_sum += np.outer(p, q)

        u_row_all = m_row @ q
        u_col_all = p @ m_col
        u_row_cur = float(p @ u_row_all)
        u_col_cur = float(u_col_all @ q)

        regret_row += u_row_all - u_row_cur
        regret_col += u_col_all - u_col_cur

    sigma = joint_sum / float(iterations)
    sigma /= float(sigma.sum())
    row_marginal = sigma.sum(axis=1)
    col_marginal = sigma.sum(axis=0)
    row_val = float(np.sum(sigma * m_row))
    col_val = float(np.sum(sigma * m_col))
    row_regret, col_regret = compute_external_regret(m_row, m_col, sigma)

    return GeneralSumSolution(
        solver="cce_rm",
        joint_distribution=sigma,
        row_strategy=row_marginal,
        column_strategy=col_marginal,
        row_value=row_val,
        column_value=col_val,
        social_welfare=row_val + col_val,
        row_external_regret=row_regret,
        column_external_regret=col_regret,
        diagnostics={"iterations": float(iterations)},
    )


def solve_general_sum_game(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    solver: MetaSolverName = "alpha_rank",
    alpha: float = 50.0,
    cce_objective: CCEObjective = "max_welfare",
    rm_iterations: int = 4_000,
) -> GeneralSumSolution:
    """一般和双矩阵博弈元求解器统一调度入口。"""

    if solver == "alpha_rank":
        return solve_alpha_rank(payoff_row, payoff_col, alpha=alpha)
    if solver == "cce_lp":
        return solve_cce_lp(payoff_row, payoff_col, objective=cce_objective)
    if solver == "cce_rm":
        return solve_cce_regret_matching(
            payoff_row, payoff_col, iterations=rm_iterations
        )
    raise ValueError(f"unsupported general-sum meta solver: {solver}")

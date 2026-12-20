"""有限两人一般和博弈的主从均衡（Strong Stackelberg Equilibrium, SSE）精确求解器。

核心算法：**Conitzer & Sandholm (2006) Multiple-LP 算法**
在先手承诺（Leader-Follower）设定下：
1. **Leader（领导者/先手）** 首先承诺并公开一个混合策略分布 ``p ∈ Δ``；
2. **Follower（跟随者/后手）** 观测到 ``p`` 后，选择最大化自身期望收益的纯策略最优响应 ``j*(p)``；
3. **Leader 反向优化承诺**：枚举 Follower 的每一个候选纯策略 ``j*``，分别求解一个线性规划（LP）：
   - 目标：``max_p  p^T M_Leader[:, j*]``（最大化 Leader 期望收益）；
   - 激励相容约束（IC）：``p^T (M_Follower[:, j] - M_Follower[:, j*]) <= 0, ∀ j != j*``
     （保证 ``j*`` 确实是 Follower 对 ``p`` 的最优响应）；
   - 概率单纯形约束：``p >= 0, Σ p_i = 1``。
4. 在所有存在可行解的候选 ``j*`` 中，选取令 Leader 收益最大的 ``(p*, j*)``，即为全局精确的
   **强主从均衡（SSE）**（平局时 Follower 按强均衡约定倾向对 Leader 最有利的响应）。

在严格零和博弈中，Stackelberg 值等于极小极大纳什值（无先手优势）；
而在一般和博弈（``M_J + M_R != 0``）中，Leader 可通过承诺混合策略主动诱导 Follower，
获得严格超越纳什均衡、α-Rank 甚至 CCE 的**先手承诺红利（First-Mover Advantage）**。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from algorithms.agents.general_sum_game import (
    _validate_bimatrix,
    solve_alpha_rank,
    solve_cce_lp,
    solve_cce_regret_matching,
)

LeaderRole = Literal["jammer", "radar"]


@dataclass(frozen=True)
class StackelbergSolution:
    """两人一般和双矩阵博弈的精确强主从均衡（SSE）解结构。"""

    leader: LeaderRole
    leader_strategy: np.ndarray       # Leader 承诺的最优混合策略分布 p* (或 q*)
    follower_best_response: int       # 被诱导出的 Follower 纯策略最优响应索引 j* (或 i*)
    follower_strategy: np.ndarray     # Follower 的 one-hot 纯策略向量
    row_strategy: np.ndarray          # (m,) 行玩家（蓝方干扰机）策略分布
    column_strategy: np.ndarray       # (n,) 列玩家（红方雷达）策略分布
    joint_distribution: np.ndarray    # (m, n) 乘积联合分布 row_strategy[:, None] * col_strategy[None, :]
    leader_value: float               # SSE 下 Leader 期望收益
    follower_value: float             # SSE 下 Follower 期望收益
    row_value: float                  # SSE 下行玩家（蓝方）期望收益
    column_value: float               # SSE 下列玩家（红方）期望收益
    social_welfare: float             # 社会总福利 row_value + column_value
    follower_regret: float            # 检验项：Follower 相对承诺分布的最大偏离遗憾（精确解应 <= 1e-7）
    feasible_candidates: int          # 存在可行承诺分布的 Follower 候选动作数
    diagnostics: dict[str, float]     # 诊断统计

    @property
    def leader_support_size(self) -> int:
        return int(np.count_nonzero(self.leader_strategy > 1.0e-8))


def _solve_row_leader_sse(
    m_leader: np.ndarray,
    m_follower: np.ndarray,
    *,
    atol: float = 1.0e-8,
    ic_tol: float = 1.0e-9,
) -> tuple[np.ndarray, int, float, float, float, int]:
    """在标准“行玩家为 Leader、列玩家为 Follower”视角下运行 Multiple-LP 精确求解 SSE。"""

    n_leader, n_follower = m_leader.shape
    a_eq = np.ones((1, n_leader), dtype=np.float64)
    b_eq = np.asarray([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_leader

    best_p: np.ndarray | None = None
    best_j = -1
    best_leader_val = -np.inf
    best_follower_val = -np.inf
    feasible_count = 0

    for j_star in range(n_follower):
        # 最小化 -p^T M_L[:, j*]  <=>  最大化 Leader 收益
        c_vec = -m_leader[:, j_star].astype(np.float64)

        if n_follower > 1:
            ub_rows: list[np.ndarray] = []
            for j_other in range(n_follower):
                if j_other == j_star:
                    continue
                # 激励相容约束：p^T (M_F[:, j_other] - M_F[:, j_star]) <= ic_tol
                ub_rows.append(m_follower[:, j_other] - m_follower[:, j_star])
            a_ub = np.vstack(ub_rows)
            b_ub = np.full(a_ub.shape[0], ic_tol, dtype=np.float64)
        else:
            a_ub = None
            b_ub = None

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
            continue

        p = np.asarray(result.x, dtype=np.float64)
        p[np.abs(p) <= atol] = 0.0
        p = np.maximum(p, 0.0)
        p_sum = float(p.sum())
        if p_sum <= 0.0:
            continue
        p /= p_sum

        # 精确核验激励相容性（清理极小噪声后仍需满足 Follower 最优响应）
        f_payoffs = p @ m_follower
        f_val = float(f_payoffs[j_star])
        f_regret = max(0.0, float(np.max(f_payoffs)) - f_val)
        if f_regret > 1.0e-5:
            # 若清理噪声造成微弱偏离，则直接使用未阈值化的高精度原始解
            p_raw = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0)
            p_raw /= float(p_raw.sum())
            f_payoffs_raw = p_raw @ m_follower
            f_val_raw = float(f_payoffs_raw[j_star])
            f_regret_raw = max(0.0, float(np.max(f_payoffs_raw)) - f_val_raw)
            if f_regret_raw < f_regret:
                p, f_val, f_regret = p_raw, f_val_raw, f_regret_raw

        feasible_count += 1
        l_val = float(p @ m_leader[:, j_star])

        # 强主从均衡（SSE）：优先选 Leader 收益最高；几乎相等时选 Follower 收益更高者
        if (l_val > best_leader_val + 1.0e-10) or (
            abs(l_val - best_leader_val) <= 1.0e-10 and f_val > best_follower_val
        ):
            best_p = p
            best_j = j_star
            best_leader_val = l_val
            best_follower_val = f_val

    if best_p is None or best_j < 0:
        raise RuntimeError("Multiple-LP failed to find any feasible Stackelberg equilibrium")

    f_all = best_p @ m_follower
    final_f_val = float(f_all[best_j])
    final_f_regret = max(0.0, float(np.max(f_all)) - final_f_val)
    final_l_val = float(best_p @ m_leader[:, best_j])
    return best_p, best_j, final_l_val, final_f_val, final_f_regret, feasible_count


def solve_stackelberg_sse(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    leader: LeaderRole = "jammer",
    atol: float = 1.0e-8,
) -> StackelbergSolution:
    """用 Multiple-LP 精确求解两人一般和双矩阵博弈的强主从均衡（SSE）。

    参数说明：
    - ``payoff_row``：行玩家（蓝方干扰机）收益矩阵 ``M_J``，形状 ``(m, n)``；
    - ``payoff_col``：列玩家（红方雷达）收益矩阵 ``M_R``，形状 ``(m, n)``；
    - ``leader``：
      - ``"jammer"``：蓝方干扰机为 Leader（承诺混合策略 ``p``），红方雷达为 Follower；
      - ``"radar"``：红方雷达为 Leader（承诺混合策略 ``q``，经典安防博弈），蓝方干扰机为 Follower。
    """

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    n_rows, n_cols = m_row.shape

    if leader == "jammer":
        p_star, j_star, l_val, f_val, f_regret, n_feas = _solve_row_leader_sse(
            m_row, m_col, atol=atol
        )
        q_star = np.zeros(n_cols, dtype=np.float64)
        q_star[j_star] = 1.0
        joint = np.outer(p_star, q_star)
        return StackelbergSolution(
            leader="jammer",
            leader_strategy=p_star,
            follower_best_response=j_star,
            follower_strategy=q_star,
            row_strategy=p_star,
            column_strategy=q_star,
            joint_distribution=joint,
            leader_value=l_val,
            follower_value=f_val,
            row_value=l_val,
            column_value=f_val,
            social_welfare=l_val + f_val,
            follower_regret=f_regret,
            feasible_candidates=n_feas,
            diagnostics={
                "n_leader_actions": float(n_rows),
                "n_follower_actions": float(n_cols),
                "feasible_candidates": float(n_feas),
            },
        )

    if leader == "radar":
        # 转置后红方成为行玩家（Leader），蓝方成为列玩家（Follower）
        q_star, i_star, l_val, f_val, f_regret, n_feas = _solve_row_leader_sse(
            m_col.T, m_row.T, atol=atol
        )
        p_star = np.zeros(n_rows, dtype=np.float64)
        p_star[i_star] = 1.0
        joint = np.outer(p_star, q_star)
        return StackelbergSolution(
            leader="radar",
            leader_strategy=q_star,
            follower_best_response=i_star,
            follower_strategy=p_star,
            row_strategy=p_star,
            column_strategy=q_star,
            joint_distribution=joint,
            leader_value=l_val,
            follower_value=f_val,
            row_value=f_val,
            column_value=l_val,
            social_welfare=l_val + f_val,
            follower_regret=f_regret,
            feasible_candidates=n_feas,
            diagnostics={
                "n_leader_actions": float(n_cols),
                "n_follower_actions": float(n_rows),
                "feasible_candidates": float(n_feas),
            },
        )

    raise ValueError(f"unsupported Stackelberg leader: {leader!r}")


def compare_stackelberg_and_simultaneous(
    payoff_row: np.ndarray,
    payoff_col: np.ndarray,
    *,
    alpha: float = 50.0,
    rm_iterations: int = 4_000,
) -> dict[str, dict[str, float]]:
    """在同一双矩阵上横向对比 5 类求解器，并直接量化双边先手承诺红利（First-Mover Advantage）。"""

    m_row, m_col = _validate_bimatrix(payoff_row, payoff_col)
    ar = solve_alpha_rank(m_row, m_col, alpha=alpha)
    cce = solve_cce_lp(m_row, m_col, objective="max_welfare")
    rm = solve_cce_regret_matching(m_row, m_col, iterations=rm_iterations)
    sse_j = solve_stackelberg_sse(m_row, m_col, leader="jammer")
    sse_r = solve_stackelberg_sse(m_row, m_col, leader="radar")

    return {
        "alpha_rank": {
            "jammer_value": float(ar.row_value),
            "radar_value": float(ar.column_value),
            "social_welfare": float(ar.social_welfare),
            "jammer_support": float(ar.row_support_size),
            "radar_support": float(ar.column_support_size),
        },
        "cce_lp": {
            "jammer_value": float(cce.row_value),
            "radar_value": float(cce.column_value),
            "social_welfare": float(cce.social_welfare),
            "jammer_support": float(cce.row_support_size),
            "radar_support": float(cce.column_support_size),
        },
        "cce_rm": {
            "jammer_value": float(rm.row_value),
            "radar_value": float(rm.column_value),
            "social_welfare": float(rm.social_welfare),
            "jammer_support": float(rm.row_support_size),
            "radar_support": float(rm.column_support_size),
        },
        "sse_jammer_leader": {
            "jammer_value": float(sse_j.row_value),
            "radar_value": float(sse_j.column_value),
            "social_welfare": float(sse_j.social_welfare),
            "jammer_support": float(sse_j.leader_support_size),
            "radar_support": 1.0,
            "follower_regret": float(sse_j.follower_regret),
            "first_mover_gain_vs_cce": float(sse_j.row_value - cce.row_value),
            "first_mover_gain_vs_alpha_rank": float(sse_j.row_value - ar.row_value),
        },
        "sse_radar_leader": {
            "jammer_value": float(sse_r.row_value),
            "radar_value": float(sse_r.column_value),
            "social_welfare": float(sse_r.social_welfare),
            "jammer_support": 1.0,
            "radar_support": float(sse_r.leader_support_size),
            "follower_regret": float(sse_r.follower_regret),
            "first_mover_gain_vs_cce": float(sse_r.column_value - cce.column_value),
            "first_mover_gain_vs_alpha_rank": float(sse_r.column_value - ar.column_value),
        },
    }

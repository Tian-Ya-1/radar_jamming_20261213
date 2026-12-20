# 主从博弈（Stackelberg Game）与 Multiple-LP 速成教程与学习资料汇总

> 本教程仿照 [CHAPTER7_TUTORIAL.md](CHAPTER7_TUTORIAL.md) 与 [GENERAL_SUM_TUTORIAL.md](GENERAL_SUM_TUTORIAL.md) 的体例，结合本仓库主从博弈代码（`src/algorithms/agents/stackelberg_game.py`、`src/algorithms/game/stackelberg_psro.py` 与 `tests/test_stackelberg_game.py`）编写，帮助从零吃透**主从博弈（Leader-Follower）、先手承诺红利（First-Mover Advantage）、Conitzer & Sandholm Multiple-LP 精确求解算法、Stackelberg PPO-PSRO 及承诺稳健性审计**的原理与代码逐行对应关系。

---

## 一、 核心基础知识（结合仓库代码）

### 1. 什么是主从博弈（Stackelberg Game）？和同时博弈有什么区别？

- **同时博弈（第 7～11 章）**：红蓝双方同时亮牌，谁也不知道对方提前定好了什么策略。
- **主从博弈（Leader-Follower / Security Game）**：分**先手（Leader）**和**后手（Follower）**：
  1. **Leader 先亮出承诺**：率先确定并公开（或被对手长期侦察摸透）一个混合策略概率分布 $p^*$；
  2. **Follower 理性跟进**：看清 $p^*$ 后，选出最大化自己期望收益的纯策略最优响应 $j^*(p^*)$；
  3. **Leader 反向拿捏**：Leader 早就料到“只要我承诺 $p^*$，你为了自己利益最大就一定会选 $j^*$”，于是专门挑一个 $p^*$，**把 Follower 诱导到对 Leader 最有利的那个回应上！**

> **两个核心定理（面试高频）**：
> 1. **零和博弈里没有先手优势**：在严格零和博弈中，Stackelberg 值恒等于极小极大纳什值（谁先亮牌都没用，代码单测 `test_stackelberg_equals_minimax_on_zero_sum_rps` 专门验证了这一点）；
> 2. **一般和博弈里先手承诺永远不亏、甚至严格更赚**：数学上可证明，Leader 在混合承诺下的强主从均衡（SSE）收益 $\ge$ 任何纳什均衡收益，甚至常常超越 `α-Rank` 和 `CCE-LP`！

---

### 2. 手算经典 2×2 例子：为什么“主动承诺”能从 2.0 涨到 3.67？

对应单测：`tests/test_stackelberg_game.py` 中的 `test_conitzer_sandholm_classic_first_mover_advantage`（Conitzer & Sandholm, ACM EC 2006 原论文例子）：

| Leader（行） \ Follower（列） | 动作 `0`（左） | 动作 `1`（右） |
| --- | :---: | :---: |
| **动作 `0`（上）** | `(2, 1)` | `(4, 0)` |
| **动作 `1`（下）** | `(1, 0)` | `(3, 2)` |

- **如果是同时博弈（纳什均衡）**：
  - 对行玩家来说，“上”永远比“下”高 1 分（`2>1` 且 `4>3`），所以行玩家必选“上”；
  - 列玩家猜到行玩家必选“上”，于是选“左”（`1>0`）；
  - 唯一纳什均衡是 `(上, 左)`，行玩家只拿 **`2.0`** 分！
- **如果行玩家当 Leader（主从博弈）**：
  - 行玩家先公开承诺一个混合策略：**“我有 $p_0 = 2/3$ 概率出‘上’，有 $p_1 = 1/3$ 概率出‘下’！”**
  - 列玩家（Follower）立刻拿计算器一算：
    - 我选“左”的期望收益 $= \frac{2}{3}\times 1 + \frac{1}{3}\times 0 = \mathbf{\frac{2}{3}}$；
    - 我选“右”的期望收益 $= \frac{2}{3}\times 0 + \frac{1}{3}\times 2 = \mathbf{\frac{2}{3}}$！
  - 两者打平！按**强主从均衡（Strong Stackelberg Equilibrium, SSE）**约定（打平时 Follower 选对 Leader 更有利的动作，或者 Leader 只要把 $p_1$ 稍微提高到 $1/3 + \varepsilon$ 就能严格打破平局），Follower 选择“右”！
  - 此时 Leader 拿到的期望收益直接暴涨到：
    $$\frac{2}{3}\times 4 + \frac{1}{3}\times 3 = \frac{11}{3} \approx \mathbf{3.6667} \quad (\text{远超纳什的 } 2.0\text{！})$$

---

### 3. 核心算法：Multiple-LP 逐行代码拆解

对应代码：`src/algorithms/agents/stackelberg_game.py` 中的 `_solve_row_leader_sse`（L64–L137）与 `solve_stackelberg_sse`（L140–L216）

**核心思想超级简单**：既然 Follower 面对给定的 $p$ 总会选某个纯策略 $j^* \in \{0, 1, \dots, n-1\}$，那我们就**把 $j^*$ 挨个枚举一遍，对每个 $j^*$ 解一个极小的线性规划（LP）**！

1. **外层循环（L78）**：`for j_star in range(n_follower):` —— 假设“我就想诱导 Follower 选第 `j_star` 招”。
2. **定目标（L80）**：
   ```python
   c_vec = -m_leader[:, j_star]
   ```
   `linprog` 默认求最小，加负号就是**最大化 Leader 收益** $\max_p \sum_i p_i M_L[i, j^*]$。
3. **写激励相容约束 IC（L82–L90）**：
   ```python
   for j_other in range(n_follower):
       if j_other == j_star:
           continue
       ub_rows.append(m_follower[:, j_other] - m_follower[:, j_star])
   ```
   - 翻译成大白话：**“Follower 选别的招 `j_other` 的期望收益，必须 $\le$ 选 `j_star` 的期望收益”**，即：
     $$\sum_i p_i\bigl(M_F[i, j_{\text{other}}] - M_F[i, j^*]\bigr) \le 0$$
   - 只要这个不等式成立，理性的 Follower 就真的会乖乖选 `j_star`！
   - （拿刚才 2×2 例子代入 `j_star = 1`：`m_follower[:, 0] - m_follower[:, 1] = [1 - 0, 0 - 2] = [+1, -2]`，约束就是 $p_0 - 2p_1 \le 0$，即 $p_0 \le 2p_1$；结合 $p_0+p_1=1$，立刻解出最优边界 $p_0 = 2/3, p_1 = 1/3$！）
4. **解 LP 并跳过无解分支（L95–L104）**：有些太菜的 `j_star`（严格劣策略）无论 Leader 怎么混合都诱导不出来，`linprog` 会返回无可行解（`result.success == False`），直接 `continue` 跳过即可。
5. **取全局最优（L123–L129）**：在所有可行候选 `j_star` 中，挑出让 Leader 收益最高的 $(p^*, j^*)$，就是精确的 **强主从均衡（SSE）**！
6. **如何支持红方雷达当 Leader？（L188–L214）**：
   只需要把双矩阵**转置**——把 `m_col.T` 当作 `m_leader`、把 `m_row.T` 当作 `m_follower`，直接复用同一套 `_solve_row_leader_sse`！

---

### 4. 主从博弈如何接入 PPO-PSRO 与承诺稳健性审计？

对应代码：`src/algorithms/game/stackelberg_psro.py` 与 `src/algorithms/plotting/stackelberg_plots.py`

1. **双层扩充循环**：每轮在当前双矩阵 $(M_J, M_R)$ 上用 Multiple-LP 求出当前最优 Leader 承诺分布 $\pi_L^*$ 与被诱导纯策略 $a_F^*$；Follower 针对 $\pi_L^*$ 用 PPO 训出新响应（看现实深度 RL 能不能钻承诺的空子），Leader 针对 $a_F^*$ 扩充新策略入池。
2. **1000 回合承诺稳健性审计**：8 轮结束后，冻结 Leader 承诺分布 $\pi_L^*$，在独立测试区间（`6_120_000..6_121_000`）从零新训一个外部 RL Follower 探针 `FOLLOWER_PROBE_FINAL` 专门攻击 $\pi_L^*$，检验：
   - **外部 Follower 探针遗憾**（新探针比被诱导的旧策略最多多赚多少）；
   - **Leader 收益滑落**（面对真实新探针时，Leader 的先手红利会不会崩盘）。

本仓库正式 8 轮实测结果（`local_runs/formal/stackelberg_game/`）：

| 正式运行 | Leader 支撑集 | 诱导 Follower | SSE 理论 Leader 收益 | 外部探针攻击下实测 Leader 收益 | 外部 Follower 遗憾 | 先手红利（vs `CCE-LP`） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`radar_leader`**（雷达安防） | `4`（`PR5/PR2`为主） | `PJ2` | `-0.6915` | **`-0.6980`**（仅滑落 `0.0065`） | **`0.0053`** | **`+0.0050`** |
| **`jammer_leader`**（蓝方先手） | **`2`**（`PJ2/PJ4`） | `PR8` | `+0.4534` | **`+0.4380`**（仅滑落 `0.0154`） | **`0.0325`** | **`+0.0103`** |

---

### 5. 推荐仓库调试与阅读顺序（15 分钟速通）

```bash
# 直接运行或在 test_conitzer_sandholm_classic_first_mover_advantage 打断点按 F5 Debug
python tests/test_stackelberg_game.py
```

1. 打开 `tests/test_stackelberg_game.py`，在第 34 行 `sol = solve_stackelberg_sse(...)` 打断点，按 **F5 → F11** 跟进 `_solve_row_leader_sse`；
2. 观察 `j_star = 0` 和 `j_star = 1` 两次循环里的 `c_vec`、`a_ub` 和解出来的 `p`（第二次循环直接算出 `[0.6667, 0.3333]`，收益 `3.6667`）；
3. 对照查看 `local_runs/figures/stackelberg_*.png` 三张正式图，直观感受先手承诺红利与外部探针稳健性。

---

## 二、 网络优质教程与参考资料

1. **Multiple-LP 开山原论文（ACM EC 2006）**：Vincent Conitzer & Tuomas Sandholm, *Computing the Optimal Strategy to Commit to* — [PDF (CMU)](https://www.cs.cmu.edu/~sandholm/Computing%20commitment%20strategy.ec06.pdf)
   - **必看范围**：Section 2.3（Commitment to mixed strategies，仅 2 页，直接给出了本仓库 `stackelberg_game.py` 的完整 Multiple-LP 推导与多项式时间定理）。
2. **CMU 15-896 讲义（安防博弈与 Stackelberg 承诺）**：[Lecture 20: Solving Security Games (PDF)](https://www.cs.cmu.edu/~arielpro/15896s15/docs/896s15-20.pdf)
   - 用机场安检/巡逻调度实例直观讲解为什么“先手承诺混合策略”能极大提升防御收益。
3. **UIUC CS 580 幻灯片（Stackelberg Commitment）**：[Lecture 18: Commitment / Stackelberg Strategies (PDF)](https://courses.grainger.illinois.edu/cs580/fa2022/Slides/Lec18-StackelbergNashbargaining.pdf)
4. **Cornell CS 6840 讲义（Learning in Stackelberg Equilibrium）**：[Lecture 33 Scribe Notes (PDF)](https://www.cs.cornell.edu/courses/cs6840/2020sp/note/CS6840_Scribe_May_6.pdf)
5. **随机博弈中的 Stackelberg 综述短文（SIGecom Exchanges）**：Joshua Letchford et al., *Computing Stackelberg Strategies in Stochastic Games* — [PDF](https://www.sigecom.org/exchanges/volume_11/2/LETCHFORD.pdf)

---

## 三、 极简 30 分钟速通路线

1. **0 ~ 10 分钟**：看本文第一部分第 1～2 节，亲手算一遍 2×2 例子里为什么承诺 `(2/3, 1/3)` 能把收益从 `2.0` 抬到 `3.67`。
2. **10 ~ 20 分钟**：打开 `tests/test_stackelberg_game.py` 单步 F5 跟进 `_solve_row_leader_sse`（L64–L137），只盯 `c_vec`、`a_ub`、`p` 三个变量。
3. **20 ~ 30 分钟**：翻阅 Conitzer & Sandholm 原论文 [Section 2.3](https://www.cs.cmu.edu/~sandholm/Computing%20commitment%20strategy.ec06.pdf)（2 页），再对照看你本地生成的 3 张 `stackelberg_*.png` 正式结果图，彻底打通。

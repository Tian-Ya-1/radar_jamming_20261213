# 一般和博弈与三大元博弈求解器速成教程与学习资料汇总

> 本教程仿照 [CHAPTER7_TUTORIAL.md](CHAPTER7_TUTORIAL.md) 的体例，结合本仓库一般和博弈扩展代码（`src/radar_jamming_env/envs/general_sum_radar_game_env.py`、`src/algorithms/agents/general_sum_game.py`、`src/algorithms/game/general_sum_psro.py` 与 `tests/test_general_sum_game.py`）编写，帮助从零吃透**两人一般和（非零和）双矩阵博弈、DeepMind α-Rank、精确线性规划求粗相关均衡（CCE-LP）、无悔学习（Regret Matching）以及一般和 PPO-PSRO 与外部遗憾审计**的核心原理与代码对应关系。

---

## 一、 核心基础知识（结合仓库代码）

### 1. 从“零和博弈”到“一般和博弈（General-Sum Game）”

对应代码：`src/radar_jamming_env/envs/general_sum_radar_game_env.py`（继承自第 7 章 `SingleRadarGameEnv`）

在第 7 章零和博弈中，雷达与干扰机满足严格零和：
$$r_R = -r_J$$
这会带来两个不贴近真实电子战的现象：① 干扰机自己耗电扣分时，雷达居然凭空加分；② 雷达开启抗干扰（ECCM）完全免费，所以第 7 章里雷达几乎全程开抗干扰，常规隐蔽模式 `NORMAL` 只占 **`8.17%`**。

在 `GeneralSumRadarGameEnv`（仅重写了 `__init__` 与 `step`，其余物理转移和蓝方回报 100% 沿用第 7 章）中，我们打破严格零和：

- **蓝方（干扰机）回报 $r_J$**：与第 7 章完全一致（威胁削减 + 成功突防奖励 + 高威胁惩罚 + 步长代价 + 蓝方自身耗电）。
- **红方（雷达）独立回报 $r_R$**：
  1. **保留真正对抗项**：阻止威胁削减、维持高威胁、阻止突防、拖延时间；
  2. **去耦蓝方耗电**：蓝方省不省电不再算进红方收益；
  3. **引入红方自身 ECCM 暴露 / LPI 代价**（`DEFAULT_RADAR_ECCM_LPI_COSTS`）：
     - `NORMAL`：`0.0`（免费隐蔽）
     - `ANTI_SUPPRESSION` / `ANTI_DECEPTION`：`-0.015` / 步
     - `ANTI_COMPOSITE`：`-0.025` / 步

把双方回报相加，对抗项正好抵消，剩下双方各自付出的代价：
$$r_J + r_R = \underbrace{\text{蓝方耗电}(\le 0)}_{\text{负值}} + \underbrace{(-\text{红方 LPI 代价})(\le 0)}_{\text{负值}} \le 0$$

- 因此博弈不再只有一张收益矩阵 $M$，而是由**两张矩阵**构成**双矩阵博弈（Bimatrix Game）** $(M_J, M_R)$，其中 $M_J[i,j]$ 是干扰机策略 $i$ 对阵雷达策略 $j$ 时干扰机的平均收益，$M_R[i,j]$ 是雷达的平均收益。
- **社会总福利（Social Welfare）**定义为 $W = r_J + r_R$：双方如果盲目死磕互轰，会导致 $W$ 很负（两败俱伤）；如果学会克制节能，总损失更小。在正式 1000 回合审计中，这一改动让雷达 `NORMAL` 隐蔽节能占比从第 7 章的 **`8.17%`** 跃升至 **`85.4% ~ 86.2%`**。

---

### 2. 为什么第 7 章的“零和 LP 求纳什均衡”在一般和里用不了了？

在零和博弈中，极小极大定理保证：所有纳什均衡具有**唯一博弈值**，且可以写成标准线性规划（LP）在多项式时间内秒解。

一旦进入一般和博弈（$M_J + M_R \neq 0$），纳什均衡同时面临**两大难题**：
1. **计算困难（PPAD-Complete）**：求一般和纳什均衡不再是线性规划，而是线性互补问题（LCP），策略数一多最坏呈指数复杂度；
2. **均衡选择问题（不唯一）**：以经典的**鹰鸽博弈（Chicken / 路口会车）**为例（单元测试 `tests/test_general_sum_game.py` 中就有这个例子）：

| 行 \ 列 | 让行（Dove） | 硬闯（Hawk） |
| --- | :---: | :---: |
| **让行（Dove）** | `(6, 6)` | `(2, 7)` |
| **硬闯（Hawk）** | `(7, 2)` | `(0, 0)`（撞车） |

这个 $2 \times 2$ 博弈有 **3 个纳什均衡**：
- 纯纳什 1：`(硬闯, 让行)`，收益 `(7, 2)`；
- 纯纳什 2：`(让行, 硬闯)`，收益 `(2, 7)`；
- 混合纳什：双方各以 `2/3` 概率让行、`1/3` 概率硬闯，期望收益仅 `(4.67, 4.67)`，社会总福利 `9.33`（因为有 `1/9` 概率撞车）。

PSRO 每一轮必须算出一个**明确的混合分布**去训练下一轮的新策略，纳什均衡既算不动又选不定，因此现代一般和 PSRO 引入了**三大多项式时间元博弈求解器**：**α-Rank**、**CCE-LP** 与 **Regret Matching**。

---

### 3. 求解器一：DeepMind α-Rank（演化动力学 / 打擂台）

对应代码：`src/algorithms/agents/general_sum_game.py` 中的 `solve_alpha_rank`（L176–L279）

#### 直观类比：两群生物打擂台
把策略池想象成两个物种（干扰机种群、雷达种群）。系统当前停在某个联合策略状态 $s = (i, j)$：
1. **单边突变（Single-Player Mutation）**：随机有一方尝试换一个策略（比如干扰机把 $i$ 换成 $i'$，雷达暂时保持 $j$ 不变），收益变化量为：
   $$\Delta = M_J[i', j] - M_J[i, j]$$
2. **费米入侵固定概率（Fermi Fixation Probability）**：新策略 $i'$ 能否淘汰旧策略 $i$，由代码中的 `_fermi_fixation_probability`（L103–L130）决定：
   $$\rho(\Delta) = \begin{cases} \dfrac{1 - e^{-\alpha \Delta}}{1 - e^{-m \alpha \Delta}}, & \Delta \neq 0 \\[6pt] \dfrac{1}{m}, & \Delta = 0 \end{cases}$$
   - 参数 `alpha`（默认 `50.0`）是**选择强度**：$\alpha$ 越大，优胜劣汰越干脆（只要 $\Delta > 0$，$\rho$ 迅速逼近 $1$；只要 $\Delta < 0$，$\rho$ 迅速逼近 $0$）；
   - 参数 `population_size`（即 $m$，默认 `50`）是有限种群规模；
   - `mutation_floor`（默认 `1e-12`）给所有单边跳转加一个极小正下界，保证整个状态图连通（不可约），从而马尔可夫链一定存在**唯一平稳分布**。
3. **构造转移矩阵 $C$ 并求平稳分布 $\pi$**：
   - 总共有 $N = n_{\text{rows}} \times n_{\text{cols}}$ 个联合状态 $(i, j)$，每个状态有 $\eta = (n_{\text{rows}} - 1) + (n_{\text{cols}} - 1)$ 个单边突变邻居；
   - 非对角转移概率为 $C_{(i,j)\to(i',j)} = \frac{\max(\rho, \text{floor})}{\eta}$，留在原地的概率为 $1 - \sum \text{跳出概率}$；
   - 调用 `_stationary_distribution`（L133–L173）解线性方程组：
     $$\pi^\top C = \pi^\top, \qquad \sum_{i,j} \pi(i, j) = 1$$
   - 最后把 $\pi$ 还原成 `(n_rows, n_cols)` 联合矩阵，按行/列求和即得到双方的边际元策略 $p_J, p_R$。

#### 核心特点
- **优点**：无论多少人、无论零和还是一般和，解**永远存在且唯一**，多项式时间直接解线性方程即可算出；
- **注意点**：α-Rank 度量的是**演化沉降分量（哪些策略在循环克制中活得久）**，而不是“零遗憾”。因此在存在强循环克制的雷达博弈中，α-Rank 会把概率分散给几乎所有策略（例如本次正式实验支撑集为全池 `9 × 10`，矩阵内总遗憾 `0.0776`）。

---

### 4. 求解器二：CCE-LP（线性规划求粗相关均衡）

对应代码：`src/algorithms/agents/general_sum_game.py` 中的 `solve_cce_lp`（L282–L364）与 `compute_external_regret`（L72–L100）

#### 直观类比：路口的“红绿灯 / 调度员”
在混合纳什均衡里，双方必须**各自独立掷骰子**，所以鹰鸽博弈里难免撞车。
现在引入一个公信力极高的**调度员（联合概率分布 $\sigma(i, j)$）**：每局开打前，调度员按 $\sigma(i, j)$ 抽出一对动作 $(i, j)$，分别悄悄发给双方：“这局你出 $i$，你出 $j$”。

- **什么是外部遗憾（External Regret）？**
  在**还没看到**调度员这一局抽了什么之前，假设行玩家（干扰机）动了歪心思：“我干脆完全不听调度员的，以后永远死磕某一个纯策略 $i'$！”
  他死磕 $i'$ 相比乖乖听调度员的，能多赚多少？
  $$\text{Regret}_J(i') = \sum_{i,j} \sigma(i, j)\Bigl(M_J[i', j] - M_J[i, j]\Bigr)$$
  列玩家（雷达）同理：
  $$\text{Regret}_R(j') = \sum_{i,j} \sigma(i, j)\Bigl(M_R[i, j'] - M_R[i, j]\Bigr)$$
- **什么是粗相关均衡（Coarse Correlated Equilibrium, CCE）？**
  只要对**所有** $i'$ 和 **所有** $j'$ 都满足 $\text{Regret}_J(i') \le 0$ 且 $\text{Regret}_R(j') \le 0$，即**任何一方事先单方面叛变都不划算**，$\sigma(i, j)$ 就是一个精确的 **CCE**！

> **对比 CE（相关均衡）与 CCE（粗相关均衡）**：
> - **CE** 要求“**看到**调度员推荐你出 $i$ **之后**，你临时改出 $i'$ 也不划算”（有 $m(m-1)+n(n-1)$ 条约束）；
> - **CCE** 只要求“**看到之前**决定无视调度员、永远改出 $i'$ 不划算”（只有 $m + n$ 条约束）。
> - 包含关系：**纯纳什 $\subseteq$ 混合纳什 $\subseteq$ CE $\subseteq$ CCE**，所以 CCE 一定非空（至少包含所有纳什均衡），而且约束极少、极容易求解。

#### 写成标准线性规划（对应 `solve_cce_lp` L302–L335）
决策变量就是铺平后的联合分布 $\sigma \in \mathbb{R}^{m \times n}$：
$$\begin{aligned}
\max_{\sigma} \quad & \sum_{i,j} \sigma_{ij}\bigl(M_J[i,j] + M_R[i,j]\bigr) \qquad \text{（默认目标：最大化社会总福利）} \\
\mathrm{s.t.} \quad & \sum_{i,j} \sigma_{ij}\bigl(M_J[i',j] - M_J[i,j]\bigr) \le 0, \qquad \forall i' \in \{1,\dots,m\} \\
& \sum_{i,j} \sigma_{ij}\bigl(M_R[i,j'] - M_R[i,j]\bigr) \le 0, \qquad \forall j' \in \{1,\dots,n\} \\
& \sum_{i,j} \sigma_{ij} = 1, \qquad \sigma_{ij} \ge 0.
\end{aligned}$$
直接丢给 `scipy.optimize.linprog(..., method="highs")` 即可在毫秒级求出精确解！

- **回到鹰鸽博弈的神奇效果**：混合纳什的社会总福利只有 `9.33`，而 `solve_cce_lp` 算出来的最大福利 CCE 直接把 `(让行, 让行)`、`(硬闯, 让行)`、`(让行, 硬闯)` 组合起来，彻底避开 `(0, 0)` 撞车，社会总福利直接飙升到 **`12.0`**（或者接近帕累托最优）！
- **在咱们的雷达对抗实验里**：同样面对 `9 × 10` 策略池，`cce_lp` 自动把概率集中到最精干的 `3 × 4` 核心策略上，矩阵内遗憾严格为 **`0.0000`**，社会总福利（`-0.1493` vs `-0.1639`）和雷达隐蔽节能效果（LPI 代价 `0.0526` vs `0.0619`）都优于 `alpha_rank`。

---

### 5. 求解器三：Regret Matching（无悔学习迭代逼近 CCE）

对应代码：`src/algorithms/agents/general_sum_game.py` 中的 `solve_cce_regret_matching`（L367–L424）

当策略规模非常大、连线性规划都放不下时，工业界最常用的是**无悔学习（No-Regret Learning）**，其中最经典的就是 **Hart & Mas-Colell（2000）的 Regret Matching**：

1. **初始化**：维护双方的累计遗憾向量 `regret_row`（长度 $m$）、`regret_col`（长度 $n$），初始全为 `0`。
2. **每轮迭代 $t = 1, \dots, T$**（默认 `4000` 轮）：
   - **按正遗憾比例出招**（L385–L392）：
     $$p_t(i) = \frac{\max(0, R_J^{(t-1)}(i))}{\sum_{k} \max(0, R_J^{(t-1)}(k))}$$
     （如果所有累计遗憾都 $\le 0$，则均匀随机出招；列玩家 $q_t$ 同理。）
   - **记录本轮联合分布**（L395）：把外积 $p_t q_t^\top$ 累加到 `joint_sum` 中。
   - **事后复盘更新遗憾**（L397–L403）：算一下“如果刚才我换每个纯策略 $i'$，比我实际拿到的收益多赚多少”，加到累计遗憾里：
     $$R_J^{(t)}(i') = R_J^{(t-1)}(i') + \Bigl((M_J q_t)_{i'} - p_t^\top M_J q_t\Bigr)$$
3. **输出历史平均联合分布**（L405）：
   $$\bar{\sigma} = \frac{1}{T}\sum_{t=1}^{T} p_t q_t^\top$$

**核心数学定理（Blackwell 可逼近性 / 无悔收敛定理）**：只要双方都采用外部遗憾以 $O(1/\sqrt{T})$ 速率趋于 0 的无悔算法，**历史经验联合分布 $\bar{\sigma}$ 必然收敛到该一般和博弈的 CCE！**（注意：收敛的是**联合时间平均 $\bar{\sigma}$**，而不是最后一轮的瞬时策略 $(p_T, q_T)$。）

---

### 6. 三大求解器对比 & 一般和 PSRO 实验全景

对应代码：`src/algorithms/game/general_sum_psro.py` 与 `src/algorithms/plotting/general_sum_plots.py`

#### （1）三大求解器横向速查表

| 维度 | α-Rank (`solve_alpha_rank`) | CCE-LP (`solve_cce_lp`) | Regret Matching (`solve_cce_regret_matching`) |
| --- | --- | --- | --- |
| **数学本质** | 马尔可夫链平稳分布（演化动力学） | 线性规划（LP）求粗相关均衡 | 迭代无悔学习（Hart & Mas-Colell） |
| **解的唯一性** | **严格唯一** | 一般不唯一（通过 `max_welfare` 选优） | 依赖迭代轨迹（收敛至 CCE 集合内） |
| **矩阵内外部遗憾** | 非零（衡量演化生存率而非遗憾） | **严格 `0.0000`** | 随迭代趋近 `0`（4000 步约 `1e-3`） |
| **支撑集风格** | 宽泛分散（保留演化循环成员） | 稀疏干脆（LP 顶点解） | 较分散 |
| **可扩展性** | 中等（状态数 $m \times n$） | 中等（变量数 $m \times n$） | **极强**（无需建大矩阵，可扩展至 CFR） |
| **代表论文/应用** | DeepMind OpenSpiel / α-PSRO | DeepMind JPSRO / 算法博弈论 | 扑克 AI（Pluribus）/ 外交官（Cicero） |

#### （2）一般和 PPO-PSRO 闭环流程与本项目正式实测结果

`general_sum_psro.py` 复用与第 7 章同源的 8 轮 PPO-PSRO 框架（隔离种子 `4_000_000..4_121_000`）：
1. **双矩阵评估**：每对策略 `(J_i, R_j)` 评估 200 回合，同时记录蓝方矩阵 $M_J$ 和红方矩阵 $M_R$；
2. **元求解**：调用 `alpha_rank` 或 `cce_lp` 算出双方当前边际混合权重 $(p_J, p_R)$；
3. **训练最佳响应（Best Response）**：冻结对方按元分布抽样，用 PPO 为己方训练新策略并入池；
4. **独立外部遗憾审计（External Regret Audit）**：8 轮结束后，冻结最终元策略，用独立种子各训 50k 步新探针 `J_PROBE_EXT` / `R_PROBE_EXT`，在 1000 回合独立测试集上检验“外部新策略最多还能多占多少便宜”。

本仓库正式实验实测结果（`local_runs/formal/general_sum_game/`）：

| 正式运行 | 1000 回合 $J$ 收益 | 1000 回合 $R$ 收益 | 社会总福利 $W$ | 雷达 `NORMAL` 占比 | 雷达 LPI 代价 | 最终支撑集 | 外部探针总遗憾 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`alpha_rank`** | `+0.5080` | `-0.6719` | `-0.1639` | `85.4%` | `0.0619` | `9 × 10` | **`0.0394`** (`J=0, R=0.0394`) |
| **`cce_lp`** | **`+0.5220`** | `-0.6713` | **`-0.1493`** | **`86.2%`** | **`0.0526`** | **`3 × 4`** | **`0.0206`** (`J=0, R=0.0206`) |

---

### 7. 推荐仓库阅读与调试顺序

你可以先跑一遍内置的经典博弈单元测试（包含囚徒困境、鹰鸽博弈、石头剪刀布、猎鹿博弈，1 秒出结果），再对照源码阅读：

```bash
# 1. 运行经典双矩阵博弈 + 环境去耦 + 烟雾测试（几秒跑完）
pytest tests/test_general_sum_game.py -v

# 2. 用 smoke 模式跑一次极简一般和 PSRO，观察完整日志
python src/algorithms/game/general_sum_psro.py --solver cce_lp
```

推荐文件阅读顺序：
1. `src/radar_jamming_env/envs/general_sum_radar_game_env.py`（仅 93 行，看清零和如何解耦为一般和）
2. `src/algorithms/agents/general_sum_game.py`（重点精读 `compute_external_regret`、`solve_alpha_rank`、`solve_cce_lp`、`solve_cce_regret_matching`）
3. `tests/test_general_sum_game.py`（对照囚徒困境 / 鹰鸽 / 猎鹿博弈的断言，直观验证三个求解器的数学性质）
4. `src/algorithms/game/general_sum_psro.py` $\rightarrow$ `src/algorithms/plotting/general_sum_plots.py`

---

## 二、 网络优质教程与参考资料

### 1. 相关均衡（CE / CCE）与无悔学习经典讲义
- **MIT 6.S890 多智能体学习讲义（第 3 讲：Correlated Equilibrium）**：[MIT 6.S890 Lecture 03 (PDF)](https://ocw.mit.edu/courses/6-s890-topics-in-multiagent-learning-fall-2024/mit6_s890_f24_lec03.pdf)（从极小极大对偶自然过渡到 CE/CCE 的几何与线性规划视角）
- **CMU 15-888 讲义（一般和博弈学习：CE / CCE 与 Regret）**：[Lecture 6 Slides (PDF)](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture6-Slides.pdf) / [Lecture 6 Notes (PDF)](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture6-Gordon.pdf)
- **ETH Zürich 算法博弈论讲义（无悔学习与 CCE 收敛证明）**：[AGT Lecture 4: Regret Minimization and Correlated Equilibria (PDF)](https://ml2.inf.ethz.ch/courses/agt/lectures/AGT_HS21_lecture4.pdf)（对应 Tim Roughgarden 名著 *Twenty Lectures on Algorithmic Game Theory* 第 17 章）
- **JHU 算法博弈论讲义（No-Regret 与 CCE）**：[Lecture 6: No-Regret and Coarse Correlated Equilibria (PDF)](https://www.cs.jhu.edu/~mdinitz/classes/AGT/Spring2022/Lectures/Lecture6/lecture6.pdf)

### 2. DeepMind 一般和元博弈与 PSRO 核心论文
- **α-Rank 原论文（Scientific Reports 2019，DeepMind）**：Shayegan Omidshafiei et al., *α-Rank: Multi-Agent Evaluation by Evolution* — [arXiv:1903.01373](https://arxiv.org/abs/1903.01373)
  - 重点看 Section 2（为什么 Nash/Elo 在非传递/一般和博弈里失效）与 Section 3（费米演化马尔可夫链与平稳分布构造）。
- **α-PSRO 论文（ICLR 2020，DeepMind）**：Paul Muller et al., *A Generalized Training Approach for Multiagent Learning* — [arXiv:1909.12823](https://arxiv.org/abs/1909.12823)
  - 首次把 α-Rank 接入 PSRO 作为一般和/多人元求解器，直接对应本仓库 `general_sum_psro.py --solver alpha_rank`。
- **JPSRO 与相关均衡元求解器（ICML 2021，DeepMind）**：Luke Marris et al., *Multi-Agent Training beyond Zero-Sum with Correlated Equilibrium Meta-Solvers* — [arXiv:2106.09435](https://arxiv.org/abs/2106.09435)
  - 系统讨论了为什么用 CE/CCE 替代纳什作为一般和 PSRO 元求解器，以及如何通过目标函数（如最大福利 / 最大熵 / 最大基尼）解决均衡选择问题。

### 3. 开源代码与中文参考文档
- **Google DeepMind OpenSpiel**：[google-deepmind/open_spiel](https://github.com/google-deepmind/open_spiel)（内含官方 `alpharank.py`、`cce` / `ce` LP 求解器与 JPSRO 参考实现）
- **OpenDILab DI-engine 中文文档（League 训练与 α-Rank 解析）**：[零和与一般和博弈 / α-Rank 简介（中文）](https://opendilab.github.io/DI-engine/02_algo/league_zh.html)

---

## 三、 资料观看与学习顺序（按阶段推进）

建议按**“先跑单元测试看直觉 $\rightarrow$ 吃透 CCE 与无悔学习 $\rightarrow$ 理解 α-Rank 演化马尔可夫链 $\rightarrow$ 对照本仓库实验图表”**的顺序推进，约 **2 天** 即可彻底掌握：

### 第 1 步：用 2×2 玩具博弈建立直觉（1~2 小时）
1. 先看本教程第一部分第 1~2 节，再打开 `tests/test_general_sum_game.py`，跑一遍 `pytest tests/test_general_sum_game.py -v`。
2. 亲手算一遍**鹰鸽博弈（Chicken）**：对比混合纳什福利 `9.33` 与 CCE-LP 福利 `12.0`，立刻明白“调度员（联合分布）”为什么比各自乱猜强。

### 第 2 步：吃透 CCE-LP 与 Regret Matching（半天）
3. 精读 **JHU Lecture 6** [lecture6.pdf](https://www.cs.jhu.edu/~mdinitz/classes/AGT/Spring2022/Lectures/Lecture6/lecture6.pdf) 或 **MIT Lecture 03** [mit6_s890_f24_lec03.pdf](https://ocw.mit.edu/courses/6-s890-topics-in-multiagent-learning-fall-2024/mit6_s890_f24_lec03.pdf) 的前 10 页，重点记住两件事：
   - 外部遗憾 $\le 0$ 为什么天然是关于 $\sigma_{ij}$ 的**线性不等式**；
   - 为什么双方各自运行无悔算法，历史联合分布平均后自动满足 CCE 约束。
4. 对照阅读本仓库 `src/algorithms/agents/general_sum_game.py` 的 `solve_cce_lp`（L282–L364）和 `solve_cce_regret_matching`（L367–L424），把每一行矩阵构造和公式一一对应。

### 第 3 步：吃透 α-Rank 演化思想（半天）
5. 先看中文文档 [DI-engine α-Rank 简介](https://opendilab.github.io/DI-engine/02_algo/league_zh.html) 建立整体印象，再翻阅原论文 [arXiv:1903.01373](https://arxiv.org/abs/1903.01373) 的第 2~3 节。
6. 对照阅读 `solve_alpha_rank`（L176–L279）：重点看懂 `transition` 矩阵里“为什么每次只允许**单个玩家**突变（$i \to i'$ 或 $j \to j'$），不允许两人同时突变”，以及为什么最后解 $\pi^\top C = \pi^\top$ 就能得到唯一平稳分布。

### 第 4 步：串联一般和 PSRO 与本仓库实验图（半天）
7. 略读 [arXiv:1909.12823](https://arxiv.org/abs/1909.12823)（α-PSRO）与 [arXiv:2106.09435](https://arxiv.org/abs/2106.09435)（JPSRO）的引言与算法框图。
8. 回到本仓库对照打开 4 张正式结果图（`local_runs/figures/general_sum_*.png`），特别是 `general_sum_solver_weights_comparison.png`（同一双矩阵下 α-Rank 分散 vs CCE-LP 稀疏零遗憾）与 `general_sum_regret_audit.png`（外部探针遗憾验收），把理论与实测现象彻底打通。

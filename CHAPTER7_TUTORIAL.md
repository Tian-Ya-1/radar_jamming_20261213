# 第 7 章基础知识速成教程与学习资料汇总

> 本教程结合本仓库第 7 章代码（`src/radar_jamming_env/envs/single_radar_game_env.py` 与 `src/algorithms/game/`）编写，帮助快速理解**两人零和马尔可夫博弈、交替自博弈（Self-Play）、线性规划求纳什均衡、PPO-PSRO 以及可利用度（Exploitability）闭合审计**的核心原理与代码对应关系。

---

## 一、 核心基础知识（结合仓库代码）

### 1. 从单智能体 MDP 到“两人零和马尔可夫博弈”

在第 4/5 章中，雷达的行为模式是环境固定写死的；而在第 7 章的 `SingleRadarGameEnv`（`src/radar_jamming_env/envs/single_radar_game_env.py`）中，雷达也成为了一个主动决策的智能体：

- **同时决策**：每一步干扰机选择 10 维离散动作之一，雷达同时从 4 种抗干扰动作 `RADAR_ACTIONS` 中选 1 种：
  - `NORMAL`
  - `ANTI_SUPPRESSION`（抗压制）
  - `ANTI_DECEPTION`（抗欺骗）
  - `ANTI_COMPOSITE`（抗复合）
- **零和收益**：干扰机拿到环境奖励 $r_{\text{jammer}}$，雷达拿到严格相反的奖励：
  $$r_{\text{radar}} = -r_{\text{jammer}}$$
  一方多得分，另一方就等额失分。
- **循环克制关系（为什么需要博弈论）**：查看 `EFFECT_MULTIPLIERS`（`src/radar_jamming_env/models/game_interaction.py`）可以看到类似“石头-剪刀-布”的克制链：
  - 雷达使用 `ANTI_SUPPRESSION` 能把压制干扰效果压到 `0.60`，但面对欺骗/复合干扰时效果反而放大到 `1.10` / `1.05`；
  - 抗欺骗、抗复合同理，**不存在一个固定不变且能通吃所有干扰的纯策略**。

---

### 2. 第一阶段：最优响应（BR）与交替自博弈（Self-Play）

对应代码：`src/algorithms/game/selfplay.py`

1. **最优响应（Best Response, BR）**：把对手的策略完全冻结当成“环境的一部分”，我方问题就退化成普通的单智能体强化学习（第 7 章使用 PPO 求解），训出来的最优策略就是针对该对手的近似 BR。
2. **交替自博弈（Latest-vs-Latest Self-Play）**：按照 `CANONICAL_STAGE_SEEDS` 的顺序轮流当“靶子”：
   $$J_1 \text{ 打 } R_0 \;\rightarrow\; R_1 \text{ 打 } J_1 \;\rightarrow\; J_2 \text{ 打 } R_1 \;\rightarrow\; R_2 \text{ 打 } J_2 \;\rightarrow\; J_3 \text{ 打 } R_2 \;\rightarrow\; R_3 \text{ 打 } J_3$$
3. **Self-Play 的局限性（策略遗忘与循环震荡）**：由于存在循环克制，每次只针对**最新单一对手**训练，会导致新策略学会了克制 $R_2$，却遗忘了如何应对早期的 $R_0$ 或 $R_1$，容易被早期策略反杀。

---

### 3. 核心数学工具：经验博弈矩阵与线性规划（LP）求纳什均衡

对应代码：`src/algorithms/agents/zero_sum_game.py`（已同步至 `master_thesis` 分支第 7.4.1 节）

为了打破循环克制，双方需要采用**混合策略**（按概率分布随机选择策略池中的策略，使对手无法针对）。

1. **构建经验支付矩阵 $M$**：
   设干扰机与雷达策略种群分别为 $\Pi_J=\{\pi_J^1,\ldots,\pi_J^m\}$ 与 $\Pi_R=\{\pi_R^1,\ldots,\pi_R^n\}$。通过交叉对战（Cross-Play）评估得到经验收益矩阵 $M \in \mathbb{R}^{m \times n}$，其中 $M_{ij}=\mathbb{E}[G_J\mid\pi_J^i,\pi_R^j]$（零和条件下雷达侧收益矩阵为 $-M$）。
2. **理解“原问题与对偶”（零和博弈的直觉）**：
   - **原问题（干扰机视角，抬高地板）**：选混合策略 $p \in \Delta^m$，让自己的**保底收益 $v_{\mathrm{primal}}$ 越高越好（$\max$）**；
   - **对偶问题（雷达视角，压低天花板）**：选混合策略 $q \in \Delta^n$，把干扰机最高能拿到的**收益上限 $w_{\mathrm{dual}}$ 压得越低越好（$\min$）**。
   在零和博弈中，**求原问题的对偶，本质上就是在求对手的最优策略**。
3. **线性规划（LP）精确求解混合纳什均衡 $(p^*, q^*)$**：
   将极大极小问题 $\max_{p\in\Delta^m}\min_j (M^\top p)_j$ 与 $\min_{q\in\Delta^n}\max_i (Mq)_i$ 转化为一对互为对偶的线性规划（由 SciPy HiGHS 求解）：
   - **干扰机（行玩家）原问题**：
     $$\max_{p,\, v_{\mathrm{primal}}} \; v_{\mathrm{primal}} \quad \mathrm{s.t.} \quad M^\top p \ge v_{\mathrm{primal}}\mathbf{1}_n, \quad \mathbf{1}_m^\top p = 1, \quad p \ge \mathbf{0}_m$$
   - **雷达（列玩家）对偶问题**：
     $$\min_{q,\, w_{\mathrm{dual}}} \; w_{\mathrm{dual}} \quad \mathrm{s.t.} \quad M q \le w_{\mathrm{dual}}\mathbf{1}_m, \quad \mathbf{1}_n^\top q = 1, \quad q \ge \mathbf{0}_n$$
   - **极小极大定理与强对偶性**：最优时 $v_{\mathrm{primal}}^* = w_{\mathrm{dual}}^*$，即当前受限博弈唯一博弈值 $v = \frac{1}{2}(v_{\mathrm{primal}}^* + w_{\mathrm{dual}}^*)$，最优解 $(p^*, q^*)$ 即为混合策略纳什均衡。
4. **代码中的两项数值精度校验（对应 `lec009` P49–P50）**：
   - **强对偶间隙校验**：清洗极小浮点噪声并重新归一化概率分布后，检验 $|v_{\mathrm{primal}}^* - w_{\mathrm{dual}}^*| \le 10^{-8}$；
   - **纳什偏离残差校验**：验证任意单边改用纯策略都无法显著获利，即
     $$\max\bigl(0,\max_i (Mq^*)_i - v\bigr) \le 10^{-7},\qquad \max\bigl(0,v - \min_j (p^{*\top}M)_j\bigr) \le 10^{-7}.$$

---

### 4. 第二阶段：PPO-PSRO（种群响应空间预言机）

对应代码：`src/algorithms/game/psro.py`

PSRO（Policy-Space Response Oracles）的核心思想是：**不再只打“最新单一对手”，而是针对“历史所有强手组成的混合纳什均衡”训练新策略**，逐轮扩充策略池：

1. **初始化种群**：使用 Self-Play 产出的冻结策略（`J1..J3` 和 `R0..R3`）作为初始策略池。
2. **补全支付矩阵 & 求解纳什元策略**：调用 `solve_zero_sum_game` 计算当前策略池的纳什混合权重 $(p^*, q^*)$。
3. **训练新最优响应（Oracle）**：
   - 干扰机从零用 PPO 训练新策略 $J_{\text{new}}$，训练时**每回合按雷达元策略 $q^*$ 随机抽样一个雷达策略作为对手**；
   - 雷达同理，每回合按干扰机元策略 $p^*$ 随机抽样一个干扰机策略，用 PPO 训出 $R_{\text{new}}$。
4. **入池迭代**：将 $J_{\text{new}}$ 和 $R_{\text{new}}$ 加入双方种群，进入下一轮（正式实验共扩充 8 轮）。

---

### 5. 第三阶段：可利用度（Exploitability）与闭合审计

对应代码：`src/algorithms/game/psro_final_audit.py`

训练完 8 轮 PSRO 后，需要验证得到的混合策略 $(p^*, q^*)$ 是否真正接近纳什均衡，核心验收指标是**可利用度（Exploitability, $\varepsilon$）**：

- **直观含义**：把冻结的混合策略 $(p^*, q^*)$ 固定下来，允许外部使用全新的随机种子、从零专门训练一个“最擅长抓你漏洞的外部探针（Probe）”。如果探针也占不到多少便宜，说明策略已经足够接近纳什均衡。
- **定量定义**：
  - 干扰机侧可利用度：$\varepsilon_J = \max\bigl(0,\, V(J_{\text{probe}}, q^*) - v\bigr)$（外部最强干扰探针打雷达元策略 $q^*$ 比当前博弈值 $v$ 多赚多少）
  - 雷达侧可利用度：$\varepsilon_R = \max\bigl(0,\, v - V(p^*, R_{\text{probe}})\bigr)$（外部最强雷达探针打干扰机元策略 $p^*$ 把干扰机收益压低多少）
  - 总可利用度：$\varepsilon_{\text{total}} = \varepsilon_J + \varepsilon_R$（越接近 $0$ 越接近精确纳什均衡）
- **最终闭合审计**：使用隔离种子（`85999` / `86999`）训练外部探针 `J_PROBE_FINAL` 与 `R_PROBE_FINAL`，在全新 1000 回合测试区间检验是否满足闭合阈值：$\varepsilon_J, \varepsilon_R \le 0.15$ 且 $\varepsilon_{\text{total}} \le 0.20$。

---

### 推荐仓库阅读与调试顺序

所有第 7 章脚本默认配置为 `RUN_MODE = "smoke"`，几秒即可跑完调试日志：
1. `src/radar_jamming_env/models/game_interaction.py` + `src/radar_jamming_env/envs/single_radar_game_env.py`
2. `src/algorithms/agents/zero_sum_game.py`
3. `src/algorithms/game/selfplay.py` $\rightarrow$ `src/algorithms/game/psro.py` $\rightarrow$ `src/algorithms/game/psro_final_audit.py`

---

## 二、 网络优质教程与参考资料

### 1. 博弈论基础与线性规划求纳什均衡
- **《博弈论基础》课程讲义（中文 PDF）**：[lec009 博弈论.pdf](https://www.shaofengjiang.cn/networks-course/lec009%E5%8D%9A%E5%BC%88%E8%AE%BA.pdf)
  - **推荐页数范围**：基础概念看 **P14–P15、P20**；核心必看 **P28–P54**（混合策略 P28–P37，零和博弈线性规划与强对偶证明重点精读 **P38–P53**）；P55 之后（PPAD、不动点证明、进化稳定策略、网络流量博弈）可跳过。
- **矩阵对策求解理论博客（中文）**：[对策论——矩阵对策求解理论（三）](https://www.cnblogs.com/haohai9309/p/17132144.html)（以矩阵例子演示如何将混合纳什均衡转化为 LP）

### 2. Double Oracle 与 PSRO 核心论文及综述
- **PSRO 原论文（NeurIPS 2017，DeepMind）**：Marc Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning* — [arXiv:1711.00832](https://arxiv.org/abs/1711.00832)
  - 配套英文拆解笔记：[Medium: A Unified Game-Theoretic Approach to MARL](https://gema-parreno-piqueras.medium.com/a-unified-game-theoretic-approach-to-multi-agent-reinforcement-learning-4b291b786446)
- **PSRO 系统综述（IJCAI 2024）**：*Policy Space Response Oracles: A Survey* — [arXiv:2403.02227](https://arxiv.org/abs/2403.02227) / [IJCAI PDF](https://ijcai.org/proceedings/2024/0880.pdf)
- **名校 Double Oracle 讲义**：
  - MIT 6.S890: [Lecture 20: Double Oracle (PDF)](https://www.mit.edu/~gfarina/6S890_f23/lecture20.pdf)
  - CMU 15-888: [Lecture 13: Double Oracle-based methods (PDF)](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture13-Slides.pdf)
- **中文多智能体博弈综述（《自动化学报》2025）**：[基于多智能体强化学习的博弈综述](https://aas.net.cn/cn/article/doi/10.16383/j.aas.c240478?viewType=HTML)

### 3. 开源代码教程与视频
- **Google DeepMind OpenSpiel**：
  - GitHub 仓库：[google-deepmind/open_spiel](https://github.com/google-deepmind/open_spiel)（内置标准 PSRO、Double Oracle 与 Exploitability 实现）
  - 交互式 Colab 教程：[OpenSpielTutorial.ipynb](https://colab.research.google.com/github/deepmind/open_spiel/blob/master/open_spiel/colabs/OpenSpielTutorial.ipynb)
  - 作者入门幻灯片：[Introduction to OpenSpiel (Marc Lanctot)](https://mlanctot.info/open_spiel-tutorial-kuleuven-mar11-2020.pdf)
- **极简 Python 版 Double Oracle 示例**：[maggio-a/double-oracle](https://github.com/maggio-a/double-oracle)
- **中文视频讲解（B站）**：[多智能体马尔可夫博弈及纳什均衡求解](https://www.bilibili.com/video/BV1Fa411W7t2/)

---

## 三、 资料观看与学习顺序（按阶段推进）

建议按**“先视频建立直觉 $\rightarrow$ 再补博弈数学 $\rightarrow$ 跑通极简代码 $\rightarrow$ 最后精读论文与本仓库”**的顺序学习，总计约 2～3 天即可彻底打通第 7 章：

### 第 1 步：建立强化学习与马尔可夫博弈直觉（入门视频）
1. 先看 **B 站视频**：[多智能体马尔可夫博弈及纳什均衡求解](https://www.bilibili.com/video/BV1Fa411W7t2/)，快速理解“马尔可夫博弈 + 纳什均衡”的整体图像。
2. 若对单智能体 PPO（第 7 章每次训练最优响应的底层算法）还不熟，先补看 [《动手学强化学习》PPO 章节](https://hrl.boyuai.com/) 或 [《蘑菇书 EasyRL》](https://github.com/datawhalechina/easy-rl) 的第 13 章（AlphaStar 自博弈与种群思想）。

### 第 2 步：吃透零和博弈与线性规划（数学基础）
3. 精读 **《博弈论基础》讲义** [lec009 博弈论.pdf](https://www.shaofengjiang.cn/networks-course/lec009%E5%8D%9A%E5%BC%88%E8%AE%BA.pdf) 的 **P14–P15、P20** 与 **P28–P54**（核心是 **P38–P53** 的 LP 原对偶转化与极小极大定理，可配合 [矩阵对策求解理论（三）](https://www.cnblogs.com/haohai9309/p/17132144.html) 的数值例子）。
4. 对照阅读本仓库 `code` 分支的 `src/algorithms/agents/zero_sum_game.py`（L75–L142），把原问题 / 对偶问题公式、强对偶间隙校验与偏离残差校验逐行对应起来。

### 第 3 步：理解 Double Oracle 到 PSRO 的演进（代码 + 讲义）
5. 先跑一遍极简仓库 [maggio-a/double-oracle](https://github.com/maggio-a/double-oracle)（几十行纯矩阵代码，看懂“求均衡 $\rightarrow$ 找最优响应 $\rightarrow$ 扩充策略池”的循环）。
6. 结合 MIT [Lecture 20: Double Oracle](https://www.mit.edu/~gfarina/6S890_f23/lecture20.pdf)（或 CMU [Lecture 13](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture13-Slides.pdf)）理解为什么 Double Oracle 能收敛到纳什均衡。
7. 运行 DeepMind 的交互式笔记本 [OpenSpielTutorial.ipynb](https://colab.research.google.com/github/deepmind/open_spiel/blob/master/open_spiel/colabs/OpenSpielTutorial.ipynb)（配合幻灯片 [Introduction to OpenSpiel](https://mlanctot.info/open_spiel-tutorial-kuleuven-mar11-2020.pdf)），直观感受 Exploitability（可利用度）的计算。

### 第 4 步：精读核心论文并回到本仓库实战（写论文 / 做实验）
8. 读 **PSRO 原论文** [arXiv:1711.00832](https://arxiv.org/abs/1711.00832) 的前 3 节（可对照 [Medium 拆解笔记](https://gema-parreno-piqueras.medium.com/a-unified-game-theoretic-approach-to-multi-agent-reinforcement-learning-4b291b786446)），重点看它如何把 Self-Play 和 Double Oracle 统一。
9. 写论文综述/理论章节时，参考 **IJCAI 2024 PSRO 综述** [arXiv:2403.02227](https://arxiv.org/abs/2403.02227) 与中文综述 [《基于多智能体强化学习的博弈综述》](https://aas.net.cn/cn/article/doi/10.16383/j.aas.c240478?viewType=HTML) 的规范术语，并结合 `master_thesis` 分支第 7.4.1 节的受限元博弈 LP 形式。
10. 最后回到本仓库 `code` 分支，按 `selfplay.py` $\rightarrow$ `psro.py` $\rightarrow$ `psro_final_audit.py` 的顺序以 `RUN_MODE = "smoke"` 跑一遍日志，对照本文“第一部分”彻底串联。


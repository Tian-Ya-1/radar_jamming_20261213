<div align="right">

分类号：待填　　　　密级：公开

</div>

<div align="center">

# 学校名称待填

## 硕士学位论文

<br>

## 基于强化学习的雷达干扰决策技术研究

### Research on Radar Jamming Decision-Making Technology Based on Reinforcement Learning

<br>

| 项目 | 内容 |
| :--- | :--- |
| **作者姓名：** | 待填 |
| **学　　号：** | 待填 |
| **指导教师：** | 待填 |
| **学位类别：** | 待填 |
| **学科专业：** | 待填 |
| **研究方向：** | 雷达干扰决策与强化学习 |
| **所在学院：** | 学院名称待填 |

<br>

**2026年8月**

</div>

---

<a id="front-declaration-orig"></a>

# 学位论文原创性声明

本人郑重声明：所呈交的学位论文，是本人在指导教师指导下独立进行研究工作所取得的成果。除文中已经注明引用的内容外，本论文不包含任何他人已经发表或撰写过的研究成果，也不包含为获得其他教育机构的学位或证书而使用过的材料。对本文研究作出重要贡献的个人和集体，均已在文中以明确方式标明。本人完全意识到本声明的法律后果由本人承担。

<div align="right">

作者签名：＿＿＿＿＿＿＿＿＿＿　　日期：＿＿＿＿＿＿＿＿

</div>

---

<a id="front-declaration-auth"></a>

# 学位论文使用授权声明

本人完全了解学校关于保存、使用学位论文的有关规定，同意学校保留并向有关机构送交论文的纸质版和电子版，允许论文被查阅、借阅，并可以采用影印、缩印、数字化或其他复制手段保存和汇编本学位论文。涉密论文在解密后适用本授权声明。

<div align="right">

作者签名：＿＿＿＿＿＿＿＿　　指导教师签名：＿＿＿＿＿＿＿＿

日期：＿＿＿＿＿＿＿＿＿＿　　日期：＿＿＿＿＿＿＿＿

</div>

---

<a id="front-abstract-cn"></a>

# 摘　要

面向多功能雷达及自适应抗干扰条件下的动态电子对抗问题，本文开展基于强化学习的雷达干扰决策建模与方法研究。针对现有研究在状态描述、动作空间、奖励设计与实验条件等方面差异较大、不同算法结果难以直接比较的问题，构建了由完全可观测单干扰机决策、部分可观测单干扰机决策、双干扰机协同以及自适应雷达对抗组成的递进式研究框架，并在完全可观测与部分可观测两类信息条件下进一步考察离散动作与连续强度混合动作表示的影响。依据公开文献对雷达行为、干扰样式与资源约束等关键机制进行功能级抽象，并在一致的训练、验证与测试流程下完成全部对比实验。

首先，建立面向决策研究的紧凑型功能级合成仿真环境，将雷达工作过程抽象为搜索、截获、跟踪和高威胁四类功能状态，以雷达模式、归一化威胁、剩余干扰资源和时间构成核心状态。在威胁抑制、资源消耗和高威胁惩罚的基础上，引入成功终止奖励与逐步时间代价，使累计回报与任务成功及完成效率具有更一致的优化方向。训练、验证与最终测试使用相互独立且互不重叠的随机样本集合，以保证不同方法在统一条件下进行评价。

在单干扰机条件下，对时间感知Q-learning、DQN、PPO和LSTM-PPO进行比较。完全可观测条件下，DQN取得0.7356的平均回报和0.799的成功率，PPO分别为0.7073和0.853，二者平均回报差的95%配对自助置信区间包含0，而PPO具有更高的任务成功率、更短的任务过程和更低的资源消耗。部分可观测条件下，DQN与PPO的平均回报分别为0.7220和0.6854，二者平均回报差的95%置信区间同样包含0；PPO成功率达到0.860，高于DQN的0.779，同时具有更短的任务过程和更低的资源消耗。LSTM-PPO在本文设置的两类信息条件下均未表现出相对于PPO的总体回报优势。

在上述两类单干扰机信息条件下，进一步将三级离散干扰强度扩展为连续强度，比较离散PPO、Flat Hybrid-PPO和Hierarchical Hybrid-PPO。实验表明，增加连续强度自由度并不必然提高累计回报；层次化动作结构在两类信息条件下均显著优于扁平混合动作策略（完全可观测条件下平均回报分别为0.6810和0.6021，部分可观测条件下分别为0.6146和0.5559），并在完全可观测条件下大幅降低了动作回退次数。随后将决策主体扩展为两台分别维护资源状态的协同干扰机。在相同总初始资源预算下，MAPPO的平均回报和成功率分别为0.4608和0.849，高于QMIX的0.3476和0.712，并具有更短的任务过程和更低的资源消耗。MAPPO相对QMIX的平均回报差为0.1132，95%配对自助置信区间为$[0.0607,0.1632]$。

最后，将固定雷达环境扩展为单干扰机与单自适应雷达之间的严格零和马尔可夫博弈。雷达在常规、抗压制、抗欺骗和抗复合四类抗干扰动作之间进行选择，并采用归一化合成交互系数构造可控的非传递对抗关系。在该模型下，基于最新策略对抗的自博弈出现策略循环和历史遗忘。为提高有限策略空间的覆盖度，采用PPO-PSRO维护历史策略种群和经验收益矩阵，并按照预先设定的八轮扩充方案生成策略种群。扩充后受限博弈价值为0.2943，开发阶段近似外部可利用度估计为0.0800。随后固定策略种群，并采用放宽训练预算（100000步）的新双侧近似最佳响应和1000个独立测试回合进行闭环评估，得到干扰机侧近似外部可利用度估计0、雷达侧近似外部可利用度估计0.0354、总近似外部可利用度估计0.0354，均满足预先设定的接受阈值。

在此基础上，进一步将双干扰机CTDE协同与自适应雷达零和博弈统一，建立相同总初始资源预算$[0.78,1.0]$下的2v1双干扰机协同对抗自适应雷达零和马尔可夫博弈模型。干扰机团队采用CTDE框架下的MAPPO与独立局部动作掩码，雷达采用PPO执行集中式状态下的抗干扰决策，形成$100\times4$联合对抗结构。面对100维联合干扰动作空间，在统一75000步训练与800回合经验矩阵评估预算下开展十二轮MAPPO-PSRO单次扩充，最终形成8×8混合纳什支撑集，受限博弈价值为0.2555。固定策略种群后经100000步外部探针和1000个独立测试回合一次性闭环审计，得到干扰机侧、雷达侧和总近似外部可利用度估计分别为0.0147、0和0.0147，直接通过闭合检验；同时在等总初始资源下取得0.2903的纳什平均回报（较1v1提升28.5%）和75.9%的干扰成功率（较1v1提升11.7个百分点），任务平均长度缩短至27.43步、总资源消耗降至0.4817，并自然涌现出9.02%的异构干扰协同与12.39%的单机错峰分工。

最后，将对抗场景进一步拓展至2v2双干扰机对抗双组网自适应雷达的团队零和马尔可夫博弈。蓝方在19维显式目标分配离散动作空间上按目标数等比配给初始资源$[1.56,2.0]$，红方两部雷达在$4\times4$协同ECCM动作空间下引入同伴数据链引导与并集防空威胁判据，双方均采用CTDE MAPPO开展十二轮双侧MAPPO-PSRO扩充，形成$15\times16$种群与$6\times6$混合纳什支撑集（受限博弈价值-0.6038）。经100000步新鲜双侧探针与1000个独立测试回合闭环审计，测得蓝方侧、红方侧及总近似外部可利用度估计分别为0、0.1137和0.1137，一次通过闭合检验；均衡行为中蓝方自发转向分兵双压制（14.00%）与单机牵制（11.36%），红方涌现出58.53%的异构ECCM协同分工与平台角色分化，定量揭示了强组网防空体制下的显著防御不对称性。

综上，本文形成了从功能级环境建模、完全与部分可观测单干扰机决策、动作表示比较、多干扰机协同、单机博弈、2v1双机协同博弈到2v2组网雷达团队博弈的统一研究脉络。实验结果表明，对雷达干扰强化学习方法进行有效比较，不仅需要考察算法结构，还需统一状态信息边界、奖励目标、动作表示、多智能体协同机制与对手组网适应机制。

**关键词：**雷达干扰决策；强化学习；马尔可夫决策过程；部分可观测马尔可夫决策过程；近端策略优化；多智能体强化学习；组网雷达；马尔可夫博弈；MAPPO-PSRO

---

<a id="front-abstract-en"></a>

# ABSTRACT

This thesis investigates reinforcement-learning-based radar jamming decision-making in dynamic multifunction-radar environments with adaptive countermeasures. To improve the comparability of different learning methods, a progressive framework is developed that covers fully observable single-jammer decision-making, partially observable single-jammer decision-making, cooperative two-jammer decision-making, 1v1 adversarial learning against an adaptive radar, 2v1 cooperative two-jammer versus adaptive-radar zero-sum Markov games, and 2v2 cooperative team-versus-team games against networked adaptive radars. Within the two single-jammer information settings, the study further compares discrete actions with mixed-action formulations using continuous jamming intensity. The principal radar behaviors, jamming actions, and resource constraints are abstracted at the functional decision level with reference to publicly available literature, and all comparative experiments are conducted under consistent training, validation, and testing procedures.

A compact functional-level synthetic environment is first constructed. Radar operation is represented by four functional modes—SEARCH, ACQUIRE, TRACK, and HIGH_THREAT—and the core state consists of radar mode, normalized threat, remaining jamming resource, and time. A success-terminal bonus and a small per-step time cost are introduced in addition to threat reduction, resource cost, and high-threat penalty so that cumulative return is more closely aligned with task success and completion efficiency. Training, validation, and final testing use mutually independent and non-overlapping random sample sets to support comparison under consistent conditions.

Single-jammer experiments compare time-aware Q-learning, DQN, PPO, and LSTM-PPO. In the fully observable setting, DQN achieves a mean return of 0.7356 and a success rate of 0.799, while PPO obtains 0.7073 and 0.853. The 95% paired-bootstrap confidence interval for their mean-return difference includes zero, whereas PPO achieves a higher success rate together with shorter task duration and lower resource consumption. Under partial observability, DQN and PPO obtain mean returns of 0.7220 and 0.6854, respectively, and their mean-return difference is again not separated at the 95% paired-bootstrap level. PPO nevertheless achieves a success rate of 0.860, compared with 0.779 for DQN, together with shorter task duration and lower resource consumption. LSTM-PPO does not achieve a higher overall return than PPO under either information setting considered in this thesis.

Within both single-jammer information settings, the three-level discrete jamming intensity is further extended to continuous intensity, and discrete PPO is compared with Flat Hybrid-PPO and Hierarchical Hybrid-PPO. The results show that additional continuous-intensity freedom does not necessarily improve cumulative return; however, Hierarchical Hybrid-PPO significantly outperforms Flat Hybrid-PPO under both information settings (mean returns of 0.6810 vs. 0.6021 in MDP and 0.6146 vs. 0.5559 in POMDP) and substantially reduces action fallbacks in the fully observable setting. The decision problem is then extended to two cooperative jammers that maintain separate resource states under the same total initial resource budget. In this setting, MAPPO achieves a mean return of 0.4608 and a success rate of 0.849, compared with 0.3476 and 0.712 for QMIX, while also producing shorter task duration and lower resource consumption. The MAPPO-minus-QMIX mean-return difference is 0.1132, with a 95% paired-bootstrap confidence interval of $[0.0607,0.1632]$.

Furthermore, the fixed-radar formulation is extended to a strict zero-sum Markov game between one jammer and one adaptive radar. The radar selects among NORMAL, anti-suppression, anti-deception, and anti-composite countermeasures, while normalized synthetic interaction coefficients are used to construct a controllable non-transitive adversarial relation. Self-play against the latest policy exhibits policy cycling and historical forgetting in this setting. PPO-PSRO is therefore used to maintain historical policy populations and an empirical payoff matrix, with eight population-expansion rounds specified in advance. The resulting restricted-game value is 0.2943, and the development-stage finite-budget approximate external exploitability estimate is 0.0800. The policy population is then fixed and evaluated using fresh approximate best responses trained with an expanded 100,000-step budget on both sides over 1000 independent test episodes. The resulting jammer-side, radar-side, and total finite-budget approximate external exploitability estimates are 0, 0.0354, and 0.0354, respectively, all within the pre-specified acceptance thresholds.

Cooperative multi-jammer control and adaptive-radar zero-sum game learning are next unified into a 2v1 cooperative zero-sum Markov game under the same total initial resource budget $[0.78,1.0]$. The two-jammer team adopts CTDE MAPPO over a 100-dimensional joint discrete action space against a PPO-controlled adaptive radar. Under a unified 75,000-step training budget and 800-episode empirical payoff matrix evaluation, twelve single-pass MAPPO-PSRO expansion rounds yield an $8\times8$ mixed Nash support with a restricted-game value of 0.2555. In the one-shot 100,000-step external probe audit over 1000 independent episodes, the jammer-side, radar-side, and total approximate external exploitability estimates reach 0.0147, 0, and 0.0147, respectively, passing closure directly. Under the equal total resource constraint, the 2v1 Nash mixture achieves a mean return of 0.2903 (+28.5% over 1v1 PPO-PSRO) and a success rate of 0.759 (+11.7 percentage points), reduces mean episode length to 27.43 steps and resource usage to 0.4817, and exhibits emergent division of labor with 9.02% heterogeneous concurrent jamming and 12.39% staggered single-jammer activation.

Finally, the adversarial framework is extended to a 2v2 team zero-sum Markov game between two cooperative jammers and two networked adaptive radars. Each jammer chooses from 19 discrete actions encoding explicit target allocation with proportionally scaled total initial resources $[1.56,2.0]$, while the two networked radars coordinate over a $4\times4$ joint ECCM space with inter-radar cueing and a union-threat termination criterion. Dual-sided CTDE MAPPO-PSRO over twelve expansion rounds yields a $15\times16$ population with a $6\times6$ mixed Nash support (restricted-game value -0.6038). The one-shot 100,000-step external probe audit over 1000 independent episodes obtains jammer-side, radar-side, and total approximate external exploitability estimates of 0, 0.1137, and 0.1137, passing closure on the first run. Under equilibrium, the jammer team shifts to split-target suppression (14.00%) and single-platform screening (11.36%), whereas the networked radars exhibit 58.53% heterogeneous ECCM coordination and distinct role specialization, quantitatively demonstrating the strong defensive asymmetry induced by networked air-defense coupling.

Overall, this thesis establishes a unified research framework spanning functional environment modeling, fully and partially observable single-jammer decision-making, action-representation comparison, multi-agent cooperation, 1v1 and 2v1 adaptive-opponent games, and 2v2 networked-radar team game learning. The results indicate that meaningful comparison of radar-jamming reinforcement-learning methods depends not only on algorithmic structure, but also on the information boundary, reward objective, action representation, multi-agent coordination, and networked opponent adaptation mechanism.

**Keywords:** radar jamming decision-making; reinforcement learning; Markov decision process; partially observable Markov decision process; proximal policy optimization; multi-agent reinforcement learning; networked radar; Markov game; MAPPO-PSRO

---

<a id="front-toc"></a>

# 目　录

- [学位论文原创性声明](#front-declaration-orig)
- [学位论文使用授权声明](#front-declaration-auth)
- [摘要](#front-abstract-cn)
- [ABSTRACT](#front-abstract-en)
- [插图目录](#front-lof)
- [表格目录](#front-lot)
- [主要符号与缩略语](#front-symbols)
- [第1章 绪论](#chap-1)
  - [1.1 研究背景与意义](#sec-1-1)
  - [1.2 雷达干扰决策问题的主要技术特征](#sec-1-2)
    - [1.2.1 状态演化具有任务驱动和随机性](#subsec-1-2-1)
    - [1.2.2 真实状态与可获得观测并不等价](#subsec-1-2-2)
    - [1.2.3 动作与资源约束存在长期耦合](#subsec-1-2-3)
    - [1.2.4 对手适应使环境呈现非平稳性](#subsec-1-2-4)
  - [1.3 国外研究现状](#sec-1-3)
    - [1.3.1 多功能雷达行为建模与认知决策基础](#subsec-1-3-1)
    - [1.3.2 不确定状态、博弈与部分可观测决策](#subsec-1-3-2)
    - [1.3.3 深度强化学习与复杂动作优化](#subsec-1-3-3)
    - [1.3.4 多智能体、鲁棒学习与工程化趋势](#subsec-1-3-4)
  - [1.4 国内研究现状](#sec-1-4)
    - [1.4.1 从规则决策到Q-learning与深度价值学习](#subsec-1-4-1)
    - [1.4.2 POMDP、策略优化与时序信息利用](#subsec-1-4-2)
    - [1.4.3 资源联合优化、协同干扰与多智能体决策](#subsec-1-4-3)
    - [1.4.4 效果评估、系统实现与工程转化](#subsec-1-4-4)
  - [1.5 国内外研究综合评述](#sec-1-5)
  - [1.6 本文研究内容与技术路线](#sec-1-6)
  - [1.7 本文主要工作与创新点](#sec-1-7)
  - [1.8 论文组织结构](#sec-1-8)
  - [1.9 本章小结](#sec-1-9)
- [第2章 雷达干扰决策建模与强化学习理论基础](#chap-2)
  - [2.1 引言](#sec-2-1)
  - [2.2 雷达干扰序贯决策要素](#sec-2-2)
  - [2.3 马尔可夫决策过程](#sec-2-3)
    - [2.3.1 马尔可夫性质与MDP五元组](#subsec-2-3-1)
    - [2.3.2 回报、价值函数与Bellman方程](#subsec-2-3-2)
    - [2.3.3 雷达干扰问题的MDP映射](#subsec-2-3-3)
  - [2.4 从MDP扩展到POMDP](#sec-2-4)
    - [2.4.1 完全可观测假设的局限](#subsec-2-4-1)
    - [2.4.2 POMDP形式化描述](#subsec-2-4-2)
    - [2.4.3 信念状态与贝叶斯更新](#subsec-2-4-3)
    - [2.4.4 历史信息与时序策略](#subsec-2-4-4)
    - [2.4.5 本文MDP与POMDP实验的关系](#subsec-2-4-5)
  - [2.5 Q-learning算法](#sec-2-5)
  - [2.6 DQN算法](#sec-2-6)
  - [2.7 Actor–Critic与PPO算法](#sec-2-7)
  - [2.8 LSTM-PPO时序策略](#sec-2-8)
  - [2.9 多智能体CTDE、QMIX与MAPPO](#sec-2-9)
    - [2.9.1 QMIX值分解](#subsec-2-9-1)
    - [2.9.2 MAPPO集中式Critic](#subsec-2-9-2)
  - [2.10 算法关系与比较原则](#sec-2-10)
  - [2.11 本章小结](#sec-2-11)
- [第3章 雷达干扰决策仿真环境设计](#chap-3)
  - [3.1 引言](#sec-3-1)
  - [3.2 总体状态与简化原则](#sec-3-2)
  - [3.3 雷达功能状态与随机转移](#sec-3-3)
  - [3.4 干扰动作、效能与资源模型](#sec-3-4)
    - [3.4.1 统一离散动作空间](#subsec-3-4-1)
    - [3.4.2 模式–样式效能](#subsec-3-4-2)
    - [3.4.3 资源消耗与动作可执行性](#subsec-3-4-3)
  - [3.5 奖励函数与终止条件](#sec-3-5)
    - [3.5.1 任务目标对齐奖励](#subsec-3-5-1)
    - [3.5.2 终止条件](#subsec-3-5-2)
  - [3.6 完全可观测与部分可观测条件](#sec-3-6)
  - [3.7 实验样本划分与可复现性](#sec-3-7)
  - [3.8 本章小结](#sec-3-8)
- [第4章 完全可观测条件下的强化学习干扰决策方法研究](#chap-4)
  - [4.1 引言](#sec-4-1)
  - [4.2 实验设置](#sec-4-2)
    - [4.2.1 训练、验证与独立测试](#subsec-4-2-1)
    - [4.2.2 算法配置与模型选择](#subsec-4-2-2)
  - [4.3 基础算法的训练与验证过程](#sec-4-3)
  - [4.4 评价指标与统计方法](#sec-4-4)
  - [4.5 完全可观测条件下的基础算法测试结果](#sec-4-5)
  - [4.6 关键算法差异分析](#sec-4-6)
    - [4.6.1 DQN与PPO](#subsec-4-6-1)
    - [4.6.2 PPO与LSTM-PPO](#subsec-4-6-2)
    - [4.6.3 Q-learning基线](#subsec-4-6-3)
  - [4.7 完全可观测条件下的混合动作扩展](#sec-4-7)
    - [4.7.1 混合动作建模](#subsec-4-7-1)
    - [4.7.2 模型选择与训练过程](#subsec-4-7-2)
    - [4.7.3 最终测试结果与分析](#subsec-4-7-3)
  - [4.8 本章小结](#sec-4-8)
- [第5章 部分可观测条件下的深度强化学习干扰决策研究](#chap-5)
  - [5.1 引言](#sec-5-1)
  - [5.2 观测模型与实验设置](#sec-5-2)
  - [5.3 基础算法的训练与验证过程](#sec-5-3)
  - [5.4 部分可观测条件下的基础算法测试结果](#sec-5-4)
  - [5.5 算法差异分析](#sec-5-5)
    - [5.5.1 DQN与PPO](#subsec-5-5-1)
    - [5.5.2 PPO与LSTM-PPO](#subsec-5-5-2)
  - [5.6 完全可观测与部分可观测条件的描述性比较](#sec-5-6)
  - [5.7 时序记忆的作用边界](#sec-5-7)
  - [5.8 部分可观测条件下的混合动作扩展](#sec-5-8)
    - [5.8.1 模型设置与训练过程](#subsec-5-8-1)
    - [5.8.2 最终测试结果与分析](#subsec-5-8-2)
  - [5.9 混合动作在两类信息条件下的比较](#sec-5-9)
  - [5.10 本章小结](#sec-5-10)
- [第6章 双干扰机协同强化学习干扰决策方法研究](#chap-6)
  - [6.1 引言](#sec-6-1)
  - [6.2 双干扰机协同决策建模](#sec-6-2)
    - [6.2.1 状态、局部观测与资源预算](#subsec-6-2-1)
    - [6.2.2 共享团队奖励](#subsec-6-2-2)
  - [6.3 QMIX与MAPPO协同决策方法](#sec-6-3)
  - [6.4 训练与验证过程](#sec-6-4)
  - [6.5 最终测试结果与分析](#sec-6-5)
  - [6.6 本章小结](#sec-6-6)
- [第7章 面向自适应雷达的零和博弈强化学习方法](#chap-7)
  - [7.1 引言](#sec-7-1)
  - [7.2 零和马尔可夫博弈建模](#sec-7-2)
    - [7.2.1 状态、动作与联合决策](#subsec-7-2-1)
    - [7.2.2 干扰–抗干扰交互](#subsec-7-2-2)
    - [7.2.3 严格零和奖励](#subsec-7-2-3)
  - [7.3 基于最新对手的自博弈与策略循环](#sec-7-3)
    - [7.3.1 自博弈交替训练](#subsec-7-3-1)
    - [7.3.2 历史策略交叉对局](#subsec-7-3-2)
  - [7.4 八轮PPO-PSRO策略种群扩充](#sec-7-4)
    - [7.4.1 经验博弈与受限纳什混合策略](#subsec-7-4-1)
    - [7.4.2 受限博弈结果与开发阶段外部响应评估](#subsec-7-4-2)
  - [7.5 固定策略种群与独立闭环评估](#sec-7-5)
  - [7.6 结果讨论](#sec-7-6)
  - [7.7 本章小结](#sec-7-7)
- [第8章 双干扰机协同对抗自适应雷达的零和博弈方法](#chap-8)
  - [8.1 引言](#sec-8-1)
  - [8.2 2v1零和马尔可夫博弈建模](#sec-8-2)
    - [8.2.1 联合状态、分散观测与总资源约束](#subsec-8-2-1)
    - [8.2.2 抗干扰交互与双机效能融合](#subsec-8-2-2)
    - [8.2.3 零和奖励与样本区间划分](#subsec-8-2-3)
  - [8.3 2v1交替自博弈与策略循环](#sec-8-3)
    - [8.3.1 MAPPO与PPO交替训练](#subsec-8-3-1)
    - [8.3.2 历史策略交叉对局](#subsec-8-3-2)
  - [8.4 十二轮MAPPO-PSRO策略种群扩充](#sec-8-4)
    - [8.4.1 经验支付矩阵与受限纳什均衡](#subsec-8-4-1)
    - [8.4.2 十二轮演化过程与开发阶段探针评估](#subsec-8-4-2)
  - [8.5 独立闭环审计、协同分工涌现与1v1对比](#sec-8-5)
    - [8.5.1 100k步外部探针一次性闭环审计](#subsec-8-5-1)
    - [8.5.2 纳什均衡下的双机协同模式与分工涌现](#subsec-8-5-2)
    - [8.5.3 等总初始资源下2v1与1v1的对比分析](#subsec-8-5-3)
  - [8.6 本章小结](#sec-8-6)
- [第9章 双干扰机对抗双组网自适应雷达的团队零和博弈方法](#chap-9)
  - [9.1 引言](#sec-9-1)
  - [9.2 2v2组网雷达零和马尔可夫博弈建模](#sec-9-2)
    - [9.2.1 显式目标分配、双侧CTDE架构与资源配给](#subsec-9-2-1)
    - [9.2.2 集火并集融合、组网数据链引导与并集威胁判据](#subsec-9-2-2)
    - [9.2.3 零和奖励归一化与2v2专属样本分区](#subsec-9-2-3)
  - [9.3 2v2交替自博弈与策略循环](#sec-9-3)
    - [9.3.1 双侧CTDE MAPPO交替训练](#subsec-9-3-1)
    - [9.3.2 历史策略交叉对局](#subsec-9-3-2)
  - [9.4 十二轮双侧CTDE MAPPO-PSRO策略种群扩充](#sec-9-4)
    - [9.4.1 经验支付矩阵与双侧BR选型](#subsec-9-4-1)
    - [9.4.2 十二轮演化过程与最终15×16受限纳什均衡](#subsec-9-4-2)
  - [9.5 独立闭环审计、双边战术涌现与非对称机理分析](#sec-9-5)
    - [9.5.1 100k步外部探针一次性闭环审计](#subsec-9-5-1)
    - [9.5.2 2v2纳什均衡下的双边战术协同涌现](#subsec-9-5-2)
    - [9.5.3 1v1、2v1与2v2跨架构对比及强组网防御不对称性讨论](#subsec-9-5-3)
  - [9.6 本章小结](#sec-9-6)
- [第10章 面向非零和对抗的一般和博弈与元求解器方法研究](#chap-10)
  - [10.1 引言](#sec-10-1)
  - [10.2 1v1一般和雷达对抗马尔可夫博弈建模](#sec-10-2)
    - [10.2.1 红蓝回报解耦与红方LPI暴露代价机制](#sec-10-2-1)
  - [10.3 三大一般和元博弈求解器原理与实现](#sec-10-3)
  - [10.4 八轮一般和PPO-PSRO与独立外部遗憾审计](#sec-10-4)
  - [10.5 行为涌现与求解器机理分析](#sec-10-5)
  - [10.6 本章小结](#sec-10-6)
- [第11章 双边底牌隔离的不完全信息一般和博弈（POSG）方法研究](#chap-11)
  - [11.1 引言](#sec-11-1)
  - [11.2 双边底牌隔离POSG建模与极简非对称LSTM-PPO](#sec-11-2)
    - [11.2.1 零新增变量的原生双边视野隔离](#sec-11-2-1)
    - [11.2.2 极简非对称Actor-Critic LSTM-PPO架构](#sec-11-2-2)
  - [11.3 POSG CCE-LP PSRO公平对照与跨家族互打结果](#sec-11-3)
  - [11.4 非对称记忆价值与实验机理分析](#sec-11-4)
  - [11.5 本章小结](#sec-11-5)
- [第12章 一般和雷达对抗主从博弈（Stackelberg Game）方法研究](#chap-12)
  - [12.1 引言](#sec-12-1)
  - [12.2 强主从均衡（SSE）与Multiple-LP精确求解算法](#sec-12-2)
  - [12.3 Stackelberg PPO-PSRO与承诺稳健性独立审计](#sec-12-3)
  - [12.4 先手承诺红利与稳健性机理分析](#sec-12-4)
  - [12.5 本章小结](#sec-12-5)
- [第13章 总结与展望](#chap-13)
  - [13.1 全文工作总结](#sec-13-1)
  - [13.2 主要结论](#sec-13-2)
  - [13.3 不足与展望](#sec-13-3)
- [参考文献](#back-references)
- [攻读学位期间取得的研究成果](#back-achievements)
- [致谢](#back-acknowledgements)

---

<a id="front-lof"></a>

# 插图目录

- [图 4.1　完全可观测条件下三种深度强化学习方法的训练回报曲线](#fig-4-1)
- [图 4.2　完全可观测条件下三种深度强化学习方法的验证回报曲线](#fig-4-2)
- [图 4.3　完全可观测条件下两种混合动作PPO的训练回报曲线](#fig-4-3)
- [图 5.1　部分可观测条件下三种深度强化学习方法的训练回报曲线](#fig-5-1)
- [图 5.2　部分可观测条件下三种深度强化学习方法的验证回报曲线](#fig-5-2)
- [图 5.3　部分可观测条件下两种混合动作PPO的训练回报曲线](#fig-5-3)
- [图 6.1　双干扰机QMIX的训练回报曲线](#fig-6-1)
- [图 6.2　双干扰机MAPPO的训练优化诊断](#fig-6-2)
- [图 6.3　QMIX与MAPPO的验证回报曲线](#fig-6-3)
- [图 6.4　双干扰机条件下的最终平均回报比较](#fig-6-4)
- [图 6.5　双干扰机条件下的最终成功率比较](#fig-6-5)
- [图 7.1　自博弈各阶段入选模型检查点及学习方验证回报](#fig-7-1)
- [图 7.2　自博弈阶段历史策略交叉对局的干扰机平均回报](#fig-7-2)
- [图 7.3　八轮PPO-PSRO双侧近似最佳响应的模型选择结果](#fig-7-3)
- [图 7.4　八轮PPO-PSRO扩充过程中的受限博弈价值与近似可利用度趋势](#fig-7-4)
- [图 7.5　八轮PPO-PSRO最终策略种群交叉收益矩阵](#fig-7-5)
- [图 7.6　固定策略种群的独立近似外部可利用度估计结果](#fig-7-6)
- [图 8.1　2v1交替自博弈各阶段入选模型检查点及验证回报](#fig-8-1)
- [图 8.2　2v1交替自博弈历史策略交叉对局的干扰机团队平均回报](#fig-8-2)
- [图 8.3　十二轮MAPPO-PSRO双侧近似最佳响应的模型选择结果](#fig-8-3)
- [图 8.4　十二轮MAPPO-PSRO受限博弈价值与支撑集规模演化趋势](#fig-8-4)
- [图 8.5　十二轮MAPPO-PSRO最终15×16策略种群交叉收益矩阵](#fig-8-5)
- [图 8.6　十二轮MAPPO-PSRO可利用度演化与最终独立闭环审计结果](#fig-8-6)
- [图 8.7　2v1纳什均衡下的双机联合干扰样式热力图与协同分工统计](#fig-8-7)
- [图 8.8　等总初始资源下1v1 PPO-PSRO与2v1 MAPPO-PSRO性能对比](#fig-8-8)
- [图 9.1　2v2交替自博弈各阶段入选模型检查点及验证回报](#fig-9-1)
- [图 9.2　2v2交替自博弈历史策略交叉对局的干扰机团队平均回报](#fig-9-2)
- [图 9.3　十二轮2v2 MAPPO-PSRO双侧近似最佳响应的模型选择结果](#fig-9-3)
- [图 9.4　十二轮2v2 MAPPO-PSRO受限博弈价值与支撑集规模演化趋势](#fig-9-4)
- [图 9.5　十二轮2v2 MAPPO-PSRO最终15×16策略种群交叉收益矩阵](#fig-9-5)
- [图 9.6　十二轮2v2 MAPPO-PSRO可利用度演化与最终独立闭环审计结果](#fig-9-6)
- [图 9.7　2v2纳什均衡下蓝方战术分工、红方组网ECCM协同与联合干扰样式统计](#fig-9-7)
- [图 9.8　1v1、2v1与2v2三代零和博弈架构最终独立审计性能对比](#fig-9-8)
- [图 10.1　一般和博弈最终9×10策略种群双支付矩阵与社会福利热力图](#fig-10-1)
- [图 10.2　同一双矩阵下三大一般和元求解器边际策略权重分布对比](#fig-10-2)
- [图 10.3　八轮一般和PPO-PSRO期望收益、社会总福利与雷达`NORMAL`隐蔽节能占比演化轨迹](#fig-10-3)
- [图 10.4　一般和博弈独立外部探针遗憾审计结果](#fig-10-4)
- [图 11.1　POSG环境下Asymmetric-LSTM最终9×10双支付矩阵与社会福利热力图](#fig-11-1)
- [图 11.2　POSG环境下Asymmetric-LSTM与MLP的CCE-LP PSRO演化轨迹对比](#fig-11-2)
- [图 11.3　POSG环境下Asymmetric-LSTM与MLP独立审计、外部遗憾与跨家族正面互打对比](#fig-11-3)
- [图 12.1　红方先手主从博弈最终9×10双支付矩阵与SSE承诺分布](#fig-12-1)
- [图 12.2　同一双矩阵下同时博弈与主从博弈横向对比及先手承诺红利](#fig-12-2)
- [图 12.3　双边先手Stackelberg PPO-PSRO演化轨迹与1000回合承诺稳健性审计](#fig-12-3)

---

<a id="front-lot"></a>

# 表格目录

- [表 1.1　雷达干扰决策主要研究路线及其比较关注点](#tab-1-1)
- [表 3.1　雷达干扰决策环境主要设计环节及文献依据](#tab-3-1)
- [表 3.2　雷达功能状态与归一化威胁基准](#tab-3-2)
- [表 3.3　基础实验采用的离散干扰动作](#tab-3-3)
- [表 3.4　干扰样式–雷达模式归一化效能先验](#tab-3-4)
- [表 3.5　完全可观测与部分可观测场景的主要差异](#tab-3-5)
- [表 4.1　完全可观测条件下四种算法的实验设置](#tab-4-1)
- [表 4.2　完全可观测条件下基础算法的模型选择结果](#tab-4-2)
- [表 4.3　完全可观测条件下四种基础算法的最终测试结果](#tab-4-3)
- [表 4.4　完全可观测条件下PPO与混合动作策略的模型选择结果](#tab-4-4)
- [表 4.5　完全可观测条件下PPO与混合动作策略的最终测试结果](#tab-4-5)
- [表 5.1　部分可观测条件下三种深度强化学习算法的实验设置](#tab-5-1)
- [表 5.2　部分可观测条件下三种基础算法的模型选择结果](#tab-5-2)
- [表 5.3　部分可观测条件下三种深度强化学习算法的最终测试结果](#tab-5-3)
- [表 5.4　三种深度强化学习算法在两类信息条件下的实验结果比较](#tab-5-4)
- [表 5.5　部分可观测条件下PPO与混合动作策略的模型选择结果](#tab-5-5)
- [表 5.6　部分可观测条件下PPO与混合动作策略的最终测试结果](#tab-5-6)
- [表 6.1　双干扰机QMIX与MAPPO的最终测试结果](#tab-6-1)
- [表 7.1　干扰类型与雷达ECCM的归一化交互系数](#tab-7-1)
- [表 7.2　自博弈各阶段的模型选择结果](#tab-7-2)
- [表 7.3　八轮PPO-PSRO的近似外部可利用度估计结果](#tab-7-3)
- [表 8.1　2v1交替自博弈各阶段的模型选择结果](#tab-8-1)
- [表 8.2　十二轮MAPPO-PSRO的近似外部可利用度估计结果](#tab-8-2)
- [表 8.3　等总初始资源下2v1 MAPPO-PSRO与1v1 PPO-PSRO最终审计对比](#tab-8-3)
- [表 9.1　2v2交替自博弈各阶段的模型选择结果](#tab-9-1)
- [表 9.2　十二轮2v2 MAPPO-PSRO的近似外部可利用度估计结果](#tab-9-2)
- [表 9.3　1v1、2v1与2v2三代零和博弈架构1000回合最终独立闭环审计对比](#tab-9-3)
- [表 10.1　1v1一般和博弈（`alpha_rank` vs `cce_lp`）1000回合独立闭环审计对比](#tab-10-1)
- [表 10.2　同一最终双矩阵（`alpha_rank` 9×10种群）上三大元求解器横向对比](#tab-10-2)
- [表 11.1　POSG环境下 `Asymmetric-LSTM` 与无记忆 `MLP` 1000回合独立审计对比](#tab-11-1)
- [表 11.2　1000回合跨家族正面互打（`Asymmetric-LSTM` vs `MLP`）核心结果](#tab-11-2)
- [表 12.1　双边先手主从博弈（`radar_leader` vs `jammer_leader`）1000回合承诺稳健性审计对比](#tab-12-1)
- [表 12.2　同一最终双矩阵上五类博弈求解器横向对比与先手承诺红利](#tab-12-2)

---

<a id="front-symbols"></a>

# 主要符号与缩略语

| 符号或缩略语 | 含义 |
| :--- | :--- |
| $\mathcal{S}$ | 环境状态空间（state space） |
| $\mathcal{O}$ | 智能体观测空间（observation space） |
| $\mathcal{A}$ | 干扰动作空间（action space） |
| $x_t$ | 时刻 $t$ 的环境内部状态，包含雷达模式、威胁、资源和时间 |
| $o_t$ | 时刻 $t$ 的策略可用观测 |
| $m_t$ | 时刻 $t$ 的雷达功能模式 |
| $T_t$ | 时刻 $t$ 的归一化雷达威胁 |
| $R_t$ | 时刻 $t$ 的归一化剩余干扰资源 |
| $\tau_t$ | 归一化决策时间 |
| $\boldsymbol b_t$ | POMDP 中的雷达模式置信向量 |
| $a_t$ | 时刻 $t$ 的干扰动作 |
| $r_t$ | 时刻 $t$ 的即时奖励 |
| $\gamma$ | 折扣因子 |
| $\alpha$ | 学习率 |
| $\pi_\theta$ | 参数为 $\theta$ 的策略 |
| $Q(s,a)$ | 状态–动作价值函数 |
| $V(s)$ | 状态价值函数 |
| $A(s,a)$ | 优势函数 |
| $P(s'\mid s,a)$ | 状态转移概率 |
| $Z(o\mid s)$ | POMDP 观测概率模型 |
| $\epsilon$ | $\epsilon$-greedy 探索概率或 PPO 裁剪阈值，具体含义由上下文确定 |
| MFR | 多功能雷达（Multifunction Radar） |
| RL | 强化学习（Reinforcement Learning） |
| DRL | 深度强化学习（Deep Reinforcement Learning） |
| MDP | 马尔可夫决策过程（Markov Decision Process） |
| POMDP | 部分可观测马尔可夫决策过程（Partially Observable Markov Decision Process） |
| Q-learning | 基于时序差分的表格型离策略价值学习算法 |
| DQN | 深度 Q 网络（Deep Q-Network） |
| PPO | 近端策略优化（Proximal Policy Optimization） |
| GAE | 广义优势估计（Generalized Advantage Estimation） |
| LSTM | 长短期记忆网络（Long Short-Term Memory） |
| MLP | 多层感知机（Multilayer Perceptron） |
| JSR | 干扰信号功率与雷达信号功率之比（Jamming-to-Signal Ratio） |
| SNR | 信噪比（Signal-to-Noise Ratio） |

---

<a id="chap-1"></a>

# 第1章 绪论

<a id="sec-1-1"></a>

## 1.1 研究背景与意义

雷达是现代信息化体系中承担搜索、探测、跟踪、识别和火控支援等任务的关键传感器。随着有源相控阵、数字阵列、软件定义和智能资源管理技术的发展，现代雷达已由工作方式相对固定的单功能系统逐步演进为多功能、网络化和认知化系统。多功能雷达（multifunction radar，MFR）能够在统一硬件平台上调度波束、时间、频率和能量资源完成多类任务，其辐射行为表现出任务依赖、事件驱动、随机切换和强时序相关等特征。认知雷达进一步强调感知、记忆、反馈和自适应闭环，使雷达能够依据目标与电磁环境变化持续调整工作策略。因此，雷达对抗正由“固定体制–固定样式”的静态匹配转变为双方持续观测、学习和调整策略的动态对抗过程。

雷达干扰决策位于电子侦察、信号识别、威胁评估和干扰执行之间，其核心任务是依据雷达状态、任务意图、态势信息、可用资源和历史干扰效果，选择干扰对象、干扰样式、功率等级、作用时机或波形参数。近期综述将相关任务概括为干扰资源分配、干扰样式选择、干扰波形优化和干扰时机确定等层次<sup>[1–3]</sup>。这些任务不是相互独立的单步分类问题：当前动作会影响后续雷达状态、剩余资源、对手适应以及未来可行动作，因此更适合建模为序贯决策问题。

传统方法主要依赖专家规则库、模板匹配、案例推理、概率图模型、博弈分析或启发式优化。这类方法在任务边界清楚、先验充分和状态规模有限时具有可解释性强、实现成本较低等优点，但容易受到规则覆盖范围、模型准确性和人工维护成本限制。面对工作模式未知、任务转换灵活且具备抗干扰能力的非合作多功能雷达，干扰方通常只能通过截获信号和识别结果间接推断雷达状态，观测还可能受到噪声、误分类、漏检和时延影响；同时，干扰效果还与雷达任务、态势、资源和重复使用历史有关。固定规则难以穷举此类高维、随机、部分可观测的决策空间。

强化学习（reinforcement learning，RL）通过智能体与环境之间的“状态或观测–动作–奖励–下一状态”闭环，使策略能够从交互中学习长期收益较高的行为。表格型Q-learning适用于有限离散状态；DQN使用深度网络逼近动作价值函数<sup>[4]</sup>；Actor–Critic与近端策略优化（proximal policy optimization，PPO）可直接优化参数化策略，并便于扩展到复杂观测和资源约束<sup>[5]</sup>。强化学习的价值函数、策略优化以及探索–利用关系可由统一框架描述<sup>[6]</sup>。这种面向长期累积收益的学习机制与雷达干扰中的状态演化、资源消耗和反馈调整具有较高一致性，已成为智能干扰决策的重要研究方向。

然而，算法性能高度依赖环境定义。如果真实雷达模式、转移概率或干扰效能先验被直接提供给策略，问题将比实际非合作场景简单；如果训练集、验证集和测试集未严格隔离，算法比较又可能出现乐观偏差。为此，本文以功能级、决策级仿真为基础，首先构建信息充分的完全可观测MDP用于验证底层决策控制关系，再在相同功能语义上引入观测误差形成POMDP，并在统一训练与评价协议下比较多类强化学习基线。

<a id="sec-1-2"></a>

## 1.2 雷达干扰决策问题的主要技术特征

结合现有研究，智能雷达干扰决策具有以下几个相互耦合的技术特征。

<a id="subsec-1-2-1"></a>

### 1.2.1 状态演化具有任务驱动和随机性

多功能雷达的外部辐射序列由任务请求、优先级、资源调度和事件触发共同决定。随机离散事件系统、广义半Markov过程和随机语法等模型均表明，雷达状态通常既存在统计规律，又不能简单等价为固定周期循环。因此，干扰环境需要保留状态转移随机性，而不能只使用确定性状态机。

<a id="subsec-1-2-2"></a>

### 1.2.2 真实状态与可获得观测并不等价

非合作条件下，干扰方不能直接读取雷达内部任务状态，只能依据截获参数、模式识别和态势估计构造观测。POMDP通过真实状态、观测概率和信念状态描述这种信息不完备性。因此，建模过程中需明确区分环境内部真实状态与策略可用观测，避免信息泄漏。

<a id="subsec-1-2-3"></a>

### 1.2.3 动作与资源约束存在长期耦合

高强度干扰可能提高即时效果，但会加速资源消耗；频繁切换样式或频段也可能产生额外成本。随着研究从单一样式选择扩展到功率、频率、时机和目标联合优化，动作空间逐步由单一离散变量转变为多维离散、连续或参数化混合结构。因此，算法评价除平均回报外，还应考虑资源利用和不可执行动作等指标。

<a id="subsec-1-2-4"></a>

### 1.2.4 对手适应使环境呈现非平稳性

认知雷达可能依据受扰效果改变工作模式、频率或资源调度。博弈论研究已经揭示了自适应雷达与干扰机之间的策略耦合。当双方均具有学习能力时，转移规律和有效动作甚至可能随交互历史变化，这也是鲁棒强化学习、多智能体和在线适应方法受到关注的重要原因。

<a id="sec-1-3"></a>

## 1.3 国外研究现状

国外公开研究围绕多功能雷达行为认知、部分可观测决策、强化学习策略优化和多平台协同等问题形成了较为连续的技术演进。结合近年的综述可以看出，研究对象已由“已知雷达状态下选择一种干扰样式”逐步扩展为包含状态估计、资源约束、参数联合优化、对手适应和多智能体协同的复杂序贯决策问题<sup>[7–9]</sup>。

<a id="subsec-1-3-1"></a>

### 1.3.1 多功能雷达行为建模与认知决策基础

多功能雷达行为建模是智能干扰决策的前提。Visnevski等较早将多功能雷达辐射行为描述为随机离散事件系统，并采用广义半Markov过程和Markov调制过程刻画任务驻留与状态转移<sup>[10]</sup>；随后又利用随机上下文无关语法表达任务层次和辐射序列约束，使信号解释从参数聚类上升到任务语义推断<sup>[11]</sup>。Wang和Krishnamurthy进一步研究了基于随机语法的多功能雷达信号解释与统计处理<sup>[12]</sup>。这些工作共同说明，多功能雷达并非若干固定波形的简单切换，其外部行为受到任务请求、优先级和资源调度的共同驱动，因此更适合使用随机状态模型而非确定性状态机描述。

认知雷达理论进一步强调了环境感知、记忆与闭环自适应的重要性。Haykin提出认知雷达框架，阐明了由接收端感知结果驱动发射端策略调整的闭环机制<sup>[13]</sup>；Miranda等从知识驱动资源管理角度讨论了多功能雷达任务调度和优先级管理<sup>[14]</sup>。后续研究又从动态频谱接入、低截获概率波形和信号功率自适应等角度扩展认知闭环，例如动态频谱环境下的认知雷达决策和功率/调制自适应问题<sup>[15–17]</sup>。从干扰方视角看，这意味着对手策略会随环境和受扰反馈持续演化，干扰决策必须兼顾当前效果与后续状态转移。

<a id="subsec-1-3-2"></a>

### 1.3.2 不确定状态、博弈与部分可观测决策

在深度强化学习广泛应用之前，概率推理与博弈模型是处理不确定电子对抗决策的重要工具。Tang和Gao利用离散动态贝叶斯网络表达威胁、观测与干扰决策之间的概率依赖<sup>[18]</sup>；Bachmann等从博弈论角度分析自适应雷达与干扰机之间的策略耦合<sup>[19]</sup>。随后，带时间约束的雷达抗干扰博弈、机器博弈与强化学习融合等工作进一步表明，双方策略具有显著的动态性和非平稳性<sup>[20–22]</sup>。

非合作条件下，干扰方通常不能直接获得雷达真实工作状态。Jiang等将认知雷达抗干扰问题建模为POMDP，通过belief描述隐藏状态不确定性<sup>[23]</sup>。此后，部分可观测思想逐渐与模型自由学习、时序表示和不确定性推断结合；例如面向不完全信息的频谱调度、非平稳环境下的在线抗干扰和混合动作学习等研究，均强调观测不确定性对策略设计的影响<sup>[24–26]</sup>。相关工作说明，部分可观测性并非只是在状态上叠加噪声，而是策略可利用的信息集合发生变化，因而历史观测、显式belief或隐状态估计才具有理论价值。

另一方面，认知雷达抗干扰研究也从对方视角揭示了智能干扰策略的潜在脆弱性。多智能体深度强化学习、知识辅助模型强化学习和复杂域表示被用于提升雷达在智能干扰条件下的适应能力<sup>[27–30]</sup>；近期研究还开始讨论针对深度强化学习干扰决策策略的对抗攻击<sup>[31]</sup>。这类工作提示，算法评价不能只关注单一训练场景中的平均回报，还需要考虑策略在模型误差、对手变化和观测扰动下的鲁棒性。

<a id="subsec-1-3-3"></a>

### 1.3.3 深度强化学习与复杂动作优化

以DQN和PPO为代表的通用深度强化学习方法，为高维观测和长期决策提供了价值函数逼近与策略优化两类基础工具；其共同目标是通过交互数据改善长期累积收益，并在探索、稳定更新和函数逼近之间取得平衡。这些方法进入雷达对抗研究后，关注点逐渐由“是否能学习有效策略”转向“如何处理复杂动作、资源限制和不确定状态”。

在频率捷变和抗干扰场景中，强化学习被用于主动对抗、频率跳变间隔、自主频点选择、抗干扰波形以及在线策略更新<sup>[32–35]</sup>；在干扰决策侧，研究又逐渐把单一干扰类型选择扩展为样式、功率、波形和目标的联合优化。Pan等研究干扰类型与功率控制的联合决策<sup>[36]</sup>，后续又出现任务与功率分层分配、面向组网多功能雷达的类型–功率协同优化以及状态不确定条件下的混合动作联合决策<sup>[37–39]</sup>。这说明实际问题的动作空间正在由有限离散动作向参数化、混合和分层动作演进。

与此同时，深度价值学习本身也在不断引入结构改进。Dueling Double DQN、GA-Dueling DQN、多时间尺度集成Q学习以及Rainbow DQN与贝叶斯推断等方法分别从价值分解、搜索、集成和不确定性推断角度改善策略学习<sup>[40–43]</sup>。这些研究丰富了算法工具，但也使方法比较面临一个共同挑战：若缺少统一的环境定义、训练预算与测试协议，便难以厘清性能增益究竟源自算法结构本身，还是源自额外先验、动作约束或更充分的训练。

<a id="subsec-1-3-4"></a>

### 1.3.4 多智能体、鲁棒学习与工程化趋势

当对抗场景扩展到多雷达、多干扰机和多平台协同时，单智能体决策难以同时处理目标分配、功率协调和任务分工。值分解方法QMIX为合作多智能体强化学习提供了经典框架<sup>[44]</sup>。在雷达对抗领域，已有研究进一步将多智能体强化学习用于协同干扰和多维资源优化<sup>[45–48]</sup>。进一步的工作又将注意力机制、局部信息、动态重配置和多域资源优化引入MAPPO类方法<sup>[49–51]</sup>，表明集中训练、分散执行和协同资源配置正在成为复杂电子对抗的重要研究方向。

相关公开研究还呈现由算法验证向工程约束延伸的趋势。一类工作关注联合波形调整以及数据辅助干扰抑制<sup>[52]</sup>；另一类工作分别关注非平稳环境下的在线抗干扰与奖励机制设计<sup>[25, 53]</sup>。这些研究使评价指标从单一回报扩展到资源消耗、实时性、鲁棒性和任务完成质量，也使“训练时可获得什么信息、执行时可获得什么信息”成为必须明确的实验条件。

国外专利公开同样反映了电子对抗由固定规则向基于强化学习与闭环认知的数据驱动自主决策演进。在明确采用强化学习的国外公开专利中，早期及近年工作主要集中在自适应抗干扰、多臂老虎机在线决策与雷达资源调度方向：Dandekar等将定向抗干扰与信道/波束选择建模为非平稳多臂老虎机并采用自适应追随强化学习求解<sup>[55]</sup>，Nguyen等进一步采用深度双Q强化学习在宽带频谱下联合优化抗干扰信道与功率选择<sup>[54]</sup>，El-Jamous等将深度强化学习用于无线节点自适应发射功率控制<sup>[57]</sup>，Durst等则将强化学习智能体直接引入雷达任务配置与资源管理<sup>[56]</sup>。在认知电子战系统架构侧，近年的BAE Systems专利将未知、模糊或未响应雷达威胁下的对抗措施生成、参数优化和实时效果评估组织为闭环认知电子战链路<sup>[58–60]</sup>；2024年公开的机器学习专利进一步将雷达网络运行模型与强化学习反制动作生成相结合<sup>[61]</sup>。总体而言，国外公开专利侧重强化学习抗干扰、雷达资源调度与无威胁库闭环认知电子战工程实现。

总体来看，国外公开研究在随机行为建模、认知闭环、POMDP理论、深度强化学习和多智能体方法方面形成了较完整的方法基础，专利公开也体现出实时选择、效能评估、资源协调和自动任务规划等工程化方向。但公开论文之间的雷达状态定义、动作粒度、环境随机化、训练预算与评价指标差异较大。对本文而言，更具借鉴意义的是将状态转移、信息边界、资源约束和评价协议明确写入环境定义，并在同一问题上比较不同算法。

<a id="sec-1-4"></a>

## 1.4 国内研究现状

国内雷达干扰决策研究与多功能雷达认知、资源分配和电子对抗工程实现结合紧密。已有综述从多功能相控阵雷达干扰决策、强化学习干扰决策和认知智能抗干扰等角度总结了该领域的快速演进<sup>[62–64]</sup>。结合近年来期刊论文、会议论文和学位论文，可以将国内研究脉络概括为“规则/表格学习–深度价值学习–POMDP与策略优化–资源联合与多智能体–系统实现与工程验证”。

<a id="subsec-1-4-1"></a>

### 1.4.1 从规则决策到Q-learning与深度价值学习

国内早期干扰决策更多依赖规则库、威胁评估和案例推理。随着未知体制和规则不完备问题受到关注，研究开始引入无模型强化学习。李云杰等较早将Q-learning用于认知雷达对抗过程<sup>[65]</sup>；邢强等研究了基于Q-learning的智能雷达对抗，并进一步讨论干扰规则库未知条件下的决策<sup>[66, 67]</sup>。张柏开、朱卫纲围绕多功能雷达连续开展Q-learning、DQN以及认知干扰决策体系研究<sup>[68–70]</sup>，推动研究从规则匹配向可学习策略转变。

随后，研究重点转向提高表格学习和深度价值学习的收敛速度、稳定性与状态扩展能力。双Q学习被用于降低价值高估并进行干扰资源分配<sup>[71]</sup>；改进Q-learning通过调整学习与探索机制提升认知干扰决策性能<sup>[72]</sup>；Dyna-Q通过规划步数自适应提高样本利用效率<sup>[73]</sup>。在深度价值方法方面，参数迁移DQN等方法被用于应对更高维状态和训练效率问题<sup>[74]</sup>。张旺等进一步研究探索率自适应设置<sup>[75]</sup>，近期彩虹深度Q网络联合优化等工作继续扩展价值学习路线<sup>[76]</sup>。

学位研究也较系统地覆盖了这一演进过程。从强化学习智能干扰决策、雷达干扰策略分配，到深度强化学习干扰决策和雷达对抗自主决策，相关工作逐步把状态建模、动作设计和资源约束纳入统一框架<sup>[77–80]</sup>。这些研究说明，Q-learning仍适合作为可解释的小规模基线，而DQN类方法更适合高维连续观测；两者的差异不应只通过最终回报判断，还应结合状态压缩方式、探索预算和训练稳定性分析。

<a id="subsec-1-4-2"></a>

### 1.4.2 POMDP、策略优化与时序信息利用

随着非合作雷达工作模式识别误差受到重视，国内研究开始显式区分真实状态和策略可获得观测。朱霸坤等从Markov建模和先验知识嵌入角度研究多功能雷达认知干扰决策<sup>[81, 82]</sup>；冯路为等进一步将智能雷达干扰决策形式化为POMDP，通过状态概率分布和贝叶斯更新描述隐藏状态不确定性<sup>[83]</sup>。与此同时，工作模式识别、态势感知、行为威胁和效果评估逐步与决策模块结合<sup>[84–88]</sup>，使策略输入由“真实模式”逐渐转向识别结果、软概率和历史观测。

策略梯度和Actor–Critic方法成为近年国内研究的另一条主线。邹玮琦等研究A3C多功能雷达认知干扰决策<sup>[89]</sup>，优势Actor–Critic和PPO也被用于自主干扰和多功能雷达认知干扰<sup>[90, 91]</sup>。娄雨璇等将PPO与Mask-TIT网络结合，用动作约束与时序特征处理多功能雷达决策<sup>[92]</sup>；张静克等研究先验知识嵌入LSTM-PPO，显式利用历史信息<sup>[93]</sup>。随后，启发式改进A2C、时序GRU资源分配等工作继续探索策略优化与序列建模的结合<sup>[94, 95]</sup>。

上述研究对本文具有重要启发，但仍需辨析“网络具备记忆结构”与“历史序列确实提供有效增量信息”之间的差异：当观测状态已满足Markov性质时，循环神经网络未必优于前馈策略；仅当模式识别误差、观测缺失或隐变量使当前观测不足以充分预测后续转移分布时，LSTM、GRU等时序表征才具备明确的信息补偿价值。据此，本文将LSTM-PPO纳入MDP与POMDP对照实验，以定量检验时序记忆在不同信息条件下的增益边界。

<a id="subsec-1-4-3"></a>

### 1.4.3 资源联合优化、协同干扰与多智能体决策

国内研究已明显由“选择一种干扰样式”转向“任务、目标、样式和资源联合决策”。一对多雷达干扰资源分配、干扰策略与波形双层优化、伴随压制干扰与组网雷达功率分配等工作分别从资源竞争、层次动作和博弈优化角度扩展了动作空间<sup>[96–98]</sup>。在既有联合类型–功率研究基础上，国内研究又将动作扩展到频率捷变雷达的智能频点决策和自适应干扰波形生成等方向<sup>[99]</sup>。近期学位论文则集中讨论雷达干扰资源分配、资源–决策联合优化以及复杂电子对抗下的资源配置<sup>[100–102]</sup>。

多平台场景进一步推动多智能体和分层强化学习的发展。分布式多智能体协同干扰、深度强化学习协同干扰和多机协同资源分配等学位研究系统讨论了任务分工与协同控制<sup>[103–105]</sup>；面向多功能雷达和组网雷达，已有工作采用深度强化学习开展协同决策<sup>[106]</sup>。2025年前后的研究进一步关注分层多智能体雷达干扰以及协同模式调整<sup>[107, 108]</sup>；最新研究又将双决策PPO和离线奖励回填多智能体策略用于频域协同和协同干扰学习<sup>[109, 110]</sup>。

多智能体研究拓展了应用边界，但其比较难度也显著提高。一方面，集中训练阶段可能使用全局状态，而单智能体基线只使用局部观测；另一方面，通信、信用分配和智能体数量都会改变问题难度。因此，若不明确训练阶段和执行阶段的信息边界，就难以将多智能体算法的性能提升单纯归因于网络结构。

<a id="subsec-1-4-4"></a>

### 1.4.4 效果评估、系统实现与工程转化

随着算法研究深入，国内工作越来越重视“感知–决策–执行–评估”的完整闭环。在线干扰效果评估研究尝试直接从信号处理结果形成反馈指标<sup>[111]</sup>；数字孪生与强化学习被用于协同认知干扰场景<sup>[112]</sup>；改进Q-learning与FPGA硬件实现相结合的研究则关注决策算法的实时执行<sup>[113]</sup>。相关学位论文也从系统实现和深度强化学习认知干扰等角度形成较完整的方法链<sup>[114–116]</sup>。

专利公开信息进一步反映了工程化方向。近年来出现了优先经验采样DQN、分层强化学习、样式–参数联合优化、双层深度价值网络、MADDPG资源分配、多域联合干扰和协同欺骗干扰等技术方案<sup>[117–123]</sup>，也有工作围绕经验存储优化、自适应间歇采样转发波形和组网频率捷变雷达对抗展开<sup>[124–126]</sup>。尽管公开专利侧重工程技术方案而非严格的算法对比验证，但仍清晰反映出智能干扰决策正由概念验证加速向系统接口、实时执行与复杂任务集成演进。

总体来看，国内研究在Q-learning/DQN改进、POMDP建模、PPO时序策略、资源联合优化和多智能体协同方面形成了较丰富的成果，且学位论文与工程专利覆盖了从算法设计到系统实现的多个环节。与此同时，不同研究的状态语义、真实信息暴露程度、动作数量、资源模型、训练预算和最终测试方法差异较大，这使“算法结构更复杂”与“问题信息更充分”之间容易发生混淆。

<a id="sec-1-5"></a>

## 1.5 国内外研究综合评述

综合上述研究，雷达干扰决策的技术演进可以归纳为五个方面。第一，**问题模型由规则匹配转向随机序贯决策**。多功能雷达行为建模和认知闭环研究说明雷达状态具有任务驱动和随机性，MDP、POMDP以及随机博弈因此成为更自然的描述工具。第二，**策略信息由真实状态转向不完备观测**。工作模式识别、态势感知、belief和历史序列逐步进入策略输入。第三，**动作空间由单一干扰样式转向联合资源配置**，目标、样式、功率、频率、波形和时机开始被统一考虑。第四，**决策主体由单智能体扩展到多平台协同**，分层强化学习、MAPPO和多智能体值分解逐渐用于组网对抗。第五，**评价目标由单一回报扩展到资源效率、鲁棒性、实时性和泛化能力**，工程实现与在线评估开始成为算法研究的重要补充。

尽管文献数量和算法种类快速增长，现有公开研究仍存在四类共性不足。

（1）**可观测条件和信息边界不统一。** 一些工作直接将雷达真实模式或较完整状态提供给策略，另一些工作只使用识别结果、belief或带噪观测；集中训练的多智能体方法还可能额外使用全局状态。如果不区分这些信息条件，算法回报差异不能完全归因于网络或优化方法。

（2）**环境定义和动作接口不统一。** 不同研究采用的模式数量、状态变量、动作集合、资源约束、干扰效能、奖励权重和终止条件差异较大。对于联合功率、频率或多目标决策，动作空间规模本身就可能显著改变学习难度。

（3）**训练–验证–测试协议缺少统一约束。** 部分研究只报告训练曲线或单次最终结果，训练随机种子、模型选择和测试场景随机化没有完全公开。对于深度强化学习，训练预算和模型选择方式可能与网络结构同样影响结果。已有研究的共同趋势也表明，仿真环境、可复现性和工程验证仍是该方向的重要问题。

（4）**复杂模型的机制解释仍不充分。** LSTM、GRU、Transformer、动作Mask、先验知识和多智能体通信均可能改善结果，但这些结构同时改变了信息量、搜索空间或优化难度。若缺少完全可观测/部分可观测对照、历史信息消融和统一训练预算，便难以界定性能提升究竟源于时序记忆、领域先验抑或额外引入的观测信息。

<a id="tab-1-1"></a>

<p align="center"><strong>表 1.1　雷达干扰决策主要研究路线及其比较关注点</strong></p>

| 研究路线 | 代表方法 | 主要能力 | 比较时需关注的问题 |
| :--- | :--- | :--- | :--- |
| 规则与概率推理 | 规则库、贝叶斯网络、博弈 | 可解释、可嵌入专家先验 | 先验覆盖范围、对手模型准确性 |
| 表格型强化学习 | Q-learning、Double Q、Dyna-Q | 结构简单、便于审计 | 状态离散化、维数灾难、探索预算 |
| 深度价值学习 | DQN、DDQN、Dueling、Rainbow | 高维观测下的离散动作决策 | 回放分布、目标网络、训练稳定性 |
| 策略优化与时序策略 | A3C、PPO、LSTM/GRU-PPO | 随机策略、序列信息和复杂约束 | 训练预算、历史增量信息、隐藏状态处理 |
| 联合资源与混合动作 | 分层RL、参数化动作、Hybrid RL | 样式、功率、频率和任务联合配置 | 动作维度、约束处理、奖励尺度 |
| 多智能体协同 | QMIX、MAPPO、分层多智能体 | 多平台任务分工与资源协调 | 全局信息、通信、信用分配、非平稳性 |
| 策略种群与博弈学习 | Self-Play、PSRO、restricted Nash | 自适应对手、历史策略与最坏情况鲁棒性 | 策略循环、经验收益估计、外部可利用度 |

基于上述评述，本文采用由完全可观测到部分可观测、由单智能体到多智能体、由固定环境到自适应对手的递进研究思路。首先在信息充分条件下建立紧凑MDP模型，用于验证状态转移、动作、资源和奖励之间的基本控制关系，并在该信息条件下进一步考察连续强度与层次化混合动作表示；随后在不改变雷达状态演化规律与任务机制的前提下引入模式识别误差和威胁观测噪声，形成部分可观测决策问题，并在相同观测条件下再次比较离散与混合动作策略。此后将决策主体由单干扰机扩展为双干扰机协同，最后将雷达由固定环境的一部分提升为具有独立抗干扰动作的决策主体，从而研究自适应对手条件下的策略鲁棒性。

在算法选择上，本文采用Q-learning、DQN和PPO分别代表表格价值学习、深度价值学习和策略优化方法，并引入LSTM-PPO作为时序记忆对照。在动作表示比较中，以离散PPO为统一参照，比较Flat Hybrid-PPO和Hierarchical Hybrid-PPO；在多智能体场景中选取QMIX和MAPPO代表值分解与集中训练–分散执行两类典型方法；在自适应对手场景中，以自博弈作为基线，并进一步采用策略空间响应Oracle（PSRO）研究历史策略种群与混合策略的作用。

<a id="sec-1-6"></a>

## 1.6 本文研究内容与技术路线

围绕上述问题，本文主要开展以下七方面研究。

1. **构建统一的功能级雷达干扰决策模型。** 在公开文献所揭示的多功能雷达随机行为、认知干扰决策和资源约束机制基础上，建立紧凑的完全可观测MDP模型，并在沿用相同雷达状态转移规律的条件下构造相应的POMDP观测模型，为后续算法比较提供统一的状态、动作、奖励与终止条件。
2. **比较两类信息条件下的策略表现并分析时序记忆作用。** 在完全可观测条件下比较Q-learning、DQN、PPO和LSTM-PPO，在部分可观测条件下比较DQN、PPO和LSTM-PPO，并通过独立训练、验证和测试过程描述两类信息条件下的性能差异，分析循环记忆结构在当前观测模型中的实际作用边界，而不将跨场景差异解释为观测噪声的严格因果效应。
3. **研究动作表示方式对干扰决策性能的影响。** 在第4章完全可观测和第5章部分可观测单干扰机实验中，均以离散干扰样式与强度为基线，引入连续强度控制以及层次化动作组织方式，比较离散PPO、Flat Hybrid-PPO和Hierarchical Hybrid-PPO，分析连续动作自由度和层次结构在不同信息条件下的适用边界。
4. **研究双干扰机协同决策问题。** 沿用相同的雷达状态演化规律与总初始资源预算构建双干扰机环境，采用统一的局部观测、全局训练信息和资源约束，对QMIX与MAPPO两类多智能体强化学习方法进行比较，分析不同协同学习机制的任务性能与资源利用特征。
5. **研究自适应雷达条件下的单机对抗决策与策略闭环性。** 将雷达抗干扰措施建模为独立动作，构建单干扰机–单自适应雷达零和Markov game；在观察自博弈策略循环与历史遗忘现象的基础上，引入PPO-PSRO维护历史策略种群和经验收益矩阵，通过受限纳什混合策略、近似最佳响应、冻结策略种群与独立最终闭环审计，分析有限策略空间中的外部可利用缺口及其适用边界。
6. **研究双干扰机协同对抗单自适应雷达的2v1零和博弈问题。** 将第6章的双机协同架构与第7章的自适应雷达ECCM对抗机制统一至2v1完全可观测零和Markov game框架中，采用“各平台独立乘性抑制 + 概率并集融合”耦合机理及与1v1同预算的半份单机资源配置，对比双机自博弈与十二轮MAPPO-PSRO，分析双机协同分布、雷达反制响应、经验纳什闭环性与1v1基线的性能增益。
7. **研究双干扰机对抗双组网自适应雷达的2v2团队零和博弈问题。** 进一步将红方扩展为具备数据链引导与并集防空判据的双雷达协同防空网，设计19维显式目标分配离散动作空间与双侧对称CTDE MAPPO-PSRO算法框架，系统分析双边团队自博弈循环、十二轮PSRO闭环收敛、蓝方分兵与红方异构ECCM涌现分工，以及强组网防空体系下的攻防不对称机理。

本文技术路线可概括为

$$
\begin{aligned}
\text{问题与文献分析}
&\rightarrow \text{功能级MDP环境建模} \\
&\rightarrow \text{完全可观测方法比较与混合动作扩展} \\
&\rightarrow \text{POMDP观测扩展} \\
&\rightarrow \text{部分可观测方法比较与混合动作扩展} \\
&\rightarrow \text{双干扰机协同决策} \\
&\rightarrow \text{1v1自适应雷达零和Markov game（自博弈与PPO-PSRO）} \\
&\rightarrow \text{2v1协同对抗自适应雷达零和Markov game（MAPPO-PSRO）} \\
&\rightarrow \text{2v2组网雷达团队零和Markov game（双侧CTDE MAPPO-PSRO）}.
\end{aligned}
\tag{1.1}
$$

<a id="sec-1-7"></a>

## 1.7 本文主要工作与创新点

本文的主要工作与创新点体现在雷达干扰决策问题的统一建模、递进式对比实验设计以及自适应对手条件下的多层级博弈评价框架，概括如下。

（1）**构建面向强化学习比较的紧凑功能级雷达干扰决策模型。** 本文将雷达功能模式、归一化威胁、剩余资源和时间作为核心决策变量，在同一环境转移规律上分别形成完全可观测与部分可观测两种信息条件，并通过统一的动作、资源约束、奖励和终止机制建立可比较的实验基础，从而在统一功能语义下分析两类信息条件与时序记忆结构的作用边界。

（2）**在统一模型下系统比较信息条件、动作表示与多智能体协同策略。** 在完全可观测与部分可观测单干扰机条件下分别考察时序记忆、连续强度和层次动作，并进一步扩展至双干扰机协同，在一致的任务目标和独立数据划分下开展对照，明确了循环记忆、层次混合动作及CTDE协同机制在不同场景下的适用边界与资源利用特征。

（3）**建立从1v1、2v1到2v2组网团队对抗的多层级零和博弈评价框架。** 本文将雷达ECCM由固定环境响应扩展为独立及组网协同决策动作，依次构建单机（1v1）、双机协同对抗单雷达（2v1）以及双机对抗双组网自适应雷达（2v2）严格零和Markov game；在此基础上，将自博弈、PPO-PSRO与双侧CTDE MAPPO-PSRO引入同一功能级仿真底座，通过历史策略种群、经验收益矩阵、受限纳什混合策略以及100k步独立近似最佳响应最终审计，系统揭示了策略循环、双边分工涌现、有限策略种群闭环性及强组网防御不对称规律。

<a id="sec-1-8"></a>

## 1.8 论文组织结构

全文共十章。第1章介绍研究背景与意义、国内外研究现状、综合评述、研究内容、技术路线以及本文主要工作与创新点。第2章介绍MDP、POMDP、Q-learning、DQN、PPO、LSTM-PPO以及多智能体和博弈强化学习的相关理论基础。

第3章构建雷达干扰决策的紧凑功能级仿真环境，给出状态转移、干扰动作、效能、资源、奖励和终止机制，并在同一环境转移规律上分别定义完全可观测状态与部分可观测观测量。

第4章在完全可观测条件下首先比较Q-learning、DQN、PPO和LSTM-PPO，建立基础决策性能对照；随后以PPO为统一基线，将三级离散干扰强度扩展为连续强度，比较Flat Hybrid-PPO与Hierarchical Hybrid-PPO，分析连续强度和层次动作结构对任务性能、资源使用和动作回退的影响。

第5章在不改变雷达状态转移规律的前提下引入模式识别误差和威胁测量噪声，形成部分可观测决策问题，比较DQN、PPO和LSTM-PPO，并在同一部分可观测条件下进一步比较离散PPO与两种混合动作PPO，讨论时序信息和动作表示在当前观测不确定性水平下的作用边界。

第6章将单干扰机扩展为相同总资源预算下的双干扰机协同环境，比较QMIX与MAPPO两类集中训练、分散执行的多智能体强化学习方法，分析协同学习机制对任务成功率、任务时长和资源利用的影响。

第7章将固定雷达环境扩展为单干扰机–单自适应雷达零和Markov game，构造雷达ECCM动作，比较基于最新对手的自博弈PPO与八轮PPO-PSRO，并利用经验收益矩阵、受限纳什混合策略、冻结策略种群、新的双侧近似最佳响应和独立最终审计分析策略循环与有限策略空间闭环性。

第8章进一步将双机协同与自适应雷达对抗机制统一至2v1零和Markov game框架中，建立与1v1同预算的协同干扰模型，对比双机自博弈与十二轮MAPPO-PSRO，通过独立最终闭环审计、协同样式分布统计及与1v1基线的跨场景对比，验证多机协同博弈在抗反制与任务效能方面的优势。

第9章将对抗场景拓展为2v2组网雷达团队零和Markov game，引入显式目标分配、组网数据链引导与并集联合威胁判据，采用双侧对称CTDE MAPPO-PSRO完成十二轮扩充与100k步独立闭环审计，分析蓝方分兵压制与红方异构ECCM协同涌现，并对1v1/2v1/2v2三代架构下的强组网防御不对称性进行机理剖析。

第10章总结全文主要工作和实验结论，讨论当前功能级合成模型、部分可观测程度、训练随机性、有限策略种群以及多对多力量配比等方面的不足，并对参数物理标定、部分可观测通信受限多机博弈、多训练随机种子与兵力相变边界等后续研究方向进行展望。

<a id="sec-1-9"></a>

## 1.9 本章小结

本章从多功能雷达和认知雷达的发展出发，说明雷达干扰决策已经由静态规则匹配逐步演进为包含状态随机性、观测不确定性、资源约束、长期收益以及对手适应的序贯决策与动态博弈问题。国外研究在随机行为建模、认知闭环、概率推理和通用强化学习理论方面奠定了基础，国内研究在Q-learning/DQN、POMDP、PPO时序策略、联合资源优化和多智能体协同等方向形成了较丰富成果。针对现有研究中信息条件、环境接口和评价协议差异较大的问题，本文采用由完全可观测到部分可观测、由单智能体到多智能体、由固定雷达到自适应对手的递进研究路线，并在两类单干扰机信息条件下嵌入动作表示扩展比较，为后续各章节的建模和实验分析奠定基础。

---

<a id="chap-2"></a>

# 第2章 雷达干扰决策建模与强化学习理论基础

<a id="sec-2-1"></a>

## 2.1 引言

雷达干扰决策是一类典型的序贯决策问题：智能体在每个决策时刻根据当前环境信息选择干扰动作，动作不仅产生即时干扰效果和资源消耗，还会影响雷达后续工作状态、剩余资源以及未来可获得的累积收益。为了避免直接从部分可观测模型切入而造成概念混淆，本章按照“完全可观测马尔可夫决策过程（Markov decision process，MDP）–部分可观测马尔可夫决策过程（partially observable Markov decision process，POMDP）–强化学习求解方法”的顺序展开。首先说明状态、动作、转移与奖励如何构成MDP；随后分析非合作雷达对抗中完全可观测假设的局限，并由MDP自然扩展到POMDP；最后介绍Q-learning、DQN、PPO、LSTM-PPO以及双干扰机研究所采用的QMIX与MAPPO理论基础。

<a id="sec-2-2"></a>

## 2.2 雷达干扰序贯决策要素

本文首先面向单部多功能雷达研究单智能体干扰决策问题，并在第6章沿用相同的雷达状态演化规律与初始资源预算，将决策主体扩展为两台协同干扰机。雷达在不同工作模式之间随机演化，干扰智能体从有限动作集合中选择干扰样式和资源等级，环境据此更新雷达模式、威胁程度和剩余资源，并推进归一化时间，随后返回奖励。

设时刻$t$的环境内部状态为

$$
s_t = \bigl(m_t,T_t,R_t,\tau_t\bigr),
\tag{2.1}
$$

其中，$m_t$为雷达工作模式；$T_t\in[0,1]$为归一化威胁程度；$R_t\in[0,1]$为剩余干扰资源；$\tau_t$为归一化时间。网络输入中将$m_t$展开为4维独热（one-hot）编码向量，因此完全可观测MDP的策略输入总维数为7。

动作集合记为$\mathcal{A}$。本文把动作抽象为“干扰样式–强度等级”的有限组合，并额外设置不实施干扰动作。环境在执行动作$a_t$后产生下一状态和即时奖励：

$$
s_{t+1}\sim P(\cdot\mid s_t,a_t),\qquad
    r_t=R(s_t,a_t,s_{t+1}).
\tag{2.2}
$$

奖励综合反映威胁下降、资源消耗、高威胁状态风险、成功终止和时间成本等因素，其中成功奖励与逐步时间成本使累计回报同时体现任务成功率与完成效率，从而在有限资源与动态状态转移约束下优化长期累积收益。

<a id="sec-2-3"></a>

## 2.3 马尔可夫决策过程

<a id="subsec-2-3-1"></a>

### 2.3.1 马尔可夫性质与MDP五元组

若在给定当前状态和动作后，下一状态的条件分布与更早历史无关，即

$$
P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t)
    =P(s_{t+1}\mid s_t,a_t),
\tag{2.3}
$$

则称状态表示满足马尔可夫性质。式(2.3)并不意味着环境是确定性的，而是要求当前状态已经包含预测未来所需的信息。随机雷达模式转移、过程噪声和动作效果随机性均可以包含在转移核$P$中。

有限MDP通常表示为

$$
\mathcal{M}=\langle\mathcal{S},\mathcal{A},P,R,\gamma\rangle,
\tag{2.4}
$$

其中，$\mathcal{S}$为状态空间，$\mathcal{A}$为动作空间，$P(s'\mid s,a)$为状态转移概率，$R(s,a,s')$为奖励函数，$\gamma\in[0,1)$为折扣因子。策略$\pi(a\mid s)$给出在状态$s$下选择动作$a$的概率。

在完全可观测条件下，智能体直接获得$s_t$，决策过程为

$$
s_t\xrightarrow{\pi(a_t\mid s_t)}a_t
    \xrightarrow{P,R}(r_t,s_{t+1}).
\tag{2.5}
$$

对于雷达干扰问题，这意味着智能体能够直接获得当前雷达真实工作模式、威胁程度、剩余资源和归一化时间，而不需要先进行状态识别或信念估计。

<a id="subsec-2-3-2"></a>

### 2.3.2 回报、价值函数与Bellman方程

从时刻$t$开始的折扣回报定义为

$$
G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k}.
\tag{2.6}
$$

策略$\pi$的状态价值函数和动作价值函数分别为

$$
\begin{align}
  V^{\pi}(s)&=\mathbb{E}_{\pi}[G_t\mid S_t=s], \tag{2.7} \\
  Q^{\pi}(s,a)&=\mathbb{E}_{\pi}[G_t\mid S_t=s,A_t=a]. \tag{2.8}
\end{align}
$$

它们满足Bellman期望方程：

$$
\begin{align}
  V^{\pi}(s)
    &=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)
      \left[R(s,a,s')+\gamma V^{\pi}(s')\right], \tag{2.9} \\
  Q^{\pi}(s,a)
    &=\sum_{s'}P(s'\mid s,a)
      \left[R(s,a,s')+\gamma\sum_{a'}\pi(a'\mid s')Q^{\pi}(s',a')\right]. \tag{2.10}
\end{align}
$$

最优价值函数定义为

$$
Q^*(s,a)=\max_{\pi}Q^{\pi}(s,a),
\tag{2.11}
$$

并满足Bellman最优方程

$$
Q^*(s,a)=\sum_{s'}P(s'\mid s,a)
    \left[R(s,a,s')+\gamma\max_{a'}Q^*(s',a')\right].
\tag{2.12}
$$

表格型Q-learning和DQN均可视为对式(2.12)的采样近似，只是前者显式存储Q表，后者使用神经网络逼近动作价值函数。

<a id="subsec-2-3-3"></a>

### 2.3.3 雷达干扰问题的MDP映射

将雷达干扰决策映射为MDP时，需要保证状态表示覆盖环境推进、资源约束、有限时域和终止判定所需的信息。本文简化模型中，真实模式决定主要任务语义并参与动作条件模式转移，剩余资源决定动作可执行性，归一化时间刻画有限时域；归一化威胁$T_t$则作为当前功能状态在干扰作用与过程扰动下形成的连续风险表征，并用于策略输入和成功判定。因此，本文的完全可观测状态由真实模式、威胁程度、剩余资源和归一化时间组成，展开为4维模式独热编码向量后形成7维策略输入。

多功能雷达状态转移和任务调度具有随机性，已有研究常使用马尔可夫链、半马尔可夫模型或随机状态图描述雷达工作行为<sup>[10, 11, 81]</sup>。在本文模型中，模式转移概率构成环境动力学的一部分，干扰动作通过抽象干扰效果影响威胁和后续模式演化，并同时消耗有限资源。只要当前状态包含这些动力学所需的变量，随机环境仍然属于MDP。

完全可观测MDP具有清晰的理论边界：若状态表示充分，则历史状态在给定当前状态后不再是预测未来所必需的信息。因此，前馈策略$\pi(a_t\mid s_t)$理论上已经能够表达最优马尔可夫策略，循环神经网络提供的历史记忆主要用于函数逼近或训练过程中的表示学习，而不是弥补状态缺失。这一点也是本文设置MDP与LSTM-PPO对照实验的重要原因。

<a id="sec-2-4"></a>

## 2.4 从MDP扩展到POMDP

<a id="subsec-2-4-1"></a>

### 2.4.1 完全可观测假设的局限

在真实非合作雷达对抗中，干扰方通常无法直接读取雷达内部任务、调度队列和真实工作模式，只能依据截获信号、识别结果和态势信息进行推断。观测还可能受到噪声、漏检、误分类、参数测量误差和侦察时延影响。因此，即使环境内部状态$s_t$满足马尔可夫性质，智能体实际获得的$o_t$也不等于$s_t$。

若直接把带噪观测当作真实状态，可能出现观测混叠：不同真实状态产生相似观测，而相同观测对应的最优动作不同。此时策略仅依据当前$o_t$决策会丢失历史信息，过程对智能体而言不再满足简单的马尔可夫性。为描述这一问题，需要在MDP基础上增加观测空间和观测模型。

<a id="subsec-2-4-2"></a>

### 2.4.2 POMDP形式化描述

POMDP可表示为

$$
\mathcal{P}=\langle
    \mathcal{S},\mathcal{A},P,R,\mathcal{O},Z,\gamma
    \rangle,
\tag{2.13}
$$

其中前四项与MDP相同，$\mathcal{O}$为观测空间，$Z(o\mid s)$为观测概率。交互过程变为

$$
s_t\xrightarrow{Z}o_t
    \xrightarrow{\pi}a_t
    \xrightarrow{P,R}(r_t,s_{t+1}).
\tag{2.14}
$$

智能体不能直接访问$s_t$，只能利用观测历史

$$
h_t=(o_0,a_0,r_0,o_1,\ldots,a_{t-1},r_{t-1},o_t)
\tag{2.15}
$$

或其压缩表示进行决策。

本文部分可观测环境向策略提供4维模式置信观测向量、带噪威胁估计、剩余资源和归一化时间，共7维观测。环境内部真实模式和真实威胁仅用于状态演化和离线分析，不进入策略输入。这种真实状态与策略观测的区分，是部分可观测实验成立的基本条件。

<a id="subsec-2-4-3"></a>

### 2.4.3 信念状态与贝叶斯更新

POMDP的一个标准充分统计量是信念状态

$$
b_t(s)=P(s_t=s\mid h_t),
\tag{2.16}
$$

它表示在已有历史条件下真实状态的后验概率分布。若已知转移模型和观测模型，信念可通过贝叶斯滤波更新：

$$
\tilde b_{t+1}(s')=\sum_s P(s'\mid s,a_t)b_t(s),
\tag{2.17}
$$

$$
b_{t+1}(s')=\eta Z(o_{t+1}\mid s')\tilde b_{t+1}(s'),
\tag{2.18}
$$

其中$\eta$为归一化系数。信念空间通常是连续的，即使真实状态集合有限，精确求解也可能具有较高计算复杂度。

冯路为等将未知雷达状态建模为POMDP，并使用样本信念分布与贝叶斯更新进行干扰决策<sup>[83]</sup>；Jiang等也从认知雷达抗干扰角度研究了POMDP策略<sup>[23]</sup>。这些工作说明，信念表示能够把状态识别不确定性显式带入决策，而不是在决策前强制输出单一确定类别。

需要说明的是，本文实际输入策略的4维模式向量是由当前模式识别结果及其误识别概率构造的模式置信观测编码，并未按式(2.18)结合完整历史进行贝叶斯后验递推，因此不属于严格意义上的POMDP信念状态；该软观测表示直接向策略提供当前识别结果的不确定性信息。

<a id="subsec-2-4-4"></a>

### 2.4.4 历史信息与时序策略

当精确转移模型或观测模型未知时，可以利用神经网络从历史序列中学习隐状态。设循环编码器为

$$
h_t^{\mathrm{RNN}}=f_{\psi}(o_t,h_{t-1}^{\mathrm{RNN}}),
\tag{2.19}
$$

策略和价值函数写为

$$
\pi_{\theta}(a_t\mid h_t^{\mathrm{RNN}}),\qquad
    V_{\phi}(h_t^{\mathrm{RNN}}).
\tag{2.20}
$$

LSTM或GRU可通过门控机制保留较长时间尺度的信息；注意力与Transformer则能够对历史观测进行选择性聚合。国内已有研究将LSTM与PPO、先验知识结合用于智能干扰决策<sup>[93]</sup>，也有工作使用Mask-TIT等结构处理连续观测和动作先验<sup>[92]</sup>。这些方法的共同动机是：当前观测不足时，历史能够帮助推断潜在雷达状态。

然而，部分可观测环境并不必然使循环网络优于前馈策略：当当前观测接近充分统计量、观测噪声较大或循环网络优化受限时，时序记忆未必带来性能增益。因此，本文将LSTM-PPO作为时序记忆对照基线，以实证比较其在MDP与POMDP条件下的表现差异。

<a id="subsec-2-4-5"></a>

### 2.4.5 本文MDP与POMDP实验的关系

本文的两类实验可以概括为：

$$
\text{MDP: }a_t\sim\pi(\cdot\mid s_t),
\tag{2.21}
$$

$$
\text{POMDP: }a_t\sim\pi(\cdot\mid o_t)\quad
    \text{或}\quad a_t\sim\pi(\cdot\mid h_t).
\tag{2.22}
$$

当前MDP与POMDP的策略输入均为7维。MDP使用真实模式独热编码、真实威胁、剩余资源和归一化时间；POMDP使用模式置信观测向量、带噪威胁估计、剩余资源和归一化时间。两类场景共享相同的底层状态转移、干扰效能、资源、奖励与终止机制，模型定义层面的结构差别主要体现在观测算子。

需要说明的是，即使采用相同编号的随机试验，两类场景也可能因观测模型额外产生随机采样而形成不同的逐步轨迹。因此，跨MDP与POMDP场景的数值变化主要用于描述性比较，算法间的统计检验则在各自相同场景与测试条件下进行。

<a id="sec-2-5"></a>

## 2.5 Q-learning算法

Q-learning是典型的无模型、离策略时序差分方法，其更新公式为

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)
+\alpha\left[r_t+\gamma\max_a Q(s_{t+1},a)-Q(s_t,a_t)\right],
\tag{2.23}
$$

其中$\alpha$为学习率。训练时通常使用$\epsilon$-greedy策略，在概率$\epsilon$下随机探索，在概率$1-\epsilon$下选择当前价值最大的动作。Q-learning结构简单、可解释性强，是国内早期认知雷达和智能干扰决策研究的主要方法之一<sup>[65, 66, 68]</sup>。

本文将Q-learning作为完全可观测MDP下的有限状态表格基线。MDP条件下使用真实模式，并将威胁、剩余资源和归一化时间分别离散到有限区间，构造$s_t^Q=(m_t,\mathrm{threat\ bin},\mathrm{resource\ bin},\mathrm{time\ bin})$四元Q表键。POMDP条件下不再设置表格Q-learning，原因在于将连续模式置信向量压缩为单一类别会丢失观测不确定性，而对连续置信向量直接离散化则会造成状态空间维数膨胀。上述离散化方式在控制Q表规模的同时保留了有限时域决策所需的时间信息，使Q-learning作为经典的离散对照基线。

<a id="sec-2-6"></a>

## 2.6 DQN算法

DQN使用参数为$\theta$的神经网络$Q_{\theta}(o,a)$逼近动作价值函数，通过经验回放降低连续样本相关性，并使用目标网络提高训练稳定性<sup>[4]</sup>。其时序差分目标为

$$
y_t=r_t+\gamma(1-d_t)\max_{a'}Q_{\theta^-}(o_{t+1},a'),
\tag{2.24}
$$

其中$d_t$表示当前试验回合是否终止，$\theta^-$为目标网络参数。损失可写为

$$
L(\theta)=\mathbb{E}\left[
    \ell\bigl(y_t-Q_{\theta}(o_t,a_t)\bigr)
    \right],
\tag{2.25}
$$

本文采用Huber损失、经验回放和周期性目标网络同步。

DQN已被用于多功能雷达认知干扰决策<sup>[69]</sup>。相对于Q表，DQN能够处理连续和高维输入，但仍可能受到价值高估、样本效率、训练振荡和动作空间结构的影响。Double DQN、Dueling网络、优先经验回放、Rainbow和迁移学习等方法均是后续扩展方向<sup>[43, 74]</sup>。

<a id="sec-2-7"></a>

## 2.7 Actor–Critic与PPO算法

Actor–Critic同时学习策略和价值函数。Actor以参数$\theta$表示策略$\pi_{\theta}(a\mid o)$，Critic以参数$\phi$估计$V_{\phi}(o)$。策略梯度基本形式为

$$
\nabla_{\theta}J(\theta)=
    \mathbb{E}\left[
    \nabla_{\theta}\log\pi_{\theta}(a_t\mid o_t)\hat A_t
    \right].
\tag{2.26}
$$

PPO通过截断新旧策略概率比限制单次更新幅度<sup>[5]</sup>。定义

$$
\rho_t(\theta)=
    \frac{\pi_{\theta}(a_t\mid o_t)}
         {\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)},
\tag{2.27}
$$

其截断代理目标为

$$
L^{\mathrm{CLIP}}(\theta)=
\mathbb{E}\left[
\min\left(
\rho_t(\theta)\hat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
\tag{2.28}
$$

本文使用广义优势估计（generalized advantage estimation，GAE）：

$$
\begin{align}
  \delta_t &= r_t+\gamma(1-d_t)V(o_{t+1})-V(o_t), \tag{2.29} \\
  \hat A_t &= \sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}. \tag{2.30}
\end{align}
$$

总损失由策略损失、价值损失和熵正则项组成。PPO更新稳定、易于扩展到参数化或混合动作，已用于雷达主动对抗、样式与功率联合优化、时序干扰决策和协同频域决策<sup>[32, 36, 92, 109]</sup>。

<a id="sec-2-8"></a>

## 2.8 LSTM-PPO时序策略

LSTM-PPO在PPO的Actor–Critic前加入循环编码器。对输入观测$o_t$，先进行特征映射

$$
e_t=f_{\mathrm{enc}}(o_t),
\tag{2.31}
$$

再通过LSTM更新隐状态和细胞状态：

$$
(h_t,c_t)=\operatorname{LSTM}(e_t,h_{t-1},c_{t-1}).
\tag{2.32}
$$

策略头和价值头分别由$h_t$产生动作分布和价值估计。训练时需要保留连续序列、正确处理序列填充，并在试验回合边界清零隐状态；若PPO参数更新发生在序列中间，还需要避免继续使用旧参数网络产生的隐状态。

循环策略理论上适合利用观测历史补偿部分可观测性，但也增加了参数数量、反向传播长度和优化难度。在完全可观测MDP下，当前状态已具备马尔可夫充分性，历史信息不再是必要输入，因此前馈PPO应当成为重要对照。第4章与第5章将在统一训练预算下对比PPO与LSTM-PPO的决策表现。

<a id="sec-2-9"></a>

## 2.9 多智能体CTDE、QMIX与MAPPO

当决策主体由单个干扰机扩展为多个协同干扰机时，各智能体既需要利用自身可获得信息独立执行，又需要在训练阶段处理团队奖励、资源耦合和协同信用分配。本文采用集中训练、分散执行（centralized training with decentralized execution，CTDE）作为统一多智能体信息边界：训练阶段允许价值函数利用全局状态，执行阶段每台干扰机仅依据自己的局部观测选择动作<sup>[47, 48]</sup>。

<a id="subsec-2-9-1"></a>

### 2.9.1 QMIX值分解

QMIX将各智能体局部动作价值$Q_i(o_i,a_i)$通过依赖全局状态的混合网络组合为团队价值<sup>[44]</sup>

$$
Q_{\mathrm{tot}}(s,\boldsymbol a)
    =f_{\mathrm{mix}}\bigl(Q_1,\ldots,Q_n,s\bigr),
\tag{2.33}
$$

并通过非负混合权重满足

$$
\frac{\partial Q_{\mathrm{tot}}}{\partial Q_i}\ge 0.
\tag{2.34}
$$

该单调性使集中式团队价值的联合贪心动作能够由各智能体分别最大化自身局部$Q_i$得到。对本文双干扰机而言，每个局部网络仅输出10个动作价值，全局状态仅在训练阶段进入混合网络，因此执行阶段不需要直接搜索100个笛卡尔积联合动作。

受单调性假设限制，QMIX无法表征所有非单调联合价值关系，本文将其作为多智能体值分解方法的代表基线，并与集中式训练分散式执行框架MAPPO进行对比。

<a id="subsec-2-9-2"></a>

### 2.9.2 MAPPO集中式Critic

MAPPO将PPO扩展到合作多智能体场景，其典型CTDE形式由分散Actor和集中式Critic构成<sup>[127]</sup>。第$i$个智能体根据局部观测$o_t^{(i)}$形成离散动作策略

$$
a_t^{(i)}\sim\pi_{\theta_i}\!\left(\cdot\mid o_t^{(i)}\right),
\tag{2.35}
$$

而训练阶段的Critic使用全局状态估计团队价值

$$
V_{\phi}(s_t).
\tag{2.36}
$$

对每个智能体定义PPO概率比

$$
\rho_{t,i}(\theta_i)
    =\frac{\pi_{\theta_i}(a_t^{(i)}\mid o_t^{(i)})}
    {\pi_{\theta_i^{\mathrm{old}}}(a_t^{(i)}\mid o_t^{(i)})},
\tag{2.37}
$$

并使用由集中式价值函数计算的团队GAE $\hat A_t$更新各Actor：

$$
L_i^{\mathrm{CLIP}}=
\mathbb E\!\left[
\min\!\left(
\rho_{t,i}\hat A_t,
\operatorname{clip}(\rho_{t,i},1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
\tag{2.38}
$$

本文两台干扰机使用独立Actor参数，以允许在对称初始资源条件下形成不同角色；两者共享同一团队奖励与集中式Critic，但执行时Actor不读取另一台干扰机的剩余资源。MAPPO与QMIX因而形成两条不同的CTDE求解路线：前者属于on-policy策略优化，后者属于off-policy多智能体值分解。

<a id="sec-2-10"></a>

## 2.10 算法关系与比较原则

本文单智能体部分保留Q-learning、DQN、PPO和LSTM-PPO四类代表方法；双干扰机扩展比较QMIX与MAPPO两种CTDE方法：

1. Q-learning表示有限离散状态下的表格型价值学习；
2. DQN表示利用深度网络逼近动作价值函数的离策略方法；
3. PPO表示基于Actor–Critic的前馈策略优化方法；
4. LSTM-PPO表示显式利用历史序列的循环策略优化方法；
5. QMIX表示以局部动作价值和集中式混合网络进行合作值分解的CTDE方法；
6. MAPPO表示以分散Actor和集中式Critic进行合作策略优化的CTDE方法。

为了使算法差异具有可解释性，同一研究问题内的比较应尽量保持环境语义、奖励函数、资源预算、训练预算以及验证和测试条件一致。模型选择应仅使用训练与验证阶段的信息，独立测试数据不参与超参数选择、训练步数确定或模型结构修改。对于在同一测试样本集上评估的算法，本文采用配对自助法分析性能指标差值及其统计置信区间。

<a id="sec-2-11"></a>

## 2.11 本章小结

本章首先以完全可观测MDP形式化雷达干扰序贯决策，随后通过观测空间和严格信念状态的理论定义引出POMDP，并说明本文采用的模式置信观测向量与严格贝叶斯信念之间的区别。在此基础上，介绍Q-learning、DQN、PPO和LSTM-PPO的基本原理，并针对双干扰机扩展给出CTDE信息边界以及QMIX值分解和MAPPO集中式Critic的理论基础。后续章节将在统一的功能级环境中分别研究完全可观测、部分可观测、混合动作和多智能体协同条件下的强化学习决策性能。

---

<a id="chap-3"></a>

# 第3章 雷达干扰决策仿真环境设计

<a id="sec-3-1"></a>

## 3.1 引言

仿真环境的定义直接决定了强化学习策略的行为边界与实验结论的可解释性。围绕雷达干扰序贯决策需求，本章构建功能级与决策级抽象仿真环境，仅保留直接刻画决策过程的雷达功能模式、威胁程度、剩余资源与归一化时间四类核心状态变量。

环境设计以公开文献所揭示的主要作用机制为依据，并采用归一化合成参数对这些机制进行实例化。多功能雷达随机行为参考随机离散事件和随机语法研究<sup>[10, 11]</sup>，强化学习干扰决策中的状态–动作–收益关系参考认知干扰研究<sup>[69, 81]</sup>，干扰样式与资源联合优化参考Pan等工作<sup>[36]</sup>，部分可观测建模参考POMDP与时序决策研究<sup>[83, 92]</sup>。本文所采用的具体转移概率、归一化效能和奖励权重均为用于算法比较的合成实验参数，不对应具体装备的实测数据。

<a id="sec-3-2"></a>

## 3.2 总体状态与简化原则

一个试验回合表示有限时长的雷达干扰决策过程。环境内部状态定义为

$$
x_t=(m_t,T_t,R_t,\tau_t),
\tag{3.1}
$$

其中，$m_t$为雷达功能模式，$T_t\in[0,1]$为归一化威胁，$R_t\in[0,1]$为剩余干扰资源，$\tau_t=t/H$为归一化时间，最大决策步数$H=96$。

上述状态变量的选取综合考虑了雷达任务状态、威胁表征、干扰资源约束和有限时域信息。Tang等在雷达智能干扰决策研究中构建了包含雷达参数、干扰机状态、电磁环境和战术态势等信息的高维状态空间，其中干扰机状态包括剩余资源，战术态势信息包括威胁等级和雷达工作模式<sup>[43]</sup>；Wang等在雷达与智能干扰机动态博弈研究中显式引入剩余博弈时间，并依据每轮识别与动作实施耗时更新剩余时域<sup>[22]</sup>。结合上述领域研究，本文面向算法比较选取与状态演化、资源可行性、任务终止及有限时域决策直接相关的四类变量，构成式(3.1)所示的紧凑状态表示。

表3.1给出主要设计环节及其文献依据。

<a id="tab-3-1"></a>

<p align="center"><strong>表 3.1　雷达干扰决策环境主要设计环节及文献依据</strong></p>

| 设计环节 | 本文实现 | 主要依据 | 处理原则 |
| :--- | :--- | :--- | :--- |
| 雷达行为 | 四类功能状态与随机转移 | <sup>[10, 11, 81]</sup> | 保留状态驻留与阶段转换，具体概率采用合成参数 |
| 状态表示 | 模式、威胁、资源、时间 | <sup>[22, 43, 81]</sup> | 各状态分量依据雷达对抗决策中的典型信息进行选取，四维组合为本文面向功能级算法比较的简化设计 |
| 干扰动作 | 三类样式与三级强度 | <sup>[36, 69]</sup> | 基础实验采用离散强度，后续扩展连续强度 |
| 资源约束 | 动作成本与剩余资源 | <sup>[36]</sup> | 显式体现即时干扰效果与长期资源消耗之间的权衡 |
| 部分可观测 | 模式置信观测向量与带噪威胁 | <sup>[83, 92]</sup> | 与完全可观测模型共用状态演化规律，仅改变可获得信息 |

<a id="sec-3-3"></a>

## 3.3 雷达功能状态与随机转移

参考多功能雷达行为建模和认知干扰研究<sup>[10, 11, 81]</sup>，本文将雷达工作过程抽象为搜索（SEARCH）、截获（ACQUIRE）、跟踪（TRACK）和高威胁（HIGH_THREAT）四类功能状态。对应的归一化威胁基准见表3.2。

<a id="tab-3-2"></a>

<p align="center"><strong>表 3.2　雷达功能状态与归一化威胁基准</strong></p>

| 状态 | 威胁基准 $T^{\mathrm{base}}$ |
| :--- | :---: |
| 搜索（SEARCH） | 0.20 |
| 截获（ACQUIRE） | 0.45 |
| 跟踪（TRACK） | 0.70 |
| 高威胁（HIGH_THREAT） | 0.95 |

无干扰条件下的名义状态转移矩阵为

$$
P_0=
\begin{bmatrix}
0.58&0.29&0.10&0.03\\
0.16&0.46&0.30&0.08\\
0.07&0.16&0.53&0.24\\
0.03&0.08&0.27&0.62
\end{bmatrix},
\tag{3.2}
$$

初始模式分布为$[0.30,0.32,0.28,0.10]$。该矩阵体现了当前功能阶段具有较高驻留概率、相邻阶段转换相对更常见的结构特征，具体数值仅作为归一化仿真参数使用。

设动作产生的即时归一化效能为$e_t$，则候选下一模式$k$的修正项定义为

$$
\delta_{t,k}=\kappa_P e_t\left(\bar T^{\mathrm{base}}-T_k^{\mathrm{base}}\right),\qquad \kappa_P=1.4,
\tag{3.3}
$$

并通过

$$
p_{t,k}=\frac{\exp\left(\ln P_0(m_t,k)+\delta_{t,k}+\epsilon_{t,k}\right)}
    {\sum_j\exp\left(\ln P_0(m_t,j)+\delta_{t,j}+\epsilon_{t,j}\right)}
\tag{3.4}
$$

得到动作条件下的下一模式概率，其中逐步扰动标准差为0.045。由此，有效干扰能够提高向低威胁状态转移的相对概率，但不会确定性地指定下一雷达模式。

<a id="sec-3-4"></a>

## 3.4 干扰动作、效能与资源模型

<a id="subsec-3-4-1"></a>

### 3.4.1 统一离散动作空间

Q-learning、DQN、PPO和LSTM-PPO采用相同的10个离散干扰动作，如表3.3所示。

<a id="tab-3-3"></a>

<p align="center"><strong>表 3.3　基础实验采用的离散干扰动作</strong></p>

| 编号 | 动作 |
| :---: | :--- |
| 0 | 不实施干扰 |
| 1–3 | 压制干扰：低、中、高强度 |
| 4–6 | 欺骗干扰：低、中、高强度 |
| 7–9 | 复合干扰：低、中、高强度 |

低、中、高三级归一化强度分别为0.35、0.65和1.0。三类有效干扰样式仅表示决策层面的压制、欺骗和复合类别，不映射至具体波形参数。

<a id="subsec-3-4-2"></a>

### 3.4.2 模式–样式效能

模式–样式先验$\eta(j,m)$如表3.4所示。

<a id="tab-3-4"></a>

<p align="center"><strong>表 3.4　干扰样式–雷达模式归一化效能先验</strong></p>

| 干扰样式 | SEARCH | ACQUIRE | TRACK | HIGH_THREAT |
| :--- | :---: | :---: | :---: | :---: |
| 压制干扰 | 0.28 | 0.42 | 0.58 | 0.48 |
| 欺骗干扰 | 0.34 | 0.55 | 0.44 | 0.35 |
| 复合干扰 | 0.38 | 0.58 | 0.63 | 0.56 |

若干扰样式为$j_t$、强度为$u_t$，则即时效能定义为

$$
e_t=\eta(j_t,m_t)u_t,
\tag{3.5}
$$

不实施干扰时$e_t=0$。干扰动作造成的即时威胁降低量为

$$
\Delta T_t^{\mathrm{jam}}=0.22e_t.
\tag{3.6}
$$

采样得到下一雷达模式后，威胁状态更新为

$$
T_{t+1}=\operatorname{clip}\left(T_{m_{t+1}}^{\mathrm{base}}-\Delta T_t^{\mathrm{jam}}+\xi_t,0,1\right),
\tag{3.7}
$$

其中$\xi_t\sim\mathcal N(0,0.025^2)$。

<a id="subsec-3-4-3"></a>

### 3.4.3 资源消耗与动作可执行性

设干扰样式基础成本为$c_j$、强度成本尺度为$s_u$，则

$$
C_t=c_{j_t}s_{u_t},\qquad R_{t+1}=\max(0,R_t-C_t).
\tag{3.8}
$$

三类有效干扰样式的基础成本分别为0.035、0.030和0.045，低、中、高三级强度对应的成本尺度分别为0.6、1.0和1.4。对于单干扰机环境，当剩余资源不足以支持当前动作时，优先执行同类较低强度动作，必要时退化为不实施干扰；双干扰机算法则在动作选择阶段直接排除资源条件下不可执行的动作。两种处理方式分别对应不同的实验设定：第4、5章允许单干扰机策略输出超预算动作，并将动作回退次数作为动作可执行性的评价指标；第6章面对100种联合动作组合时引入资源可行性掩码，以过滤不可执行组合并提升探索效率。因此，动作回退次数仅在同一动作约束条件下进行对比，不跨单、双干扰机章节直接横向比较。

<a id="sec-3-5"></a>

## 3.5 奖励函数与终止条件

<a id="subsec-3-5-1"></a>

### 3.5.1 任务目标对齐奖励

若奖励函数仅包含即时威胁抑制、资源成本与高威胁惩罚，则在任务成功提前终止时，累计回报未必与“在更短时间内完成任务”的目标完全一致。为此，本文在基础威胁与资源项之外综合引入成功终止奖励与逐步时间代价，将奖励函数定义为

$$
\begin{split}
    r_t={}&\Delta T_t^{\mathrm{jam}}
        -0.22C_t
        -0.08\mathbb I(m_{t+1}=\mathrm{HIGH\_THREAT})\\
        &+0.25\mathbb I(\mathrm{success}_t)
        -\frac{0.10}{H},\qquad H=96.
\end{split}
\tag{3.9}
$$

其中，$\mathbb I(\mathrm{success}_t)=1$仅在满足成功终止条件的时刻成立。每执行一步产生$0.10/96$的时间代价，因此完整96步决策时域内的累计时间代价最多为$-0.10$。

式(3.9)的设计遵循三项原则：第一，成功奖励仅与统一终止条件相关，不针对特定算法设置；第二，时间代价的量级小于主要威胁抑制收益，用以区分“同样成功但完成速度不同”的策略，而非替代威胁抑制与资源消耗之间的基本权衡；第三，单机离散策略、LSTM-PPO、混合动作策略以及双机QMIX、MAPPO均采用一致的奖励结构，确保各方法在同一任务目标下接受比较。

式(3.9)给出的累计回报是由威胁抑制、资源消耗、高威胁风险、成功终止与时间效率共同构成的复合效用指标，并不要求平均回报与成功率、平均任务长度或资源消耗中的任一单项指标严格单调对应。因此，后续实验同时报告多项任务指标，从累计效用、任务成功、完成速度与资源利用等维度综合评价策略性能。

<a id="subsec-3-5-2"></a>

### 3.5.2 终止条件

一个试验回合在满足以下任一条件时结束：

1. 若$T_{t+1}<0.10$，认为干扰任务成功并终止；
2. 若达到最大决策步数$H=96$且仍未成功，则结束当前试验回合。

<a id="sec-3-6"></a>

## 3.6 完全可观测与部分可观测条件

在完全可观测条件下，策略直接获得真实雷达模式和威胁状态：

$$
o_t^{\mathrm{MDP}}=[\boldsymbol e(m_t),T_t,R_t,\tau_t]\in\mathbb R^7,
\tag{3.10}
$$

其中，$\boldsymbol e(m_t)$为雷达模式的4维独热编码（one-hot）。Q-learning进一步将威胁、资源和时间分别离散为5、5和8档，理论最大离散状态数为$4\times5\times5\times8=800$。

在部分可观测条件下，底层状态转移和资源模型保持不变，仅限制策略能够获得的信息：

$$
o_t^{\mathrm{POMDP}}=[\boldsymbol b_t,\hat T_t,R_t,\tau_t]\in\mathbb R^7,
\tag{3.11}
$$

其中，$\boldsymbol b_t$为模式置信观测向量，$\hat T_t$为带噪威胁估计。每个试验回合的模式误识别概率$p_e$从区间$[0.12,0.24]$内采样，威胁观测噪声标准差从区间$[0.025,0.075]$内采样。设当前模式识别结果为$\widetilde m_t$、模式总数为$M=4$。实现中首先以概率$p_e$将真实模式误识别为其余$M-1$类之一，再令$\rho=p_e/2$，按

$$
b_{t,k}=\begin{cases}
        1-\rho, & k=\widetilde m_t,\\
        \rho/(M-1), & k\neq\widetilde m_t
    \end{cases}
\tag{3.12}
$$

构造4维模式置信观测向量。该向量基于当前识别结果构建平滑置信编码，用以保留模式不确定性信息（并未按历史观测执行贝叶斯后验递推）。真实雷达模式和威胁仅用于环境状态演化及离线统计，不进入策略输入。

<a id="tab-3-5"></a>

<p align="center"><strong>表 3.5　完全可观测与部分可观测场景的主要差异</strong></p>

| 项目 | 完全可观测条件 | 部分可观测条件 |
| :--- | :--- | :--- |
| 策略输入维数 | 7 | 7 |
| 模式信息 | 真实独热编码 | 模式置信观测向量 |
| 威胁信息 | 当前真实值 | 带噪估计值 |
| 资源与时间 | 真实可用量 | 真实可用量 |
| 模式转移、效能、资源 | 相同 | 相同 |
| 奖励与终止 | 式(3.9) | 式(3.9) |
| 主要用途 | 完全可观测算法比较 | 信息受限与时序记忆研究 |

由于部分可观测环境在观测生成过程中引入了额外随机采样，即使使用相同随机种子，两类场景的逐回合状态轨迹也不完全重合，因此跨场景对比仅用于描述性比较，而同一场景内的算法比较则在同一测试种子集上进行配对统计检验。

<a id="sec-3-7"></a>

## 3.7 实验样本划分与可复现性

训练、验证和最终测试采用相互独立且互不重叠的随机样本集合。各算法的超参数、训练预算和模型选择规则在最终测试前确定；最终测试共包含1000个试验回合，仅用于评价已确定策略的性能，不参与超参数选择、训练预算判断或后续结构调整。所有环境与实验过程均由显式随机种子控制，以确保结果可复现；独立测试阶段的算法性能差异采用配对自助法（paired bootstrap）构建95%置信区间进行统计分析。

<a id="sec-3-8"></a>

## 3.8 本章小结

本章构建了一个紧凑、统一的雷达干扰决策仿真环境。环境维护雷达模式、威胁程度、剩余资源和时间四类核心变量；基础实验采用10个离散干扰动作，并通过模式–样式效能、随机模式转移、威胁更新和资源消耗形成闭环决策过程，在威胁抑制、资源消耗和高威胁惩罚基础上引入成功终止奖励和逐步时间代价，使累计回报与任务成功及完成速度具有更一致的优化方向。

在统一的状态演化模型基础上，本文分别定义了7维完全可观测状态和7维部分可观测观测量，并建立了相互独立的训练、验证与最终测试流程，为后续完全可观测算法比较、部分可观测决策、混合动作和双干扰机协同学习提供了统一研究基础。

---

<a id="chap-4"></a>

# 第4章 完全可观测条件下的强化学习干扰决策方法研究

<a id="sec-4-1"></a>

## 4.1 引言

第3章建立了采用任务目标对齐奖励的雷达干扰决策环境。本章在完全可观测条件下首先比较Q-learning、DQN、PPO和LSTM-PPO。四种算法具有一致的环境状态语义和信息边界，并采用相同的离散动作空间、资源约束和终止规则；其中Q-learning将相同状态信息离散化为表格状态，三种深度方法使用7维状态或状态序列，以分析不同类型强化学习方法在同一决策问题中的性能差异。在此基础上，以PPO为统一策略优化基线，将三级离散干扰强度扩展为连续强度，进一步比较离散PPO、扁平混合动作PPO（Flat Hybrid-PPO）和层次混合动作PPO（Hierarchical Hybrid-PPO），考察动作表示方式对资源使用、动作可执行性和任务性能的影响。

<a id="sec-4-2"></a>

## 4.2 实验设置

<a id="subsec-4-2-1"></a>

### 4.2.1 训练、验证与独立测试

为保证算法比较的一致性，所有单干扰机方法采用相同的训练随机条件。训练阶段使用固定训练样本序列，模型选择阶段使用与训练过程相互独立的200个验证回合。时间感知Q-learning最多训练25000个回合，每2500个回合进行一次验证；DQN、PPO和LSTM-PPO的最大训练预算均为150000个环境交互步，每5000步进行一次验证。候选模型按照“验证平均回报优先、验证成功率次优、若仍相同则优先选择较早训练阶段模型”的预定规则进行选择。

完成模型选择后，使用与训练和验证过程相互独立的1000个测试回合进行最终评价。测试样本仅用于最终性能比较，不参与超参数确定、训练预算选择和模型选择。

<a id="tab-4-1"></a>

<p align="center"><strong>表 4.1　完全可观测条件下四种算法的实验设置</strong></p>

| 项目 | Q-learning | DQN | PPO | LSTM-PPO |
| :--- | :---: | :---: | :---: | :---: |
| 信息条件 | 完全可观测 | 完全可观测 | 完全可观测 | 完全可观测 |
| 策略输入 | 4元离散状态 | 7维状态 | 7维状态 | 7维状态序列 |
| 最大训练预算 | 25000回合 | 150000步 | 150000步 | 150000步 |
| 验证回合数 | 200 | 200 | 200 | 200 |
| 最终测试回合数 | 1000 | 1000 | 1000 | 1000 |
| 测试期间是否学习 | 否 | 否 | 否 | 否 |

<a id="subsec-4-2-2"></a>

### 4.2.2 算法配置与模型选择

时间感知Q-learning采用初始学习率$\alpha_0=0.10$并结合按状态–动作访问次数衰减的学习率机制，折扣因子$\gamma=0.99$，$\epsilon$由1.0经2000回合线性衰减至0.05，并采用

$$
s_t^Q=(m_t,\mathrm{threat\ bin},\mathrm{resource\ bin},\mathrm{time\ bin})
\tag{4.1}
$$

作为表格状态。威胁和资源分别离散为5档，时间离散为8档，理论最大状态数为$4\times5\times5\times8=800$。

DQN采用两层128单元ReLU网络；PPO采用Actor与Critic骨干解耦的两层128单元MLP网络并施加线性学习率衰减；LSTM-PPO在相同7维输入基础上采用Actor与Critic解耦的循环骨干结构。三种深度强化学习方法的折扣因子均为0.99。

验证集上的模型选择结果见表4.2。Q-learning在17500回合处入选；DQN、PPO和LSTM-PPO分别在125000、95000和150000个环境交互步处入选。

<a id="tab-4-2"></a>

<p align="center"><strong>表 4.2　完全可观测条件下基础算法的模型选择结果</strong></p>

| 算法 | 选中训练位置 | 验证平均回报 | 验证成功率 |
| :--- | ---: | ---: | ---: |
| Q-learning | 17500回合 | 0.634878 | 0.755 |
| DQN | 125000步 | 0.757520 | 0.765 |
| PPO | 95000步 | 0.669047 | 0.835 |
| LSTM-PPO | 150000步 | 0.635877 | 0.750 |

<a id="sec-4-3"></a>

## 4.3 基础算法的训练与验证过程

由于Q-learning以训练回合计量、而深度强化学习方法以环境交互步数计量，Q-learning的模型选择与验证结果由表4.2直接给出。图4.1与图4.2分别给出DQN、PPO和LSTM-PPO在100回合移动平均下的训练回报及在固定验证集上的平均回报，其中最终模型依据验证集表现确定。

<a id="fig-4-1"></a>

![图 4.1 完全可观测条件下三种深度强化学习方法的训练回报曲线](figures/windows_cuda_mdp_deep_training_return.png)

<p align="center"><strong>图 4.1　完全可观测条件下三种深度强化学习方法的训练回报曲线</strong></p>

<a id="fig-4-2"></a>

![图 4.2 完全可观测条件下三种深度强化学习方法的验证回报曲线](figures/windows_cuda_mdp_validation.png)

<p align="center"><strong>图 4.2　完全可观测条件下三种深度强化学习方法的验证回报曲线</strong></p>

训练曲线表明，三种深度方法均存在较明显的回合级随机波动，验证回报也并非随训练步数单调提高。因此，本文不将训练末端策略默认作为最终模型，而是按照独立验证集上的预定规则选择最终模型。

<a id="sec-4-4"></a>

## 4.4 评价指标与统计方法

最终评价指标包括平均回报、成功率、达到最大步数比例、平均任务长度、资源消耗及动作回退次数。对于同一测试回合上的算法性能差值，基于1000组共享测试回合开展2000次配对自助法重采样，计算差值的95%置信区间。

<a id="sec-4-5"></a>

## 4.5 完全可观测条件下的基础算法测试结果

表4.3给出四种基础算法的最终测试结果。

<a id="tab-4-3"></a>

<p align="center"><strong>表 4.3　完全可观测条件下四种基础算法的最终测试结果</strong></p>

| 算法 | 平均回报 | 成功率 | 最大步数比例 | 平均长度 | 资源消耗 | 回退次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning | 0.633550 | 0.778 | 0.222 | 28.671 | 0.527819 | 15.619 |
| DQN | **0.735577** | 0.799 | 0.201 | 30.489 | 0.567229 | 13.460 |
| PPO | 0.707281 | **0.853** | **0.147** | **20.108** | **0.405256** | **11.394** |
| LSTM-PPO | 0.586742 | 0.754 | 0.246 | 31.357 | 0.515672 | 18.251 |

从点估计结果看，DQN取得最高平均回报0.735577；PPO的平均回报为0.707281，与DQN较为接近，但在任务成功率（0.853）、平均任务长度（20.108步）、资源消耗（0.405256）与动作回退次数（11.394次）四项指标上均为最优。引入时间离散化与按访问次数衰减学习率后的Q-learning取得了0.633550的平均回报和0.778的成功率，高于LSTM-PPO的0.586742和0.754，但总体回报仍低于两个前馈深度策略。

<a id="sec-4-6"></a>

## 4.6 关键算法差异分析

<a id="subsec-4-6-1"></a>

### 4.6.1 DQN与PPO

DQN相对PPO的平均回报差为0.028297，其95%置信区间为$[-0.019749,0.073573]$，区间包含0，因此当前1000个测试回合尚不足以支持二者在平均回报上存在明确差异。

与此同时，DQN相对PPO的成功率差为$-0.054$（95%置信区间$[-0.081,-0.027]$），平均任务长度增加10.381步（区间$[8.202,12.573]$），资源消耗增加0.161973（区间$[0.144711,0.180400]$），动作回退增加2.066次（区间$[0.182,3.861]$）。由此可见，二者的累计回报在统计上无显著差异，而PPO在任务成功率、完成速度、资源利用效率与动作可执行性方面均具有显著优势。

<a id="subsec-4-6-2"></a>

### 4.6.2 PPO与LSTM-PPO

PPO相对LSTM-PPO的平均回报差为0.120539，95%置信区间为$[0.077666,0.163056]$；成功率差为0.099，区间为$[0.076,0.121]$；平均任务长度减少11.249步，区间为$[-13.246,-9.231]$；资源消耗降低0.110416，区间为$[-0.126905,-0.093861]$；动作回退减少6.857次，区间为$[-8.573,-5.139]$。各项置信区间均不包含0，表明在当前信息完备的完全可观测环境中，前馈PPO在所有主要性能指标上均明显优于引入循环状态的LSTM-PPO。

<a id="subsec-4-6-3"></a>

### 4.6.3 Q-learning基线

时间感知Q-learning相对DQN的平均回报差为$-0.102027$，95%置信区间为$[-0.149724,-0.054399]$；成功率差为$-0.021$，区间为$[-0.048,0.009]$（包含0）；资源消耗反而比DQN低0.039410（区间$[-0.055275,-0.023074]$）。

相对PPO，Q-learning的平均回报差为$-0.073730$（区间$[-0.107171,-0.039418]$），成功率差为$-0.075$（区间$[-0.094,-0.055]$），平均任务长度增加8.563步，资源消耗增加0.122563。此外，Q-learning相对LSTM-PPO的平均回报高0.046808（区间$[0.001984,0.091062]$）。结果表明，结合时间离散化与按访问次数学习率衰减的表格Q-learning在紧凑型MDP问题中能够形成具备一定竞争力的策略，但在连续状态表征充分的完全可观测条件下，总体回报仍低于前馈DQN与PPO。

<a id="sec-4-7"></a>

## 4.7 完全可观测条件下的混合动作扩展

<a id="subsec-4-7-1"></a>

### 4.7.1 混合动作建模

前述Q-learning、DQN、PPO和LSTM-PPO均采用第3章定义的10个离散动作，其中三类主动干扰样式分别设置低、中、高三级强度。为考察动作表示方式本身的影响，本节保持完全可观测状态、雷达状态转移规律、奖励函数和最终测试流程不变，仅将主动干扰强度扩展为连续变量$u_t\in[0,1]$。

对于扁平混合动作PPO，动作表示为

$$
a_t=(j_t,u_t),
\tag{4.2}
$$

其中$j_t$表示干扰样式。策略采用类别分布描述样式选择，并采用条件Beta分布描述连续干扰强度：

$$
\pi(a_t\mid s_t)=\pi_j(j_t\mid s_t)\pi_u(u_t\mid j_t,s_t).
\tag{4.3}
$$

当选择不实施干扰时，不再生成连续强度；其余情况下，连续强度直接进入第3章定义的干扰效能和资源消耗模型，而不重新量化为离散等级。连续强度的成本尺度以$(u,s_u)=(0,0)$、$(0.35,0.6)$、$(0.65,1.0)$和$(1.0,1.4)$为锚点进行分段线性插值。若策略提出的连续强度在当前剩余资源下不可执行，则保持所选干扰样式不变，优先将强度下调至当前资源能够承担的最大值；仅当剩余资源无法支持正的可执行强度时，才退化为不实施干扰。因此，混合动作实验中的动作回退既可能表示连续强度被下调，也可能表示最终退化为不实施干扰。

为进一步分离“是否实施干扰”和“采用何种干扰”，Hierarchical Hybrid-PPO采用

$$
s_t\rightarrow g_t\rightarrow j_t\rightarrow u_t,
\tag{4.4}
$$

其中$g_t\in\{0,1\}$表示是否实施干扰；当$g_t=1$时，再选择主动干扰类型并生成与该类型对应的连续强度。该层次结构仅改变动作生成方式，不增加策略可获得的环境信息。

<a id="subsec-4-7-2"></a>

### 4.7.2 模型选择与训练过程

两种混合动作策略与离散PPO均采用150000个环境交互步的最大训练预算，每5000步在固定200个验证回合上评价一次。完全可观测条件下，Flat Hybrid-PPO与Hierarchical Hybrid-PPO分别选择140000步和125000步模型；离散PPO选择95000步模型。对应模型选择结果列于表4.4。

<a id="tab-4-4"></a>

<p align="center"><strong>表 4.4　完全可观测条件下PPO与混合动作策略的模型选择结果</strong></p>

| 策略 | 选中步数 | 验证平均回报 | 验证成功率 |
| :--- | ---: | ---: | ---: |
| PPO | 95000 | 0.669047 | 0.835 |
| Flat Hybrid-PPO | 140000 | 0.505060 | 0.710 |
| Hierarchical Hybrid-PPO | 125000 | 0.712568 | 0.825 |

图4.3给出Flat Hybrid-PPO和Hierarchical Hybrid-PPO在100回合移动平均下的训练回报变化。两类方法在训练过程中均存在明显波动，并未呈单调上升趋势，因此均依据固定验证集上的表现确定最终模型。

<a id="fig-4-3"></a>

![图 4.3 完全可观测条件下两种混合动作PPO的训练回报曲线](figures/windows_cuda_mdp_hybrid_training_return.png)

<p align="center"><strong>图 4.3　完全可观测条件下两种混合动作PPO的训练回报曲线</strong></p>

<a id="subsec-4-7-3"></a>

### 4.7.3 最终测试结果与分析

<a id="tab-4-5"></a>

<p align="center"><strong>表 4.5　完全可观测条件下PPO与混合动作策略的最终测试结果</strong></p>

| 策略 | 平均回报 | 成功率 | 最大步数比例 | 平均长度 | 资源消耗 | 回退次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO | **0.707281** | **0.853** | **0.147** | **20.108** | **0.405256** | 11.394 |
| Flat Hybrid-PPO | 0.602114 | 0.800 | 0.200 | 26.473 | 0.455903 | 9.878 |
| Hierarchical Hybrid-PPO | 0.681048 | 0.834 | 0.166 | 23.677 | 0.434637 | **2.636** |

PPO相对Flat Hybrid-PPO的平均回报高0.105167，95%配对自助置信区间为$[0.066386,0.141537]$；成功率高0.053，区间为$[0.033,0.075]$；平均任务长度减少6.365步，区间为$[-8.093,-4.582]$；资源消耗降低0.050647，区间为$[-0.062619,-0.038602]$；但动作回退平均多1.516次，区间为$[0.123,2.871]$。因此，在完全可观测条件下，离散PPO在累计回报、成功率和资源效率上均显著优于扁平混合动作策略。

PPO相对Hierarchical Hybrid-PPO的平均回报差为0.026233，95%置信区间为$[-0.014622,0.067351]$；成功率差为0.019，区间为$[-0.002,0.041]$。两项核心指标的置信区间均包含0，表明层次混合动作策略在总体回报和成功率上已接近离散PPO；不过，PPO的任务长度仍短3.569步（区间$[-5.315,-1.859]$）、资源消耗少0.029381（区间$[-0.040270,-0.018829]$），而Hierarchical Hybrid-PPO的动作回退平均仅2.636次，比PPO大幅减少8.758次（区间$[7.240,10.344]$）。

Flat Hybrid-PPO相对Hierarchical Hybrid-PPO的平均回报低0.078934（95%置信区间$[-0.112501,-0.043253]$），成功率低0.034（区间$[-0.053,-0.015]$），平均任务长度增加2.796步（区间$[1.287,4.222]$），资源消耗增加0.021266（区间$[0.010951,0.030952]$），动作回退多7.242次（区间$[6.225,8.249]$）。各项区间均不包含0，表明将“是否实施干扰”与“干扰样式及连续强度”显式解耦的层次化动作组织方式，在完全可观测条件下全面优于扁平式混合动作结构。

总体而言，在当前功能级环境中，增加连续强度自由度并不必然带来更高的累计回报，但采用层次化动作组织能够有效缓解扁平混合动作的优化困难，在保持接近离散PPO回报与成功率的同时显著降低动作回退。第5章将在部分可观测信息条件下继续开展同类动作表示对比。

<a id="sec-4-8"></a>

## 4.8 本章小结

本章在完全可观测条件下从算法结构和动作表示两个层面研究单干扰机强化学习决策。统一离散动作比较中，DQN取得最高平均回报0.735577，PPO为0.707281，二者平均回报差的置信区间包含0，但PPO在任务成功率（0.853）、任务长度和资源消耗方面表现更优。PPO相对LSTM-PPO在全部主要指标上均具有明确优势。结合时间离散化与按访问次数学习率衰减的Q-learning取得了0.633550的平均回报，超过LSTM-PPO但仍低于DQN与PPO。

在完全可观测混合动作扩展中，Flat Hybrid-PPO与Hierarchical Hybrid-PPO分别将离散强度改为连续强度，并采用扁平式或层次式动作组织。Hierarchical Hybrid-PPO在回报、成功率、任务效率和动作回退上全面优于Flat Hybrid-PPO，并在回报与成功率上接近离散PPO，同时将动作回退大幅降至2.636次。下一章在保持状态转移、干扰效能、资源模型、奖励函数和测试流程一致的条件下，引入模式识别误差和威胁测量噪声，研究部分可观测条件下算法结构与动作表示的性能。

---

<a id="chap-5"></a>

# 第5章 部分可观测条件下的深度强化学习干扰决策研究

<a id="sec-5-1"></a>

## 5.1 引言

本章保持第3章所定义的雷达状态转移、干扰效能、资源模型、奖励函数和终止机制不变，仅限制策略能够获得的状态信息。具体而言，将真实雷达模式替换为模式置信观测向量，将真实威胁替换为带噪估计值，从而构成7维部分可观测观测量。该模式向量能够表示当前模式识别结果的不确定性，但并非依据完整观测历史进行贝叶斯递推得到的严格信念状态。考虑到将连续置信向量直接压缩为单一$\arg\max$类别会损失观测不确定性信息，本章首先选择DQN、PPO和LSTM-PPO三种深度强化学习方法进行比较，并进一步沿用第4章的混合动作建模，在相同部分可观测条件下比较离散PPO、Flat Hybrid-PPO和Hierarchical Hybrid-PPO，以分析信息不完备与动作表示复杂度共同作用时的策略表现。由于观测误差设定固定，本章结果与第4章完全可观测结果之间的对比主要用于刻画两类信息条件下的策略表现差异。

<a id="sec-5-2"></a>

## 5.2 观测模型与实验设置

部分可观测条件下的策略输入为

$$
o_t=[\boldsymbol b_t,\hat T_t,R_t,\tau_t]\in\mathbb R^7,
\tag{5.1}
$$

其中$\boldsymbol b_t\in\mathbb R^4$为第3章定义的模式置信观测向量，$\hat T_t$为带噪威胁估计。每个试验回合的模式误识别概率从区间$[0.12,0.24]$内采样，威胁测量噪声标准差从区间$[0.025,0.075]$内采样。真实模式和真实威胁仅用于环境状态演化及离线分析，不作为策略输入。

DQN、PPO和LSTM-PPO采用相同训练随机条件，最大训练预算均为150000个环境交互步，每5000步使用固定的200个验证回合评价一次。模型选择完成后，统一使用与训练和验证过程相互独立的1000个测试回合进行最终评价。

<a id="tab-5-1"></a>

<p align="center"><strong>表 5.1　部分可观测条件下三种深度强化学习算法的实验设置</strong></p>

| 项目 | DQN | PPO | LSTM-PPO |
| :--- | :---: | :---: | :---: |
| 信息条件 | 部分可观测 | 部分可观测 | 部分可观测 |
| 策略输入 | 7维观测 | 7维观测 | 7维观测序列 |
| 最大训练预算 | 150000步 | 150000步 | 150000步 |
| 验证回合数 | 200 | 200 | 200 |
| 最终测试回合数 | 1000 | 1000 | 1000 |
| 测试期间是否学习 | 否 | 否 | 否 |

验证集上的模型选择结果见表5.2。DQN、PPO和LSTM-PPO分别选择训练至135000、50000和80000个环境交互步时的模型参数。

<a id="tab-5-2"></a>

<p align="center"><strong>表 5.2　部分可观测条件下三种基础算法的模型选择结果</strong></p>

| 算法 | 选中训练位置 | 验证平均回报 | 验证成功率 |
| :--- | ---: | ---: | ---: |
| DQN | 135000步 | 0.817255 | 0.825 |
| PPO | 50000步 | 0.748943 | 0.885 |
| LSTM-PPO | 80000步 | 0.682712 | 0.850 |

<a id="sec-5-3"></a>

## 5.3 基础算法的训练与验证过程

图5.1与图5.2分别给出DQN、PPO和LSTM-PPO在部分可观测条件下的训练回报曲线（100回合移动平均）及在固定200回合验证集上的平均回报，其中最终模型依据验证集表现确定。

<a id="fig-5-1"></a>

![图 5.1 部分可观测条件下三种深度强化学习方法的训练回报曲线](figures/windows_cuda_pomdp_deep_training_return.png)

<p align="center"><strong>图 5.1　部分可观测条件下三种深度强化学习方法的训练回报曲线</strong></p>

<a id="fig-5-2"></a>

![图 5.2 部分可观测条件下三种深度强化学习方法的验证回报曲线](figures/windows_cuda_pomdp_validation.png)

<p align="center"><strong>图 5.2　部分可观测条件下三种深度强化学习方法的验证回报曲线</strong></p>

训练与验证曲线表明，三种基础深度方法均存在明显的阶段性波动，较晚的训练位置并不必然对应更高的独立验证回报。因此，本章以训练曲线描述优化过程，以独立验证集确定最终模型，并将最终测试保留至模型选择完成后进行。

<a id="sec-5-4"></a>

## 5.4 部分可观测条件下的基础算法测试结果

表5.3给出三种深度强化学习算法的最终测试结果。

<a id="tab-5-3"></a>

<p align="center"><strong>表 5.3　部分可观测条件下三种深度强化学习算法的最终测试结果</strong></p>

| 算法 | 平均回报 | 成功率 | 最大步数比例 | 平均长度 | 资源消耗 | 回退次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | **0.721991** | 0.779 | 0.221 | 31.239 | 0.550497 | 15.309 |
| PPO | 0.685396 | **0.860** | **0.140** | **19.761** | **0.397290** | **7.323** |
| LSTM-PPO | 0.591404 | 0.811 | 0.189 | 23.890 | 0.424245 | 14.512 |

从点估计结果看，DQN的平均回报0.721991略高于PPO的0.685396；PPO的成功率为0.860，高于DQN的0.779，同时具有更短的任务过程（19.761步）、更低的资源消耗（0.397290）和更少的动作回退（7.323次）。LSTM-PPO的成功率为0.811，高于DQN但低于PPO，而平均回报（0.591404）低于DQN和PPO。

按第3章式(3.9)的奖励构造，平均回报为多项任务指标共同构成的综合效用，而非成功率或资源效率的单一代理指标；因此DQN的平均回报点估计略高与PPO在成功率、任务长度和资源消耗上的优势并不矛盾，反映了不同策略在威胁抑制、终止效率与资源开销之间的权衡差异。

<a id="sec-5-5"></a>

## 5.5 算法差异分析

<a id="subsec-5-5-1"></a>

### 5.5.1 DQN与PPO

DQN相对PPO的平均回报差为0.036595，95%配对自助置信区间为$[-0.002879,0.076105]$，其中包含0。因此，基于当前1000个测试回合，尚不能认为两种方法的累计回报存在明确差异。与此同时，DQN的成功率低0.081，对应区间为$[-0.104,-0.058]$；平均任务长度增加11.478步，区间为$[9.482,13.586]$；资源消耗增加0.153207，区间为$[0.134378,0.172347]$；动作回退增加7.986次，区间为$[6.562,9.576]$。由此可见，PPO在任务成功率、完成速度、资源利用效率与动作可执行性方面均优于DQN，而二者的平均回报在统计上无显著差异。

<a id="subsec-5-5-2"></a>

### 5.5.2 PPO与LSTM-PPO

PPO相对LSTM-PPO的平均回报差为0.093992，95%置信区间为$[0.059911,0.130469]$；成功率差为0.049，区间为$[0.029,0.069]$；平均任务长度差为$-4.129$步，区间为$[-5.781,-2.472]$；资源消耗差为$-0.026955$，区间为$[-0.036636,-0.017592]$；回退次数差为$-7.189$次，区间为$[-8.662,-5.667]$。上述区间均不包含0，说明在本文观测不确定性设置下，本次训练得到的前馈PPO在平均回报、成功率、任务长度、资源消耗及动作回退等指标上均优于LSTM-PPO。

这一结果不能简单解释为“LSTM不适用于部分可观测问题”。本文的部分可观测环境仍保留较强的当前时刻信息：资源和时间完全可见，模式识别不确定性又通过4维模式置信向量直接提供给策略。在观测时延、连续缺失或严重状态混叠等条件下，历史信息的边际价值可能进一步提高。

<a id="sec-5-6"></a>

## 5.6 完全可观测与部分可观测条件的描述性比较

表5.4给出三个深度策略在两类信息条件下的点估计结果。

<a id="tab-5-4"></a>

<p align="center"><strong>表 5.4　三种深度强化学习算法在两类信息条件下的实验结果比较</strong></p>

| 算法 | MDP回报 | POMDP回报 | MDP成功率 | POMDP成功率 |
| :--- | ---: | ---: | ---: | ---: |
| DQN | 0.735577 | 0.721991 | 0.799 | 0.779 |
| PPO | 0.707281 | 0.685396 | 0.853 | 0.860 |
| LSTM-PPO | 0.586742 | 0.591404 | 0.754 | 0.811 |

部分可观测条件并未使所有算法产生相同方向和幅度的性能变化：DQN的平均回报与成功率均略有下降，PPO平均回报略有下降而成功率保持在0.860的高位，LSTM-PPO则在部分可观测条件下回报略有回升且成功率由0.754提高至0.811。由于两类场景中的策略分别训练且POMDP观测生成引入了额外随机性，跨场景差异仅用于描述性比较。

<a id="sec-5-7"></a>

## 5.7 时序记忆的作用边界

完全可观测条件下，PPO相对LSTM-PPO的平均回报差为0.120539、成功率差为0.099；部分可观测条件下，PPO相对LSTM-PPO的平均回报差收窄至0.093992、成功率差收窄至0.049，但两项置信区间仍均不包含0。两种信息条件下，本次训练得到的LSTM-PPO均未在总体回报上超过前馈PPO，说明循环结构本身并不能保证在当前观测模型中带来性能增益。

<a id="sec-5-8"></a>

## 5.8 部分可观测条件下的混合动作扩展

<a id="subsec-5-8-1"></a>

### 5.8.1 模型设置与训练过程

本节沿用第4章定义的两种混合动作策略，不再改变动作语义：Flat Hybrid-PPO采用“干扰样式+连续强度”的扁平参数化，Hierarchical Hybrid-PPO采用“是否干扰–干扰样式–连续强度”的层次参数化。与第4章相比，唯一变化是策略输入由完全可观测状态$s_t$替换为本章定义的部分可观测观测量$o_t$，即

$$
\pi(a_t\mid o_t)=\pi_j(j_t\mid o_t)\pi_u(u_t\mid j_t,o_t),
\tag{5.2}
$$

层次策略相应采用$o_t\rightarrow g_t\rightarrow j_t\rightarrow u_t$。因此，本节用于考察在观测信息受限时，连续强度和层次动作表示是否仍能形成稳定的任务性能优势。

两种混合动作策略与离散PPO均采用150000个环境交互步的最大训练预算，每5000步在固定200个验证回合上评价一次。部分可观测条件下，Flat Hybrid-PPO与Hierarchical Hybrid-PPO分别选择150000步和145000步模型；离散PPO选择50000步模型。对应模型选择结果列于表5.5。

<a id="tab-5-5"></a>

<p align="center"><strong>表 5.5　部分可观测条件下PPO与混合动作策略的模型选择结果</strong></p>

| 策略 | 选中步数 | 验证平均回报 | 验证成功率 |
| :--- | ---: | ---: | ---: |
| PPO | 50000 | 0.748943 | 0.885 |
| Flat Hybrid-PPO | 150000 | 0.693912 | 0.795 |
| Hierarchical Hybrid-PPO | 145000 | 0.770078 | 0.850 |

图5.3给出两种混合动作PPO在100回合移动平均下的训练回报变化。两类方法在训练过程中均存在明显波动，并未呈单调上升趋势，因此均依据固定验证集上的表现确定最终模型。

<a id="fig-5-3"></a>

![图 5.3 部分可观测条件下两种混合动作PPO的训练回报曲线](figures/windows_cuda_pomdp_hybrid_training_return.png)

<p align="center"><strong>图 5.3　部分可观测条件下两种混合动作PPO的训练回报曲线</strong></p>

<a id="subsec-5-8-2"></a>

### 5.8.2 最终测试结果与分析

<a id="tab-5-6"></a>

<p align="center"><strong>表 5.6　部分可观测条件下PPO与混合动作策略的最终测试结果</strong></p>

| 策略 | 平均回报 | 成功率 | 最大步数比例 | 平均长度 | 资源消耗 | 回退次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO | **0.685396** | **0.860** | **0.140** | **19.761** | **0.397290** | **7.323** |
| Flat Hybrid-PPO | 0.555857 | 0.717 | 0.283 | 34.119 | 0.514798 | 10.911 |
| Hierarchical Hybrid-PPO | 0.614605 | 0.763 | 0.237 | 30.045 | 0.487188 | 7.770 |

PPO相对Flat Hybrid-PPO的平均回报高0.129539，95%区间为$[0.089131,0.167785]$；成功率高0.143，区间为$[0.118,0.169]$；平均任务长度减少14.358步，资源消耗降低0.117508，动作回退减少3.588次，相关区间均不包含0。相对Hierarchical Hybrid-PPO，PPO的平均回报高0.070791，区间为$[0.033735,0.108158]$；成功率高0.097，区间为$[0.073,0.120]$；平均任务长度减少10.284步，资源消耗降低0.089898，而动作回退差为$-0.447$次（区间$[-1.444,0.534]$，包含0），二者回退水平较为接近。

Flat Hybrid-PPO相对Hierarchical Hybrid-PPO的平均回报低0.058748（95%区间$[-0.085092,-0.034931]$），成功率低0.046（区间$[-0.061,-0.032]$），平均任务长度增加4.074步（区间$[2.948,5.246]$），资源消耗增加0.027610（区间$[0.020286,0.035413]$），动作回退多3.141次（区间$[2.593,3.687]$）。与完全可观测场景一致，层次策略在所有指标上均显著优于扁平混合动作策略，但总体性能仍低于离散PPO。

<a id="sec-5-9"></a>

## 5.9 混合动作在两类信息条件下的比较

结合第4章和本章的混合动作实验，可以得到以下三点认识。第一，增加连续强度自由度并不必然提高累计回报：在部分可观测条件下离散PPO显著优于两种混合动作策略，在完全可观测条件下离散PPO点估计亦保持领先。第二，层次化动作结构相对扁平混合动作结构具有稳定优势：在两类信息条件下，Hierarchical Hybrid-PPO在平均回报、成功率、任务长度、资源消耗和动作回退五项指标上均全面优于Flat Hybrid-PPO。第三，在完全可观测条件下Hierarchical Hybrid-PPO已能在回报和成功率上接近离散PPO并大幅减少动作回退（2.636次），但在引入观测误差后其优势有所削弱，说明连续动作空间在观测不确定性下对策略泛化提出了更高要求。

上述结果主要源于本文的功能级建模抽象：当前连续强度仅通过归一化效能系数与资源消耗作用于环境，尚未显式刻画干信比、作用距离、天线增益与检测概率等连续物理关系，因而连续功率自由度难以直接转化为额外收益；若后续模型引入物理层信号传播与检测参数，混合动作策略的性能仍需重新评估。

<a id="sec-5-10"></a>

## 5.10 本章小结

本章在不改变雷达状态转移规律与奖励目标的前提下，引入模式识别误差和威胁测量噪声形成部分可观测决策问题，并从算法结构和动作表示两个层面开展比较。基础深度算法中，DQN的平均回报点估计略高于PPO，但二者平均回报差异的置信区间包含0；PPO则在成功率（0.860）、任务长度和资源消耗方面表现更优。PPO相对LSTM-PPO在本次部分可观测实验中取得了具有统计证据支持的多指标优势，说明循环记忆结构在当前观测模型下并未自动带来性能提升。

混合动作实验中，Flat Hybrid-PPO和Hierarchical Hybrid-PPO的总体回报与成功率均低于离散PPO；但层次策略在全部指标上均显著优于扁平策略。结合第4章结果可见，层次化动作组织能够明显改善混合动作策略的可优化性与动作可执行性，但在当前功能级模型中仍未超越离散PPO的综合任务效率。下一章将研究重点由单干扰机扩展到双干扰机，在相同总初始资源预算下比较QMIX与MAPPO的多智能体协同决策性能。

---

<a id="chap-6"></a>

# 第6章 双干扰机协同强化学习干扰决策方法研究

<a id="sec-6-1"></a>

## 6.1 引言

第4、5章围绕单干扰机决策问题，分别在完全可观测和部分可观测条件下比较强化学习方法，并进一步考察离散动作与连续强度混合动作表示的影响。在此基础上，本章将研究重点由单智能体动作选择扩展到多智能体协同决策：沿用第3章单雷达状态演化规律及总体初始干扰资源预算，将决策主体扩展为两台分别维护资源状态的干扰机，并比较QMIX与MAPPO两种集中训练、分散执行（centralized training with decentralized execution，CTDE）方法。

多平台协同资源分配与多智能体强化学习是雷达干扰决策的重要扩展方向<sup>[47, 48, 103, 105]</sup>。在雷达电子对抗的信号级研究中，已有工作明确采用双干扰机协同对抗单个SAR-GMTI雷达系统，通过两部干扰机协同弥补单干扰机在可控压制和多通道对消条件下的局限<sup>[128, 129]</sup>。因此，本文采用“双干扰机–单雷达”作为由单干扰机向多智能体协同决策扩展的最小场景。为聚焦协同决策机制本身，本文在沿用第3章单雷达功能级模型的基础上增加第二个干扰执行单元，并使两台干扰机分别维护各自的剩余资源状态。

<a id="sec-6-2"></a>

## 6.2 双干扰机协同决策建模

<a id="subsec-6-2-1"></a>

### 6.2.1 状态、局部观测与资源预算

双干扰机环境内部状态表示为

$$
s_t^{2J}=\bigl(m_t,T_t,R_t^{(1)},R_t^{(2)},\tau_t\bigr),
\tag{6.1}
$$

其中两台干扰机共享同一雷达模式、威胁状态和任务时间，但分别维护独立的剩余资源$R_t^{(1)}$和$R_t^{(2)}$。由于每台干扰机的资源容量上限为0.5，算法输入前将其按容量归一化为

$$
\widetilde R_t^{(i)}=\frac{R_t^{(i)}}{0.5}\in[0,1],
    \qquad i\in\{1,2\}.
\tag{6.2}
$$

网络输入中同时将雷达模式展开为4维独热编码$\boldsymbol e(m_t)$。按照CTDE的信息边界，第$i$台干扰机在分散执行时仅获得

$$
o_t^{(i)}=
    [\boldsymbol e(m_t),T_t,\widetilde R_t^{(i)},\tau_t]\in\mathbb R^7,
    \qquad i\in\{1,2\},
\tag{6.3}
$$

即可以获得公共雷达信息和自身剩余资源，但不读取另一台干扰机的剩余资源。训练阶段用于QMIX混合网络和MAPPO集中式Critic的全局状态为

$$
s_t^{\mathrm{global}}=
    [\boldsymbol e(m_t),T_t,\widetilde R_t^{(1)},\widetilde R_t^{(2)},\tau_t]\in\mathbb R^8.
\tag{6.4}
$$

因此，全局信息只参与集中训练，最终测试中的局部Q网络和Actor均依据式(6.3)独立选择动作，从而避免将另一台干扰机的私有资源状态泄漏到分散执行阶段。

两台干扰机各自从单机的10个离散动作中进行选择，因此共有100种联合动作组合。每个试验回合首先按照单机环境的规则采样总初始资源$R_0\sim U(0.78,1.0)$，随后平均分配给两台干扰机：

$$
R_0^{(1)}=R_0^{(2)}=R_0/2.
\tag{6.5}
$$

两台干扰机的名义效能$e_1,e_2$采用具有边际递减特性的有界融合形式

$$
e_{\mathrm{joint}}=1-(1-e_1)(1-e_2),
\tag{6.6}
$$

不额外设置经验性的协同增益系数。QMIX与MAPPO采用相同的单智能体资源可行性约束，在动作选择阶段直接排除剩余资源不足以执行的动作，因此最终测试中不存在资源不足导致的动作回退。

上述总资源等分、100种联合离散动作及式(6.6)所示有界效能融合构成面向算法比较的功能级协同模型；保持总初始资源预算与单干扰机实验一致，旨在排除资源规模变化的影响，使QMIX与MAPPO的比较聚焦于协同决策机制差异。

<a id="subsec-6-2-2"></a>

### 6.2.2 共享团队奖励

双干扰机采用单一共享团队奖励，而不为两台干扰机分别设置局部奖励。设两台干扰机在时刻$t$的资源消耗分别为$C_t^{(1)}$和$C_t^{(2)}$，联合效能产生的威胁降低量为$\Delta T_t^{\mathrm{joint}}$，则团队奖励沿用第3章的任务目标对齐结构：

$$
\begin{split}
    r_t^{\mathrm{team}}={}&\Delta T_t^{\mathrm{joint}}
        -0.22\bigl(C_t^{(1)}+C_t^{(2)}\bigr)
        -0.08\mathbb I(m_{t+1}=\mathrm{HIGH\_THREAT})\\
        &+0.25\mathbb I(\mathrm{success}_t)
        -\frac{0.10}{H},\qquad H=96.
\end{split}
\tag{6.7}
$$

该标量奖励同时用于QMIX的团队TD目标和MAPPO的团队优势估计。该设置使两台干扰机围绕联合威胁抑制、总资源消耗与任务完成效率优化共同目标，保持QMIX与MAPPO在一致激励条件下的可比性；多智能体信用分配分别由QMIX的价值分解结构与MAPPO的集中式价值网络完成。

<a id="sec-6-3"></a>

## 6.3 QMIX与MAPPO协同决策方法

QMIX采用价值分解思想，为两台干扰机分别建立局部动作价值函数$Q_i$，并利用依赖全局状态的混合网络形成联合动作价值$Q_{\mathrm{tot}}$。混合网络满足对各局部动作价值的单调性约束，从而使集中训练得到的联合价值最大化能够与执行阶段各智能体依据局部价值独立选择动作保持一致。本文采用两套局部Q网络，在训练阶段利用式(6.4)所示全局状态完成价值混合，在测试阶段由两台干扰机分别依据式(6.3)所示局部观测选择可行动作。

MAPPO采用集中式价值评估与分散式策略执行结构<sup>[127]</sup>。两台干扰机分别由策略网络（Actor）依据各自局部观测产生动作，集中式价值网络（Critic）在训练阶段利用式(6.4)所示联合状态信息估计团队价值，以缓解多智能体同时学习带来的非平稳性；测试阶段仅保留各干扰机的分散式Actor进行动作选择。两台Actor使用式(6.7)所示同一团队奖励计算优势，但执行时均不能访问另一台干扰机的剩余资源。QMIX与MAPPO使用完全相同的双干扰机环境、资源预算、动作可行性约束和最终测试样本，因此二者的差异主要来自价值分解与集中式策略优化两类协同学习机制。

QMIX训练50000个环境交互步，每5000步在200个固定验证回合上评价一次，最终50000步模型在验证阶段入选，验证平均回报为0.453460，成功率为0.770。MAPPO同样训练50000步，并在25000步取得最高验证平均回报0.471997，验证成功率为0.845。

<a id="sec-6-4"></a>

## 6.4 训练与验证过程

图6.1采用100回合移动平均展示QMIX的训练回报变化，图6.2展示MAPPO策略损失（policy loss）与价值损失（value loss）随环境交互步数的变化趋势，最终模型选择统一依据图6.3所示的独立验证结果完成。

<a id="fig-6-1"></a>

![图 6.1 双干扰机QMIX的训练回报曲线](figures/windows_cuda_qmix_training_return.png)

<p align="center"><strong>图 6.1　双干扰机QMIX的训练回报曲线</strong></p>

<a id="fig-6-2"></a>

![图 6.2 双干扰机MAPPO的训练优化诊断](figures/windows_cuda_mappo_training_optimization.png)

<p align="center"><strong>图 6.2　双干扰机MAPPO的训练优化诊断</strong></p>

图6.3给出QMIX与MAPPO的验证回报曲线。可以看到，两种方法均在独立验证集上进行模型选择，而不是直接使用训练末端模型。图6.4和图6.5分别给出最终平均回报和成功率。

<a id="fig-6-3"></a>

![图 6.3 QMIX与MAPPO的验证回报曲线](figures/windows_cuda_dual_validation.png)

<p align="center"><strong>图 6.3　QMIX与MAPPO的验证回报曲线</strong></p>

<a id="fig-6-4"></a>

![图 6.4 双干扰机条件下的最终平均回报比较](figures/windows_cuda_dual_final_return.png)

<p align="center"><strong>图 6.4　双干扰机条件下的最终平均回报比较</strong></p>

<a id="fig-6-5"></a>

![图 6.5 双干扰机条件下的最终成功率比较](figures/windows_cuda_dual_final_success.png)

<p align="center"><strong>图 6.5　双干扰机条件下的最终成功率比较</strong></p>

<a id="sec-6-5"></a>

## 6.5 最终测试结果与分析

<a id="tab-6-1"></a>

<p align="center"><strong>表 6.1　双干扰机QMIX与MAPPO的最终测试结果</strong></p>

| 策略 | 平均回报 | 成功率 | 最大步数比例 | 平均任务步数 | 平均资源消耗 | 动作回退 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| QMIX | 0.347612 | 0.712 | 0.288 | 33.713 | 0.566477 | 0.000 |
| MAPPO | **0.460767** | **0.849** | **0.151** | **18.660** | **0.399193** | 0.000 |

MAPPO相对QMIX的平均回报差为0.113155，95%配对自助置信区间为$[0.060698,0.163229]$；成功率差为0.137，区间为$[0.107,0.166]$；最大步数比例差为$-0.137$，区间为$[-0.166,-0.107]$；平均任务长度差为$-15.053$步，区间为$[-17.502,-12.433]$；资源消耗差为$-0.167284$，区间为$[-0.185423,-0.147753]$。上述区间均不包含0，表明在当前测试条件下，MAPPO在平均回报、成功率、任务长度和资源消耗方面均显著优于QMIX。

从协同机制角度看，QMIX通过局部动作价值的单调混合实现分散执行，结构较为明确，但联合价值受限于单调可分解假设；MAPPO则在训练阶段由集中式Critic利用联合状态评估两台干扰机的协同行为，再由分散式Actor完成执行，因此在本文双干扰机功能级环境中取得了更高的验证与测试性能。

<a id="sec-6-6"></a>

## 6.6 本章小结

本章将前述单干扰机决策问题扩展为双干扰机协同决策问题。在沿用单雷达状态演化模型与相同总初始资源预算的条件下，两台干扰机分别维护独立资源并联合影响雷达状态，形成100种联合离散动作组合。本文比较了QMIX与MAPPO两种CTDE方法：两台干扰机分散执行时均使用7维局部观测，集中训练阶段则使用包含双方资源的8维全局状态，并共享同一团队奖励；前者通过局部动作价值分解和单调混合形成联合价值，后者采用分散式Actor与集中式Critic进行策略优化。

独立测试结果表明，MAPPO取得0.460767的平均回报和0.849的成功率，高于QMIX的0.347612和0.712，同时具有更短的任务过程和更低的资源消耗。下一章进一步将雷达由固定环境的一部分提升为具有独立抗干扰动作的决策主体，研究单干扰机与自适应雷达之间的零和对抗学习问题。

---

<a id="chap-7"></a>

# 第7章 面向自适应雷达的零和博弈强化学习方法

<a id="sec-7-1"></a>

## 7.1 引言

前述章节均将雷达行为纳入环境动力学，干扰策略面对的是预先给定的雷达状态转移规律。当雷达能够依据受扰状态和干扰类型主动选择电子反干扰（electronic counter-countermeasures，ECCM）措施时，仅将其视为固定环境的一部分，难以充分描述双方持续观测、决策和适应所形成的动态对抗过程。已有研究从博弈论角度分析自适应雷达与干扰机之间的策略耦合关系<sup>[19, 130]</sup>；近年来，多智能体深度强化学习也被用于认知雷达与智能干扰机之间的对抗决策<sup>[27]</sup>，协同雷达抗干扰问题则被建模为双人零和博弈并采用多智能体强化学习求解<sup>[28]</sup>。Geng等进一步针对雷达与智能干扰机的多轮对抗采用神经虚拟自博弈方法求解近似纳什均衡<sup>[131]</sup>。这些研究表明，将雷达与干扰机同时作为具有独立动作和相互适应能力的决策主体，具有明确的研究基础。

在理论层面，马尔可夫博弈（Markov game）将马尔可夫决策过程扩展至多个具有独立动作的决策主体，可用于描述竞争或协作条件下的动态序贯决策<sup>[132, 133]</sup>。据此，本章在第3章功能级雷达环境基础上增加雷达侧ECCM动作，将单干扰机与单自适应雷达建模为严格零和马尔可夫博弈，并研究基于最新对手的自博弈方法以及基于策略种群的PPO-PSRO方法。

本章继续遵循功能级和决策级建模原则，将抗压制、抗欺骗和抗复合作为雷达决策层的ECCM类别，在统一、可控的标准化合成对抗模型中分析对手适应、策略循环、历史遗忘以及策略种群闭环性之间的关系。

<a id="sec-7-2"></a>

## 7.2 零和马尔可夫博弈建模

<a id="subsec-7-2-1"></a>

### 7.2.1 状态、动作与联合决策

定义两方零和马尔可夫博弈

$$
\mathcal G=\langle \mathcal S,\mathcal A_J,\mathcal A_R,P,r_J,r_R,\gamma\rangle,
\tag{7.1}
$$

其中，干扰机动作$a_t^J\in\mathcal A_J$，雷达ECCM动作$a_t^R\in\mathcal A_R$。双方在同一决策时刻根据当前状态独立选择动作：

$$
(a_t^J,a_t^R)\sim\left(\pi_J(\cdot\mid s_t),\pi_R(\cdot\mid s_t)\right).
\tag{7.2}
$$

状态仍采用第3章的7维完全可观测状态，即雷达模式独热编码、归一化威胁、剩余干扰资源和归一化时间。干扰机沿用10个离散动作，包括不实施干扰以及压制、欺骗和复合三类干扰的低、中、高三级强度。雷达ECCM动作集合定义为

$$
\mathcal A_R=\{\mathrm{NORMAL},\mathrm{ANTI\_SUPPRESSION},
    \mathrm{ANTI\_DECEPTION},\mathrm{ANTI\_COMPOSITE}\}.
\tag{7.3}
$$

分别表示常规工作、抗压制、抗欺骗和抗复合四类决策。雷达功能模式属于环境状态，ECCM属于雷达决策动作，两者在模型中具有不同语义。

<a id="subsec-7-2-2"></a>

### 7.2.2 干扰–抗干扰交互

将第3章定义的名义干扰效能记为$e_t^{\mathrm{base}}$。为描述雷达ECCM动作对不同干扰类型的相对影响，引入归一化交互系数$K(a_t^R,j_t)$，并定义

$$
e_t^{\mathrm{game}}=\operatorname{clip}\left(e_t^{\mathrm{base}}K(a_t^R,j_t),0,1\right).
\tag{7.4}
$$

具体交互系数见表7.1。

<a id="tab-7-1"></a>

<p align="center"><strong>表 7.1　干扰类型与雷达ECCM的归一化交互系数</strong></p>

| 雷达ECCM | 压制干扰 | 欺骗干扰 | 复合干扰 |
| :--- | ---: | ---: | ---: |
| 常规工作 | 1.00 | 1.00 | 1.00 |
| 抗压制 | 0.60 | 1.10 | 1.05 |
| 抗欺骗 | 1.05 | 0.60 | 1.10 |
| 抗复合 | 1.10 | 1.05 | 0.60 |

表7.1中的系数为归一化合成参数，用以刻画不同干扰与抗干扰样式间的相对克制关系。其中，三种针对性ECCM与三类干扰构成的$3\times3$即时交互子矩阵不存在纯策略鞍点，形成了非传递对抗结构，为后续策略循环、混合均衡求解及策略种群演化研究提供实验基础。

对抗条件下仅以$e_t^{\mathrm{game}}$替换第3章模型中的名义干扰效能，雷达模式转移、随机扰动、威胁更新、资源约束和终止规则均保持一致。与前述单智能体环境相比，本章的核心变化是将ECCM由固定环境响应提升为雷达侧的独立决策动作。

<a id="subsec-7-2-3"></a>

### 7.2.3 严格零和奖励

雷达与干扰机之间采用博弈论描述对抗关系在雷达抗干扰研究中已有相应基础<sup>[19, 28, 130]</sup>。为使有限经验博弈能够采用统一收益矩阵进行受限纳什求解，本文将双方即时收益设置为严格相反。干扰机奖励沿用第3章的任务目标对齐形式：

$$
r_t^J=\Delta T_t^{\mathrm{jam}}-0.22C_t-0.08\mathbb I(m_{t+1}=\mathrm{HIGH\_THREAT})
 +0.25\mathbb I(\mathrm{success})-\frac{0.10}{96},
\tag{7.5}
$$

雷达奖励定义为

$$
r_t^R=-r_t^J.
\tag{7.6}
$$

由此构成严格零和收益关系，便于在有限经验博弈中求解受限纳什混合策略并开展近似外部可利用度评估，同时避免双方奖励尺度不一致引入额外偏差。

<a id="sec-7-3"></a>

## 7.3 基于最新对手的自博弈与策略循环

<a id="subsec-7-3-1"></a>

### 7.3.1 自博弈交替训练

首先建立仅针对最新对手进行优化的自博弈（self-play）基线。初始雷达策略$R_0$固定为常规工作策略，随后按照

$$
R_0\rightarrow J_1\rightarrow R_1\rightarrow J_2\rightarrow R_2\rightarrow J_3\rightarrow R_3
\tag{7.7}
$$

的顺序交替训练干扰机和雷达策略。每个新策略均从新的随机初始化PPO开始，最大训练预算为30000个环境交互步，每5000步在固定200个验证回合上评价一次；当前一方学习时，对手参数保持固定，并依据独立验证集选择最终模型。

各阶段入选训练位置及验证结果见表7.2。雷达侧回报按照$r_R=-r_J$计分；表中成功率始终表示干扰任务成功率，因此，对于雷达侧策略，较低的干扰任务成功率对应更强的抑制效果。

<a id="tab-7-2"></a>

<p align="center"><strong>表 7.2　自博弈各阶段的模型选择结果</strong></p>

| 策略 | 选中训练步 | 学习方验证平均回报 | 干扰任务成功率 |
| :--- | ---: | ---: | ---: |
| $J_1$ | 30000 | 0.638052 | 0.830 |
| $R_1$ | 30000 | 0.400869 | 0.350 |
| $J_2$ | 15000 | 0.725946 | 0.845 |
| $R_2$ | 30000 | 0.387731 | 0.405 |
| $J_3$ | 30000 | 0.681919 | 0.825 |
| $R_3$ | 15000 | 0.203866 | 0.455 |

图7.1汇总了表7.2中自博弈各阶段入选模型的训练步数与学习方验证平均回报。

<a id="fig-7-1"></a>

![图 7.1 自博弈各阶段入选模型检查点及学习方验证回报](figures/windows_cuda_selfplay_checkpoint_selection.png)

<p align="center"><strong>图 7.1　自博弈各阶段入选模型检查点及学习方验证回报</strong></p>

<a id="subsec-7-3-2"></a>

### 7.3.2 历史策略交叉对局

对$J_1,J_2,J_3$和$R_0,R_1,R_2,R_3$进行$3\times4$交叉对局。三代干扰策略面对历史雷达策略集合时的最坏情形平均回报分别为

$$
-0.4805,\quad -0.5077,\quad -0.4714.
\tag{7.8}
$$

其中，$J_1$对$R_1$回报为$-0.4805$，对$R_2$则为0.6296；$J_2$对$R_1$回报为0.6702，而对$R_2$降至$-0.5077$；$J_3$对$R_2$为0.6216，对$R_1$与$R_3$分别降至$-0.4714$和$-0.2817$。这些交替出现的正负回报说明，仅针对当前最新对手进行优化容易产生策略循环和历史遗忘。

<a id="fig-7-2"></a>

![图 7.2 自博弈阶段历史策略交叉对局的干扰机平均回报](figures/windows_cuda_selfplay_crossplay.png)

<p align="center"><strong>图 7.2　自博弈阶段历史策略交叉对局的干扰机平均回报</strong></p>

图7.2进一步呈现了上述非传递克制结构，表明在动态非传递对抗环境中，仅保留最新对手难以形成对历史策略集合的稳定鲁棒性。已有雷达–干扰智能博弈研究采用神经虚拟自博弈求解近似纳什均衡<sup>[131]</sup>，同样印证了在双方均具备学习能力时对历史策略与均衡行为建模的必要性。

<a id="sec-7-4"></a>

## 7.4 八轮PPO-PSRO策略种群扩充

<a id="subsec-7-4-1"></a>

### 7.4.1 经验博弈与受限纳什混合策略

为缓解最新策略对抗中观察到的历史遗忘问题，本文进一步引入策略空间响应预言机（Policy-Space Response Oracles，PSRO）框架。PSRO通过维护策略种群、构建经验收益矩阵、求解元策略并训练近似最佳响应，将强化学习与经验博弈分析相结合<sup>[134, 135]</sup>，从而在既有雷达–干扰自博弈研究基础上引入显式历史策略种群与受限纳什混合策略。

设干扰机和雷达策略种群分别为

$$
\Pi_J=\{\pi_J^1,\ldots,\pi_J^m\},\qquad
    \Pi_R=\{\pi_R^1,\ldots,\pi_R^n\},
\tag{7.9}
$$

经验收益矩阵定义为

$$
M_{ij}=\mathbb E[G_J\mid\pi_J^i,\pi_R^j].
\tag{7.10}
$$

记干扰机与雷达在当前种群上的混合策略分别为概率分布$p\in\Delta^m$和$q\in\Delta^n$（其中$\Delta^k=\{x\in\mathbb R^k\mid \mathbf 1_k^\top x=1,\,x\ge\mathbf 0_k\}$）。在严格零和受限博弈（雷达侧收益矩阵为$-M$）下，受限纳什混合策略$(p^*,q^*)$对应极小极大问题$\max_{p\in\Delta^m}\min_j (M^\top p)_j$与$\min_{q\in\Delta^n}\max_i (Mq)_i$。引入标量价值变量$v_{\mathrm{primal}}$和$w_{\mathrm{dual}}$，可将其等价转化为一对互为对偶的线性规划问题：

$$
\begin{align}
  &\max_{p,\,v_{\mathrm{primal}}} v_{\mathrm{primal}} \quad \mathrm{s.t.}\quad M^\top p\ge v_{\mathrm{primal}}\mathbf 1_n,\quad \mathbf 1_m^\top p=1,\quad p\ge\mathbf 0_m, \tag{7.11} \\
  &\min_{q,\,w_{\mathrm{dual}}} w_{\mathrm{dual}} \quad \mathrm{s.t.}\quad Mq\le w_{\mathrm{dual}}\mathbf 1_m,\quad \mathbf 1_n^\top q=1,\quad q\ge\mathbf 0_n. \tag{7.12}
\end{align}
$$

由有限两人零和博弈的极小极大定理与线性规划强对偶性可知，上述原问题与对偶问题最优值严格相等（$v_{\mathrm{primal}}^*=w_{\mathrm{dual}}^*$），其最优解$(p^*,q^*)$即构成当前受限经验博弈的混合策略纳什均衡，且对应的受限博弈价值$v=\frac{1}{2}(v_{\mathrm{primal}}^*+w_{\mathrm{dual}}^*)$唯一。数值求解后，先对极小浮点噪声截断并重新归一化概率分布，再检验强对偶间隙$|v_{\mathrm{primal}}^*-w_{\mathrm{dual}}^*|\le 10^{-8}$以及受限博弈内的单边纯策略偏离残差$\max(0,\max_i (Mq^*)_i-v)\le 10^{-7}$和$\max(0,v-\min_j (p^{*\top}M)_j)\le 10^{-7}$，从而保证每轮元策略求解的数值一致性。

训练近似最佳响应时，每个试验回合首先依据对手混合策略采样一个历史策略，并在整个回合内保持该对手策略不变，从而使学习方面对回合内稳定、回合间按混合分布变化的对手策略。

初始种群使用自博弈得到的$J_1,J_2,J_3$和$R_0,R_1,R_2,R_3$。按照预定实验协议，固定执行8轮策略扩充；每轮分别训练新的干扰机和雷达近似最佳响应（单轮最大训练预算30000步），得到$PJ_1\sim PJ_8$与$PR_1\sim PR_8$。图7.3汇总了8轮中双侧近似最佳响应的入选训练步数及对应学习方验证平均回报。

<a id="fig-7-3"></a>

![图 7.3 八轮PPO-PSRO双侧近似最佳响应的模型选择结果](figures/windows_cuda_psro_br_checkpoint_selection.png)

<p align="center"><strong>图 7.3　八轮PPO-PSRO双侧近似最佳响应的模型选择结果</strong></p>

<a id="subsec-7-4-2"></a>

### 7.4.2 受限博弈结果与开发阶段外部响应评估

八轮扩充完成后，受限经验博弈价值由初始种群的0.1217提升并稳定至

$$
v=0.294329.
\tag{7.13}
$$

最终干扰机受限纳什混合策略由7个支撑策略构成，主要包括$PJ_6$（0.2744）、$PJ_1$（0.2620）、$PJ_8$（0.1796）、$PJ_3$（0.1207）、$PJ_4$（0.0668）、$PJ_5$（0.0492）和$J_3$（0.0473）。最终雷达混合策略同样包含7个支撑策略，主要包括$PR_6$（0.2071）、$PR_8$（0.1984）、$R_2$（0.1947）、$PR_2$（0.1415）、$R_1$（0.1095）、$PR_3$（0.0989）和$PR_4$（0.0500），固定常规雷达$R_0$权重收敛为0。原问题–对偶问题间隙处于$10^{-16}$数值精度量级，表明有限经验收益矩阵上的线性规划求解具有内部一致性。在1000回合开发验证交叉对局中，最终干扰机混合策略面对全部12个雷达策略时的最坏情形收益达到$+0.2280$（而单一自博弈纯策略$J_1,J_2,J_3$的最坏情形收益低至$-0.4875\sim-0.8086$）；同时，混合均衡下双方动作自发趋于三向平衡（干扰方高功率压制、欺骗、复合占比分别为9.45%、9.44%和7.31%，雷达方抗欺骗、抗压制、抗复合占比分别为35.96%、29.41%和26.54%）。

图7.4给出8轮扩充过程中受限博弈价值与近似可利用度的变化趋势，图7.5给出最终策略种群的交叉收益矩阵。从图7.4(a)可见，受限博弈价值由初始自博弈种群（第0轮）的0.1217迅速跃升并在后半程稳定在0.27～0.32区间内（最终为0.2943）；图7.4(b)进一步给出各轮末由新一轮双侧近似最佳响应估算的近似可利用度，可见第0轮与第1轮后仍存在0.4356和0.6017的显著外部可利用缺口（说明第1轮虽博弈值接近0.276，但策略并未收敛），随着种群扩充，近似可利用度整体呈下降收敛趋势，在第8轮末降至0.0800（100000步独立闭环审计进一步验证为0.0354），稳定低于0.20验收阈值。

<a id="fig-7-4"></a>

![图 7.4 八轮PPO-PSRO扩充过程中的受限博弈价值与近似可利用度趋势](figures/windows_cuda_psro_restricted_game_value.png)

<p align="center"><strong>图 7.4　八轮PPO-PSRO扩充过程中的受限博弈价值与近似可利用度趋势</strong></p>

<a id="fig-7-5"></a>

![图 7.5 八轮PPO-PSRO最终策略种群交叉收益矩阵](figures/windows_cuda_psro_final_crossplay.png)

<p align="center"><strong>图 7.5　八轮PPO-PSRO最终策略种群交叉收益矩阵</strong></p>

为在最终独立评估前检验当前策略种群是否仍存在可由有限预算近似最佳响应发现的外部缺口，额外训练不加入策略种群的开发阶段响应策略$J_{\mathrm{PROBE}}$和$R_{\mathrm{PROBE}}$，并定义

$$
\begin{align}
  \epsilon_J&=\max(0,V(J_{\mathrm{PROBE}},q^*)-v), \tag{7.14} \\
  \epsilon_R&=\max(0,v-V(p^*,R_{\mathrm{PROBE}})), \tag{7.15} \\
  \epsilon&=\epsilon_J+\epsilon_R. \tag{7.16}
\end{align}
$$

本文将上述由有限预算PPO近似最佳响应得到的$\epsilon_J$、$\epsilon_R$和$\epsilon$称为近似外部可利用度估计量，以区别于全局最佳响应意义下的解析纳什可利用度。开发阶段得到

$$
\epsilon_J=0,\qquad \epsilon_R=0.080046,\qquad \epsilon=0.080046.
\tag{7.17}
$$

其中，$\epsilon_J=0$表示当前有限训练预算下的干扰机近似最佳响应未检测到高于受限博弈价值$v$的正偏离增益。

<a id="sec-7-5"></a>

## 7.5 固定策略种群与独立闭环评估

开发阶段评估完成后，固定最终策略种群参数与混合权重不再扩充或重新训练，并在独立的测试种子集合上开展一次性闭环评估：干扰机与雷达分别采用新的独立响应策略随机种子85999和86999，将最终审计探针的训练预算由种群扩充阶段的30000步放宽至100000步以更严格地检验冻结种群的外部可利用度；最终评价使用1000个此前未参与训练、验证、经验收益构建及开发评估的独立回合（随机种子范围1120000–1120999）。闭环判据预先固定为

$$
\epsilon_J\le0.15,\qquad \epsilon_R\le0.15,\qquad \epsilon\le0.20.
\tag{7.18}
$$

鉴于本文奖励采用归一化尺度（成功终止奖励为0.25），在开启独立评估前预先将单侧0.15和总量0.20设为工程化接受容差，要求有限预算外部响应所发现的偏离增益控制在一个成功终止奖励的量级之下，从而在测试前确定评价标准。

新训练的$J_{\mathrm{PROBE\_FINAL}}$（45000步入选）和$R_{\mathrm{PROBE\_FINAL}}$（55000步入选）针对固定的受限纳什混合策略在1000个独立测试回合上进行评价：在同一审计种子集上，双方混合纳什策略直接对局的实测平均回报为0.225932（干扰成功率0.642），$J_{\mathrm{PROBE\_FINAL}}$对雷达混合策略的平均回报为0.256825，$R_{\mathrm{PROBE\_FINAL}}$将干扰机混合策略压低至0.258943。按式(7.14)–(7.16)相对受限博弈价值$v=0.294329$计算，得到

$$
\epsilon_J=0,\qquad \epsilon_R=0.035386,
 \qquad \epsilon=0.035386.
\tag{7.19}
$$

三项近似外部可利用度估计均显著低于预先设定的闭环阈值，说明当前八轮PSRO策略种群在放宽至100000步的外部探针检验下保持了良好的闭环性。其中，$\epsilon_J=0$是由于$J_{\mathrm{PROBE\_FINAL}}$实测回报（0.256825）虽略高于同种子混合对局基线（0.225932，高出0.030892），但未超过200回合经验矩阵解出的受限博弈价值$v=0.294329$，经$\max(0,\cdot)$截断后为0。

<a id="fig-7-6"></a>

![图 7.6 固定策略种群的独立近似外部可利用度估计结果](figures/windows_cuda_psro_final_closure.png)

<p align="center"><strong>图 7.6　固定策略种群的独立近似外部可利用度估计结果</strong></p>

表7.3汇总了开发阶段与独立最终评估结果。由于两组评估采用不同的响应探针、训练预算与评价种子，二者数值差异不作直接优劣比较，但均一致表明最终固定种群稳定满足预设闭环阈值。

<a id="tab-7-3"></a>

<p align="center"><strong>表 7.3　八轮PPO-PSRO的近似外部可利用度估计结果</strong></p>

| 阶段 | $\epsilon_J$ | $\epsilon_R$ | $\epsilon$ | 评价结论 |
| :--- | ---: | ---: | ---: | ---: |
| 开发阶段外部响应评估 | 0.000000 | 0.080046 | 0.080046 | 满足开发阈值 |
| 独立最终评估 | 0.000000 | 0.035386 | 0.035386 | **满足阈值** |

<a id="sec-7-6"></a>

## 7.6 结果讨论

本章实验结果表明，在本文构造的标准化非传递干扰–抗干扰关系下，基于最新对手的自博弈并未形成对历史策略集合的单调鲁棒性提升，交叉对局中观察到的循环克制为进一步采用策略种群方法提供了实验依据。按照预定方案完成八轮PSRO策略种群扩充后，受限博弈价值由初始自博弈种群的0.1217提升至0.294329，双方均形成了包含7个策略的有效混合支撑集，开发阶段评估和放宽至100000步探针预算的独立最终评估均显著低于预设阈值。该结果说明，增加策略种群覆盖深度有助于降低可由外部响应检测到的经验博弈缺口。

需要指出的是，本文报告的$\epsilon$均为有限预算PPO近似最佳响应给出的近似外部可利用度估计，而非解析意义上的全局最佳响应可利用度；满足闭环阈值表明在固定策略种群与当前近似最佳响应学习器条件下未检测到超过容差的外部偏离缺口，更强最佳响应学习器与多随机种子下的收敛稳定性仍待后续进一步验证。

<a id="sec-7-7"></a>

## 7.7 本章小结

本章在雷达对抗博弈和智能抗干扰研究基础上，将单干扰机与单自适应雷达建模为严格零和马尔可夫博弈，并通过基于最新对手的自博弈实验观察到策略循环和历史遗忘现象（三代纯策略最坏情形回报介于$-0.5077$至$-0.4714$之间）。随后采用PPO-PSRO维护历史策略种群和经验收益矩阵，并按照预先设定的八轮方案扩充策略种群。最终受限博弈价值为0.294329，开发阶段近似外部可利用度估计为0.080046。固定策略种群后，采用放宽至100000步预算的新双侧近似最佳响应和1000个独立测试回合进行闭环评估，得到干扰机侧近似外部可利用度估计$\epsilon_J=0$、雷达侧近似外部可利用度估计$\epsilon_R=0.035386$、总近似外部可利用度估计$\epsilon=0.035386$，显著满足单侧0.15和总量0.20的预设阈值，为本文有限经验博弈中的策略种群闭环性提供了实验支持。

---

<a id="chap-8"></a>

# 第8章 双干扰机协同对抗自适应雷达的零和博弈方法

<a id="sec-8-1"></a>

## 8.1 引言

第6章在固定雷达转移规律下验证了双干扰机集中训练、分散执行（CTDE）协同决策相较于独立平台的资源与效能优势；第7章在单干扰机对抗条件下揭示了自适应雷达抗干扰（ECCM）引发的非传递策略循环问题，并验证了PPO-PSRO在1v1零和Markov game中的经验闭环性。然而，实际电子对抗往往同时包含多平台协同与对手自适应抗干扰两重复杂性：双干扰机在面对具备独立反制能力的多功能雷达时，如何通过分工互补削弱单平台抗干扰收益，并在经验博弈框架下抑制策略循环、实现低可利用度闭环，仍有待在统一基准下系统检验。

为此，本章将第6章的2v1协同环境与第7章的自适应雷达ECCM机制相融合，构建完全可观测双干扰机协同对抗单自适应雷达的严格零和Markov game（`DualRadarGameEnv`，注册标识`DualRadarGame-v0`），系统对比双机交替自博弈与十二轮MAPPO-PSRO演进性能，并通过100k步外部探针最终独立闭环审计、协同样式分布统计及与第7章1v1基线的等总初始资源跨场景对照，评估多平台协同博弈在抗反制与任务效能方面的实际增益。

<a id="sec-8-2"></a>

## 8.2 2v1零和马尔可夫博弈建模

<a id="subsec-8-2-1"></a>

### 8.2.1 联合状态、分散观测与总资源约束

本章构建的双干扰机协同对抗单自适应雷达环境`DualRadarGameEnv`沿用第6章`dual_jammer_mdp_v1`的状态转移框架并设定为完全可观测（`fully_observable=True`）。博弈双方分别为由两部干扰机组成的协同蓝方联盟$\mathcal{J}=\{1,2\}$和作为自适应对手的单部多功能雷达红方$R$。

在信息与观测结构上，系统沿用第6章CTDE多智能体范式：决策执行阶段，第$i \in \{1,2\}$部干扰机依据自身局部观测向量选择离散干扰动作（涵盖休眠`NO_JAM`及压制、欺骗、复合三类样式与三级强度的共10个离散动作，联合动作空间规模为$10 \times 10 = 100$）；集中式价值网络则拼接全局联合状态与动作掩码以稳定优势估计。自适应雷达红方作为单智能体对抗方，每步依据当前全局态势在`NORMAL`、`ANTI_SUPPRESSION`、`ANTI_DECEPTION`与`ANTI_COMPOSITE`共4种ECCM动作中选择一种应对策略。

为确保与第7章1v1单干扰机博弈保持严格的等总初始资源预算对比，设定每部干扰机的初始可用资源为单机基线的一半，从$[0.39, 0.50]$独立均匀采样，使得双机总初始资源预算仍保持在$[0.78, 1.0]$区间，不因平台数量翻倍而引入额外能量红利。

<a id="subsec-8-2-2"></a>

### 8.2.2 抗干扰交互与双机效能融合

在干扰效能–ECCM交互耦合上，模型首先在单平台层面计算雷达ECCM动作$a_t^R$对第$i\in\{1,2\}$部干扰机基础效能$e_t^{(i),\mathrm{base}}$的乘性调制效果：

$$
e_{t}^{(i),\mathrm{game}} = \operatorname{clip}\!\left(e_t^{(i),\mathrm{base}} K(a_t^R, j_t^{(i)}),\, 0,\, 1\right), \quad i \in \{1, 2\},
\tag{8.1}
$$

其中$K(a_t^R, j_t^{(i)})$沿用第7章的非传递交互系数矩阵（克制为$0.60$、常规或轻微增强为$1.00$或$1.05$、错配或过载增益为$1.10$）。随后，两部干扰机经过ECCM修正后的有效干扰效能通过概率并集融合机理合成为联合干扰效能：

$$
e_{\mathrm{joint}}^{\mathrm{game}} = 1 - \left(1 - e_t^{(1),\mathrm{game}}\right)\left(1 - e_t^{(2),\mathrm{game}}\right).
\tag{8.2}
$$

该耦合机理具有明确的电子对抗结构意义：当两部干扰机采用相同干扰样式（同质协同）时，若恰好命中雷达当前ECCM的针对性克制模式，则双机效能均受到$0.60$的乘性衰减；而当双机采用差异化样式组合（异质协同，例如压制配合欺骗或复合干扰）时，单台雷达在每步只能选择一种主导ECCM动作，无法同时压制双机的不同调制特征，从而使至少一条干扰通道在公式(8.2)并集融合下保持有效威胁压制力。

<a id="subsec-8-2-3"></a>

### 8.2.3 零和奖励与样本区间划分

经联合效能$e_{\mathrm{joint}}^{\mathrm{game}}$驱动雷达模式转移与威胁度下降后，系统依据第6章统一的威胁抑制、资源消耗、高威胁惩罚、成功终止奖励与步长代价生成干扰机联盟联合即时奖励$r_t^J$。在严格零和博弈设定下，自适应雷达红方的即时回报满足：

$$
r_t^R = -r_t^J.
\tag{8.3}
$$

为消除训练步数、矩阵估计方差及终审测试泄露对博弈评价的影响，本章统一设定训练预算并执行严格的随机种子区间隔离：

- **在线训练区间（`2_000_000` ~ `2_099_999`）**：自博弈各阶段、MAPPO-PSRO每轮双侧最佳响应（BR）及开发阶段外部探针统一采用75000步训练预算；最终独立闭环审计探针采用100000步预算（独立种子`95999`与`96999`）。
- **验证选型与经验收益矩阵区间（`2_100_000` ~ `2_100_999`）**：训练过程中每5000步在`2_100_000` ~ `2_100_199`（200回合）上评估并择优保存检查点；MAPPO-PSRO经验收益矩阵每个对弈单元在`2_100_200` ~ `2_100_999`（800回合/格）上独立估计。
- **开发探针验证与全量交叉评估区间（`2_111_000` ~ `2_112_199`）**：开发阶段探针检查点筛选使用`2_111_000` ~ `2_111_199`（200回合）；自博弈1000回合交叉对局与开发阶段纳什混合策略协同统计使用`2_111_200` ~ `2_112_199`（1000回合）。
- **最终独立闭环审计区间（`2_120_000` ~ `2_120_999`）**：冻结第12轮策略种群及元混合权重后，所有终审指标与100k步双侧探针可利用度均在完全隔离的1000个终审测试回合上一次性完成评估。

<a id="sec-8-3"></a>

## 8.3 2v1交替自博弈与策略循环

<a id="subsec-8-3-1"></a>

### 8.3.1 MAPPO与PPO交替训练

在构建历史策略种群前，首先开展2v1交替自博弈基线实验（`dual_selfplay`）。实验从随机基线雷达`R0`出发，依次交替使用CTDE参数共享MAPPO训练干扰机联盟（`J1`、`J2`、`J3`）与单智能体PPO训练自适应雷达（`R1`、`R2`、`R3`），每一阶段仅针对上一代最新对手训练75000步，并依据200个固定验证回合筛选最优检查点，结果汇总于表8.1与图8.1。

<a id="tab-8-1"></a>

<p align="center"><strong>表 8.1　2v1交替自博弈各阶段的模型选择结果</strong></p>

| 训练阶段 | 学习方（算法） | 固定对手 | 入选检查点步数 | 验证集自身视角平均回报 |
| :---: | :---: | :---: | :---: | :---: |
| 第1阶段 | `J1`（MAPPO） | `R0` | 75000 | 0.689969 |
| 第2阶段 | `R1`（PPO） | `J1` | 75000 | 0.281794 |
| 第3阶段 | `J2`（MAPPO） | `R1` | 15000 | 0.487697 |
| 第4阶段 | `R2`（PPO） | `J2` | 10000 | 0.000491 |
| 第5阶段 | `J3`（MAPPO） | `R2` | 60000 | 0.542690 |
| 第6阶段 | `R3`（PPO） | `J3` | 65000 | 0.341510 |

由表8.1与图8.1可见，各阶段均在75000步预算内完成针对性收敛与检查点选型，其中`J2`（第15000步）与`R2`（第10000步）在训练初期即达到验证回报峰值随后出现显著波动，反映出单纯追随最新单一对手的梯度更新极易发生过拟合震荡。

<a id="fig-8-1"></a>

![2v1交替自博弈各阶段入选模型检查点及验证回报](figures/dual_selfplay_checkpoint_selection.png)

<p align="center"><strong>图 8.1　2v1交替自博弈各阶段入选模型检查点及验证回报</strong></p>

<a id="subsec-8-3-2"></a>

### 8.3.2 历史策略交叉对局

将选出的三代干扰机联盟（`J1, J2, J3`）与四代雷达策略（`R0, R1, R2, R3`）在1000个独立验证回合（`2_111_200` ~ `2_112_199`）上执行全量交叉对局评估，所得干扰机团队视角平均回报及成功率热力图如图8.2所示。

交叉对局数据清楚揭示了2v1交替自博弈中的非传递策略循环与历史遗忘现象：

- `J1`对抗其直接训练目标`R0`取得0.641987的平均回报（成功率0.874），对抗`R2`和`R3`分别为0.589076（0.857）与0.241448（0.686），但在面对针对其反制训练的`R1`时急剧跌落至-0.208475（0.502）。
- `J2`对抗`R1`成功反弹至0.417331（0.808），对抗`R0`与`R3`分别为0.373722（0.797）和0.416064（0.809），然而在面对`R2`时跌至-0.001093（0.695）。
- 最新一代`J3`在对抗`R2`时重获0.523373的高回报（0.802），对抗`R0`与`R1`分别为0.448033（0.783）和0.110966（0.660），但在面对`R3`时暴跌至-0.299464（成功率仅0.516），成为三代中最严重的被利用缺口。

三代纯策略的最坏情形回报均处于负值区间（`J1`为-0.208475、`J2`为-0.001093、`J3`为-0.299464），表明在2v1非传递ECCM零和博弈中，仅针对最新对手训练的自博弈无法避免策略循环与历史遗忘，亟需引入覆盖历史策略种群的PSRO方法。

<a id="fig-8-2"></a>

![2v1交替自博弈历史策略交叉对局的干扰机团队平均回报](figures/dual_selfplay_crossplay_heatmap.png)

<p align="center"><strong>图 8.2　2v1交替自博弈历史策略交叉对局的干扰机团队平均回报</strong></p>

<a id="sec-8-4"></a>

## 8.4 十二轮MAPPO-PSRO策略种群扩充

<a id="subsec-8-4-1"></a>

### 8.4.1 经验支付矩阵与受限纳什均衡

为克服自博弈循环，本章采用`MAPPO-PSRO`维护并扩充双侧历史策略种群。实验以自博弈得到的`J1, J2, J3`与`R0, R1, R2, R3`为初始种群（$3 \times 4$），连续执行12轮单次从零开始的PSRO扩充。每一轮依据当前经验收益矩阵（每格800独立回合，种子`2_100_200` ~ `2_100_999`）求解受限零和博弈的极小极大纳什混合策略$(\sigma_J^*, \sigma_R^*)$，进而分别训练75000步干扰机联盟最佳响应`PJk`（MAPPO）与自适应雷达最佳响应`PRk`（PPO），经200回合验证选型后补充至策略种群并补全对应行/列经验收益。

图8.3展示了12轮过程中双侧最佳响应策略的验证集选型轨迹（例如第1轮`PJ1`于第45000步入选、`PR1`于第40000步入选）。

<a id="fig-8-3"></a>

![十二轮MAPPO-PSRO双侧近似最佳响应的模型选择结果](figures/dual_psro_br_checkpoint_selection.png)

<p align="center"><strong>图 8.3　十二轮MAPPO-PSRO双侧近似最佳响应的模型选择结果</strong></p>

<a id="subsec-8-4-2"></a>

### 8.4.2 十二轮演化过程与开发阶段探针评估

图8.4刻画了12轮MAPPO-PSRO扩充期间受限博弈价值与受限纳什支撑集规模的演化过程。从演化轨迹可见：前4轮属于初期剧烈博弈期（第1轮由初值0.222714升至0.238102，第2轮受`PR2`强反制回落至0.195404，第3~4轮逐步回升至0.216745与0.232332，支撑集规模为$3 \times 3$至$4 \times 4$）；第5~8轮进入中期稳定扩充期（博弈价值依次为0.244013、0.254964、0.254382与0.254479，支撑集扩至$4 \times 4$ ~ $6 \times 6$）；第9~12轮步入后期均衡收敛期，受限博弈价值稳定收敛于0.255~0.258极窄带内（第9轮0.255910、第10轮0.254894、第11轮0.258141、第12轮0.255548），最终形成$8 \times 8$高多样性均衡支撑集。

<a id="fig-8-4"></a>

![十二轮MAPPO-PSRO受限博弈价值与支撑集规模演化趋势](figures/dual_psro_restricted_game_value.png)

<p align="center"><strong>图 8.4　十二轮MAPPO-PSRO受限博弈价值与支撑集规模演化趋势</strong></p>

经过12轮扩充后，策略种群规模增长至$15 \times 16$，最终受限纳什均衡价值收敛至0.255548，且在$15 \times 16$交叉矩阵中形成规模为$8 \times 8$的广泛混合支撑集（图8.5）：

- **干扰机联盟元策略支撑权重（8个策略）**：`J1`（0.0849）、`PJ2`（0.2270）、`PJ4`（0.2418）、`PJ5`（0.0584）、`PJ6`（0.1657）、`PJ8`（0.1200）、`PJ9`（0.0200）与`PJ11`（0.0822）。
- **自适应雷达元策略支撑权重（8个策略）**：`R2`（0.2936）、`PR3`（0.1327）、`PR7`（0.0401）、`PR8`（0.2154）、`PR9`（0.0168）、`PR10`（0.1954）、`PR11`（0.0187）与`PR12`（0.0874）。

<a id="fig-8-5"></a>

![十二轮MAPPO-PSRO最终15×16策略种群交叉收益矩阵](figures/dual_psro_final_crossplay_heatmap.png)

<p align="center"><strong>图 8.5　十二轮MAPPO-PSRO最终 $15 \times 16$ 策略种群交叉收益矩阵</strong></p>

为实时监控策略种群的外部闭合趋势，每轮均在开发阶段（`Dev Probe`）采用75000步独立训练的双侧近似最佳响应评估近似外部可利用度：

$$
\epsilon_J = \max\!\left(0,\; V(\pi_J^{\text{probe}}, \sigma_R^*) - v^*\right), \qquad
\epsilon_R = \max\!\left(0,\; v^* - V(\sigma_J^*, \pi_R^{\text{probe}})\right), \qquad
\epsilon_{\text{total}} = \epsilon_J + \epsilon_R,
\tag{8.4}
$$

其中$v^*$为当轮受限纳什博弈价值。图8.6呈现了12轮开发探针总可利用度$\epsilon_{\text{total}}$的下降趋势与最终审计结果：至第12轮结束时，75000步开发探针测得$\epsilon_J = 0.000000$（`J_PROBE`对抗`radar_meta`回报0.208382、成功率0.725），$\epsilon_R = 0.053570$（`jammer_meta`对抗`R_PROBE`回报0.201978、成功率0.705），总可利用度$\epsilon_{\text{total}} = 0.053570$。同时，开发阶段1000回合验证评估（`2_111_200` ~ `2_112_199`）显示该纳什混合策略取得平均回报0.254537、成功率0.757、平均步长27.360与资源消耗0.471494。

<a id="sec-8-5"></a>

## 8.5 独立闭环审计、协同分工涌现与1v1对比

<a id="subsec-8-5-1"></a>

### 8.5.1 100k步外部探针一次性闭环审计

为避免开发阶段探针信息对策略选择造成隐式过拟合，在彻底冻结第12轮$15 \times 16$策略种群与$8 \times 8$纳什混合权重后，使用全新随机种子（`95999`与`96999`）将双侧近似最佳响应预算提升至100000步，并在完全未参与训练和矩阵估计的1000个终审测试回合（`2_120_000` ~ `2_120_999`）上执行一次性最终独立闭环审计，结果汇总于表8.2及图8.6。

<a id="tab-8-2"></a>

<p align="center"><strong>表 8.2　十二轮MAPPO-PSRO的近似外部可利用度估计结果</strong></p>

| 评估阶段 | 探针步数预算 | 测试回合数 | 干扰机侧 $\epsilon_J$ | 雷达侧 $\epsilon_R$ | 总可利用度 $\epsilon_{\text{total}}$ | 闭环判定（单侧 $\le 0.15$，总和 $\le 0.20$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 第12轮开发探针（Dev Probe） | 75000 | 200 | 0.000000 | 0.053570 | 0.053570 | 满足预设阈值 |
| 最终独立闭环审计（Final Audit） | 100000 | 1000 | **0.014664** | **0.000000** | **0.014664** | **通过（`passed = true`）** |

在最终独立闭环审计中，干扰机侧外部探针`J_PROBE_FINAL`在第60000步入选，于1000终审回合对抗冻结`radar_meta`取得回报0.270212（成功率0.732），相对于受限博弈价值0.255548的增益为$\epsilon_J^{\text{final}} = 0.014664$；雷达侧外部探针`R_PROBE_FINAL`在第35000步入选，冻结`jammer_meta`在其对抗下取得回报0.274180（成功率0.754），未低于0.255548，故$\epsilon_R^{\text{final}} = 0.000000$；最终总近似外部可利用度$\epsilon_{\text{total}}^{\text{final}} = 0.014664$，远低于0.20的闭环判定阈值（`closure_passed = true`）。与此同时，双侧冻结纳什混合策略在1000终审测试回合上取得均衡平均回报0.290321、成功率0.759、平均步长27.426以及平均总资源消耗0.481749。

<a id="fig-8-6"></a>

![十二轮MAPPO-PSRO可利用度演化与最终独立闭环审计结果](figures/dual_psro_closure_progression.png)

<p align="center"><strong>图 8.6　十二轮MAPPO-PSRO可利用度演化与最终独立闭环审计结果</strong></p>

<a id="subsec-8-5-2"></a>

### 8.5.2 纳什均衡下的双机协同模式与分工涌现

为探究双机联盟在对抗自适应雷达ECCM时所涌现的战术协作规律，统计了1000个最终独立闭环审计回合内每步的双方联合动作分布（图8.7）。

<a id="fig-8-7"></a>

![2v1纳什均衡下的双机联合干扰样式热力图与协同分工统计](figures/dual_cooperation_pattern_analysis.png)

<p align="center"><strong>图 8.7　2v1纳什均衡下的双机联合干扰样式热力图与协同分工统计</strong></p>

统计结果揭示了三项显著的协同分工特征（且与开发阶段1000回合统计结果——异质8.86%、同质4.51%、单机12.34%、双休眠74.30%高度一致）：

1. **高占比协同休眠与按需节能**：双机同时休眠（`both_no_jam`）占比达74.13%（0.741304），表明CTDE协同策略学会了在低威胁搜索窗口严格抑制无谓发射，把有限的半份单机资源集中用于高威胁跟踪与截获压制阶段，从而将平均总资源消耗控制于0.481749。
2. **以单机轮替和异质互补为主导的有效激活分工**：在占总步数25.87%的干扰激活步中，单机轮替掩护（`single`）占比12.39%（0.123933）；双机同步发射时，异质协同（`hetero`，两机选用不同干扰样式）占比9.02%（0.090170），超过同质协同（`homo`，4.46% / 0.044593）的两倍。双机联盟主动利用样式错配来破解雷达每步只能启用单一ECCM模式的结构性制约。
3. **典型联合样式分布与雷达ECCM反制响应**：激活步中出现频次居前的联合样式组合依次为`NO_JAM|GENERIC_DECEPTION`（4.26%）、`GENERIC_DECEPTION|GENERIC_DECEPTION`（3.38%）、`GENERIC_COMPOSITE|GENERIC_DECEPTION`（2.32%）、`GENERIC_COMPOSITE|NO_JAM`（2.17%）、`GENERIC_COMPOSITE|GENERIC_SUPPRESSION`（1.73%）、`GENERIC_SUPPRESSION|GENERIC_COMPOSITE`（1.72%）与`NO_JAM|GENERIC_SUPPRESSION`（1.63%）。对应地，自适应雷达红方在ECCM分布上呈现以抗欺骗为主导、抗压制与抗复合为辅的混合响应格局：`ANTI_DECEPTION`占44.71%、`ANTI_SUPPRESSION`占31.11%、`ANTI_COMPOSITE`占20.33%、常规`NORMAL`仅占3.84%。

<a id="subsec-8-5-3"></a>

### 8.5.3 等总初始资源下2v1与1v1的对比分析

将本章2v1 `MAPPO-PSRO`最终独立闭环审计结果与第7章同等总初始资源预算下1v1 `PPO-PSRO`的最终独立闭环审计基线进行跨场景横向对比，结果汇总于表8.3与图8.8。

<a id="tab-8-3"></a>

<p align="center"><strong>表 8.3　等总初始资源下2v1 MAPPO-PSRO与1v1 PPO-PSRO最终审计对比</strong></p>

| 对抗场景 | 混合策略均衡回报 | 任务成功率 | 平均回合步长 | 平均总资源消耗 | 最终审计总可利用度 $\epsilon_{\text{total}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 第7章 1v1（单干扰机 `PPO-PSRO`） | 0.225932 | 0.642 | 39.087 | 0.543513 | 0.035386 |
| 第8章 2v1（双干扰机 `MAPPO-PSRO`） | **0.290321** | **0.759** | **27.426** | **0.481749** | **0.014664** |
| 2v1 相对 1v1 变化量 | +0.064389（+28.50%） | +0.117（+11.7个百分点） | -11.661（-29.83%） | -0.061764（-11.36%） | -0.020722（-58.56%） |

<a id="fig-8-8"></a>

![等总初始资源下1v1 PPO-PSRO与2v1 MAPPO-PSRO性能对比](figures/dual_vs_single_game_comparison.png)

<p align="center"><strong>图 8.8　等总初始资源下1v1 PPO-PSRO与2v1 MAPPO-PSRO性能对比</strong></p>

由表8.3与图8.8可见，在总初始能量预算完全相等（$[0.78, 1.0]$）的严格约束下，双干扰机协同零和博弈在所有核心评价维度上均显著超越1v1单机基线：任务成功率由64.2%提升至75.9%（提高11.7个百分点），纳什均衡平均回报由0.225932提升至0.290321（相对提高28.50%）；依托单机轮替与异质干扰组合对雷达单步ECCM造成的牵制效应，平均对抗时长由39.087步缩短至27.426步（缩短29.83%），平均总资源消耗反而由0.543513降至0.481749（节省11.36%），最终独立审计总近似外部可利用度亦由0.035386进一步压低至0.014664（降幅58.56%）。

<a id="sec-8-6"></a>

## 8.6 本章小结

本章将多智能体CTDE协同框架与自适应雷达ECCM对抗机制统一至完全可观测2v1零和Markov game，系统评估了`dual_selfplay`与十二轮`MAPPO-PSRO`在等总初始资源条件下的博弈动力学与闭环稳定性。实验结果表明：在非传递ECCM交互结构下，仅追随最新对手训练的2v1交替自博弈同样会产生剧烈的策略循环与历史遗忘（三代纯策略最坏情形回报低至-0.299464）；而十二轮`MAPPO-PSRO`通过维护经验收益矩阵与双侧混合策略种群，形成了规模为$8 \times 8$的受限纳什均衡（博弈价值0.255548），并在100k步外部探针与1000回合独立终审上取得$\epsilon_{\text{total}}^{\text{final}} = 0.014664$的极低可利用度（`closure_passed = true`）。联合动作与跨场景对比进一步证实，双机联盟自发涌现出高比例按需休眠、单机轮替掩护及占优的异质样式互补，在同等总资源预算下有效破解了自适应雷达的单步反制能力，实现了任务效能、时间效率、资源经济性与均衡闭环性的全面提升。

---

<a id="chap-9"></a>

# 第9章 双干扰机对抗双组网自适应雷达的团队零和博弈方法

<a id="sec-9-1"></a>

## 9.1 引言

第8章在单部自适应雷达条件下验证了双干扰机CTDE协同结合十二轮MAPPO-PSRO在等总资源约束下对单机博弈的全面优势。然而，现代防空探测体系通常由多部雷达通过数据链协同组网构成，不仅能够各自独立部署抗干扰（ECCM）措施，还可通过组网目标指示（Networked Cueing）在多传感器间传递高阶跟踪态势，从而大幅增强防空网的抗毁与抗饱和能力。在此情形下，蓝方双干扰机不再仅仅需要决定“选用何种干扰样式与强度”，还必须在每步实时做出显式的目标雷达分配决策（集火单部雷达或分兵双压制）；红方两部组网雷达同样构成需要协同分工的多智能体团队。

为此，本章进一步将第8章的2v1博弈拓展为完全可观测的**2v2组网雷达团队零和马尔可夫博弈**（`TeamRadarGameEnv`，注册标识`TeamRadarGame-v0`），蓝方干扰机团队与红方组网雷达团队均采用CTDE框架下的`DualMAPPOAgent`开展对称的多智能体博弈学习。本章依次完成2v2组网建模、双侧交替自博弈、十二轮双侧CTDE MAPPO-PSRO扩充、100k步外部探针一次性闭环审计、双边涌现战术统计以及1v1/2v1/2v2三代博弈架构的跨场景机理分析。

<a id="sec-9-2"></a>

## 9.2 2v2组网雷达零和马尔可夫博弈建模

<a id="subsec-9-2-1"></a>

### 9.2.1 显式目标分配、双侧CTDE架构与资源配给

`TeamRadarGameEnv`采用配置文件`team_radar_mdp_v1.yaml`（`fully_observable=True`，最大步数$H=96$）。博弈双方均为双智能体协作团队：蓝方干扰机联盟$\mathcal{J}=\{1,2\}$与红方组网雷达团队$\mathcal{R}=\{1,2\}$。

在动作空间与资源预算上，两部雷达各自维护独立的状态模式$m_t^{(r)}\in\{\text{SEARCH},\text{ACQUIRE},\text{TRACK},\text{HIGH\_THREAT}\}$与归一化威胁度$\tau_t^{(r)}\in[0,1]$（$r\in\{1,2\}$）：

- **蓝方显式目标分配动作空间（$19\times19=361$）**：每架干扰机每步可从19个离散动作中选择，其中索引`0`为休眠（`NO_JAM`），索引`1..9`为瞄准雷达1（`R1`）的3种干扰样式（压制、欺骗、复合）与3级强度的全部组合，索引`10..18`为瞄准雷达2（`R2`）的对应9种组合。由于对抗目标由1部雷达扩展至2部独立组网雷达，每架干扰机按目标数等比配给单机级初始能量预算$[0.78,1.0]$（双机总初始资源$[1.56,2.0]$）。当某架干扰机剩余资源不足以支付所选动作时，自动回退至`NO_JAM`并清零其目标分配。
- **红方组网双雷达ECCM动作空间（$4\times4=16$）**：两部组网雷达每步各自独立从`NORMAL`、`ANTI_SUPPRESSION`、`ANTI_DECEPTION`与`ANTI_COMPOSITE`共4种ECCM动作中选择响应。
- **双侧对称CTDE观测与价值架构**：系统定义14维全局状态向量（含两部雷达模式独热编码、各自威胁度、组网联合威胁、两架干扰机归一化剩余资源及归一化时间），供蓝方与红方的中心化Critic分别评估团队状态价值；执行阶段，蓝方各干扰机输入13维局部观测（双雷达态势、组网联合威胁、自身剩余资源与时间）并施加19维资源可行掩码；红方各雷达输入12维局部观测（自身态势在前、同伴组网态势在后，外加组网联合威胁与时间），**执行期不暴露蓝方剩余能量**，严格遵循真实雷达侦察信息边界。

<a id="subsec-9-2-2"></a>

### 9.2.2 集火并集融合、组网数据链引导与并集威胁判据

针对每部目标雷达$r\in\{1,2\}$，设第$t$步瞄准雷达$r$的有效干扰机集合为$\mathcal{J}_t^{(r)}\subseteq\{1,2\}$。模型首先在单干扰机–目标雷达层面，将基础效能$e_{i\to r}^{\mathrm{base}}$与雷达$r$当前ECCM动作$a_t^{R,r}$按第7章非传递交互系数矩阵$K(\cdot,\cdot)$进行乘性调制，再对所有指向雷达$r$的调制效能做概率并集融合：

$$
e_{i\to r}^{\mathrm{game}} = \operatorname{clip}\!\left(e_{i\to r}^{\mathrm{base}} K(a_t^{R,r}, j_t^{(i)}),\,0,\,1\right), \qquad
e_t^{(r)} = 1 - \prod_{i\in\mathcal{J}_t^{(r)}}\left(1 - e_{i\to r}^{\mathrm{game}}\right).
\tag{9.1}
$$

当双机分兵瞄准不同雷达（`split_target`）时，每部雷达仅受单机干扰；当双机集火同一雷达（`focus_hetero`或`focus_homo`）时，被集火雷达按公式(9.1)融合双机效能，而未被瞄准的同伴雷达受扰效能为0。

为刻画多雷达组网的数据链协同指引（Networked Cueing）能力，当同伴雷达$\bar{r}=3-r$处于高阶状态且未被深度压制时，其通过组网链路向雷达$r$输出定向升级引导强度：

$$
c_t^{\bar{r}\to r} = \left(1 - e_t^{(\bar{r})}\right)\, g_{\mathrm{cue}}\!\left(m_t^{(\bar{r})}\right),
\tag{9.2}
$$

其中模式引导增益$g_{\mathrm{cue}}$对`SEARCH`、`ACQUIRE`、`TRACK`和`HIGH_THREAT`依次取`0.00`、`0.04`、`0.10`和`0.16`。雷达$r$的状态转移净有效干扰为$e_t^{(r)} - c_t^{\bar{r}\to r}$，同时未受压制的同伴引导对雷达$r$的次步威胁基线产生$+0.05\,c_t^{\bar{r}\to r}$的轻微抬升。由此，蓝方若仅压制单部雷达而放任同伴处于跟踪/高威胁态，同伴雷达会经组网链路持续拉升被压制雷达的升级概率。

进一步地，双雷达防空网的联合威胁定义为概率并集融合：

$$
\tau_t^{\mathrm{net}} = 1 - \left(1 - \tau_t^{(1)}\right)\left(1 - \tau_t^{(2)}\right),
\tag{9.3}
$$

仅当两部组网雷达被同步压制至$\tau_t^{\mathrm{net}} < 0.10$（约要求两部雷达在同一时间步均降至$\tau_t^{(r)} \lesssim 0.05$）时才判定突防成功终止。

<a id="subsec-9-2-3"></a>

### 9.2.3 零和奖励归一化与2v2专属样本分区

为保持步进奖励量纲与第7章、第8章可比，将两部雷达的平均威胁削减、按双雷达折半归一化的资源代价以及高威胁雷达占比按既有权重组合生成基础回报，再经统一的任务对齐项（成功终止$+0.25$、步进时间代价$-0.10/H$）得到蓝方团队回报$r_t^J$，并设定严格零和红方团队回报$r_t^R = -r_t^J$。

在训练预算与样本隔离上，本章延续第8章统一预算（单轮BR训练75000步、每5000步验证200回合、经验支付矩阵800回合/格、最终闭合审计外部探针100000步 + 1000独立终审回合），并启用与1v1（`1_xxx_xxx`）和2v1（`2_xxx_xxx`）完全隔离的2v2专属随机种子分区：训练区间`3_000_000` ~ `3_099_999`、检查点验证区间`3_100_000` ~ `3_100_199`、经验矩阵评估区间`3_100_200` ~ `3_100_999`、开发探针评估区间`3_111_000` ~ `3_111_199`、全量交叉与协同验证区间`3_111_200` ~ `3_112_199`以及最终独立闭环审计区间`3_120_000` ~ `3_120_999`。

<a id="sec-9-3"></a>

## 9.3 2v2交替自博弈与策略循环

<a id="subsec-9-3-1"></a>

### 9.3.1 双侧CTDE MAPPO交替训练

作为Phase-2基线，`team_selfplay`从双雷达均不启用抗干扰的固定基线`R0:BOTH_NORMAL`出发，交替使用CTDE `DualMAPPOAgent`训练三代蓝方干扰机团队（`J1`、`J2`、`J3`）与三代红方组网雷达团队（`R1`、`R2`、`R3`），每阶段固定训练75000步（6阶段总耗时2790.8s），模型选型结果汇总于表9.1与图9.1。

<a id="tab-9-1"></a>

<p align="center"><strong>表 9.1　2v2交替自博弈各阶段的模型选择结果</strong></p>

| 训练阶段 | 学习方（CTDE MAPPO） | 固定对手团队 | 入选检查点步数 | 验证集自身视角平均回报 | 验证集突防成功率 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 第1阶段 | `J1`（蓝方团队） | `R0:BOTH_NORMAL` | 75000 | -0.386601 | 0.020 |
| 第2阶段 | `R1`（红方团队） | `J1` | 65536 | +0.957721 | 0.000 |
| 第3阶段 | `J2`（蓝方团队） | `R1` | 50176 | -0.438198 | 0.050 |
| 第4阶段 | `R2`（红方团队） | `J2` | 75000 | +1.098862 | 0.000 |
| 第5阶段 | `J3`（蓝方团队） | `R2` | 75000 | -0.271510 | 0.015 |
| 第6阶段 | `R3`（红方团队） | `J3` | 70656 | +0.958819 | 0.000 |

<a id="fig-9-1"></a>

![2v2交替自博弈各阶段入选模型检查点及验证回报](figures/team_selfplay_checkpoint_selection.png)

<p align="center"><strong>图 9.1　2v2交替自博弈各阶段入选模型检查点及验证回报</strong></p>

<a id="subsec-9-3-2"></a>

### 9.3.2 历史策略交叉对局

将选出的三代蓝方团队（`J1, J2, J3`）与四代红方团队（`R0:BOTH_NORMAL, R1, R2, R3`）在1000个独立验证回合（`3_111_200` ~ `3_112_199`）上执行全量交叉对局，干扰机团队视角平均回报热力图如图9.2所示。

<a id="fig-9-2"></a>

![2v2交替自博弈历史策略交叉对局的干扰机团队平均回报](figures/team_selfplay_crossplay_heatmap.png)

<p align="center"><strong>图 9.2　2v2交替自博弈历史策略交叉对局的干扰机团队平均回报</strong></p>

1000回合交叉对局呈现出比1v1和2v1更为剧烈的双边非传递循环：

- `J1`对抗`R0:BOTH_NORMAL`取得-0.384634的平均回报（对抗`R2`和`R3`分别为-0.651041和-0.681411），但在面对针对其反制训练的`R1`时深跌至-0.922615（成功率0.000）；
- `J2`成功适应`R1`（回升至-0.432632，成功率0.046），但面对`R2`时暴跌至-1.055154，且对抗`R0:BOTH_NORMAL`也退化至-0.500240；
- `J3`在对抗`R2`时取得三代最佳单格回报-0.226145（对抗`R0:BOTH_NORMAL`亦达-0.334483），但在面对`R1`（-0.831171）和`R3`（-0.920770）时再次出现严重的性能塌陷。

三代纯策略的最坏情形回报分别低至`-0.922615`（`J1`）、`-1.055154`（`J2`）和`-0.920770`（`J3`）。这表明在红蓝双方均为多智能体团队的2v2对抗中，仅针对最新单一对手团队的自博弈同样会出现显著的历史遗忘与策略循环。

<a id="sec-9-4"></a>

## 9.4 十二轮双侧CTDE MAPPO-PSRO策略种群扩充

<a id="subsec-9-4-1"></a>

### 9.4.1 经验支付矩阵与双侧BR选型

以Phase-2产出的`J1, J2, J3`与`R0:BOTH_NORMAL, R1, R2, R3`构成初始$3 \times 4$种群，连续执行12轮单次从零开始的**双侧CTDE MAPPO-PSRO**扩充（全流程耗时40523.6s，约11.3小时）。每轮基于800回合/格的经验支付矩阵精确求解极小极大混合纳什均衡$(\sigma_J^*, \sigma_R^*)$，随后同步训练75000步蓝方团队最佳响应`PJk`与红方团队最佳响应`PRk`。图9.3展示了12轮扩充中双侧最佳响应的选中检查点步数与验证自身回报。

<a id="fig-9-3"></a>

![十二轮2v2 MAPPO-PSRO双侧近似最佳响应的模型选择结果](figures/team_psro_br_checkpoint_selection.png)

<p align="center"><strong>图 9.3　十二轮2v2 MAPPO-PSRO双侧近似最佳响应的模型选择结果</strong></p>

<a id="subsec-9-4-2"></a>

### 9.4.2 十二轮演化过程与最终$15 \times 16$受限纳什均衡

图9.4刻画了12轮扩充期间受限博弈价值$v^*$与活跃支撑集规模的演化轨迹：第1~3轮受限博弈价值由初始值-0.653195稳步位于-0.648附近（支撑集规模由$3 \times 3$扩至$4 \times 4$）；第4轮强力蓝方响应`PJ4`（验证自身回报-0.5386）推动博弈价值跃升至-0.593135（支撑集$5 \times 5$）；第5~9轮受限博弈价值稳定收敛于-0.613 ~ -0.600窄带（支撑集保持$5 \times 5$）；第10~11轮支撑集进一步扩展至$7 \times 7$（博弈价值-0.610709与-0.608163）；至第12轮结束，种群规模达$15 \times 16$，最终受限博弈价值收敛于**-0.603798**（线性规划对偶间隙$2.22 \times 10^{-16}$），形成规模为$6 \times 6$的混合纳什支撑集（图9.5）。

<a id="fig-9-4"></a>

![十二轮2v2 MAPPO-PSRO受限博弈价值与支撑集规模演化趋势](figures/team_psro_restricted_game_value.png)

<p align="center"><strong>图 9.4　十二轮2v2 MAPPO-PSRO受限博弈价值与支撑集规模演化趋势</strong></p>

最终求解得到的$6 \times 6$受限纳什均衡权重分配如下：

- **蓝方干扰机团队元策略（6个活跃支撑策略）**：`J2`（0.2731）、`J3`（0.0999）、`PJ4`（0.0596）、`PJ7`（0.3938）、`PJ11`（0.0367）与`PJ12`（0.1369）；
- **红方组网雷达团队元策略（6个活跃支撑策略）**：`R1`（0.1156）、`R2`（0.1438）、`R3`（0.1309）、`PR3`（0.2114）、`PR10`（0.0593）与`PR12`（0.3389）。

从图9.5的$15 \times 16$全量交叉收益热力图可见，相比自博弈三代纯策略最坏情形动辄跌至-0.92 ~ -1.06，PSRO混合均衡将蓝方在任一红方支撑策略下的期望损失稳定收窄在-0.604附近，显著缓解了历史遗忘与单策略被针对性击穿的风险。在开发阶段，75000步外部探针测得$\epsilon_J = 0.000000$、$\epsilon_R = 0.028498$、$\epsilon_{\text{total}} = 0.028498$；1000回合开发集纳什混合评估取得平均回报-0.626098、成功率0.006、平均步长95.488、总资源消耗1.761135。

<a id="fig-9-5"></a>

![十二轮2v2 MAPPO-PSRO最终15×16策略种群交叉收益矩阵](figures/team_psro_final_crossplay_heatmap.png)

<p align="center"><strong>图 9.5　十二轮2v2 MAPPO-PSRO最终 $15 \times 16$ 策略种群交叉收益矩阵</strong></p>

<a id="sec-9-5"></a>

## 9.5 独立闭环审计、双边战术涌现与非对称机理分析

<a id="subsec-9-5-1"></a>

### 9.5.1 100k步外部探针一次性闭环审计

冻结第12轮$15 \times 16$策略种群与`SHA256SUMS.txt`校验清单后，使用全新未曝光随机种子（`105999`与`106999`）分别从零训练100000步双侧CTDE MAPPO外部探针`J_PROBE_FINAL`与`R_PROBE_FINAL`，在完全隔离的1000个终审测试回合（`3_120_000` ~ `3_120_999`）上执行一次性独立闭环审计（耗时1037.8s），结果汇总于表9.2与图9.6。

<a id="tab-9-2"></a>

<p align="center"><strong>表 9.2　十二轮2v2 MAPPO-PSRO的近似外部可利用度估计结果</strong></p>

| 评估阶段 | 探针步数预算 | 测试回合数 | 干扰机团队侧 $\epsilon_J$ | 组网雷达团队侧 $\epsilon_R$ | 总可利用度 $\epsilon_{\text{total}}$ | 闭环判定（单侧 $\le 0.15$，总和 $\le 0.20$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 第12轮开发探针（Dev Probe） | 75000 | 200 | 0.000000 | 0.028498 | 0.028498 | 满足预设阈值 |
| 最终独立闭环审计（Final Audit） | 100000 | 1000 | **0.000000** | **0.113711** | **0.113711** | **通过（`closure_passed = true`）** |

<a id="fig-9-6"></a>

![十二轮2v2 MAPPO-PSRO可利用度演化与最终独立闭环审计结果](figures/team_psro_closure_progression.png)

<p align="center"><strong>图 9.6　十二轮2v2 MAPPO-PSRO可利用度演化与最终独立闭环审计结果</strong></p>

最终独立审计中，`J_PROBE_FINAL`在第65536步入选，对抗冻结红方元策略`radar_meta`取得回报-0.678580（成功率0.002），未能超越受限博弈价值-0.603798，故$\epsilon_J^{\text{final}} = 0.000000$；`R_PROBE_FINAL`在第50176步入选，使冻结蓝方元策略`jammer_meta`的回报压低至-0.717509（成功率0.002），对应$\epsilon_R^{\text{final}} = 0.113711$；总近似外部可利用度$\epsilon_{\text{total}}^{\text{final}} = 0.113711$，单侧与总和均一次通过预设闭环接受阈值（`closure_passed = true`）。值得注意的是，由于红方在2v2场景下同样拥有双智能体16维协同ECCM动作空间，100k步红方新鲜探针仍保留0.1137的微弱突破裕度，但已在有限预算经验博弈意义下完成有效闭合。

<a id="subsec-9-5-2"></a>

### 9.5.2 2v2纳什均衡下的双边战术协同涌现

在1000个最终独立闭环审计回合上，冻结双侧$6 \times 6$纳什混合策略的统计结果如图9.7所示（与开发集1000回合统计结果高度一致），清晰揭示了红蓝双方在2v2组网对抗中自发涌现出的多智能体协同分工：

<a id="fig-9-7"></a>

![2v2纳什均衡下蓝方战术分工、红方组网ECCM协同与联合干扰样式统计](figures/team_cooperation_tactics_analysis.png)

<p align="center"><strong>图 9.7　2v2纳什均衡下蓝方战术分工、红方组网ECCM协同与联合干扰样式统计</strong></p>

1. **蓝方从“异构集火”全面转向“分兵双压制”**：与第8章2v1场景中只能集火唯一雷达不同，在2v2组网并集威胁约束下，蓝方除按需静默省电（`both_no_jam`占73.31%）外，有效干扰激活步（26.69%）以**分兵双压制（`split_target`，14.00%）**和**单机轮替牵制（`single_active`，11.36%）**为主导，而双机集火同一雷达的比例被压缩至极低水平（同构集火`focus_homo`仅0.70%、异构集火`focus_hetero`仅0.63%，合计1.33%）。这在机理上完全合理：若双机集火同一雷达，另一部未受压制的雷达不仅将维持高威胁使公式(9.3)的并集威胁无法降破阈值，还会通过公式(9.2)持续向被集火雷达发送组网引导。
2. **红方组网双雷达涌现显著的异构ECCM角色分化**：在所有决策步中，红方两部雷达同时启用**差异化ECCM（`radar_hetero_eccm`）占比高达58.53%**，是同构ECCM（`radar_homo_eccm`，26.88%）的2.18倍；单机常规（`radar_partial_normal`）占14.41%，双机常规（`radar_both_normal`）仅占0.18%，且全过程保持了平均0.0785的持续数据链引导强度（`mean_cue_strength = 0.078494`）。逐平台统计更进一步揭示了两部雷达自发形成互补防空分工：`R1`偏重`ANTI_COMPOSITE`（37.99%）与`ANTI_SUPPRESSION`（32.82%），而`R2`偏重`ANTI_DECEPTION`（38.26%）；在全部联合ECCM组合中，异构配对`ANTI_COMPOSITE|ANTI_DECEPTION`（21.64%）与`ANTI_SUPPRESSION|ANTI_COMPOSITE`（14.38%）稳居前两位，有效封堵了蓝方高频使用的欺骗/复合干扰样式组合（`GENERIC_DECEPTION|GENERIC_DECEPTION` 4.47%、`GENERIC_DECEPTION|GENERIC_COMPOSITE` 4.26%）。

<a id="subsec-9-5-3"></a>

### 9.5.3 1v1、2v1与2v2跨架构对比及强组网防御不对称性讨论

将第7章1v1、第8章2v1与本章2v2在1000回合独立最终闭环审计上的核心指标汇总于表9.3与图9.8。

<a id="tab-9-3"></a>

<p align="center"><strong>表 9.3　1v1、2v1与2v2三代零和博弈架构1000回合最终独立闭环审计对比</strong></p>

| 对抗架构与算法 | 蓝方初始总资源 | 纳什混合平均回报 | 任务成功率 | 平均回合步长 | 平均总资源消耗 | 100k探针总可利用度 $\epsilon_{\text{total}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 第7章 1v1（`PPO-PSRO`） | $[0.78, 1.0]$ | 0.225932 | 0.642 | 39.087 | 0.543513 | 0.035386（通过） |
| 第8章 2v1（`MAPPO-PSRO`） | $[0.78, 1.0]$ | 0.290321 | 0.759 | 27.426 | 0.481749 | 0.014664（通过） |
| 第9章 2v2（`Team MAPPO-PSRO`） | $[1.56, 2.0]$ | **-0.665276** | **0.004** | **95.662** | **1.754111** | **0.113711（通过）** |

<a id="fig-9-8"></a>

![1v1、2v1与2v2三代零和博弈架构最终独立审计性能对比](figures/team_vs_dual_single_comparison.png)

<p align="center"><strong>图 9.8　1v1、2v1与2v2三代零和博弈架构最终独立审计性能对比</strong></p>

对比表9.3与图9.8呈现出一个极为鲜明且具有物理洞见的现象：从1v1演进到2v1时，干扰方多平台协同使任务成功率由64.2%跃升至75.9%；但当红方由单雷达升级为**双雷达协同组网**（2v2）后，即便蓝方总资源按目标数等比翻倍至$[1.56,2.0]$，纳什均衡回报仍由正转负（-0.665276），蓝方平均耗尽绝大部分资源（1.754111）并持续缠斗至95.662步，终审突防成功率仅0.4%。

为区分该结果究竟源于算法欠拟合还是环境结构性不对称，在无任何ECCM反制的`R0:BOTH_NORMAL`基线下对若干确定性人工启发式策略进行了200回合对照诊断：双机全程静默（`NO_JAM`）平均回报为-2.3496（成功率0.000，最小并集威胁均值0.386）；双机分兵高强度复合干扰为-0.7308（成功率0.005，最小并集威胁均值0.280）；双机按模式匹配分兵压制（`TRACK/HIGH_THREAT`用高强度复合、`SEARCH/ACQUIRE`用高强度欺骗）平均回报为-0.3900（成功率0.010，最小并集威胁均值0.274）。而本章MAPPO自博弈策略`J3`在对抗`R0:BOTH_NORMAL`时取得-0.3345，已优于上述人工模式匹配启发式策略。这说明2v2低突防率并非学习失效，而是由**强组网防空系统的结构性防御不对称性**所决定：

1. **并集终止判据的乘法压缩效应**：$\tau_t^{\mathrm{net}} = 1 - (1-\tau_t^{(1)})(1-\tau_t^{(2)}) < 0.10$要求两部独立随机演化的雷达在同一时间步内同时处于低威胁态（$\tau_t^{(r)} \lesssim 0.05$）；在单雷达`SEARCH`基准威胁0.20且单机最大威胁削减幅度0.22的约束下，单机对单雷达的容错窗口极为狭窄；
2. **组网数据链引导与异构ECCM的双重放大**：红方58.53%的异构ECCM协同覆盖结合0.0785的持续同伴数据链引导，使任意一部雷达的瞬时漏防都会迅速拉升另一部雷达的模式升级概率，迫使蓝方退守高消耗的持久消耗战而非快速突防。

这一发现从量化博弈视角印证了雷达组网协同防空相对于单雷达体制的本质优势：当防空系统完成多节点组网与异构抗干扰协同后，单纯按数量等比增加干扰机能源并不足以维持2v1时期的突防优势，亟需在更高层次引入电子压制饱和冗余或跨平台协同软硬杀伤手段。

<a id="sec-9-6"></a>

## 9.6 本章小结

本章构建了包含显式目标分配、组网数据链引导与并集联合威胁判据的2v2组网雷达团队零和马尔可夫博弈环境`TeamRadarGameEnv`，并实现了蓝红双侧对称的CTDE `DualMAPPOAgent`交替自博弈与十二轮MAPPO-PSRO策略种群扩充框架。实验结果表明：在非传递双边团队对抗下，自博弈三代纯策略最坏情形回报深跌至-1.055154；而十二轮双侧MAPPO-PSRO收敛至规模为$6 \times 6$的受限纳什均衡（$v^*=-0.603798$），并在100k步外部探针与1000回合独立终审中以$\epsilon_J^{\text{final}}=0.000000$、$\epsilon_R^{\text{final}}=0.113711$、$\epsilon_{\text{total}}^{\text{final}}=0.113711$一次通过闭环审计。战术涌现与跨场景机理分析揭示，面对强组网防空体系，蓝方自发放弃集火并转向14.00%的分兵双压制与11.36%的单机轮替，红方则涌现出58.53%的异构ECCM协同分工与平台角色分化；同时，双雷达并集威胁判据与组网引导共同带来了显著的红方防御不对称性，为评估复杂组网电磁对抗中的力量配比与战术边界提供了定量依据。

---

<a id="chap-10"></a>

# 第10章 面向非零和对抗的一般和博弈与元求解器方法研究

<a id="sec-10-1"></a>

## 10.1 引言

第7章至第9章均在严格零和假设（$r_R = -r_J$）下研究雷达干扰对抗问题。然而，在真实电子对抗场景中，红蓝双方的成本结构并不对称：一方面，蓝方干扰机消耗机载能量应当仅作为蓝方自身代价，不应凭空转化为红方雷达的正向得分；另一方面，红方雷达开启主动抗干扰措施（`ANTI_SUPPRESSION`、`ANTI_DECEPTION`、`ANTI_COMPOSITE`）相比常规隐蔽工作模式（`NORMAL`）会显著增大电磁辐射暴露风险与低截获概率（Low Probability of Intercept, LPI）代价。在第7章零和博弈中，由于抗干扰完全免费，红方雷达几乎全程开启主动抗干扰，`NORMAL`模式占比仅为8.17%，难以刻画现实雷达在“隐蔽节能”与“主动防反制”之间的权衡。

一旦打破严格零和条件，博弈演变为双支付矩阵形式的一般和（非零和）博弈（$M_J + M_R \neq 0$）。此时，传统零和线性规划失效，且一般和纳什均衡面临计算复杂度高（PPAD-Complete）与均衡解不唯一（Equilibrium Selection）两大难题。为此，本章在第7章`SingleRadarGameEnv`基础上零侵入扩展构建1v1一般和雷达对抗博弈环境`GeneralSumRadarGameEnv`，系统实现并对比现代多智能体博弈领域三大主流多项式时间元求解器——DeepMind $\alpha$-Rank、精确线性规划粗相关均衡（CCE-LP）与无悔学习（Regret Matching），并在独立隔离种子分区下完成8轮一般和PPO-PSRO及1000回合独立外部遗憾闭环审计。

<a id="sec-10-2"></a>

## 10.2 1v1一般和雷达对抗马尔可夫博弈建模

<a id="sec-10-2-1"></a>

### 10.2.1 红蓝回报解耦与红方LPI暴露代价机制

本章环境`GeneralSumRadarGameEnv`（注册标识`GeneralSumRadarGame-v0`，`src/radar_jamming_env/envs/general_sum_radar_game_env.py`）完整保留第7章`thesis_mdp`的四态状态转移、干扰–ECCM交互系数表以及蓝方回报$r_J$，仅重构红方独立回报$r_R$：

1. **对抗核心项**：阻止威胁削减（$-r_{\text{threat\_red}}$）、维持高威胁态（$-r_{\text{high\_threat}}$）、阻止蓝方突防（$-r_{\text{success}}$）以及拖延时间收益（$-r_{\text{time}}$）；
2. **解耦蓝方耗电**：蓝方自身干扰能量消耗$r_{\text{res}} \le 0$不再计入红方收益；
3. **引入红方自身ECCM LPI暴露代价**：开启不同抗干扰模式的单步LPI代价定义为`NORMAL`: $0.000$、`ANTI_SUPPRESSION`: $0.015$、`ANTI_DECEPTION`: $0.015$、`ANTI_COMPOSITE`: $0.025$。

将双方单步回报相加，所有对抗项严格抵消，得到系统社会总福利（Social Welfare）：
$$w_t = r_J + r_R = r_{\text{res}}(\le 0) - c_{\text{LPI}}(a_R)(\le 0) \le 0$$
由此构成严格双支付矩阵一般和博弈$(M_J, M_R)$：若双方盲目死磕互轰，将导致社会总福利大幅恶化；若双方在非关键时刻克制节能，则可降低整体消耗。

<a id="sec-10-3"></a>

## 10.3 三大一般和元博弈求解器原理与实现

对应代码实现于`src/algorithms/agents/general_sum_game.py`，并在囚徒困境、鹰鸽博弈、石头剪刀布与猎鹿博弈四类标准双矩阵博弈上通过了严格数值单元测试（`tests/test_general_sum_game.py`）。

1. **DeepMind $\alpha$-Rank（`solve_alpha_rank`）**：在双种群联合策略剖面$(i, j)$上构造单边突变费米演化马尔可夫链转移矩阵$C$（默认选择强度$\alpha=50.0$、有限种群规模$m=50$、最小正突变下界$10^{-12}$），通过求解线性方程组$\pi^\top C = \pi^\top$得到唯一平稳分布$\pi(i,j)$及其边际元策略$(p_J, p_R)$，彻底规避一般和纳什均衡不唯一问题。
2. **精确线性规划求粗相关均衡 CCE-LP（`solve_cce_lp`）**：引入联合策略分布$\sigma(i, j) \ge 0$（$\sum_{i,j}\sigma_{ij}=1$），以双边最大外部遗憾均非正作为线性不等式约束：
   $$\sum_{i,j}\sigma_{ij}\bigl(M_J[i',j] - M_J[i,j]\bigr) \le 0\ (\forall i'),\qquad \sum_{i,j}\sigma_{ij}\bigl(M_R[i,j'] - M_R[i,j]\bigr) \le 0\ (\forall j')$$
   以最大化社会总福利$\max_\sigma \sum_{i,j}\sigma_{ij}(M_J[i,j]+M_R[i,j])$为目标，由SciPy HiGHS精确求解。
3. **无悔学习 Regret Matching（`solve_cce_regret_matching`）**：基于Hart & Mas-Colell无悔动态，双方在$T=4000$轮迭代中按累计正外部遗憾比例更新出招概率，其历史经验联合分布$\bar{\sigma} = \frac{1}{T}\sum_{t=1}^T p_t q_t^\top$渐近收敛至CCE集合，提供无需LP求解器的可扩展迭代基线。

<a id="sec-10-4"></a>

## 10.4 八轮一般和PPO-PSRO与独立外部遗憾审计

为避免与前序章节发生样本重叠，本章启用独立种子分区`4_000_000..4_121_000`，在同一协议（初始种群`J1`与`R0:NORMAL, R1`，8轮扩充至$9 \times 10$策略池，每格评估400回合，最终1000回合独立审计与50k步双边外部探针）下分别运行`alpha_rank`与`cce_lp`两组完整正式实验（耗时分别为1983.6s与1999.3s）。

<a id="tab-10-1"></a>

**表 10.1　1v1一般和博弈（`alpha_rank` vs `cce_lp`）1000回合独立闭环审计对比**

| 评估指标 | 第7章零和1v1基准 | 一般和 `alpha_rank` | 一般和 `cce_lp` |
| :--- | :---: | :---: | :---: |
| 干扰机期望回报 $J$ | — | `+0.5080` | **`+0.5220`** |
| 雷达期望回报 $R$ | — | `-0.6719` | `-0.6713` |
| 社会总福利 $W = J + R$ | `0.0000`（恒为零） | `-0.1639` | **`-0.1493`** |
| 干扰突防成功率 | — | `77.0%` | **`80.0%`** |
| 平均任务步长 | — | `27.24` | `24.26` |
| 蓝方平均资源消耗 | — | `0.4633` | `0.4396` |
| 雷达 `NORMAL` 隐蔽节能占比 | `8.17%` | `85.4%` | **`86.2%`** |
| 雷达平均 LPI 暴露代价 | `0`（零和免费） | `0.0619` | **`0.0526`** |
| 蓝方 `NO_JAM` 静默省电占比 | — | `65.9%` | `64.8%` |
| 最终支撑集规模（$9 \times 10$池） | 稀疏 | `9 × 10`（全支撑） | **`3 × 4`**（稀疏） |
| 矩阵内总外部遗憾 | — | `0.0776` | **`0.0000`** |
| 独立外部探针总遗憾 | — | `0.0394` (`J=0, R=0.0394`) | **`0.0206`** (`J=0, R=0.0206`) |

<a id="tab-10-2"></a>

**表 10.2　同一最终双矩阵（`alpha_rank` 9×10种群）上三大元求解器横向对比**

| 元求解器 | 蓝方收益 $J$ | 红方收益 $R$ | 社会总福利 $W$ | 矩阵内遗憾 $(r_J, r_R)$ | 支撑集规模 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `alpha_rank` | `+0.4904` | `-0.6513` | `-0.1609` | `(0.0487, 0.0289)` | `9 × 10` |
| `cce_lp` (`max_welfare`) | **`+0.5134`** | `-0.6514` | **`-0.1380`** | **`(0.0000, 0.0000)`** | **`2 × 2`** |
| `cce_rm` (`4000`步) | `+0.5133` | `-0.6518` | `-0.1385` | `(0.0003, 0.0003)` | `9 × 10` |

<a id="fig-10-1"></a>

![图 10.1　一般和博弈最终9×10策略种群双支付矩阵与社会福利热力图](figures/general_sum_bimatrix_heatmaps.png)

*图 10.1　一般和博弈最终9×10策略种群双支付矩阵（$M_J, M_R$）与社会总福利（$W=M_J+M_R$）热力图*

<a id="fig-10-2"></a>

![图 10.2　同一双矩阵下三大一般和元求解器边际策略权重分布对比](figures/general_sum_solver_weights_comparison.png)

*图 10.2　同一双矩阵下 $\alpha$-Rank、CCE-LP 与 Regret Matching 边际策略权重分布对比*

<a id="fig-10-3"></a>

![图 10.3　八轮一般和PPO-PSRO期望收益、社会总福利与雷达NORMAL隐蔽节能占比演化轨迹](figures/general_sum_psro_trajectory.png)

*图 10.3　八轮一般和PPO-PSRO期望收益、社会总福利与雷达`NORMAL`隐蔽节能占比演化轨迹*

<a id="fig-10-4"></a>

![图 10.4　一般和博弈独立外部探针遗憾审计结果](figures/general_sum_regret_audit.png)

*图 10.4　一般和博弈最终策略种群1000回合独立外部探针遗憾审计结果*

<a id="sec-10-5"></a>

## 10.5 行为涌现与求解器机理分析

1. **雷达LPI隐蔽节能行为剧烈涌现（8.17% $\rightarrow$ 86.2%）**：引入独立ECCM暴露代价后，红方不再全程盲目开启主动抗干扰，而是学会仅在关键高威胁与强压制窗口精准启用抗干扰，常规隐蔽模式`NORMAL`占比跃升至85.4%（`alpha_rank`）与86.2%（`cce_lp`），更贴合真实低截获电子战规律。
2. **$\alpha$-Rank 与 CCE-LP 的解结构差异**：$\alpha$-Rank 刻画演化循环中的长期存活概率，在非传递雷达博弈中自然呈现全支撑分散权重（`9 × 10`）及非零矩阵内遗憾（`0.0776`）；而 `cce_lp` 严格约束双边外部遗憾为0并显式最大化社会福利，解收缩至精干顶点支撑集（`2 × 2`或`3 × 4`），同时取得更高的社会总福利（`-0.1493` vs `-0.1639`）、更低的LPI代价（`0.0526` vs `0.0619`）与更紧的外部探针总遗憾（`0.0206` vs `0.0394`）。
3. **Regret Matching 的逼近有效性**：无需调用线性规划求解器，4000轮无悔迭代即在同矩阵上取得与`cce_lp`几乎一致的社会福利（`-0.1385` vs `-0.1380`）与极低矩阵内遗憾（`0.0006`），验证了无悔学习面向超大规模一般和博弈的可扩展潜力。

<a id="sec-10-6"></a>

## 10.6 本章小结

本章突破前序章节严格零和限制，构建了引入红方LPI暴露代价的一般和雷达对抗环境`GeneralSumRadarGameEnv`，实现并系统评估了$\alpha$-Rank、CCE-LP与Regret Matching三大一般和元博弈求解器。正式实验与1000回合独立审计表明：一般和建模自发催生了85.4%~86.2%的雷达LPI隐蔽节能行为；`alpha_rank`与`cce_lp`均实现了低外部探针遗憾闭环收敛（`0.0394`与`0.0206`），其中`cce_lp`在社会总福利、支撑集稀疏性与收敛紧度上表现最优。

---

<a id="chap-11"></a>

# 第11章 双边底牌隔离的不完全信息一般和博弈（POSG）方法研究

<a id="sec-11-1"></a>

## 11.1 引言

第10章虽然完成了由零和向一般和的跨越，但红蓝双方仍共享完全可观测的全局状态，即雷达能直接看到干扰机剩余电量、干扰机也能直接读取雷达内部工作模式与精确威胁值。与第5章仅考虑单智能体传感器观测噪声的POMDP不同，真实电子对抗中的不完全信息本质上源于**双边私密状态隔离（Partially Observable Stochastic Game, POSG）**：雷达内部火控模式与精确威胁值属于红方机密，干扰机机载剩余电量与功率档位属于蓝方机密，双方必须依据连续多步的交手历史推断对方隐藏底牌。

为此，本章完全基于无传感器噪声的`thesis_mdp`物理动力学与第10章一般和收益，构建双边原生底牌隔离的不完全信息博弈环境`ImperfectInfoRadarGameEnv`，并设计实现**极简非对称循环网络PPO（Asymmetric Actor-Critic LSTM-PPO）**，在同一CCE-LP PSRO协议下与无记忆前馈`MLP-PPO`基线展开8轮正式对照实验与1000回合跨家族正面互打。

<a id="sec-11-2"></a>

## 11.2 双边底牌隔离POSG建模与极简非对称LSTM-PPO

<a id="sec-11-2-1"></a>

### 11.2.1 零新增变量的原生双边视野隔离

`ImperfectInfoRadarGameEnv`（注册标识`ImperfectInfoRadarGame-v0`，`src/radar_jamming_env/envs/imperfect_info_radar_game_env.py`）不引入任何人为假设变量或传感器高斯噪声，仅将`thesis_mdp`原生状态严格切分为三份独立张量：

| 视角 | 公开/共享信息 | 独享的原生底牌（对手不可见） | 上一步交互历史线索 |
| :--- | :--- | :--- | :--- |
| **蓝方私密观测 `jammer_obs`（12维）** | `time`(1) + 粗粒度2档告警 `alert`(2)<br>（`<0.50`低告警 / `≥0.50`高告警） | 蓝方机载剩余电量 `resource`(1) | 上步红方ECCM(4) + 自己干扰类别(4) |
| **红方私密观测 `radar_obs`（14维）** | `time`(1) | 雷达真实模式 `mode`(4) + 精确威胁 `threat`(1) | 上步蓝方干扰类别(4) + 自己ECCM(4) |
| **全局上帝状态 `global_state`（15维）** | `time`(1) | 双方底牌全有：`mode`(4) + `threat`(1) + `resource`(1) | 上步双方动作类别(8)（仅训练期Critic可见） |

该切分彻底杜绝了精确`threat`单步泄露雷达`mode`的“假隐藏”问题：蓝方单步仅凭2档粗告警无法区分`SEARCH/ACQUIRE`或`TRACK/HIGH_THREAT`；红方则完全无法观测蓝方初始电量与每步强弱档位，必须依靠历史交手序列累计推断蓝方能量消耗。

<a id="sec-11-2-2"></a>

### 11.2.2 极简非对称Actor-Critic LSTM-PPO架构

对应代码实现于`src/algorithms/agents/asymmetric_lstm_ppo.py`：
- **执行侧Actor（部署完全合法）**：仅接收己方私密观测（蓝方12维 / 红方14维），经`Linear(128) + Tanh -> 1层LSTM(128) -> Policy Head`输出动作概率，并在回合内持续更新隐状态$(h_t, c_t)$以整合历史交手记忆；
- **训练侧Critic（CTDE全局估值）**：仅在训练阶段接收完全马尔可夫的15维`global_state`，经`Linear(128) + Tanh -> Linear(128) + Tanh -> Value Head`输出低方差状态估值；在部署与评估阶段（`global_state=None`）严禁调用Critic；
- **截断BPTT序列更新**：按`sequence_length=32`定长切片打包，在`episode_starts=1`处精确清零$(h_t, c_t)$并用`valid_mask`屏蔽补齐步，彻底避免跨回合记忆串扰。

<a id="sec-11-3"></a>

## 11.3 POSG CCE-LP PSRO公平对照与跨家族互打结果

在完全隔离的种子分区`5_000_000..5_121_000`下，采用统一元求解器`CCE-LP`（最大化社会总福利）、8轮扩充（每轮30k步，每格200回合，最终1000回合独立审计与外部探针），分别完成`asymmetric_lstm`（耗时3006.8s）与无记忆`mlp`基线（耗时569.5s）两组正式运行，并开展4组1000回合跨家族正面互打（`head_to_head.json`）。

<a id="tab-11-1"></a>

**表 11.1　POSG环境下 `Asymmetric-LSTM` 与无记忆 `MLP` 1000回合独立审计对比**

| 评估指标 | `Asymmetric-LSTM`（极简非对称LSTM） | `MLP`（无记忆前馈基线） |
| :--- | :---: | :---: |
| 8轮总训练耗时 | `3006.8 s`（50.1 min） | `569.5 s`（9.5 min） |
| 蓝方自对弈回报 $J$ | `+0.4571` | `+0.5650` |
| 红方自对弈回报 $R$ | **`-0.5904`** | `-0.6775` |
| 社会总福利 $W = J + R$ | `-0.1332` | `-0.1125` |
| 蓝方突防成功率 | **`76.3%`** | `81.3%` |
| 平均任务步长 | `27.61` | `23.00` |
| 雷达 `NORMAL` 隐蔽节能占比 | `92.1%` | `93.4%` |
| 最终支撑集规模（$9 \times 10$池） | `4 × 6` | `3 × 4` |
| 独立外部探针总遗憾 | `0.1826` (`J=0.0468, R=0.1358`) | **`0.0259`** (`J=0.0193, R=0.0066`) |

<a id="tab-11-2"></a>

**表 11.2　1000回合跨家族正面互打（`Asymmetric-LSTM` vs `MLP`）核心结果**

| 对阵组合（蓝方 vs 红方） | 蓝方收益 $J$ | 红方收益 $R$ | 社会总福利 $W$ | 蓝方突防成功率 |
| :--- | :---: | :---: | :---: | :---: |
| `LSTM 蓝方` vs `LSTM 红方` | `+0.4532` | **`-0.5832`** | `-0.1300` | `76.5%` |
| `LSTM 蓝方` vs `MLP 红方` | `+0.5599` | `-0.6692` | `-0.1092` | `81.6%` |
| `MLP 蓝方` vs `LSTM 红方` | `+0.4967` | **`-0.6326`** | `-0.1359` | `77.1%` |
| `MLP 蓝方` vs `MLP 红方` | `+0.5825` | `-0.6926` | `-0.1101` | `81.5%` |

<a id="fig-11-1"></a>

![图 11.1　POSG环境下Asymmetric-LSTM最终9×10双支付矩阵与社会福利热力图](figures/posg_bimatrix_heatmaps.png)

*图 11.1　POSG环境下 `Asymmetric-LSTM` 最终9×10双支付矩阵（$M_J, M_R$）与社会总福利热力图*

<a id="fig-11-2"></a>

![图 11.2　POSG环境下Asymmetric-LSTM与MLP的CCE-LP PSRO演化轨迹对比](figures/posg_psro_trajectory.png)

*图 11.2　POSG环境下 `Asymmetric-LSTM` 与无记忆 `MLP` 的CCE-LP PSRO收益与社会福利演化对比*

<a id="fig-11-3"></a>

![图 11.3　POSG环境下Asymmetric-LSTM与MLP独立审计、外部遗憾与跨家族正面互打对比](figures/posg_mlp_vs_lstm_comparison.png)

*图 11.3　POSG环境下 `Asymmetric-LSTM` 与无记忆 `MLP` 独立审计、外部探针遗憾与1000回合跨家族互打对比*

<a id="sec-11-4"></a>

## 11.4 非对称记忆价值与实验机理分析

1. **红方（雷达）侧呈现决定性的时序记忆优势**：在跨家族正面互打中，无论面对`LSTM`蓝方还是`MLP`蓝方，**`Asymmetric-LSTM`红方均稳定领先无记忆`MLP`红方`+0.0600 ~ +0.0860`回报**（`-0.5832` vs `-0.6692`；`-0.6326` vs `-0.6926`），并将蓝方突防成功率由81.5%压制至76.5%~77.1%。双矩阵热力图（图11.1）进一步显示，`LSTM`红方自发进化出`PR2`、`PR4`等强反杀策略，在对抗`PJ1/PJ3/PJ4/PJ7`时取得`+0.12`的正收益，证明红方借助LSTM隐状态能够有效追踪蓝方历史耗电轨迹并实施精准反制。
2. **蓝方（干扰机）侧的样本效率与模型复杂度权衡**：在30k步单轮预算下，参数量仅为LSTM四分之一的无记忆`MLP`蓝方反而取得略高回报（`+0.4967` vs `+0.4532`；`+0.5825` vs `+0.5599`）。这是因为蓝方本身掌握自身真实电量`resource`且动作空间维度更大（10维 vs 红方4维），在有限步数下轻量化`MLP`收敛更充分。
3. **策略空间深度与遗憾收敛差异**：图11.2显示无记忆`MLP`在第3轮后曲线即趋于平台停滞（外部总遗憾仅`0.0259`），反映了无记忆策略类的表达上限；而`Asymmetric-LSTM`红方的策略天花板显著更高，其最终外部红方探针`R_PROBE_FINAL`仍能将蓝方回报进一步压低至`+0.2109`（自身取得`-0.4546`，对应红方外部遗憾`0.1358`），表明在深层不完全信息策略空间中需要更大单轮训练预算或更多PSRO轮次才能彻底逼近闭环上限。

<a id="sec-11-5"></a>

## 11.5 本章小结

本章在不引入额外传感器噪声的前提下，基于`thesis_mdp`原生状态构建了双边藏底牌POSG环境`ImperfectInfoRadarGameEnv`，并实现了极简非对称Actor-Critic LSTM-PPO与CCE-LP PSRO对照实验。1000回合独立审计与跨家族正面互打定量验证了**不完全信息博弈中时序记忆的非对称价值**：在依赖历史累计推断对手隐藏电量的红方侧，`Asymmetric-LSTM`显著超越无记忆`MLP`（多获`+0.060~+0.086`回报并涌现反杀策略）；而在自带真实电量观测的蓝方侧，有限步数下轻量化`MLP`具有更高的样本效率。

---

<a id="chap-12"></a>

# 第12章 一般和雷达对抗主从博弈（Stackelberg Game）方法研究

<a id="sec-12-1"></a>

## 12.1 引言

第7章至第11章均建立在双方**同时出招（Simultaneous-Move）**假设之上。然而，在实际防空电子战与安防部署中，攻防双方往往存在明确的决策先后与情报侦察不对称：例如防空雷达网长期值守阵地，其工作模式与抗干扰切换比例容易被蓝方长期电子侦察摸清，随后蓝方针对性发起最优干扰——这正是经典的**主从博弈（Stackelberg Game / Security Game）**结构。与零和博弈中“先手无优势”（Stackelberg值恒等于极小极大值）不同，在第10章建立的**一般和（非零和）雷达对抗博弈**中，先手方（Leader）可以通过承诺最优混合策略分布主动“诱导”理性后手方（Follower）选择对己方更有利的最优响应，从而获得严格超越同时博弈的**先手承诺红利（First-Mover Advantage）**。

本章基于第10章`GeneralSumRadarGameEnv("thesis_mdp")`，实现Conitzer & Sandholm（2006）精确**Multiple-LP强主从均衡（Strong Stackelberg Equilibrium, SSE）**求解器，并在隔离种子分区`6_000_000..6_121_000`下系统开展**红方先手（雷达安防博弈）**与**蓝方先手**两组8轮Stackelberg PPO-PSRO实验及1000回合外部RL Follower承诺稳健性审计。

<a id="sec-12-2"></a>

## 12.2 强主从均衡（SSE）与Multiple-LP精确求解算法

对应代码实现于`src/algorithms/agents/stackelberg_game.py`，并在经典Conitzer & Sandholm 2×2先手红利算例（纳什2.0提升至SSE $11/3 \approx 3.6667$）、零和石头剪刀布（无先手优势）及转置对称性单元测试（`tests/test_stackelberg_game.py`）上通过严格数值验证。

设Leader可选策略数为$m$、Follower可选策略数为$n$，双方支付矩阵为$(M_L, M_F)$。Multiple-LP算法枚举Follower的每一个候选纯策略$j^* \in \{1,\dots,n\}$，分别求解一个标准线性规划：
$$\begin{aligned}
\max_{p \in \Delta^m} \quad & \sum_{i=1}^m p_i M_L[i, j^*] \\
\mathrm{s.t.} \quad & \sum_{i=1}^m p_i \bigl(M_F[i, j] - M_F[i, j^*]\bigr) \le 0, \qquad \forall j \neq j^*
\end{aligned}$$
其中激励相容约束（IC）确保当Leader承诺混合分布$p$时，$j^*$确为Follower的最优响应；在所有可行候选$j^*$中选取令Leader收益最大者$(p^*, j^*)$，即得全局精确SSE。当红方雷达为Leader时，仅需将双矩阵转置后复用同一求解器即可。

<a id="sec-12-3"></a>

## 12.3 Stackelberg PPO-PSRO与承诺稳健性独立审计

在`stackelberg_psro.py`中，每轮使用Multiple-LP求解当前双矩阵的SSE承诺分布$\pi_L^*$与被诱导纯响应$a_F^*$，并分别用PPO（30k步/轮，每格200回合）训练双边新策略扩充至$9 \times 10$种群；8轮结束后，冻结最终Leader承诺分布$\pi_L^*$，在1000回合独立测试区间上训练全新外部RL Follower探针`FOLLOWER_PROBE_FINAL`专门攻击$\pi_L^*$，定量检验先手承诺在真实闭环下的稳健性。

<a id="tab-12-1"></a>

**表 12.1　双边先手主从博弈（`radar_leader` vs `jammer_leader`）1000回合承诺稳健性审计对比**

| 评估指标 | 红方先手（`radar_leader` 安防博弈） | 蓝方先手（`jammer_leader`） |
| :--- | :---: | :---: |
| 8轮总训练耗时 | `2642.2 s`（44.0 min） | `1039.0 s`（17.3 min） |
| Leader 承诺支撑集规模 | `4`（`PR5 55.7%, PR2 37.4%, R1 4.5%, PR1 2.3%`） | **`2`**（`PJ2 53.7%, PJ4 46.3%`） |
| 被诱导的 Follower 纯响应 | `PJ2` | `PR8` |
| SSE 承诺下1000回合 Leader 收益 | `-0.6915`（红方） | `+0.4534`（蓝方） |
| 外部RL探针攻击下实测 Leader 收益 | **`-0.6980`**（滑落仅 `0.0065`） | **`+0.4380`**（滑落仅 `0.0154`） |
| 外部 Follower 探针遗憾 | **`0.0053`** | **`0.0325`** |
| 雷达 `NORMAL` 隐蔽节能占比 | **`90.5%`** | `82.9%` |
| 同矩阵先手红利（vs `CCE-LP`） | **`+0.0050`** | **`+0.0103`** |

<a id="tab-12-2"></a>

**表 12.2　同一最终双矩阵（`radar_leader` 9×10种群）上五类博弈求解器横向对比与先手承诺红利**

| 求解器 | 蓝方收益 $J$ | 红方收益 $R$ | 社会总福利 $W$ | 先手承诺红利（vs `CCE-LP`） |
| :--- | :---: | :---: | :---: | :---: |
| `alpha_rank`（同时博弈） | `+0.5128` | `-0.6795` | `-0.1667` | — |
| `cce_lp`（同时博弈） | `+0.5819` | `-0.7091` | `-0.1272` | — |
| `cce_rm`（同时博弈） | `+0.5691` | `-0.7094` | `-0.1403` | — |
| **`sse_jammer_leader`（蓝方先手）** | **`+0.6065`** | `-0.7091` | **`-0.1026`** | **`+0.0246`**（vs $\alpha$-Rank `+0.0937`） |
| **`sse_radar_leader`（红方先手）** | `+0.5705` | **`-0.7041`** | `-0.1336` | **`+0.0050`** |

<a id="fig-12-1"></a>

![图 12.1　红方先手主从博弈最终9×10双支付矩阵与SSE承诺分布](figures/stackelberg_bimatrix_and_commitment.png)

*图 12.1　红方先手主从博弈最终9×10双支付矩阵（$M_J, M_R$）与雷达Leader最优SSE承诺分布*

<a id="fig-12-2"></a>

![图 12.2　同一双矩阵下同时博弈与主从博弈横向对比及先手承诺红利](figures/stackelberg_vs_simultaneous.png)

*图 12.2　同一双矩阵下五类博弈求解器横向对比与一般和博弈先手承诺红利（First-Mover Advantage）*

<a id="fig-12-3"></a>

![图 12.3　双边先手Stackelberg PPO-PSRO演化轨迹与1000回合承诺稳健性审计](figures/stackelberg_psro_and_audit.png)

*图 12.3　红/蓝双边先手Stackelberg PPO-PSRO演化轨迹与1000回合外部Follower承诺稳健性审计*

<a id="sec-12-4"></a>

## 12.4 先手承诺红利与稳健性机理分析

1. **双向先手承诺红利严格为正（vs `CCE-LP`）**：在`radar_leader`与`jammer_leader`两张独立生成的$9 \times 10$双矩阵上，无论红方先手还是蓝方先手，SSE均严格超越同时博弈`CCE-LP`（红方先手增益`+0.0050 ~ +0.0121`，蓝方先手增益`+0.0103 ~ +0.0246`），且蓝方先手往往顺带显著抬升系统社会总福利（`-0.1272` $\rightarrow$ `-0.1026`）。
2. **高度稳健的闭环承诺守恒性**：在1000回合外部新训RL Follower探针的针对性攻击下，红方先手与蓝方先手的外部Follower遗憾分别仅为`0.0053`和`0.0325`，Leader实测收益滑落仅`0.0065`和`0.0154`（图12.3右栏），证明基于Multiple-LP与PSRO习得的混合先手承诺能够在真实深度RL对抗闭环中保持极高稳健性。

<a id="sec-12-5"></a>

## 12.5 本章小结

本章将一般和雷达对抗进一步拓展至主从博弈（Stackelberg Game）框架，实现了精确Multiple-LP强主从均衡求解器与双边先手Stackelberg PPO-PSRO流程。正式实验与1000回合承诺稳健性审计定量验证了一般和对抗中双边先手承诺红利的存在性（相对`CCE-LP`均严格为正），并证实红/蓝先手承诺分布在外部RL探针攻击下均保持极低外部遗憾（`0.0053`与`0.0325`）与微小收益滑落。

---

<a id="chap-13"></a>

# 第13章 总结与展望

<a id="sec-13-1"></a>

## 13.1 全文工作总结

本文围绕基于强化学习的雷达干扰决策问题，按照由完全可观测到部分可观测、由单智能体到多智能体、由固定环境到自适应对手、由1v1/2v1/2v2严格零和博弈进一步拓展至一般和（非零和）博弈、双边底牌隔离不完全信息博弈（POSG）与主从博弈（Stackelberg Game）的递进思路开展研究，在统一实验环境和一致评价流程下完成算法比较与扩展验证。主要研究工作总结如下。

（1）**构建统一的功能级雷达干扰决策模型。** 在多功能雷达行为建模、认知干扰决策和强化学习相关研究基础上，将雷达工作过程抽象为搜索、截获、跟踪和高威胁四类功能状态，并以雷达模式、归一化威胁、剩余资源和时间构成紧凑状态。通过随机模式转移、模式–干扰样式效能和资源消耗建立闭环决策过程，在威胁抑制、资源消耗和高威胁惩罚基础上引入成功终止奖励与逐步时间代价，使累计回报与任务成功和完成速度具有更一致的优化方向。

（2）**比较两类信息条件下的策略表现与时序记忆作用。** 完全可观测条件下，DQN取得0.735577的平均回报和0.799的成功率，PPO分别为0.707281和0.853；二者平均回报差的95%配对自助置信区间包含0，而PPO在成功率、任务长度和资源消耗方面表现更优。部分可观测条件下，DQN与PPO的平均回报分别为0.721991和0.685396，平均回报差的95%置信区间同样包含0；PPO成功率为0.860，高于DQN的0.779，并具有更短的任务过程和更低的资源消耗。LSTM-PPO在两类信息条件下均未表现出相对于PPO的总体回报优势。由于两类场景分别独立训练且部分可观测环境引入额外观测随机性，跨场景对比仅用于描述不同信息条件下的策略表现差异，不作为观测噪声的严格因果推断。

（3）**研究动作表示方式对强化学习决策的影响。** 在第4章完全可观测和第5章部分可观测单干扰机实验中，均以离散PPO为参照，将干扰强度扩展为连续变量，并分别采用扁平式和层次式混合动作策略。完全可观测条件下，PPO、Flat Hybrid-PPO和Hierarchical Hybrid-PPO的平均回报分别为0.707281、0.602114和0.681048；部分可观测条件下分别为0.685396、0.555857和0.614605。实验结果表明，增加连续强度自由度并不必然带来更高的累计回报，但层次化动作结构在两类信息条件下均显著优于扁平混合动作策略，并在完全可观测条件下大幅减少动作回退（2.636次）。

（4）**研究双干扰机协同决策方法。** 第6章沿用相同的单雷达状态演化规律与总初始资源预算构建双干扰机协同环境，并比较QMIX与MAPPO。独立测试中，QMIX的平均回报和成功率分别为0.347612和0.712，MAPPO分别为0.460767和0.849。MAPPO相对QMIX的平均回报差为0.113155，95%配对自助置信区间为$[0.060698,0.163229]$；同时，MAPPO具有更短的任务过程和更低的资源消耗。

（5）**研究自适应雷达条件下的单机对抗决策与策略种群闭环性。** 第7章将雷达抗干扰措施作为独立动作，构建单干扰机–单自适应雷达零和马尔可夫博弈。在本文设置的非传递对抗关系下，仅针对最新对手训练的自博弈方法出现策略循环和历史遗忘。为此，采用PPO-PSRO维护历史策略种群和经验收益矩阵，并按照预先设定的八轮方案扩充策略种群。扩充后受限博弈价值为0.294329，开发阶段近似外部可利用度估计为0.080046。固定策略种群后，采用放宽至100000步预算的新双侧近似最佳响应和1000个独立测试回合进行闭环评估，得到干扰机侧近似外部可利用度估计$\epsilon_J=0$、雷达侧近似外部可利用度估计$\epsilon_R=0.035386$、总近似外部可利用度估计$\epsilon=0.035386$，显著满足单侧0.15和总量0.20的预设阈值。

（6）**研究双干扰机协同对抗单自适应雷达的2v1零和博弈方法。** 第8章将第6章的CTDE协同架构与第7章的自适应雷达ECCM机制统一至2v1完全可观测零和马尔可夫博弈，采用单平台独立ECCM乘性调制与概率并集融合机理，并在保持与1v1同总资源预算条件下系统比较双机自博弈与十二轮MAPPO-PSRO。实验表明，十二轮MAPPO-PSRO形成$8 \times 8$受限纳什均衡（受限博弈价值0.255548），最终1000回合独立闭环审计测得$\epsilon_J^{\text{final}}=0.014664$、$\epsilon_R^{\text{final}}=0.000000$、$\epsilon_{\text{total}}^{\text{final}}=0.014664$（通过闭环检验）；双机联盟通过高比例按需休眠（74.13%）、单机掩护（12.39%）以及占比约两倍于同质协同的异质协同样式分工（9.02% vs 4.46%），取得均衡回报0.290321、成功率0.759与总资源消耗0.481749，全面优于第7章1v1基线（0.225932、0.642与0.543513）。

（7）**研究双干扰机对抗双组网自适应雷达的2v2团队零和博弈方法。** 第9章将对手进一步扩展为具备数据链引导与并集联合威胁的双雷达防空网，建立显式19维目标分配动作空间与双侧对称CTDE MAPPO-PSRO博弈框架。十二轮扩充形成$15 \times 16$种群与$6 \times 6$受限纳什均衡（受限博弈价值-0.603798），100k步外部探针与1000回合独立闭环审计测得$\epsilon_J^{\text{final}}=0.000000$、$\epsilon_R^{\text{final}}=0.113711$、$\epsilon_{\text{total}}^{\text{final}}=0.113711$（一次通过闭环检验）；均衡行为中蓝方自发转向分兵双压制（14.00%）与单机牵制（11.36%），红方涌现58.53%的异构ECCM协同分工与平台角色分化，并量化揭示了强组网防空体制下的显著防御不对称性。

（8）**研究面向非零和对抗的一般和博弈与三大元求解器方法。** 第10章打破严格零和假设，解耦蓝方耗电并引入红方ECCM暴露/LPI代价，构建双支付矩阵一般和环境`GeneralSumRadarGameEnv`，实现并对比$\alpha$-Rank、CCE-LP与Regret Matching三大一般和元求解器。八轮正式PSRO与1000回合独立审计表明，一般和建模促使雷达`NORMAL`隐蔽节能占比由第7章的8.17%跃升至85.4%~86.2%；`alpha_rank`与`cce_lp`均实现低外部探针总遗憾收敛（`0.0394`与`0.0206`），其中`cce_lp`在社会总福利（`-0.1493` vs `-0.1639`）、支撑集稀疏性（`3 × 4` vs `9 × 10`）与LPI经济性上全面占优。

（9）**研究双边底牌隔离的不完全信息一般和博弈（POSG）与非对称LSTM-PPO方法。** 第11章基于无噪声`thesis_mdp`原生状态实现双边视野隔离（蓝方仅见粗告警与自身电量，红方仅见自身模式/威胁而看不到蓝方电量），提出极简非对称Actor-Critic LSTM-PPO并与无记忆`MLP`在同一CCE-LP PSRO协议下开展8轮对照与1000回合跨家族正面互打。结果揭示了不完全信息博弈中时序记忆的非对称价值：红方侧`Asymmetric-LSTM`稳定领先`MLP` `+0.060~+0.086`回报并涌现反杀策略；蓝方侧在30k步短预算下轻量化`MLP`收敛更快，而`LSTM`展现出更深的策略表达天花板。

（10）**研究一般和雷达对抗主从博弈（Stackelberg Game）与承诺稳健性。** 第12章构建精确Multiple-LP强主从均衡求解器与双边先手Stackelberg PPO-PSRO框架，实证了一般和对抗中红/蓝双边先手相对同时博弈`CCE-LP`的严格正向先手承诺红利（`+0.0050 ~ +0.0246`），并在1000回合外部RL Follower探针攻击下实现极低外部遗憾（红方先手`0.0053`、蓝方先手`0.0325`）与微小收益滑落（`0.0065`与`0.0154`）。

（11）**建立相互独立的训练、验证与测试流程。** 各算法仅利用训练数据进行参数更新，并依据独立验证数据选择模型；最终测试数据不参与训练预算、模型结构和超参数确定。第7章至第12章均实施严格互不重叠的随机种子分区（`1_xxx_xxx`至`6_xxx_xxx`），将开发阶段、固定策略种群与最终独立闭环审计彻底分离。

<a id="sec-13-2"></a>

## 13.2 主要结论

综合全文研究，可以得到以下主要结论。

第一，雷达干扰强化学习方法的性能不仅取决于算法本身，还受到状态信息边界、奖励函数、动作表示和资源约束等问题定义因素的显著影响。因此，算法比较应建立在统一环境语义和一致评价条件之上，避免将信息量或环境设置差异误认为算法结构带来的性能改进。

第二，模型复杂度与任务性能之间不存在简单的单调对应关系。在单智能体环境（第4、5章）及蓝方POSG（第11章）中，循环记忆或连续强度并不自动优于离散前馈PPO；但当对手关键隐藏状态必须通过跨步历史累计才能推断时（如第11章红方追踪蓝方隐藏电量），基于全局Critic的非对称循环网络（`Asymmetric-LSTM`）能够带来决定性的对抗收益提升（`+0.060~+0.086`）与反杀策略涌现。

第三，当雷达由固定环境响应转变为具有独立抗干扰动作的自适应对手后，策略循环和历史遗忘成为核心挑战。基于历史策略种群和经验博弈的PSRO框架在1v1/2v1/2v2零和博弈、1v1一般和博弈及主从博弈中均有效压低了外部可利用度/外部遗憾（第7~10章及第12章独立审计均一次收敛至低遗憾区间）。

第四，博弈结构（零和 vs 一般和 vs 主从承诺）与力量编成（1v1 vs 2v1 vs 2v2）深刻塑造了双方均衡战术涌现：2v1协同通过异构样式分工全面超越1v1；2v2组网防空通过异构ECCM协同与数据链引导逆转攻防态势；一般和LPI代价机制使雷达从“全程盲目开抗干扰（8.17% `NORMAL`）”转变为“高度克制隐蔽节能（86.2%~90.5% `NORMAL`）”；而在一般和前提下引入主从先手承诺，可通过Multiple-LP进一步释放正向先手红利并在外部RL攻击下保持高度稳健。

<a id="sec-13-3"></a>

## 13.3 不足与展望

尽管本文完成了从单智能体固定环境到1v1/2v1/2v2零和博弈、一般和博弈、双边底牌隔离POSG与主从博弈的递进研究，仍存在以下局限，并由此形成后续研究方向。

（1）**模型参数的物理标定与信号层耦合仍有待深化。** 四状态转移矩阵、交互系数、LPI暴露代价与组网引导增益均采用归一化合成参数，后续可接入雷达方程、干信比与高保真电磁仿真进行物理标定。

（2）**多平台、不完全信息与主从博弈的复合场景尚未统一。** 后续可将双边底牌隔离POSG与Stackelberg先手承诺进一步推广至2v2多雷达组网场景，并结合显式信念预测头（Belief Head）压低深层POSG外部遗憾。

（3）**串行采样吞吐与多随机种子统计稳定性仍可提升。** 当前PSRO主循环采用单环境串行采样，后续可引入多环境向量化并行（Vectorized Env）与GPU批推理加速，从而高效开展多随机种子稳定性评估与NFSP/Deep CFR/联盟训练（League Training）探索<sup>[134, 135]</sup>。

---

<a id="back-references"></a>

# 参考文献

<a id="ref-1"></a>[1] XIE D, PAN Y, ZHAO Y, WANG X, HUANG Z. Radar Jamming Decision-Making: A Review[J]. IEEE Access, 2025, 13: 166800-166818. DOI:10.1109/ACCESS.2025.3607937.

<a id="ref-2"></a>[2] 王海滨, 袁延鑫, 阮朗, 陈子义. 雷达智能干扰技术综述[J]. 中国电子科学研究院学报, 2025, 20(3): 277-285.

<a id="ref-3"></a>[3] 李坚波. 智能化干扰决策技术综述[J]. 舰船电子对抗, 2025, 48(6): 1-6,25. DOI:10.16426/j.cnki.jcdzdk.2025.06.001.

<a id="ref-4"></a>[4] MNIH V, KAVUKCUOGLU K, SILVER D, et al. Human-Level Control Through Deep Reinforcement Learning[J]. Nature, 2015, 518(7540): 529-533. DOI:10.1038/nature14236.

<a id="ref-5"></a>[5] SCHULMAN J, WOLSKI F, DHARIWAL P, RADFORD A, KLIMOV O. Proximal Policy Optimization Algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.

<a id="ref-6"></a>[6] SUTTON R S, BARTO A G. Reinforcement Learning: An Introduction[M]. 2nd ed. Cambridge, MA: MIT Press, 2018.

<a id="ref-7"></a>[7] ZHANG C, WANG L, JIANG R, HU J, XU S. Radar Jamming Decision-Making in Cognitive Electronic Warfare: A Review[J]. Ieee Sensors Journal, 2023, 23(11): 11383-11403. DOI:10.1109/jsen.2023.3267068.

<a id="ref-8"></a>[8] HE B, YANG N, ZHANG X, WANG W. Game Theory and Reinforcement Learning in Cognitive Radar Game Modeling and Algorithm Research: A Review[J]. Ieee Sensors Journal, 2024, 24(20): 31696-31711. DOI:10.1109/jsen.2024.3454121.

<a id="ref-9"></a>[9] 崔国龙, 余显祥, 魏文强, 熊奎, 孔昱凯, 孔令讲. 认知智能雷达抗干扰技术综述与展望[J]. 雷达学报, 2022, 11(6): 974-1002. DOI:10.12000/JR22191.

<a id="ref-10"></a>[10] VISNEVSKI N, KRISHNAMURTHY V, HAYKIN S, CURRIE B W, DILKES F A, LAVOIE P. Multi-Function Radar Emitter Modelling: A Stochastic Discrete Event System Approach[C]//Proceedings of the 42nd IEEE Conference on Decision and Control. 2003, 6: 6295-6300. DOI:10.1109/CDC.2003.1272306.

<a id="ref-11"></a>[11] VISNEVSKI N, KRISHNAMURTHY V, WANG A, HAYKIN S. Syntactic Modeling and Signal Processing of Multifunction Radars: A Stochastic Context-Free Grammar Approach[J]. Proceedings of the IEEE, 2007, 95(5): 1000-1025. DOI:10.1109/JPROC.2007.893252.

<a id="ref-12"></a>[12] WANG A, KRISHNAMURTHY V. Signal Interpretation of Multifunction Radars: Modeling and Statistical Signal Processing With Stochastic Context-Free Grammar[J]. IEEE Transactions on Signal Processing, 2008, 56(3): 1106-1119. DOI:10.1109/TSP.2007.908949.

<a id="ref-13"></a>[13] HAYKIN S. Cognitive Radar: A Way of the Future[J]. IEEE Signal Processing Magazine, 2006, 23(1): 30-40. DOI:10.1109/MSP.2006.1593335.

<a id="ref-14"></a>[14] MIRANDA S, BAKER C J, WOODBRIDGE K, GRIFFITHS H D. Knowledge-Based Resource Management for Multifunction Radar: A Look at Scheduling and Task Prioritization[J]. IEEE Signal Processing Magazine, 2006, 23(1): 66-76. DOI:10.1109/MSP.2006.1593338.

<a id="ref-15"></a>[15] THORNTON C E, BUEHRER R M. When Is Cognitive Radar Beneficial? Insights from Dynamic Spectrum Access[C]//2023 IEEE Radar Conference (RadarConf23). 2023: 1-6. DOI:10.1109/RADARCONF2351548.2023.10149461.

<a id="ref-16"></a>[16] YUAN Y, LIU X, ZHANG T, CUI G, KONG L. Reinforcement-Learning-Enhanced Adaption of Signal Power and Modulation for LPI Radar System[J]. Ieee Transactions on Aerospace and Electronic Systems, 2024, 60(6): 8555-8568. DOI:10.1109/taes.2024.3435813.

<a id="ref-17"></a>[17] THORNTON C E, KOZY M A, BUEHRER R M, MARTONE A F, SHERBONDY K D. Deep Reinforcement Learning Control for Radar Detection and Tracking in Congested Spectral Environments[J]. IEEE Transactions on Cognitive Communications and Networking, 2020, 6(4): 1335-1349. DOI:10.1109/TCCN.2020.3019605.

<a id="ref-18"></a>[18] TANG Z, GAO X. Research on the Self-Defence Electronic Jamming Decision-Making Based on the Discrete Dynamic Bayesian Network[J]. Journal of Systems Engineering and Electronics, 2008, 19(4): 702-708. DOI:10.1016/S1004-4132(08)60142-5.

<a id="ref-19"></a>[19] BACHMANN D J, EVANS R J, MORAN B. Game Theoretic Analysis of Adaptive Radar Jamming[J]. IEEE Transactions on Aerospace and Electronic Systems, 2011, 47(2): 1081-1100. DOI:10.1109/TAES.2011.5751244.

<a id="ref-20"></a>[20] FENG C, FU X, LANG P, et al. A Radar Anti-Jamming Strategy Based on Game Theory With Temporal Constraints[J]. IEEE Access, 2022, 10: 97429-97438. DOI:10.1109/ACCESS.2022.3200761.

<a id="ref-21"></a>[21] WANG X. Radar anti-jamming technology combining machine game theory and deep reinforcement learning[J]. Engineering Research Express, 2025, 7(4). DOI:10.1088/2631-8695/ae2827.

<a id="ref-22"></a>[22] WANG Y, FU X, DONG J, ZHAO Z. Radar Intelligent Game Anti-Jamming Strategy Optimisation Based on Jamming Behaviour Inference and Active Induction[J]. IET Radar, Sonar & Navigation, 2025, 19(1): e70021. DOI:10.1049/rsn2.70021.

<a id="ref-23"></a>[23] JIANG X, ZHOU F, YANG J, XI H. An Optimal POMDP-Based Anti-Jamming Policy for Cognitive Radar[C]//2017 13th IEEE Conference on Automation Science and Engineering (CASE). 2017: 938-943. DOI:10.1109/COASE.2017.8256224.

<a id="ref-24"></a>[24] SUN L, ZHAO S, WAN L, et al. Robust UAV Spectrum Scheduling Under Incomplete Information: A Fuzzy Framework Based on PPO-Assisted Evolutionary Reinforcement Learning[J]. Ieee Transactions on Consumer Electronics, 2025, 71(3): 8008-8020. DOI:10.1109/tce.2025.3594708.

<a id="ref-25"></a>[25] ZHU H, XIE R, LIU Z, XU S, RAN L. Online Antijamming Decision-Making for Frequency-Agile Radar in Nonstationary Environments[J]. Ieee Transactions on Aerospace and Electronic Systems, 2026, 62: 8113-8135. DOI:10.1109/taes.2026.3675611.

<a id="ref-26"></a>[26] ZHANG C, ZHANG Y, PEI J, ZHANG Y, HUO W, HUANG Y. An Intelligent Decision-Making Method for Radar Antijamming: Hierarchically Guided Hybrid Action Learning[J]. Ieee Transactions on Aerospace and Electronic Systems, 2026, 62: 1075-1091. DOI:10.1109/taes.2025.3626691.

<a id="ref-27"></a>[27] JIANG W, REN Y, WANG Y. Improving Anti-Jamming Decision-Making Strategies for Cognitive Radar via Multi-Agent Deep Reinforcement Learning[J]. Digital Signal Processing, 2023, 135: 103952. DOI:10.1016/j.dsp.2023.103952.

<a id="ref-28"></a>[28] FENG C, FU X, WANG Z, et al. An Optimization Method for Collaborative Radar Antijamming Based on Multi-Agent Reinforcement Learning[J]. Remote Sensing, 2023, 15(11): 2893. DOI:10.3390/rs15112893.

<a id="ref-29"></a>[29] LI K, LIU H, JIU B, et al. Knowledge-Aided Model-Based Reinforcement Learning for Anti-Jamming Strategy Learning[J]. IEEE Transactions on Aerospace and Electronic Systems, 2024, 60(3): 2976-2994. DOI:10.1109/TAES.2024.3358779.

<a id="ref-30"></a>[30] 解烽, 刘环宇, 胡锡坤, 钟平, 李君宝. 基于复数域深度强化学习的多干扰场景雷达抗干扰方法[J]. 雷达学报, 2023, 12(6): 1290-1304. DOI:10.12000/JR23139.

<a id="ref-31"></a>[31] ZHANG R, LI Y, JIA Y, LIU J. Adversarial Attacks Against Deep Reinforcement Learning-Based Jamming Decision-Making[J]. Ieee Transactions on Aerospace and Electronic Systems, 2026, 62: 11923-11940. DOI:10.1109/taes.2026.3700141.

<a id="ref-32"></a>[32] LI K, JIU B, WANG P, LIU H, SHI Y. Radar Active Antagonism Through Deep Reinforcement Learning: A Way to Address the Challenge of Mainlobe Jamming[J]. Signal Processing, 2021, 186: 108130. DOI:10.1016/j.sigpro.2021.108130.

<a id="ref-33"></a>[33] AI L, YI W, VARSHNEY P K. Adaptation of Frequency Hopping Interval for Radar Anti-Jamming Based on Reinforcement Learning[J]. IEEE Transactions on Vehicular Technology, 2022, 71(12): 12434-12449. DOI:10.1109/TVT.2022.3197425.

<a id="ref-34"></a>[34] 张嘉翔, 张凯翔, 梁振楠, 陈新亮, 刘泉华. 一种基于深度强化学习的频率捷变雷达智能频点决策方法[J]. 雷达学报, 2024, 13(1): 227-239. DOI:10.12000/JR23197.

<a id="ref-35"></a>[35] AZIZ M M, HABIB A, MAUD A R M, ZAFAR A, IRTAZA S A. Anti-jamming radar waveform design for repeater jammer using reinforcement learning[J]. Vehicular Communications, 2024, 47. DOI:10.1016/j.vehcom.2024.100768.

<a id="ref-36"></a>[36] PAN Z, LI Y, WANG S, LI Y. Joint Optimization of Jamming Type Selection and Power Control for Countering Multifunction Radar Based on Deep Reinforcement Learning[J]. IEEE Transactions on Aerospace and Electronic Systems, 2023, 59(4): 4651-4665. DOI:10.1109/TAES.2023.3272307.

<a id="ref-37"></a>[37] WANG Y, LIANG Y, WANG Z. Hierarchical Reinforcement-Learning-Based Joint Allocation of Jamming Task and Power for Countering Networked Radar[J]. Ieee Transactions on Aerospace and Electronic Systems, 2025, 61(2): 2149-2167. DOI:10.1109/taes.2024.3467041.

<a id="ref-38"></a>[38] YANG T, CHEN Y, CHENG S, ZHANG X, WANG X. Optimizing Jamming Type Selection and Power Allocation for Countering Multifunctional Radar Network Based on IMAHPPO Algorithm[J]. Ieee Transactions on Aerospace and Electronic Systems, 2025, 61(4): 10636-10648. DOI:10.1109/taes.2025.3564286.

<a id="ref-39"></a>[39] LI H, CHENG S, LU D, YANG T, CHEN Y, et al. Joint Optimization of Jamming Type and Power Under Radar State Uncertainty[J]. Defence Technology, 2026. DOI:10.1016/j.dt.2026.03.021.

<a id="ref-40"></a>[40] FENG L-W, LIU S-T, XU H-Z. Multifunctional Radar Cognitive Jamming Decision Based on Dueling Double Deep Q-Network[J]. IEEE Access, 2022, 10: 112150-112157. DOI:10.1109/ACCESS.2022.3214842.

<a id="ref-41"></a>[41] XIA L, WANG L, XIE Z, GAO X. GA-Dueling DQN Jamming Decision-Making Method for Intra-Pulse Frequency Agile Radar[J]. Sensors, 2024, 24(4): 1325. DOI:10.3390/s24041325.

<a id="ref-42"></a>[42] QIAN J, ZHOU Q, LI Z, et al. Efficient Jamming Policy Generation Method Based on Multi-Timescale Ensemble Q-Learning[J]. Remote Sensing, 2024, 16(17): 3158. DOI:10.3390/rs16173158.

<a id="ref-43"></a>[43] TANG J-C, HE C, PENG W-S, WANG J-W, NIU X-S. Intelligent Radar Jamming Decision-Making Method Based on Rainbow DQN and Bayesian Inference[J]. IET Radar, Sonar & Navigation, 2026, 20: e70198. DOI:10.1049/rsn2.70198.

<a id="ref-44"></a>[44] RASHID T, SAMVELYAN M, SCHROEDER C, FARQUHAR G, FOERSTER J, WHITESON S. QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning[C]//Proceedings of the 35th International Conference on Machine Learning. 2018: 4295-4304.

<a id="ref-45"></a>[45] PENG W, HE C, CAO F, HU C, JIAO L. Enhanced Radar Anti-Jamming With Multi-Agent Reinforcement Learning[J]. Ieee Signal Processing Letters, 2024, 31: 3114-3118. DOI:10.1109/lsp.2024.3493797.

<a id="ref-46"></a>[46] ZHANG W, ZHAO T, ZHAO Z, WANG Y, LIU F. An Intelligent Strategy Decision Method for Collaborative Jamming Based on Hierarchical Multi-Agent Reinforcement Learning[J]. Ieee Transactions on Cognitive Communications and Networking, 2024, 10(4): 1467-1480. DOI:10.1109/tccn.2024.3373640.

<a id="ref-47"></a>[47] SUN M, YIN S, ZENG D. Multi-Agent Multi-Dimensional Joint Optimisation of Jamming Decision-Making Against Multi-Functional Radar[J]. IET Radar, Sonar & Navigation, 2024, 18(10): 1980-1990. DOI:10.1049/rsn2.12632.

<a id="ref-48"></a>[48] CAI B, LI H, ZHANG N, CAO M, YU H. A Cooperative Jamming Decision-Making Method Based on Multi-Agent Reinforcement Learning[J]. Autonomous Intelligent Systems, 2025, 5: 3. DOI:10.1007/s43684-025-00090-4.

<a id="ref-49"></a>[49] LI Y, JIA Y, PAN Z. ALI-MAPPO: Attention on Local Information Aided MAPPO Algorithm for Power Allocation of Wireless Cognitive Jamming Systems[J]. Ieee Transactions on Aerospace and Electronic Systems, 2025, 61(5): 13759-13774. DOI:10.1109/taes.2025.3580014.

<a id="ref-50"></a>[50] WANG W, HE P, WAN B, CHEN Y, ZHANG Y. Learning to reallocate: MAPPO-based spectrum and power optimization for UAV-UGV clusters with dynamic reconfiguration[J]. Computer Communications, 2026, 249. DOI:10.1016/j.comcom.2026.108434.

<a id="ref-51"></a>[51] XIANG Y, YANG H. MA-PPO driven autonomous decision system for UAV swarms: Integrating semantic parsing and anti-jamming RL control[J]. Physical Communication, 2026, 75. DOI:10.1016/j.phycom.2026.103016.

<a id="ref-52"></a>[52] HUANG Y, GUO R, YU F, ZHANG Y, XU S, CHEN Z. Joint Waveform Adaptation and Data-Assisted Jamming Suppression for Multiple Target Tracking Based on Deep Reinforcement Learning[J]. Ieee Transactions on Instrumentation and Measurement, 2025, 74. DOI:10.1109/tim.2025.3577834.

<a id="ref-53"></a>[53] YU X, ZHANG J, WANG J, WU H, WANG W, MENG J. An Adaptive Threshold Reward Function for Radar Anti-Jamming Decision-Making[J]. IEEE Signal Processing Letters, 2026, 33: 883-887. DOI:10.1109/LSP.2026.3656752.

<a id="ref-54"></a>[54] NGUYEN P K H, NGUYEN V H, DO V L, DO T X. Method and Apparatus for Adaptive Anti-Jamming Communications Based on Deep Double-Q Reinforcement Learning: US12149343B2[P]. 2024.

<a id="ref-55"></a>[55] DANDEKAR K, NGUYEN D, KANDASAMY N. Adaptive Pursuit Learning Method to Mitigate Small-Cell Interference through Directionality: US10694526B2[P]. 2020.

<a id="ref-56"></a>[56] DURST S, BRÜGGENWIRTH S, FISCHER C. Radar Resource Management System, Apparatus to Train an Agent in a Radar System Using Reinforcement Learning, Method for Managing Radar Resources, and Method to Train an Agent in a Radar System Using Reinforcement Learning: EP3971659A1[P]. 2022.

<a id="ref-57"></a>[57] EL-JAMOUS Z, SAGDUYU Y E, DAVASLIOGLU K. Systems and Methods for Deep Reinforcement Learning for Optimal Power Control in Wireless Networks: US12267787B2[P]. 2025.

<a id="ref-58"></a>[58] KUZDEBA S A, ANDERSON M, HOMBS B P, MASSAR D, TRANQUILLI J A, Jr. Radar Electronic Countermeasures without a Threat Database: US11808882B2[P]. 2023.

<a id="ref-59"></a>[59] KUZDEBA S A, HOMBS B P, KAJENSKI P J, MASSAR D. Realtime Electronic Countermeasure Optimization: US11733349B2[P]. 2023.

<a id="ref-60"></a>[60] KUZDEBA S A, HOMBS B P, MASSAR D. Realtime Electronic Countermeasure Assessment: US12038530B2[P]. 2024.

<a id="ref-61"></a>[61] JAGANNATH J, POLOSKY N J, DROZD A L, FURMAN S, GWIN T. Machine Learning System for Identifying and Countering Non-Friendly Radar Networks: US20240302492A1[P]. 2024.

<a id="ref-62"></a>[62] 张柏开, 朱卫纲. 对多功能相控阵雷达干扰决策方法综述[J]. 兵器装备工程学报, 2019, 40(9): 178-183.

<a id="ref-63"></a>[63] 朱霸坤, 朱卫纲, 李伟, 杨莹, 高天昊. 基于强化学习的雷达干扰决策技术综述[J]. 电光与控制, 2022, 29(4): 52-58+111.

<a id="ref-64"></a>[64] 李康, 纠博, 赵宇, 刘宏伟. 雷达智能博弈抗干扰技术综述与展望[J]. 现代雷达, 2023, 45(5): 15-26. DOI:10.16592/j.cnki.1004-7859.2023.05.002.

<a id="ref-65"></a>[65] 李云杰, 朱云鹏, 高梅国. 基于Q-学习算法的认知雷达对抗过程设计[J]. 北京理工大学学报, 2015, 35(11): 1194-1199. DOI:10.15918/j.tbit1001-0645.2015.11.017.

<a id="ref-66"></a>[66] 邢强, 贾鑫, 朱卫纲. 基于Q-学习的智能雷达对抗[J]. 系统工程与电子技术, 2018, 40(5): 1031-1035. DOI:10.3969/j.issn.1001-506X.2018.05.11.

<a id="ref-67"></a>[67] 邢强, 朱卫纲, 贾鑫, 郑光勇. 干扰规则库未知条件下的干扰决策[J]. 系统工程与电子技术, 2019, 41(2): 298-303. DOI:10.3969/j.issn.1001-506X.2019.02.11.

<a id="ref-68"></a>[68] 张柏开, 朱卫纲. 基于Q-Learning的多功能雷达认知干扰决策方法[J]. 电讯技术, 2020, 60(2): 129-136.

<a id="ref-69"></a>[69] 张柏开, 朱卫纲. 对多功能雷达的DQN认知干扰决策方法[J]. 系统工程与电子技术, 2020, 42(4): 819-825. DOI:10.3969/j.issn.1001-506X.2020.04.12.

<a id="ref-70"></a>[70] 张柏开, 朱卫纲. MFR认知干扰决策体系构建及关键技术[J]. 系统工程与电子技术, 2020, 42(9): 1969-1975. DOI:10.3969/j.issn.1001-506X.2020.09.12.

<a id="ref-71"></a>[71] 黄星源, 李岩屹. 基于双Q学习算法的干扰资源分配策略[J]. 系统仿真学报, 2021, 33(8): 1801-1810.

<a id="ref-72"></a>[72] LI H, LI Y, HE C, ZHAN J, ZHANG H. Cognitive Electronic Jamming Decision-Making Method Based on Improved Q-Learning Algorithm[J]. International Journal of Aerospace Engineering, 2021, 2021: 8647386. DOI:10.1155/2021/8647386.

<a id="ref-73"></a>[73] 朱霸坤, 朱卫纲, 李伟, 李佳芯, 杨莹. 基于规划步数自适应Dyna-Q的多功能雷达干扰决策方法[J]. 兵工自动化, 2022, 41(7): 1-4.

<a id="ref-74"></a>[74] HUANG L, HU C. Parametric Transfer-Based DQN for Multi-Function Radar Jamming Decision Method[J]. Advances in Computer, Signals and Systems, 2024, 8(7). DOI:10.23977/acss.2024.080701.

<a id="ref-75"></a>[75] 张旺, 邵学辉, 唐慧龙, 魏建林, 王伟. 一种探索率自适应设置的强化学习雷达干扰决策方法[J]. 兵工学报, 2025, 46(3): 240357. DOI:10.12382/bgxb.2024.0357.

<a id="ref-76"></a>[76] 杨佳瑞, 王丽洋, 张奇正, 等. 彩虹深度Q网络联合二分法的有源-无源干扰策略优化方法[J]. 雷达学报(中英文), 2026, 15(1): 331-344. DOI:10.12000/JR25049.

<a id="ref-77"></a>[77] 毛少卿. 基于强化学习的智能干扰决策方法研究[D]. 哈尔滨: 哈尔滨工业大学, 2021.

<a id="ref-78"></a>[78] 黄星源. 基于强化学习的雷达干扰策略分配技术研究[D]. 哈尔滨工程大学, 2021. DOI:10.27060/d.cnki.ghbcu.2021.000720.

<a id="ref-79"></a>[79] 李永锋. 基于深度强化学习的干扰决策技术研究[D]. 西安电子科技大学, 2020. DOI:10.27389/d.cnki.gxadu.2020.000841.

<a id="ref-80"></a>[80] 王钰. 基于强化学习的雷达对抗自主决策方法研究[D]. 哈尔滨工业大学, 2024. DOI:10.27061/d.cnki.ghgdu.2024.002215.

<a id="ref-81"></a>[81] 朱霸坤, 朱卫纲, 李伟, 杨莹, 高天昊. 基于马尔可夫的多功能雷达认知干扰决策建模研究[J]. 系统工程与电子技术, 2022, 44(8): 2488-2497. DOI:10.12305/j.issn.1001-506X.2022.08.13.

<a id="ref-82"></a>[82] 朱霸坤, 朱卫纲, 李伟, 杨莹, 高天昊. 基于先验知识的多功能雷达智能干扰决策方法[J]. 系统工程与电子技术, 2022, 44(12): 3685-3695. DOI:10.12305/j.issn.1001-506X.2022.12.12.

<a id="ref-83"></a>[83] 冯路为, 刘松涛, 徐华志. 基于POMDP模型的智能雷达干扰决策方法[J]. 系统工程与电子技术, 2023, 45(9): 2755-2760. DOI:10.12305/j.issn.1001-506X.2023.09.13.

<a id="ref-84"></a>[84] 哈斯巴图·克吉力图. 基于雷达工作模式识别的干扰决策算法研究[D]. 哈尔滨工程大学, 2024. DOI:10.27060/d.cnki.ghbcu.2024.000986.

<a id="ref-85"></a>[85] 黄子纯. 雷达干扰态势感知与预测[D]. 西安电子科技大学, 2024. DOI:10.27389/d.cnki.gxadu.2024.001337.

<a id="ref-86"></a>[86] 沈晨. 基于雷达行为威胁的智能干扰决策研究[D]. 哈尔滨工程大学, 2025. DOI:10.27060/d.cnki.ghbcu.2025.002771.

<a id="ref-87"></a>[87] 黄睿. 电子对抗中干扰效果评估与干扰决策方法研究[D]. 哈尔滨工程大学, 2024. DOI:10.27060/d.cnki.ghbcu.2024.001823.

<a id="ref-88"></a>[88] 王亚洁. 雷达认知干扰策略生成及评估方法研究[D]. 哈尔滨工程大学, 2024. DOI:10.27060/d.cnki.ghbcu.2024.001275.

<a id="ref-89"></a>[89] 邹玮琦, 牛朝阳, 刘伟, 高欧阳, 张浩波. 基于A3C的多功能雷达认知干扰决策方法[J]. 系统工程与电子技术, 2023, 45(1): 86-92. DOI:10.12305/j.issn.1001-506X.2023.01.11.

<a id="ref-90"></a>[90] 梁猛, 王卫, 余波, 陈飞, 曹育维. 基于优势行动-评论的雷达自主干扰决策方法[J]. 航天电子对抗, 2023, 39(5): 17-21. DOI:10.16328/j.htdz8511.2023.05.013.

<a id="ref-91"></a>[91] QIAN J, SHI S, ZHOU Q, et al. Research on Cognitive Jamming Decision Making Method of Multifunctional Radar Based on PPO[C]//Fourth International Conference on Sensors and Information Technology (ICSI 2024). 2024, 13107: 131072M. DOI:10.1117/12.3029110.

<a id="ref-92"></a>[92] 娄雨璇, 孙闽红, 尹帅. 基于近端策略优化算法和Mask-TIT网络的多功能雷达干扰决策方法[J]. 数据采集与处理, 2024, 39(6): 1355-1369. DOI:10.16337/j.1004-9037.2024.06.006.

<a id="ref-93"></a>[93] 张静克, 杨凯, 李超, 王洪雁. 基于先验知识嵌入LSTM-PPO模型的智能干扰决策算法[J]. 通信学报, 2024, 45(12): 227-239. DOI:10.11959/j.issn.1000-436x.2024270.

<a id="ref-94"></a>[94] ZHANG C, YANG B, WANG L, JI W, WANG L, XU S. A Cognitive Jamming Decision-Making Method Based on Heuristic Improved A2C Algorithm[J]. Ieee Transactions on Vehicular Technology, 2025, 74(2): 2871-2883. DOI:10.1109/tvt.2024.3470832.

<a id="ref-95"></a>[95] ZHANG W, ZHANG M, ZHAO Z, SUN F, LIU F. Frequency Jamming Resource Allocation Method Based on Temporal Reinforcement Learning[J]. Signal Processing, 2026, 239: 110330. DOI:10.1016/j.sigpro.2025.110330.

<a id="ref-96"></a>[96] 尚熙, 杨革文, 戴少怀, 蒋伊琳. 基于强化学习的一对多雷达干扰资源分配策略研究[J]. 空天防御, 2022, 5(1): 94-101.

<a id="ref-97"></a>[97] 辛祺, 辛增献, 马亮, 辛升, 陈涛. 基于双层强化学习的干扰策略与干扰波形优化设计[J]. 制导与引信, 2023, 44(4): 35-41.

<a id="ref-98"></a>[98] 王跃东, 顾以静, 梁彦, 王增福, 张会霞. 伴随压制干扰与组网雷达功率分配的深度博弈研究[J]. 雷达学报, 2023, 12(3): 642-656. DOI:10.12000/JR23023.

<a id="ref-99"></a>[99] 管立松. 自适应雷达干扰波形智能生成方法研究[D]. 哈尔滨工程大学, 2024. DOI:10.27060/d.cnki.ghbcu.2024.000752.

<a id="ref-100"></a>[100] 张铭昊. 基于强化学习的雷达干扰资源分配方法研究[D]. 哈尔滨工程大学, 2025. DOI:10.27060/d.cnki.ghbcu.2025.001588.

<a id="ref-101"></a>[101] 黄馨瑶. 电子对抗中干扰资源分配与干扰决策方法研究[D]. 哈尔滨工程大学, 2025. DOI:10.27060/d.cnki.ghbcu.2025.000793.

<a id="ref-102"></a>[102] 蒋森. 基于强化学习的雷达干扰资源分配技术研究[D]. 杭州电子科技大学, 2025. DOI:10.27075/d.cnki.ghzdc.2025.001930.

<a id="ref-103"></a>[103] 曹德宇. 认知对抗中分布式多智能体协同干扰与评估研究[D]. 北京邮电大学, 2023. DOI:10.26969/d.cnki.gbydu.2023.000152.

<a id="ref-104"></a>[104] 王国轩. 基于深度强化学习的协同干扰决策研究[D]. 哈尔滨工程大学, 2023. DOI:10.27060/d.cnki.ghbcu.2023.001129.

<a id="ref-105"></a>[105] 李健涛. 基于强化学习的多机协同干扰资源分配方法研究[D]. 电子科技大学, 2024. DOI:10.27005/d.cnki.gdzku.2024.001495.

<a id="ref-106"></a>[106] ZHANG W, ZHAO T, ZHAO Z, MA D, LIU F. Performance Analysis of Deep Reinforcement Learning-Based Intelligent Cooperative Jamming Method Confronting Multi-Functional Networked Radar[J]. Signal Processing, 2023, 207: 108965. DOI:10.1016/j.sigpro.2023.108965.

<a id="ref-107"></a>[107] 尹帅. 基于分层多智能体强化学习的雷达干扰决策[D]. 杭州电子科技大学, 2025. DOI:10.27075/d.cnki.ghzdc.2025.001643.

<a id="ref-108"></a>[108] WANG J, LIU Y, LI C, YANG D, YIN Q. A Cooperative Jamming Mode Adjustment Method Based on Multi-Agent Reinforcement Learning[J]. Ain Shams Engineering Journal, 2025, 16(11): 103672. DOI:10.1016/j.asej.2025.103672.

<a id="ref-109"></a>[109] ZHANG W, LEI X, ZHAO Z, SUN F. A Dual-Decision-Maker Frequency Domain Cooperative Jamming Method Against Multi-Function Radar Based on PPO[J]. Digital Signal Processing, 2026, 169: 105709. DOI:10.1016/j.dsp.2025.105709.

<a id="ref-110"></a>[110] 杨博阳, 李康, 纠博, 姜汶岐, 王英华, 刘宏伟. 基于离线奖励回填机制的智能协同干扰策略学习方法[J]. 雷达学报(中英文), 2026. DOI:10.12000/JR26061.

<a id="ref-111"></a>[111] 李瑞, 朱梦韬, 李云杰. 基于逆滤波处理的雷达干扰效果在线评估方法[J]. 系统工程与电子技术, 2023, 45(9): 2706-2717. DOI:10.12305/j.issn.1001-506X.2023.09.08.

<a id="ref-112"></a>[112] 沈高青, 蔡圣所, 雷磊, 贲德. 基于数字孪生和强化学习的低空智联网协同认知干扰[J]. 数据采集与处理, 2024, 39(1): 31-44. DOI:10.16337/j.1004-9037.2024.01.003.

<a id="ref-113"></a>[113] ZHENG S, ZHANG C, HU J, XU S. Radar-Jamming Decision-Making Based on Improved Q-Learning and FPGA Hardware Implementation[J]. Remote Sensing, 2024, 16(7): 1190. DOI:10.3390/rs16071190.

<a id="ref-114"></a>[114] 袁梓翔. 基于强化学习的雷达干扰决策技术研究与系统实现[D]. 扬州: 扬州大学, 2025.

<a id="ref-115"></a>[115] 陈庚. 基于深度强化学习的认知干扰决策研究[D]. 哈尔滨工程大学, 2025. DOI:10.27060/d.cnki.ghbcu.2025.002767.

<a id="ref-116"></a>[116] 张旺. 基于强化学习的雷达干扰决策技术研究[D]. 哈尔滨工程大学, 2025. DOI:10.27060/d.cnki.ghbcu.2025.001611.

<a id="ref-117"></a>[117] 李明, 陈分雄, 任浩然. 基于优先级重要采样融合的DQN雷达干扰决策方法及装置: CN202210605946[P]. 2024.

<a id="ref-118"></a>[118] 童真. 一种基于分层强化学习的雷达认知对抗方法: CN202211056596[P]. 2024.

<a id="ref-119"></a>[119] 潘泽斯, 李岩, 李云杰. 一种面向多功能雷达的干扰样式和工作参数联合优化方法: CN202310326920[P]. 2025.

<a id="ref-120"></a>[120] 尹帅, 陈海龙, 孙闽红, 李敏乐, 仇兆炀. 双层R-D3QN的雷达智能干扰决策方法及系统: CN202410100927[P]. 2024.

<a id="ref-121"></a>[121] 蒋森, 王博, 韩志敏, 陈奕霖. 一种基于MADDPG和拍卖算法的雷达干扰资源分配方法: CN202411880494[P]. 2025.

<a id="ref-122"></a>[122] 陈涛, 辛祺, 雷舒杰, 肖易寒, 孙冠宇. 一种基于多智能体强化学习的多域联合干扰资源分配方法及系统: CN202411961184[P]. 2025.

<a id="ref-123"></a>[123] 张天贤, 张梓浩, 李雨桐, 等. 基于多智能体强化学习的组网雷达协同欺骗干扰决策方法: CN202510753135[P]. 2025.

<a id="ref-124"></a>[124] 高敬鹏, 黄煜航, 高路, 等. 一种优化经验存储的雷达干扰决策方法、程序、设备及存储介质: CN202510383714[P]. 2025.

<a id="ref-125"></a>[125] 李亚超, 杨佳瑞, 岑熙, 等. 基于jsr-ppo的自适应间歇采样转发干扰波形设计方法: CN202510596107[P]. 2025.

<a id="ref-126"></a>[126] 袁野, 程宇, 韦剑威, 等. 一种面向组网频率捷变雷达系统的强化学习智能干扰方法: CN202410529772[P]. 2025.

<a id="ref-127"></a>[127] YU C, VELU A, VINITSKY E, et al. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games[C]//Advances in Neural Information Processing Systems. 2022, 35: 24611-24624. DOI:10.52202/068431-1787.

<a id="ref-128"></a>[128] 纪朋徽, 邢世其, 代大海, 冯德军. 基于双干扰机协同的SAR-GMTI可控压制干扰生成方法[J]. 信号处理, 2022, 38(4): 667-676. DOI:10.16798/j.issn.1003-0530.2022.04.001.

<a id="ref-129"></a>[129] 刘业民, 李永祯, 黄大通, 邢世其, 余晓伟. 基于侦察干扰一体化的双干扰机系统对抗SAR-GMTI方法研究[J]. 系统工程与电子技术, 2023, 45(10): 3098-3107. DOI:10.12305/j.issn.1001-506X.2023.10.13.

<a id="ref-130"></a>[130] 赫彬, 苏洪涛. 认知雷达抗干扰中的博弈论分析综述[J]. 电子与信息学报, 2021, 43(5): 1199-1211. DOI:10.11999/JEIT200843.

<a id="ref-131"></a>[131] GENG J, JIU B, LI K, ZHAO Y, LIU H, LI H. Radar and Jammer Intelligent Game under Jamming Power Dynamic Allocation[J]. Remote Sensing, 2023, 15(3): 581. DOI:10.3390/rs15030581.

<a id="ref-132"></a>[132] LITTMAN M L. Markov Games as a Framework for Multi-Agent Reinforcement Learning[C]//Proceedings of the Eleventh International Conference on Machine Learning. Morgan Kaufmann, 1994: 157-163. DOI:10.1016/B978-1-55860-335-6.50027-1.

<a id="ref-133"></a>[133] HU J, WELLMAN M P. Nash Q-Learning for General-Sum Stochastic Games[J]. Journal of Machine Learning Research, 2003, 4: 1039-1069.

<a id="ref-134"></a>[134] LANCTOT M, ZAMBALDI V, GRUSLYS A, et al. A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning[C]//Advances in Neural Information Processing Systems. 2017, 30.

<a id="ref-135"></a>[135] BIGHASHDEL A, WANG Y, MCALEER S, SAVANI R, OLIEHOEK F A. Policy Space Response Oracles: A Survey[C]//Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence. International Joint Conferences on Artificial Intelligence, 2024: 7951-7961. DOI:10.24963/ijcai.2024/880.

---

<a id="back-achievements"></a>

# 攻读学位期间取得的研究成果

## 发表或录用的学术论文

[1] 待补充。请按照学校研究生学位论文规范填写作者顺序、论文题名、期刊或会议名称、年份、卷期页码、收录情况及本人署名位次。

## 专利、软件著作权及其他成果

[1] 待补充。没有相关成果时，应按照学校规定保留“无”或删除本节，不应虚构成果。

---

<a id="back-acknowledgements"></a>

# 致　谢

本论文的研究与撰写是在指导教师的指导下完成的。感谢指导教师在研究问题凝练、技术路线设计、实验规范和论文写作方面给予的帮助。感谢课题组老师和同学在雷达建模、强化学习算法实现、实验复现与结果讨论过程中提供的建议。

感谢相关开源软件和公开学术文献的作者，为本文的模型构建、算法实现和实验复现提供了重要基础。

最后，感谢家人在学习和研究期间给予的理解与支持。

<div align="right">

作者：待填

2026年8月

</div>

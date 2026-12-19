# 论文代码重跑版（`code_v5.0` 纯单文件直跑与全中文注释版）

本仓库在**不改变任何环境动力学、算法公式、超参数与随机种子流**的前提下，彻底统一为**直接打开并运行各 `.py` 文件**的极简使用方式（已移除顶层 `run.py`，无需 `python -m`）：

1. **架构清晰分层**：按职责划分为 `common/`、`agents/`、`trainers/`、`game/`、`pipelines/`、`plotting/` 六个子包，全仓采用绝对导入（零相对导入、零 `sys.modules` 别名、零 monkey-patch）。
2. **全仓中文注释**：所有算法网络、训练循环、博弈阶段与绘图模块均配有完整中文 docstring、关键数学公式说明与张量维度标注。
3. **VS Code 逐个文件一键直跑（调试 / 正式全量自由切换）**：
   - 每个可运行 `.py` 文件顶部都有一块清晰的中文配置区：
     ```python
     # ==================== 直接运行配置（VS Code 点击 ▶️ 时生效） ====================
     RUN_MODE = "smoke"   # "smoke"（几秒快速调试 -> local_runs/debug/）| "formal"（正式全量 -> local_runs/formal/）
     SCENARIO = "mdp"     # "mdp"（第 4 章）| "pomdp"（第 5 章）
     DEVICE = "cpu"       # "cpu" | "cuda"（正式全量建议改 "cuda"）
     # ==============================================================================
     ```
   - **默认 `RUN_MODE = "smoke"`**：在 VS Code 中打开任意文件直接点右上角 ▶️，几秒内完成烟雾调试，输出到 `local_runs/debug/`，绝不误改已冻结的 `local_runs/formal/` 或触碰 `Final-C`。
   - **跑正式全量实验**：只需把对应 `.py` 文件顶部改为 `RUN_MODE = "formal"`（GPU 机器改 `DEVICE = "cuda"`），再直接点 ▶️ 即可自动输出到标准 `local_runs/formal/` 路径；也可以在终端显式传参覆盖顶部配置。

## 目录结构

```text
protocols/                            论文实验协议（YAML，未改动）
src/radar_jamming_env/                雷达仿真环境（含 2v1 DualRadarGameEnv 与 2v2 组网雷达 TeamRadarGameEnv）
src/algorithms/
  common/                             公共基础设施（冻结常量、集中预算 budgets.py、统一 YAML 协议校验、路径、种子、回调、直跑CLI、bootstrap、报告）
  agents/                             纯算法与网络定义（TabularQ/DQN/PPO/LSTM/Hybrid/QMIX/MAPPO/LP）
  trainers/                           各算法独立可运行训练器（含公共底座 on_policy_common.py / dual_common.py，使单算法文件聚焦核心训练循环）
  game/                               第 7 章 1v1 零和博弈、2v1 协同博弈（dual_*）与 2v2 组网雷达团队博弈（team_selfplay / team_psro / team_psro_final_audit）
  pipelines/                          第 4/5 章整章 6 算法正式对比套件（formal_suite.py）
  plotting/                           只读论文结果主图、训练曲线、损失图、2v1 插图（dual_game_plots）与 2v2 团队博弈插图（team_game_plots）
tests/                                目录规范测试（test_layout.py）、环境与算法回归测试（含 2v1 与 2v2 博弈及绘图回归测试）
local_runs/                           本地正式实验产物与出版级插图输出目录（历史冻结结果保留于 tag code-v1.0..code_v8.0 / thesis-v1.0..thesis_v3.0）
```

## 环境安装

```bat
conda activate RadarWork
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 逐个 `.py` 文件直接运行完整顺序（推荐）

打开对应 `.py` 文件，在文件顶部设置 `RUN_MODE = "formal"` 与 `DEVICE = "cuda"`（先调试则保持 `RUN_MODE = "smoke"`），直接在 VS Code 点击 ▶️ 即可按顺序逐个跑完论文全部实验与出图：

| 顺序 | 对应章节 / 任务 | 直接运行的 `.py` 文件 | 顶部关键开关 | 正式输出目录 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | 第 4 章 MDP 六算法正式对比 | `src/algorithms/pipelines/formal_suite.py` | `RUN_MODE="formal"`, `SCENARIO="mdp"`, `DEVICE="cuda"` | `local_runs/formal/mdp` |
| 2 | 第 5 章 POMDP 六算法正式对比 | `src/algorithms/pipelines/formal_suite.py` | `RUN_MODE="formal"`, `SCENARIO="pomdp"`, `DEVICE="cuda"` | `local_runs/formal/pomdp` |
| 3 | 第 4 章 25k 时间感知表格 Q（budgets.py 可配） | `src/algorithms/trainers/time_q_trainer.py` | `RUN_MODE="formal"`（自动读取步骤 1 的深度对比指标） | `local_runs/formal/time_q` |
| 4 | 第 6 章双干扰机 QMIX | `src/algorithms/trainers/qmix_trainer.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/qmix` |
| 5 | 第 6 章双干扰机 MAPPO | `src/algorithms/trainers/mappo_trainer.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/mappo` |
| 6 | 第 7 章交替自博弈（Self-Play） | `src/algorithms/game/selfplay.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/single_radar_game/phase3_source/phase2_source` |
| 7 | 第 7 章 8 轮 PPO-PSRO | `src/algorithms/game/psro.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/single_radar_game/phase3_source/psro` |
| 8 | 第 7 章最终闭合审计 | `src/algorithms/game/psro_final_audit.py` | `FROZEN_ROOT`, `OUTPUT_DIR`, `DEVICE="cuda"` | `local_runs/formal/single_radar_game/final_closure_audit` |
| 9 | 生成第 4~7 章核心结果主图 | `src/algorithms/plotting/result_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `DPI=300` | `local_runs/figures` |
| 10 | 生成第 4~7 章训练过程曲线图 | `src/algorithms/plotting/training_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `GAME_SELECTION_ONLY=False` | `local_runs/figures` |
| 11 | 生成第 4~7 章全算法训练损失图（单算法分图 + 同场景对比图） | `src/algorithms/plotting/loss_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `PLOT_SCOPE="all"` | `local_runs/figures/loss` |
| 12 | 拓展研究（2v1）：Phase-2 交替自博弈（MAPPO vs PPO） | `src/algorithms/game/dual_selfplay.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/dual_radar_game/dual_selfplay` |
| 13 | 拓展研究（2v1）：Phase-3 12 轮 MAPPO-PSRO | `src/algorithms/game/dual_psro.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/dual_radar_game/dual_psro` |
| 14 | 拓展研究（2v1）：最终 100k 独立闭合审计 | `src/algorithms/game/dual_psro_final_audit.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/dual_radar_game/final_closure_audit` |
| 15 | 拓展研究（2v1）：生成全部 8 张 2v1 博弈研究插图 | `src/algorithms/plotting/dual_game_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `DPI=300` | `local_runs/figures` |
| 16 | 拓展研究（2v2）：Phase-2 交替自博弈（双侧 MAPPO vs MAPPO） | `src/algorithms/game/team_selfplay.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/team_radar_game/team_selfplay` |
| 17 | 拓展研究（2v2）：Phase-3 12 轮双侧 CTDE MAPPO-PSRO | `src/algorithms/game/team_psro.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/team_radar_game/team_psro` |
| 18 | 拓展研究（2v2）：最终 100k 双侧独立闭合审计 | `src/algorithms/game/team_psro_final_audit.py` | `RUN_MODE="formal"`, `DEVICE="cuda"` | `local_runs/formal/team_radar_game/final_closure_audit` |
| 19 | 拓展研究（2v2）：生成全部 8 张 2v2 团队博弈研究插图 | `src/algorithms/plotting/team_game_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `DPI=300` | `local_runs/figures` |

> 正式实验不得根据最终 holdout / closure audit 结果反向更换 seed、增加预算或调参。

## 拓展研究：`dual-radar-game`（2v1 双干扰机协同对抗自适应雷达，MAPPO-PSRO）

本分支在保持第 4~7 章环境动力学、协议与冻结结果完全不变的基础上，将第 6 章的双干扰机 CTDE 协同（`DualMAPPOAgent`）与第 7 章的零和自适应雷达博弈（`PSRO` + LP 纳什均衡 + 独立探针闭合审计）结合，构建了 **2v1 零和马尔可夫博弈** `DualRadarGameEnv`（Gymnasium ID：`DualRadarGame-v0`）。

### 1. 实验设定与统一预算（集中配置于 `src/algorithms/common/budgets.py`）
- **场景与可观测性**：`dual_jammer_mdp_v1`（`fully_observable = True`），两架干扰机联合动作空间 `10 × 10 = 100`，雷达抗干扰动作空间 `4`（`NORMAL / ANTI_SUPPRESSION / ANTI_DECEPTION / ANTI_COMPOSITE`），先对两架干扰机分别施加 `RadarJammerInteraction` 对抗克制后再按 `1 - (1 - e_1)(1 - e_2)` 融合干扰效果。
- **等总资源对比约束**：每架干扰机初始资源为 `[0.39, 0.50]`，双机总初始资源 `[0.78, 1.0]`，与第 7 章单干扰机 `thesis_mdp.yaml` 保持严格相等。
- **单次从零运行的统一训练/评估预算**：
  - Phase-2 交替自博弈（`dual_selfplay.py`）：6 阶段（`J1..J3`, `R1..R3`），每阶段 **`75,000` 步**（每 `5,000` 步验证 `200` 局择优）+ `1,000` 回合交叉对战。
  - Phase-3 主循环（`dual_psro.py`）：**`12` 轮**单次扩充（无续训补丁、无外部探针入池），每轮干扰机团队（`DualMAPPOAgent`）与雷达（`PPOAgent`）均训练 **`75,000` 步**，经验支付矩阵每格统一评估 **`800` 回合**（`2_100_200..2_101_000`），最终种群规模 `15 × 16`。
  - 独立闭合审计（`dual_psro_final_audit.py`）：冻结 `15 × 16` 种群，训练全新外部探针 `J_PROBE_FINAL` / `R_PROBE_FINAL`（**`100,000` 步**），在隔离审计区间 `2_120_000..2_121_000`（**`1,000` 回合**）校验双边可利用度阈值（单边 `<= 0.15`、总和 `<= 0.20`）。
- **严格隔离的 2v1 种子分区**：训练 `2_000_000..2_100_000`、验证与元博弈矩阵 `2_100_000..2_101_000`、开发探针 `2_111_000..2_111_200`、全量交叉报告 `2_111_200..2_112_200`、最终独立审计 `2_120_000..2_121_000`。

### 2. 命令行一键运行（GPU）

```bat
python src/algorithms/game/dual_selfplay.py --canonical --device cuda
python src/algorithms/game/dual_psro.py --canonical --device cuda
python src/algorithms/game/dual_psro_final_audit.py --canonical --device cuda
python src/algorithms/plotting/dual_game_plots.py
```

### 3. 已冻结正式实验结果（1000 回合独立闭合审计）
- **一次通过闭合审计**（`local_runs/formal/dual_radar_game/final_closure_audit/final_closure_audit.json`）：
  - `closure_passed = true`；`epsilon_jammer = 0.014664`、`epsilon_radar = 0.000000`、**`epsilon_total = 0.014664`**（远低于 `0.15 / 0.20` 阈值）；开发集内部探针 `epsilon_total = 0.053570`。
  - 受限博弈形成饱满的 **8 × 8 混合纳什均衡**（`restricted_game_value = 0.255548`，与 1000 局开发集均值 `0.254537` 高度一致）。
- **等总资源 `[0.78, 1.0]` 下 2v1 MAPPO-PSRO vs 1v1 PPO-PSRO（1000 回合审计集）**：

| 指标 | 1v1 PPO-PSRO（第 7 章） | 2v1 MAPPO-PSRO（本分支） |
| :--- | :---: | :---: |
| 纳什混合平均回报 | `0.2259` | **`0.2903`**（`+28.5%`） |
| 干扰成功率 | `64.2%` | **`75.9%`**（`+11.7%`） |
| 平均回合长度（步） | `39.09` | **`27.43`**（`-29.8%`） |
| 平均总资源消耗 | `0.5435` | **`0.4817`**（`-11.4%`） |
| 100k 探针总可利用度 $\varepsilon_{\text{total}}$ | `0.0354`（PASS） | **`0.0147`**（PASS） |

- **2v1 纳什均衡协同行为涌现**：异构协同干扰 `9.02%`（同构重叠 `4.46%` 的 `2.02` 倍）、单机错峰干扰 `12.39%`、双机静默省电 `74.13%`。
- **生成的 8 张 300-DPI 插图**（输出至 `local_runs/figures/`，溯源清单见 `dual_figures_manifest.json`）：
  1. `dual_selfplay_crossplay_heatmap.png`
  2. `dual_selfplay_checkpoint_selection.png`
  3. `dual_psro_restricted_game_value.png`
  4. `dual_psro_br_checkpoint_selection.png`
  5. `dual_psro_final_crossplay_heatmap.png`
  6. `dual_psro_closure_progression.png`
  7. `dual_cooperation_pattern_analysis.png`
  8. `dual_vs_single_game_comparison.png`

## 拓展研究：`TeamRadarGameEnv`（2v2 组网雷达团队对抗博弈，双侧 CTDE MAPPO-PSRO）

本模块进一步将 2v1 扩展为 **2v2 团队对抗零和马尔可夫博弈** `TeamRadarGameEnv`（Gymnasium ID：`TeamRadarGame-v0`，配置 `team_radar_mdp_v1.yaml`）：

- **显式目标分配与组网协同机制**：
  - 蓝方 2 架干扰机：每架具备按目标数等比配给的初始能量 `[0.78, 1.0]`（总预算 `[1.56, 2.0]`），每步在 `19` 个离散动作（`NO_JAM` + 目标雷达 `R1/R2` × 3 样式 × 3 强度）中独立决策（蓝方联合动作空间 `19 × 19 = 361`）；支持“异构集火”、“同构集火”、“分兵牵制”、“单机掩护”与“双机静默”五类战术分工。
  - 红方 2 部组网雷达：各自维护独立模式与威胁度，每步各自选择 4 种 ECCM 之一（红方联合动作空间 `4 × 4 = 16`），通过组网数据链提供同伴高阶引导（Networked Cueing：`SEARCH=0, ACQUIRE=0.04, TRACK=0.10, HIGH_THREAT=0.16`），联合防空威胁按概率并集融合 `threat_net = 1 - (1 - threat_1)(1 - threat_2)`，蓝方需同时压制两部雷达至 `< 0.10` 方可获胜。
- **双侧对称 CTDE MAPPO-PSRO 与专属种子分区**：
  - 蓝方与红方均采用独立双 Actor + 14 维中心化 Critic 的 `DualMAPPOAgent`，训练/评估统一预算为 `75,000` 步/轮 + `800` 回合/格经验支付矩阵 + `100,000` 步 1000 回合独立闭合审计；种子分区 `3_000_000..3_121_000` 与 1v1 / 2v1 严格隔离。
- **命令行一键运行（GPU）**：

```bat
python src/algorithms/game/team_selfplay.py --canonical --device cuda
python src/algorithms/game/team_psro.py --canonical --device cuda
python src/algorithms/game/team_psro_final_audit.py --canonical --device cuda
python src/algorithms/plotting/team_game_plots.py
```

### 已冻结正式实验结果（2v2 强组网防空场景，1000 回合独立闭合审计）
- **一次通过闭合审计**（`local_runs/formal/team_radar_game/final_closure_audit/final_closure_audit.json`）：
  - `closure_passed = true`；`epsilon_jammer = 0.000000`、`epsilon_radar = 0.113711`、**`epsilon_total = 0.113711`**（满足单侧 `<= 0.15`、总量 `<= 0.20` 阈值）；开发探针 `epsilon_total = 0.028498`。
  - 12 轮扩充形成 `15 × 16` 种群与 **`6 × 6` 受限纳什均衡**（`restricted_game_value = -0.603798`，`primal_dual_gap = 2.22e-16`）。
- **1v1 / 2v1 / 2v2 三代博弈架构跨场景终审对比（1000 回合独立审计集）**：

| 指标 | 1v1 PPO-PSRO（第 7 章） | 2v1 MAPPO-PSRO（第 8 章） | 2v2 Team MAPPO-PSRO（第 9 章） |
| :--- | :---: | :---: | :---: |
| 纳什混合平均回报 | `0.2259` | `0.2903` | **`-0.6653`** |
| 干扰成功率 | `64.2%` | `75.9%` | **`0.4%`** |
| 平均回合长度（步） | `39.09` | `27.43` | **`95.66`** |
| 平均总资源消耗 | `0.5435` | `0.4817` | **`1.7541`**（预算 `[1.56, 2.0]`） |
| 100k 探针总可利用度 $\varepsilon_{\text{total}}$ | `0.0354`（PASS） | `0.0147`（PASS） | **`0.1137`**（PASS） |

- **2v2 双边涌现战术与非对称组网防空机理**：
  - **蓝方（干扰机团队）**：双机静默省电 `73.31%`、**分兵双压制 `14.00%`**、单机轮替 `11.36%`、同构集火 `0.70%`、异构集火 `0.63%`——面对并集威胁判据，蓝方放弃集火而以分兵牵制为主导，在对抗无反制 `R0` 时即以 `-0.3345` 超越人工模式匹配分兵启发式（`-0.3900`）。
  - **红方（组网雷达团队）**：**异构 ECCM 协同 `58.53%`**（超过同构 `26.88%` 的 2 倍）、单机常规 `14.41%`、双机常规 `0.18%`，平均数据链引导强度 `mean_cue_strength = 0.0785`；两部雷达自发分化（`R1` 侧重抗复合 `37.99%` / 抗压制 `32.82%`，`R2` 侧重抗欺骗 `38.26%`）。双雷达并集终止判据（`threat_net < 0.10`）与组网数据链引导共同塑造了显著的红方防御不对称优势。
- **生成的 8 张 300-DPI 插图**（输出至 `local_runs/figures/`，溯源清单见 `team_figures_manifest.json`）：
  1. `team_selfplay_crossplay_heatmap.png`
  2. `team_selfplay_checkpoint_selection.png`
  3. `team_psro_restricted_game_value.png`
  4. `team_psro_br_checkpoint_selection.png`
  5. `team_psro_final_crossplay_heatmap.png`
  6. `team_psro_closure_progression.png`
  7. `team_cooperation_tactics_analysis.png`
  8. `team_vs_dual_single_comparison.png`

## 拓展研究：`GeneralSumRadarGameEnv`（1v1 一般和博弈：α-Rank / CCE-LP / Regret Matching）

在第 7 章 `SingleRadarGameEnv` 基础上**零侵入**拓展为**一般和（非零和）双矩阵博弈** `GeneralSumRadarGameEnv`（Gymnasium ID：`GeneralSumRadarGame-v0`），专注学习前沿一般和博弈求解技术：

- **非零和收益去耦**：蓝方保留第 7 章回报 `r_J`；红方不再与蓝方耗电强耦合，而是优化自身防空对抗目标并承担独立的 **LPI 低截获暴露/ECCM 能耗代价**（`NORMAL=0.0`, `ANTI_SUPPRESSION=0.015`, `ANTI_DECEPTION=0.015`, `ANTI_COMPOSITE=0.025`），构成双支付矩阵 `(M_J, M_R)`（满足 `r_J + r_R = resource_cost - lpi_cost <= 0`）。
- **三种一般和元求解器**（[general_sum_game.py](src/algorithms/agents/general_sum_game.py)）：
  1. `solve_alpha_rank`：DeepMind α-Rank（Moran/Fermi 双种群演化马尔可夫链平稳分布）；
  2. `solve_cce_lp`：SciPy HiGHS 线性规划精确求解最大社会福利粗相关均衡（Max-Welfare CCE）；
  3. `solve_cce_regret_matching`：Hart & Mas-Colell 无悔学习迭代逼近 CCE。
- **命令行一键运行（专属种子分区 `4_000_000..4_121_000`，不改动第 4~9 章任何代码或结果）**：

```bat
python src/algorithms/game/general_sum_psro.py --canonical --meta-solver alpha_rank --device cuda
python src/algorithms/game/general_sum_psro.py --canonical --meta-solver cce_lp --device cuda
python src/algorithms/plotting/general_sum_plots.py --input-dir local_runs/formal/general_sum_game/alpha_rank
```

## 单算法独立调试（第 4/5 章各算法单独打断点）

如果只想单独运行或断点调试某一个单干扰机算法，直接打开下列对应 `.py` 文件点击 ▶️（默认 `smoke` 几秒跑完；改 `RUN_MODE = "formal"` 则单跑完整预算至 `local_runs/standalone/`）：

```bat
python src/algorithms/trainers/tabular_q_trainer.py
python src/algorithms/trainers/dqn_trainer.py
python src/algorithms/trainers/ppo_trainer.py
python src/algorithms/trainers/lstm_ppo_trainer.py
python src/algorithms/trainers/hybrid_ppo_trainer.py
python src/algorithms/trainers/hierarchical_ppo_trainer.py
```

也可以在 `formal_suite.py` 顶部设置 `ONLY_POLICIES = "dqn,ppo"`，仅运行部分策略做横向对比调试。

## 回归测试

```bat
:: 基础目录结构、零相对导入、直跑配置与纯 Python 公共工具测试（不依赖 PyTorch）
pytest tests/test_layout.py -v

:: 在 RadarWork 环境中运行全算法 --smoke 训练/保存/重载/确定性回归测试
pytest tests/test_algorithms_smoke.py -v

:: 运行 2v1 与 2v2 博弈环境、MAPPO-PSRO 全链路 smoke 与论文图表生成回归测试
pytest tests/test_dual_radar_game_env.py tests/test_dual_game_algorithms_smoke.py tests/test_team_radar_game_env.py tests/test_team_game_algorithms_smoke.py tests/test_plots.py -v
```


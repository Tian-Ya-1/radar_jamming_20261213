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
src/radar_jamming_env/                雷达仿真环境（未改动）
src/algorithms/
  common/                             公共基础设施（冻结常量、集中预算 budgets.py、统一 YAML 协议校验、路径、种子、回调、直跑CLI、bootstrap、报告）
  agents/                             纯算法与网络定义（TabularQ/DQN/PPO/LSTM/Hybrid/QMIX/MAPPO/LP）
  trainers/                           各算法独立可运行训练器（含公共底座 on_policy_common.py / dual_common.py，使单算法文件聚焦核心训练循环）
  game/                               第 7 章单雷达零和博弈（公共博弈底座 population.py + selfplay / psro / continuation / final_a / audit）
  pipelines/                          第 4/5 章整章 6 算法正式对比套件（formal_suite.py）
  plotting/                           只读论文结果主图与训练过程曲线脚本（含公共 plot_utils.py）
tests/                                目录规范测试（test_layout.py）与全算法回归测试（test_algorithms_smoke.py）
local_runs/                           本地实验输出目录（已加入 .gitignore，重跑 formal 自动生成；历史冻结结果保留于 tag code-v1.0..code_v8.0 / thesis-v1.0..thesis_v3.0）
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
| 9 | 生成论文全部核心结果主图 | `src/algorithms/plotting/result_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `DPI=300` | `local_runs/figures` |
| 10 | 生成论文全部训练过程曲线图 | `src/algorithms/plotting/training_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `GAME_SELECTION_ONLY=False` | `local_runs/figures` |
| 11 | 生成论文全算法训练损失图（单算法分图 + 同场景对比图） | `src/algorithms/plotting/loss_plots.py` | `INPUT_ROOT`, `OUTPUT_DIR`, `PLOT_SCOPE="all"` | `local_runs/figures/loss` |

> 正式实验不得根据最终 holdout / closure audit 结果反向更换 seed、增加预算或调参。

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
```

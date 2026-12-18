"""全仓库正式实验训练预算的集中配置（保持 ``protocols/*.yaml`` 原协议文件不变）。

设计目的：
- 如需恢复论文原版全量预算（如 250,000 步）或整体缩放训练规模，只需修改本文件顶部常量，
  所有第 4～7 章训练器与博弈脚本会自动同步生效。
- 当前采用兼顾收敛质量与运行耗时的高性价比配置：单机深度 RL 设为 ``150,000`` 步，
  表格 Q 保持 ``15,000`` 回合，Time-Q 设为 ``25,000`` 回合，QMIX/MAPPO 设为 ``50,000`` 步，
  第 7 章 Self-Play/PSRO 设为 ``30,000`` 步。
- ``protocols/*.yaml`` 仍保留原始冻结协议值并通过完整性校验，不破坏历史基线对比。
"""

from __future__ import annotations

# ==================== 第 4/5 章：单干扰机深度强化学习（150,000 步高性价比收敛版） ====================
SINGLE_DEEP_TOTAL_STEPS = 150_000         # DQN / PPO / LSTM-PPO / Hybrid-PPO / Hierarchical-PPO 总步数
SINGLE_DEEP_EVALUATION_INTERVAL = 5_000   # 每 5,000 步验证一次（共 30 个验证点）
SINGLE_DEEP_VALIDATION_EPISODES = 200     # 每次验证评估的回合数（固定 200 验证种子）

# DQN 联动调度参数（按 60% 比例缩放退火步长）
SINGLE_DQN_LEARNING_STARTS = 2_000        # 预热步数（早于首次 5,000 步验证）
SINGLE_DQN_TARGET_SYNC_INTERVAL = 1_000   # 目标 Q 网络硬同步间隔
SINGLE_DQN_EPSILON_DECAY_STEPS = 36_000   # epsilon 线性衰减步数（保持 24% 退火比例）

# ==================== 第 4/5 章：单干扰机基础表格 Q-learning（完整 15,000 回合） ====================
TABULAR_Q_BUDGET_STEPS: tuple[int, ...] = (5_000, 10_000, 15_000)  # 验证曲线阶梯回合预算
TABULAR_Q_EPSILON_DECAY_EPISODES = 4_000                             # epsilon 回合退火步长

# ==================== 第 4 章：时间感知表格 Q-learning（25,000 回合） ====================
TIME_Q_TRAIN_EPISODES = 25_000                 # 总训练回合数（原 50,000 的 50%）
TIME_Q_VALIDATION_INTERVAL_EPISODES = 2_500    # 验证间隔回合数（保持 10 个验证点）
TIME_Q_EPSILON_DECAY_EPISODES = 2_000            # epsilon 回合退火步长（保持 1/2 比例）

# ==================== 第 6 章：双干扰机 MARL —— QMIX 与 MAPPO（50,000 步） ====================
DUAL_QMIX_TOTAL_STEPS = 50_000                 # 双机 QMIX 总环境步数（原 100,000 的 50%）
DUAL_QMIX_VALIDATION_INTERVAL_STEPS = 5_000    # 验证间隔（保持 10 个验证点）
DUAL_QMIX_LEARNING_STARTS = 2_000              # 预热步数
DUAL_QMIX_TARGET_SYNC_INTERVAL = 1_000         # 目标网络同步间隔
DUAL_QMIX_EPSILON_DECAY_STEPS = 30_000         # epsilon 衰减步数（保持 60% 退火比例）

DUAL_MAPPO_TOTAL_STEPS = 50_000                # 双机 MAPPO 总环境步数（原 100,000 的 50%）
DUAL_MAPPO_VALIDATION_INTERVAL_STEPS = 5_000   # 验证间隔（保持 10 个验证点）

# ==================== 第 7 章：单雷达零和博弈 Self-Play / PSRO（30,000 步） ====================
GAME_SELFPLAY_TOTAL_STEPS = 30_000             # 博弈单阶段 / 每轮 BR 训练总步数
GAME_SELFPLAY_EVALUATION_INTERVAL = 5_000      # 验证间隔（共 6 个验证点）
GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS = 100_000 # 最终闭合审计外部探针预算（充分收敛，更严格检验种群）

# ==================== 拓展研究：2v1 双干扰机零和博弈 MAPPO-PSRO 统一预算 ====================
DUAL_GAME_TOTAL_STEPS = 75_000                             # 75,000 步（2v1 100 维联合空间统一训练预算，仍严格低于 100k 审计探针）
DUAL_GAME_EVALUATION_INTERVAL = DUAL_MAPPO_VALIDATION_INTERVAL_STEPS  # 5,000 步（每轮 15 个验证点）
DUAL_GAME_META_EPISODES = 800                              # 经验支付矩阵每格统一评估 800 回合（抑制 LP 向下偏差与支撑集坍缩）

# ==================== 拓展研究：2v2 组网雷达团队零和博弈 MAPPO-PSRO 统一预算 ====================
TEAM_GAME_TOTAL_STEPS = 75_000                             # 75,000 步（2v2 双侧 CTDE MAPPO 单轮 BR 统一训练预算）
TEAM_GAME_EVALUATION_INTERVAL = DUAL_MAPPO_VALIDATION_INTERVAL_STEPS  # 5,000 步（每轮 15 个验证点）
TEAM_GAME_META_EPISODES = 800                              # 经验支付矩阵每格统一评估 800 回合（低方差经验博弈）
TEAM_GAME_AUDIT_PROBE_TOTAL_STEPS = GAME_CLOSURE_AUDIT_PROBE_TOTAL_STEPS  # 100,000 步独立闭合审计外部探针



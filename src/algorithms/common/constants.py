"""全仓库共享的冻结环境版本与协议标识常量。

将原本分散在多个训练器与博弈脚本中的环境修订号集中管理，避免多处硬编码导致漂移。
"""

from __future__ import annotations

# 论文第4~6章奖励对齐实验所绑定的冻结环境 Git 提交哈希
FROZEN_ENVIRONMENT_COMMIT = "b4c8a6c9b0356949b1563857410dff76c3b10e0d"

# 论文第7章单雷达零和马尔可夫博弈所绑定的冻结环境标识
SINGLE_RADAR_GAME_ENV_ID = "SingleRadarGameEnv:thesis_mdp:phase1-ae71c611"

# 拓展研究：2v1 双干扰机协同对抗自适应雷达零和马尔可夫博弈环境标识
DUAL_RADAR_GAME_ENV_ID = "DualRadarGameEnv:dual_jammer_mdp_v1:v0.1"

# 拓展研究：2v2 双干扰机协同对抗双组网雷达零和团队博弈环境标识
TEAM_RADAR_GAME_ENV_ID = "TeamRadarGameEnv:team_radar_mdp_v1:v0.1"

# 拓展研究：1v1 一般和（非零和）雷达干扰博弈环境标识（引入红方 LPI/ECCM 独立代价）
GENERAL_SUM_RADAR_GAME_ENV_ID = "GeneralSumRadarGameEnv:thesis_mdp:v0.1"

# 拓展研究：1v1 不完全信息一般和雷达对抗 POSG 环境标识（thesis_mdp 原生双边底牌隔离）
IMPERFECT_INFO_RADAR_GAME_ENV_ID = "ImperfectInfoRadarGameEnv:thesis_mdp:v0.1"



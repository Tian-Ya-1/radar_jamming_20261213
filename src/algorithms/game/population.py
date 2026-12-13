"""第 7 章单雷达零和博弈的种群容器、混合纳什元策略与经验支付矩阵公共模块。

本模块集中封装第 7 章 Self-Play / PSRO / 闭合审计共同依赖的核心博弈数据结构与评估函数：
- ``MetaStrategy``：混合纳什元策略概率分布（含规范化、摘要哈希与按权重抽样）；
- ``PolicyPopulation`` / ``PolicyPopulationView``：冻结策略池与只读前缀视图；
- ``EmpiricalGame``：增量式 ``(jammer_id, radar_id)`` 经验支付矩阵缓存；
- ``evaluate_candidate_against_meta`` / ``evaluate_meta_mixture`` / ``population_crossplay``：统一对抗评估器。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, SingleRadarGameEnv

from algorithms.agents.zero_sum_game import ZeroSumSolution
from algorithms.common.reporting import canonical_digest
from algorithms.game.selfplay import (
    FixedNormalRadarPolicy,
    FrozenPolicy,
    MatchSummary,
    Role,
    _joint_action,
    _rng,
    evaluate_match,
    frozen_policy_from_checkpoint,
)


@dataclass(frozen=True)
class MetaStrategy:
    """种群策略上的混合纳什元策略分布（含规范化校验、摘要哈希与按权重抽样）。"""

    policy_ids: tuple[str, ...]
    weights: np.ndarray

    def __post_init__(self) -> None:
        if not self.policy_ids:
            raise ValueError("meta-strategy requires at least one policy")
        if len(set(self.policy_ids)) != len(self.policy_ids):
            raise ValueError("meta-strategy policy ids must be unique")
        weights = np.asarray(self.weights, dtype=np.float64)
        if weights.shape != (len(self.policy_ids),):
            raise ValueError("meta-strategy weight shape does not match policy ids")
        if not np.all(np.isfinite(weights)) or np.any(weights < -1.0e-12):
            raise ValueError("meta-strategy weights must be finite and nonnegative")
        weights = np.maximum(weights, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("meta-strategy weights must have positive mass")
        object.__setattr__(self, "weights", weights / total)

    def as_dict(self) -> dict[str, float]:
        """转换为 ``{policy_id: weight}`` 字典用于序列化记录。"""

        return {
            policy_id: float(weight)
            for policy_id, weight in zip(self.policy_ids, self.weights, strict=True)
        }

    def digest(self) -> str:
        """计算元策略权重的规范 SHA-256 摘要，用于校验双方基于同一受限博弈解训练。"""

        return canonical_digest(self.as_dict())

    def sample_id(self, rng: np.random.Generator) -> str:
        """仅在正权重支撑集上按概率抽取一个策略 ID。"""

        support = np.flatnonzero(self.weights > 0.0)
        support_weights = self.weights[support]
        support_weights = support_weights / support_weights.sum()
        selected = int(rng.choice(support, p=support_weights))
        return self.policy_ids[selected]


class PolicyPopulation:
    """按插入顺序维护的单一角色冻结策略池（干扰机池或雷达池）。"""

    def __init__(self, role: Role) -> None:
        self.role = role
        self._policies: dict[str, FrozenPolicy] = {}

    @property
    def ids(self) -> tuple[str, ...]:
        """按插入顺序返回种群中全部策略 ID 元组。"""

        return tuple(self._policies)

    def __len__(self) -> int:
        return len(self._policies)

    def __contains__(self, policy_id: str) -> bool:
        return policy_id in self._policies

    def __getitem__(self, policy_id: str) -> FrozenPolicy:
        return self._policies[policy_id]

    def add(self, policy: FrozenPolicy) -> None:
        """向种群追加一条新的冻结策略（禁止角色不匹配或 ID 重复）。"""

        if policy.role != self.role:
            raise ValueError("policy role does not match population role")
        if policy.policy_id in self._policies:
            raise ValueError(f"duplicate policy id: {policy.policy_id}")
        self._policies[policy.policy_id] = policy

    def checksums(self) -> dict[str, str]:
        """返回种群所有策略参数的 SHA-256 校验字典，用于防篡改审计。"""

        return {pid: policy.checksum() for pid, policy in self._policies.items()}

    def validate_strategy(self, strategy: MetaStrategy) -> None:
        """断言元策略的 ID 集合与排列顺序与当前种群严格一致。"""

        if strategy.policy_ids != self.ids:
            raise ValueError("meta-strategy ids/order must exactly match population")

    def sample(self, strategy: MetaStrategy, rng: np.random.Generator) -> FrozenPolicy:
        """按给定混合元策略从种群中抽取一条冻结策略对象。"""

        self.validate_strategy(strategy)
        return self[strategy.sample_id(rng)]


class PolicyPopulationView(PolicyPopulation):
    """只读有序前缀视图，用于在种群扩充后序列化扩充前的纳什均衡解。"""

    def __init__(self, population: PolicyPopulation, *, exclude_last: int) -> None:
        super().__init__(population.role)
        ids = population.ids[:-exclude_last] if exclude_last else population.ids
        for policy_id in ids:
            self.add(population[policy_id])


@dataclass(frozen=True)
class MixtureEvaluation:
    """单个候选策略对抗对手混合元策略时的评估统计结果。"""

    jammer_mean_return: float
    radar_mean_return: float
    own_mean_return: float
    success_rate: float
    mean_episode_length: float
    mean_resource_used: float


class EmpiricalGame:
    """按 ``(jammer_id, radar_id)`` 索引的增量式经验支付矩阵缓存。"""

    def __init__(self) -> None:
        self._payoffs: dict[tuple[str, str], float] = {}

    def set_payoff(self, jammer_id: str, radar_id: str, value: float) -> None:
        """写入一对策略的干扰机视角平均收益。"""

        value = float(value)
        if not np.isfinite(value):
            raise ValueError("empirical payoff must be finite")
        self._payoffs[(str(jammer_id), str(radar_id))] = value

    def get_payoff(self, jammer_id: str, radar_id: str) -> float | None:
        """查询已缓存的干扰机平均收益；尚未评估时返回 ``None``。"""

        return self._payoffs.get((str(jammer_id), str(radar_id)))

    def matrix(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
    ) -> np.ndarray:
        """按当前双方种群顺序组装完整的二维支付矩阵 ``M``。"""

        rows: list[list[float]] = []
        for jammer_id in jammer_population.ids:
            row: list[float] = []
            for radar_id in radar_population.ids:
                value = self.get_payoff(jammer_id, radar_id)
                if value is None:
                    raise ValueError(f"missing empirical payoff {jammer_id} vs {radar_id}")
                row.append(value)
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)

    def complete(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
        episode_seeds: Sequence[int] | range,
    ) -> int:
        """增量补全经验支付矩阵中尚未评估的新增单元格，返回本次新评估数量。"""

        added = 0
        for jammer_id in jammer_population.ids:
            for radar_id in radar_population.ids:
                if self.get_payoff(jammer_id, radar_id) is not None:
                    continue
                summary = evaluate_match(
                    jammer_population[jammer_id],
                    radar_population[radar_id],
                    episode_seeds,
                    deterministic=True,
                    policy_seed=99301,
                )
                self.set_payoff(jammer_id, radar_id, summary.jammer_mean_return)
                added += 1
        return added

    def rows(
        self,
        jammer_population: PolicyPopulation,
        radar_population: PolicyPopulation,
    ) -> list[dict[str, object]]:
        """将当前支付矩阵展开为长表字典列表，便于导出与可视化。"""

        return [
            {
                "jammer": jammer_id,
                "radar": radar_id,
                "jammer_mean_return": float(self._payoffs[(jammer_id, radar_id)]),
            }
            for jammer_id in jammer_population.ids
            for radar_id in radar_population.ids
        ]


def strategy_from_solution(
    population: PolicyPopulation,
    probability: np.ndarray,
) -> MetaStrategy:
    """将 LP 解出的概率向量绑定到对应种群 ID 序列，构造 ``MetaStrategy``。"""

    return MetaStrategy(population.ids, np.asarray(probability, dtype=np.float64))


def solution_record(
    solution: ZeroSumSolution,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
) -> dict[str, object]:
    """将零和纳什解及支撑集大小序列化为可写入 JSON 的审计字典。"""

    return {
        "value": float(solution.value),
        "primal_value": float(solution.primal_value),
        "dual_value": float(solution.dual_value),
        "primal_dual_gap": float(solution.primal_dual_gap),
        "row_deviation_gain": float(solution.row_deviation_gain),
        "column_deviation_gain": float(solution.column_deviation_gain),
        "jammer_meta": strategy_from_solution(
            jammer_population, solution.row_strategy
        ).as_dict(),
        "radar_meta": strategy_from_solution(
            radar_population, solution.column_strategy
        ).as_dict(),
        "jammer_support_size": int(solution.row_support_size),
        "radar_support_size": int(solution.column_support_size),
    }


def payoff_snapshot(
    game: EmpiricalGame,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
) -> dict[str, object]:
    """将当前经验支付矩阵导出为包含行列策略 ID 与二维列表的快照字典。"""

    return {
        "jammer_ids": list(jammer_population.ids),
        "radar_ids": list(radar_population.ids),
        "matrix": game.matrix(jammer_population, radar_population).tolist(),
    }


def load_phase2_population(
    checkpoint_dir: str | Path,
    *,
    device: torch.device,
) -> tuple[PolicyPopulation, PolicyPopulation, dict[str, str]]:
    """从 Phase-2 交替自博弈目录加载初始种群（干扰机 J1~J3，雷达 R0~R3）。"""

    directory = Path(checkpoint_dir)
    jammer = PolicyPopulation("jammer")
    radar = PolicyPopulation("radar")
    checkpoints: dict[str, str] = {}

    for policy_id in ("J1", "J2", "J3"):
        path = directory / f"{policy_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        jammer.add(
            frozen_policy_from_checkpoint(path, policy_id=policy_id, role="jammer", device=device)
        )
        checkpoints[policy_id] = str(path)

    radar.add(FixedNormalRadarPolicy())
    for policy_id in ("R1", "R2", "R3"):
        path = directory / f"{policy_id}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        radar.add(
            frozen_policy_from_checkpoint(path, policy_id=policy_id, role="radar", device=device)
        )
        checkpoints[policy_id] = str(path)
    return jammer, radar, checkpoints


def evaluate_candidate_against_meta(
    *,
    role: Role,
    candidate: FrozenPolicy,
    opponent_population: PolicyPopulation,
    opponent_strategy: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    mixture_seed: int,
) -> MixtureEvaluation:
    """在指定种子集上评估单个候选策略对抗对手混合元策略（每回合按元策略抽样冻结对手）。"""

    if candidate.role != role:
        raise ValueError("candidate role mismatch")
    expected_opponent_role: Role = "radar" if role == "jammer" else "jammer"
    if opponent_population.role != expected_opponent_role:
        raise ValueError("opponent population role mismatch")
    opponent_population.validate_strategy(opponent_strategy)

    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    mixture_rng = _rng(mixture_seed, 701)
    candidate_rng = _rng(mixture_seed, 702)
    opponent_rng = _rng(mixture_seed, 703)

    jammer_returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []

    for seed in episode_seeds:
        opponent = opponent_population.sample(opponent_strategy, mixture_rng)
        observation, _ = env.reset(seed=int(seed))
        done = False
        jammer_return = 0.0
        resource_used = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            candidate_action = candidate.act(
                np.asarray(observation), candidate_rng, deterministic=True
            )
            opponent_action = opponent.act(
                np.asarray(observation), opponent_rng, deterministic=True
            )
            joint = _joint_action(role, candidate_action, opponent_action)
            observation, reward, terminated, truncated, info = env.step(joint)
            jammer_return += float(reward)
            resource_used += float(info.get("resource_used", 0.0))
            final_info = info
            done = bool(terminated or truncated)
        jammer_returns.append(jammer_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(float(base_env.state.step_index if base_env.state is not None else 0))
        resources.append(resource_used)

    env.close()
    jammer_mean = float(np.mean(jammer_returns))
    return MixtureEvaluation(
        jammer_mean_return=jammer_mean,
        radar_mean_return=-jammer_mean,
        own_mean_return=jammer_mean if role == "jammer" else -jammer_mean,
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
    )


def evaluate_meta_mixture(
    *,
    jammer_population: PolicyPopulation,
    jammer_strategy: MetaStrategy,
    radar_population: PolicyPopulation,
    radar_strategy: MetaStrategy,
    episode_seeds: Sequence[int] | range,
    mixture_seed: int = 99701,
) -> MatchSummary:
    """评估双方混合纳什元策略对阵时的平均收益、任务成功率与动作分布。"""

    jammer_population.validate_strategy(jammer_strategy)
    radar_population.validate_strategy(radar_strategy)
    base_env = SingleRadarGameEnv("thesis_mdp", debug_truth=False)
    env = FlatObservationWrapper(base_env)
    jammer_mix_rng = _rng(mixture_seed, 1)
    radar_mix_rng = _rng(mixture_seed, 2)
    jammer_action_rng = _rng(mixture_seed, 3)
    radar_action_rng = _rng(mixture_seed, 4)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[float] = []
    resources: list[float] = []
    jammer_counts: dict[str, int] = {}
    radar_counts: dict[str, int] = {}
    total_actions = 0

    for seed in episode_seeds:
        jammer = jammer_population.sample(jammer_strategy, jammer_mix_rng)
        radar = radar_population.sample(radar_strategy, radar_mix_rng)
        observation, _ = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        episode_resource = 0.0
        final_info: Mapping[str, object] = {}
        while not done:
            jammer_action = jammer.act(
                np.asarray(observation), jammer_action_rng, deterministic=True
            )
            radar_action = radar.act(
                np.asarray(observation), radar_action_rng, deterministic=True
            )
            observation, reward, terminated, truncated, info = env.step(
                (jammer_action, radar_action)
            )
            episode_return += float(reward)
            episode_resource += float(info.get("resource_used", 0.0))
            j_name = str(info["jammer_action"])
            r_name = str(info["radar_action"])
            jammer_counts[j_name] = jammer_counts.get(j_name, 0) + 1
            radar_counts[r_name] = radar_counts.get(r_name, 0) + 1
            total_actions += 1
            final_info = info
            done = bool(terminated or truncated)
        returns.append(episode_return)
        successes.append(float(final_info.get("terminal_reason") == "success"))
        lengths.append(float(base_env.state.step_index if base_env.state is not None else 0))
        resources.append(episode_resource)

    env.close()
    denom = max(total_actions, 1)
    mean_return = float(np.mean(returns))
    return MatchSummary(
        jammer_mean_return=mean_return,
        radar_mean_return=-mean_return,
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        mean_resource_used=float(np.mean(resources)),
        jammer_action_frequencies={
            key: float(value / denom) for key, value in sorted(jammer_counts.items())
        },
        radar_action_frequencies={
            key: float(value / denom) for key, value in sorted(radar_counts.items())
        },
    )


def population_crossplay(
    *,
    jammer_population: PolicyPopulation,
    radar_population: PolicyPopulation,
    episode_seeds: Sequence[int] | range,
) -> list[dict[str, object]]:
    """对当前干扰机种群与雷达种群的全部策略组合做确定性交叉对战评估。"""

    rows: list[dict[str, object]] = []
    for jammer_id in jammer_population.ids:
        for radar_id in radar_population.ids:
            summary = evaluate_match(
                jammer_population[jammer_id],
                radar_population[radar_id],
                episode_seeds,
                deterministic=True,
                policy_seed=99801,
            )
            rows.append({"jammer": jammer_id, "radar": radar_id, **asdict_summary(summary)})
    return rows


def asdict_summary(summary: MatchSummary) -> dict[str, object]:
    """将 ``MatchSummary`` 展开为可序列化字典（显式字段映射，可读性优于反射）。"""

    return {
        "jammer_mean_return": summary.jammer_mean_return,
        "radar_mean_return": summary.radar_mean_return,
        "success_rate": summary.success_rate,
        "mean_episode_length": summary.mean_episode_length,
        "mean_resource_used": summary.mean_resource_used,
        "jammer_action_frequencies": summary.jammer_action_frequencies,
        "radar_action_frequencies": summary.radar_action_frequencies,
    }

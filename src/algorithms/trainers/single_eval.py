"""单干扰机场景（MDP / POMDP）统一环境构造、真值隔离评估器与配对统计工具。

本模块统一服务于第4章（``thesis_mdp``）与第5章（``thesis_main``）全部单干扰机策略：
- 评估阶段仅在策略输出动作并 ``env.step()`` 之后读取 ``info["truth"]`` 用于诊断统计，
  严禁在决策前向策略暴露真实隐藏状态；
- 统一定义 checkpoint 择优规则（平均回报优先 -> 成功率次之 -> 更早步数优先）与配对 Bootstrap。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from radar_jamming_env import FlatObservationWrapper, RadarJammingEnv

from algorithms.agents.dqn import DQNAgent
from algorithms.agents.ppo import PPOAgent
from algorithms.agents.tabular_q import TabularQAgent
from algorithms.common.config import ALGORITHM_SEED, ExperimentConfig
from algorithms.common.seeding import SEED_NAMESPACES, child_rng, partition_seeds

Observation = Mapping[str, np.ndarray] | np.ndarray
Selector = Callable[[Observation, Sequence[str], np.random.Generator], int]

SUPPORTED_SCENARIOS = ("thesis_main", "thesis_mdp")


@dataclass(frozen=True)
class EvaluationPolicy:
    """统一评估策略适配器：封装策略名、动作选择回调、观测展平标志及可选回合重置钩子。"""

    name: str
    selector: Selector
    flat_observation: bool = False
    on_episode_start: Callable[[], None] | None = None


def resolve_device(requested: str) -> torch.device:
    """校验并返回 PyTorch 计算设备（仅允许 ``cpu`` 或可用状态下的 ``cuda``）。"""

    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false"
        )
    return torch.device(requested)


def better_checkpoint(
    candidate: tuple[float, float, int],
    incumbent: tuple[float, float, int] | None,
) -> bool:
    """确定性最优 checkpoint 比较规则：验证平均回报更高 -> 成功率更高 -> 步数更早。"""

    if incumbent is None:
        return True
    if candidate[0] != incumbent[0]:
        return candidate[0] > incumbent[0]
    if candidate[1] != incumbent[1]:
        return candidate[1] > incumbent[1]
    return candidate[2] < incumbent[2]


def make_single_env(
    scenario: str, *, debug_truth: bool, flat: bool
) -> tuple[RadarJammingEnv, RadarJammingEnv | FlatObservationWrapper]:
    """构造单干扰机环境，返回 ``(底层原始环境, 策略接口环境)``。

    - ``flat=False``：返回字典观测（供表格型 Q-learning 离散分箱使用）；
    - ``flat=True``：外包 ``FlatObservationWrapper`` 输出定长浮点向量（供深度 RL 使用）。
    """

    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(f"unsupported single-jammer scenario: {scenario!r}")
    base_env = RadarJammingEnv(scenario, debug_truth=debug_truth)
    policy_env: RadarJammingEnv | FlatObservationWrapper = (
        FlatObservationWrapper(base_env) if flat else base_env
    )
    return base_env, policy_env


def make_mdp_env(
    *, debug_truth: bool, flat: bool
) -> tuple[RadarJammingEnv, RadarJammingEnv | FlatObservationWrapper]:
    """构造第4章完全可观测 MDP 场景（``thesis_mdp``）的快捷工厂函数。"""

    return make_single_env("thesis_mdp", debug_truth=debug_truth, flat=flat)


def tabular_policy(agent: TabularQAgent) -> EvaluationPolicy:
    """将 ``TabularQAgent`` 封装为纯贪心字典观测评估策略。"""

    def select(
        observation: Observation,
        action_names: Sequence[str],
        rng: np.random.Generator,
    ) -> int:
        del action_names
        if not isinstance(observation, Mapping):
            raise TypeError("TABULAR_Q requires dictionary observation")
        return agent.greedy_action(observation, rng)

    return EvaluationPolicy("TABULAR_Q", select, False)


def dqn_policy(agent: DQNAgent) -> EvaluationPolicy:
    """将 ``DQNAgent`` 封装为纯贪心（``epsilon=0.0``）展平观测评估策略。"""

    def select(
        observation: Observation,
        action_names: Sequence[str],
        rng: np.random.Generator,
    ) -> int:
        del action_names
        if isinstance(observation, Mapping):
            raise TypeError("DQN requires flattened observation")
        return agent.select_action(np.asarray(observation), 0.0, rng)

    return EvaluationPolicy("DQN", select, True)


def ppo_policy(agent: PPOAgent) -> EvaluationPolicy:
    """将 ``PPOAgent`` 封装为确定性 argmax 展平观测评估策略。"""

    def select(
        observation: Observation,
        action_names: Sequence[str],
        rng: np.random.Generator,
    ) -> int:
        del action_names
        if isinstance(observation, Mapping):
            raise TypeError("PPO requires flattened observation")
        action, _log_probability, _value = agent.act(
            np.asarray(observation), rng, deterministic=True
        )
        return action

    return EvaluationPolicy("PPO", select, True)


def evaluate_policy(
    policy: EvaluationPolicy,
    *,
    scenario: str,
    episode_seeds: Sequence[int],
    policy_index: int = 0,
) -> list[dict[str, object]]:
    """在指定种子集上评估固定策略；真值 ``info['truth']`` 仅在动作执行后用于诊断统计。"""

    base_env, env = make_single_env(
        scenario, debug_truth=True, flat=policy.flat_observation
    )
    action_names = tuple(action.name for action in base_env.action_catalog)
    rows: list[dict[str, object]] = []

    for episode_seed in episode_seeds:
        observation, _ = env.reset(seed=int(episode_seed))
        if policy.on_episode_start is not None:
            policy.on_episode_start()
        # 为每个 (episode_seed, policy_index) 派生独立评估随机流，保证结果与评估顺序无关
        policy_rng = child_rng(
            int(episode_seed),
            SEED_NAMESPACES["evaluation_policy"],
            int(policy_index),
        )
        total_return = resource_used = 0.0
        fallback_count = high_threat_count = length = 0
        true_threats: list[float] = []
        action_counts = np.zeros(len(action_names), dtype=np.int64)
        terminal_reason = "horizon"

        for length in range(1, base_env.config.max_steps + 1):
            action = int(policy.selector(observation, action_names, policy_rng))
            if not env.action_space.contains(action):
                raise ValueError(f"{policy.name} returned invalid action {action}")
            action_counts[action] += 1
            observation, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            resource_used += float(info["resource_used"])
            fallback_count += int(info["action_fallback"])
            truth = info["truth"]
            true_threats.append(float(truth["threat"]))
            high_threat_count += int(
                int(truth["mode"]) == base_env.config.failure_mode
            )
            if terminated or truncated:
                terminal_reason = str(info["terminal_reason"])
                break

        row: dict[str, object] = {
            "scenario": scenario,
            "policy": policy.name,
            "seed": int(episode_seed),
            "return": total_return,
            "success": int(terminal_reason == "success"),
            "failure": int(terminal_reason == "failure"),
            "horizon": int(terminal_reason == "horizon"),
            "episode_length": length,
            "resource_used": resource_used,
            "fallback_count": fallback_count,
            "diagnostic_mean_true_threat": float(np.mean(true_threats)),
            "diagnostic_high_threat_occupancy": high_threat_count / length,
        }
        for action, count in enumerate(action_counts):
            row[f"action_{action}_count"] = int(count)
        rows.append(row)

    env.close()
    return rows


def evaluate_policies(
    policies: Sequence[EvaluationPolicy],
    *,
    scenario: str,
    episode_seeds: Sequence[int],
) -> list[dict[str, object]]:
    """依次评估一组策略并合并所有逐回合结果行。"""

    rows: list[dict[str, object]] = []
    for policy_index, policy in enumerate(policies):
        rows.extend(
            evaluate_policy(
                policy,
                scenario=scenario,
                episode_seeds=episode_seeds,
                policy_index=policy_index,
            )
        )
    return rows


def evaluate_partition(
    policies: Sequence[EvaluationPolicy],
    *,
    experiment: ExperimentConfig,
    partition: str,
    count: int | None = None,
    final_test: bool = False,
) -> list[dict[str, object]]:
    """在指定的验证分区或受保护的 Final-C 测试分区上评估一组策略。"""

    if partition == "validation":
        seeds = partition_seeds(experiment, partition, count=count)
    elif partition == "thesis_main_test":
        seeds = partition_seeds(
            experiment,
            partition,
            count=count,
            final_test=final_test,
        )
    else:
        raise ValueError(
            "final evaluator accepts validation or thesis_main_test only"
        )
    return evaluate_policies(
        policies, scenario=experiment.scenario, episode_seeds=seeds
    )


def paired_bootstrap_difference(
    rows: Sequence[Mapping[str, object]],
    *,
    left_policy: str,
    right_policy: str,
    metric: str,
    resamples: int = 2_000,
    seed: int = ALGORITHM_SEED,
    stream: int = 0,
) -> dict[str, float]:
    """在相同测试种子集上计算 ``left_policy - right_policy`` 的配对 Bootstrap 均值差与 95% CI。"""

    if resamples <= 0:
        raise ValueError("resamples must be positive")
    left = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["policy"] == left_policy
    }
    right = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["policy"] == right_policy
    }
    if not left or set(left) != set(right):
        raise ValueError(
            "paired policies must have identical non-empty episode seeds"
        )
    differences = np.asarray(
        [left[key] - right[key] for key in sorted(left)], dtype=np.float64
    )
    rng = child_rng(
        seed,
        SEED_NAMESPACES["evaluation_bootstrap"],
        int(stream),
    )
    means = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(differences), size=len(differences))
        means[index] = differences[sample].mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "estimate": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "episode_count": float(len(differences)),
        "bootstrap_resamples": float(resamples),
    }


def summarize_evaluations(
    rows: Sequence[Mapping[str, object]],
    *,
    scenario: str | None = None,
) -> list[dict[str, object]]:
    """按策略聚合逐回合评估明细，输出均值/标准差/分位数、终止状态占比及 10 维动作频率。"""

    output: list[dict[str, object]] = []
    resolved_scenario = (
        scenario
        if scenario is not None
        else (str(rows[0]["scenario"]) if rows else "thesis_main")
    )
    policies = sorted({str(row["policy"]) for row in rows})
    numeric_metrics = (
        "return",
        "episode_length",
        "resource_used",
        "fallback_count",
        "diagnostic_mean_true_threat",
        "diagnostic_high_threat_occupancy",
    )
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        summary: dict[str, object] = {
            "scenario": resolved_scenario,
            "policy": policy,
            "episodes": len(subset),
        }
        for metric in numeric_metrics:
            values = np.asarray(
                [float(row[metric]) for row in subset], dtype=np.float64
            )
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            summary[f"{metric}_median"] = float(median)
            summary[f"{metric}_q25"] = float(q25)
            summary[f"{metric}_q75"] = float(q75)
        for name in ("success", "failure", "horizon"):
            summary[f"{name}_rate"] = float(
                np.mean([float(row[name]) for row in subset])
            )
        total_actions = sum(
            int(row[f"action_{index}_count"])
            for row in subset
            for index in range(10)
        )
        for action in range(10):
            summary[f"action_{action}_frequency"] = (
                sum(int(row[f"action_{action}_count"]) for row in subset)
                / total_actions
            )
        output.append(summary)
    return output

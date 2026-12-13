"""原生 PyTorch 离散动作 PPO（Proximal Policy Optimization）核心算法（论文第4/5章）。

基于 Schulman et al. (2017) 截断代理目标（PPO-Clip）与广义优势估计（GAE）：
- 共享两层 128 维 Tanh MLP 骨干网络，输出离散策略 logits 与标量状态价值 V(s)；
- 联合优化截断策略目标、价值均方误差与熵正则项，并施加全局梯度范数裁剪；
- 所有随机采样使用外部注入的独立 ``np.random.Generator``，确保实验可复现。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from algorithms.common.config import linear_lr_schedule, load_protocol_section
from algorithms.common.paths import protocol_path
from algorithms.common.reporting import file_sha256

DEFAULT_PPO_CONFIG_PATH = protocol_path("ppo.yaml")


@dataclass(frozen=True)
class PPOConfig:
    """离散 PPO 超参数配置（与 ``protocols/ppo.yaml`` 字段一一对应）。"""

    hidden_sizes: tuple[int, int]  # 共享骨干 MLP 隐层宽度，冻结为 (128, 128)
    total_steps: int               # 总环境交互步数
    rollout_steps: int             # 每次 on-policy 采样的轨迹长度
    learning_rate: float           # Adam 学习率
    gamma: float                   # 奖励折扣因子 γ
    gae_lambda: float              # GAE 指数加权系数 λ
    clip_coef: float               # PPO 重要性采样比率截断阈值 ε
    update_epochs: int             # 每批轨迹重复更新的轮数 K
    minibatch_size: int            # 小批量大小
    entropy_coef: float            # 策略熵正则系数 c2
    value_coef: float              # 价值损失权重 c1
    max_grad_norm: float           # 梯度范数裁剪上限
    normalize_advantage: bool      # 是否对整批优势做零均值单位方差标准化
    evaluation_interval: int       # 定期验证的步数间隔
    validation_episodes: int       # 每次验证评估的回合数


# 冻结的附加 PPO 协议基准数值，用于防误改校验
EXPECTED_PPO_VALUES: Mapping[str, object] = {
    "hidden_sizes": [128, 128],
    "total_steps": 60_000,
    "rollout_steps": 1_024,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_coef": 0.20,
    "update_epochs": 10,
    "minibatch_size": 256,
    "entropy_coef": 0.01,
    "value_coef": 0.50,
    "max_grad_norm": 0.50,
    "normalize_advantage": True,
    "evaluation_interval": 10_000,
    "validation_episodes": 50,
}


def load_ppo_config(path: str | Path | None = None) -> PPOConfig:
    """加载并严格校验 ``protocols/ppo.yaml`` 冻结超参数协议。"""

    source = Path(path) if path is not None else DEFAULT_PPO_CONFIG_PATH
    values = load_protocol_section(
        source,
        section="ppo",
        expected_version="ppo_baseline_v0.1",
        expected_values=EXPECTED_PPO_VALUES,
        label="PPO",
    )
    return PPOConfig(**values)  # type: ignore[arg-type]


def ppo_config_sha256(path: str | Path | None = None) -> str:
    """计算 PPO YAML 协议文件的 SHA-256 哈希摘要。"""

    return file_sha256(Path(path) if path is not None else DEFAULT_PPO_CONFIG_PATH)


class ActorCritic(nn.Module):
    """独立骨干 Actor-Critic 网络：Actor 与 Critic 各自拥有 ``obs_dim -> 128(Tanh) -> 128(Tanh)`` 骨干。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("PPO dimensions must be positive")
        if tuple(hidden_sizes) != (128, 128):
            raise ValueError("PPO hidden sizes must be exactly (128, 128)")
        # 策略网络与价值网络分离骨干，避免价值回归梯度与策略梯度在低维状态上互相拉扯
        self.actor_backbone = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.critic_backbone = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(128, action_dim)
        self.value_head = nn.Linear(128, 1)

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播：输入 ``(B, obs_dim)``，返回 ``(logits: (B, action_dim), values: (B,))``。"""

        actor_features = self.actor_backbone(observation)
        critic_features = self.critic_backbone(observation)
        return (
            self.policy_head(actor_features),
            self.value_head(critic_features).squeeze(-1),
        )


@dataclass(frozen=True)
class RolloutBatch:
    """一次 on-policy 轨迹采样整理好的 PPO 更新批次。"""

    observations: np.ndarray  # 形状 (N, obs_dim), float32
    actions: np.ndarray       # 形状 (N,), int64
    log_probs: np.ndarray     # 采样时的旧策略对数概率 log pi_old(a|s)，形状 (N,)
    advantages: np.ndarray    # GAE 优势估计 A_t，形状 (N,)
    returns: np.ndarray       # 价值回归目标 R_t = A_t + V(s_t)，形状 (N,)

    def __post_init__(self) -> None:
        count = len(self.actions)
        if count < 1:
            raise ValueError("PPO rollout batch must be non-empty")
        if self.observations.ndim != 2:
            raise ValueError("PPO observations must be rank-2")
        if self.observations.shape[0] != count:
            raise ValueError("PPO observation/action length mismatch")
        for name in ("log_probs", "advantages", "returns"):
            if np.asarray(getattr(self, name)).shape != (count,):
                raise ValueError(f"PPO {name} shape mismatch")


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """按时间逆序计算广义优势估计（GAE）与价值目标回报。

    递推公式（对每一步 ``t = N-1 .. 0``）：
        ``delta_t = r_t + gamma * (1 - done_t) * V(s_{t+1}) - V(s_t)``
        ``A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}``
        ``R_t     = A_t + V(s_t)``
    说明：终止（terminated）与时间截断（truncated）均通过 ``dones`` 截断跨回合引导。
    """

    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    if (
        rewards.ndim != 1
        or values.shape != rewards.shape
        or dones.shape != rewards.shape
    ):
        raise ValueError("PPO GAE arrays must be aligned rank-1 arrays")
    if len(rewards) < 1:
        raise ValueError("PPO GAE requires at least one transition")
    if not (0.0 <= gamma <= 1.0 and 0.0 <= gae_lambda <= 1.0):
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_advantage = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        next_nonterminal = 1.0 - float(dones[index])
        next_state_value = (
            float(next_value)
            if index == len(rewards) - 1
            else float(values[index + 1])
        )
        delta = (
            float(rewards[index])
            + float(gamma) * next_state_value * next_nonterminal
            - float(values[index])
        )
        last_advantage = (
            delta
            + float(gamma)
            * float(gae_lambda)
            * next_nonterminal
            * last_advantage
        )
        advantages[index] = last_advantage

    returns = advantages + values
    return advantages, returns.astype(np.float32, copy=False)


class PPOAgent:
    """离散动作 PPO 智能体（含采样、价值评估、多轮小批量截断更新及 checkpoint 审计）。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        """构建共享骨干 Actor-Critic 网络与 Adam 优化器。"""

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = config
        self.device = device
        self.model = ActorCritic(
            self.observation_dim,
            self.action_dim,
            config.hidden_sizes,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

    def _tensor_observation(self, observation: np.ndarray) -> torch.Tensor:
        """将一维观测向量校验并转为 ``(1, obs_dim)`` float32 张量。"""

        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError("PPO observation dimension mismatch")
        return torch.from_numpy(array).to(self.device).unsqueeze(0)

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """根据当前观测输出 ``(action, log_prob, value)``。

        - ``deterministic=True``（验证/测试）：取最大 logit 对应的确定性动作；
        - ``deterministic=False``（训练采样）：按 softmax 概率用独立 ``rng`` 采样。
        """

        with torch.no_grad():
            logits, value = self.model(self._tensor_observation(observation))
            log_probabilities = torch.log_softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(logits, dim=-1).item())
            else:
                probabilities = (
                    torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                )
                action = int(rng.choice(self.action_dim, p=probabilities))
            log_probability = float(log_probabilities[0, action].item())
        return action, log_probability, float(value.item())

    def value(self, observation: np.ndarray) -> float:
        """仅前向估计状态价值 ``V(s)``，用于 rollout 末尾的 GAE 引导值。"""

        with torch.no_grad():
            _logits, value = self.model(self._tensor_observation(observation))
        return float(value.item())

    def anneal_learning_rate(
        self, progress: float, *, min_ratio: float = 0.5
    ) -> float:
        """按训练进度 ``[0, 1]`` 线性衰减 Adam 学习率，抑制中后期策略在最优解附近震荡。"""

        lr = linear_lr_schedule(
            self.config.learning_rate, progress, min_ratio=min_ratio
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def update(
        self,
        batch: RolloutBatch,
        minibatch_rng: np.random.Generator,
    ) -> dict[str, float]:
        """对整批轨迹执行 ``update_epochs`` 轮随机小批量 PPO-Clip 优化，返回平均诊断指标。"""

        observations = torch.as_tensor(
            batch.observations, dtype=torch.float32, device=self.device
        )  # (N, obs_dim)
        actions = torch.as_tensor(
            batch.actions, dtype=torch.int64, device=self.device
        )  # (N,)
        old_log_probs = torch.as_tensor(
            batch.log_probs, dtype=torch.float32, device=self.device
        )  # (N,)
        advantages = torch.as_tensor(
            batch.advantages, dtype=torch.float32, device=self.device
        )  # (N,)
        returns = torch.as_tensor(
            batch.returns, dtype=torch.float32, device=self.device
        )  # (N,)

        # 整批优势标准化，稳定不同回合尺度下的梯度幅值
        if self.config.normalize_advantage and len(batch.actions) > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approximate_kls: list[float] = []
        clip_fractions: list[float] = []
        total_losses: list[float] = []
        count = len(batch.actions)

        for _epoch in range(self.config.update_epochs):
            permutation = minibatch_rng.permutation(count)
            for start in range(0, count, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                mb = torch.as_tensor(indices, dtype=torch.int64, device=self.device)

                # 1. 计算新策略对数概率与重要性采样比率 r_t(θ) = exp(log π_new - log π_old)
                logits, values = self.model(observations[mb])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[mb])
                entropy = distribution.entropy().mean()
                log_ratio = new_log_probs - old_log_probs[mb]
                ratio = log_ratio.exp()

                # 2. 计算 PPO-Clip 截断策略损失、价值 MSE 损失及联合目标
                mb_advantages = advantages[mb]
                unclipped = -mb_advantages * ratio
                clipped = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                )
                policy_loss = torch.maximum(unclipped, clipped).mean()
                value_loss = 0.5 * torch.mean((values - returns[mb]) ** 2)
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                # 3. 反向传播、梯度裁剪并更新参数
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                # 4. 记录近似 KL 散度与截断比例，检查是否存在 NaN/Inf
                with torch.no_grad():
                    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.config.clip_coef)
                        .float()
                        .mean()
                    )
                metrics = (
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approximate_kl,
                    clip_fraction,
                )
                if not all(torch.isfinite(value) for value in metrics):
                    raise FloatingPointError("non-finite PPO optimization result")
                total_losses.append(float(loss.item()))
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                approximate_kls.append(float(approximate_kl.item()))
                clip_fractions.append(float(clip_fraction.item()))

        return {
            "loss": float(np.mean(total_losses)),
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approximate_kls)),
            "clip_fraction": float(np.mean(clip_fractions)),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        global_step: int,
        algorithm_seed: int,
        experiment_config_sha256: str,
        frozen_environment_commit: str,
        validation_mean_return: float,
        validation_success_rate: float,
    ) -> None:
        """保存 PPO 模型参数、优化器状态以及种子/协议/验证表现等完整溯源字段。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": int(global_step),
                "algorithm_seed": int(algorithm_seed),
                "experiment_config_sha256": str(experiment_config_sha256),
                "frozen_environment_commit": str(frozen_environment_commit),
                "ppo_config": asdict(self.config),
                "observation_dim": self.observation_dim,
                "action_dim": self.action_dim,
                "validation_mean_return": float(validation_mean_return),
                "validation_success_rate": float(validation_success_rate),
            },
            destination,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        observation_dim: int,
        action_dim: int,
        config: PPOConfig,
        algorithm_seed: int,
        experiment_config_sha256: str,
        frozen_environment_commit: str,
        device: torch.device,
    ) -> tuple["PPOAgent", Mapping[str, Any]]:
        """加载 PPO checkpoint 并逐项核验维度、超参数配置、随机种子与协议哈希。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if int(payload["observation_dim"]) != observation_dim:
            raise ValueError("PPO checkpoint observation dimension mismatch")
        if int(payload["action_dim"]) != action_dim:
            raise ValueError("PPO checkpoint action dimension mismatch")
        if int(payload["algorithm_seed"]) != int(algorithm_seed):
            raise ValueError("PPO checkpoint algorithm seed mismatch")
        if payload["experiment_config_sha256"] != experiment_config_sha256:
            raise ValueError("PPO checkpoint experiment config hash mismatch")
        if payload["frozen_environment_commit"] != frozen_environment_commit:
            raise ValueError("PPO checkpoint frozen environment mismatch")
        expected_config = asdict(config)
        checkpoint_config = dict(payload["ppo_config"])
        checkpoint_config["hidden_sizes"] = tuple(checkpoint_config["hidden_sizes"])
        if checkpoint_config != expected_config:
            raise ValueError("PPO checkpoint configuration mismatch")
        agent = cls(observation_dim, action_dim, config, device)
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload

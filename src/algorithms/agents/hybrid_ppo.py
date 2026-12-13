"""扁平混合动作空间 PPO（Flat Hybrid-PPO，论文第4/5章离散模式 + 连续强度联合决策）。

策略概率分解公式：
    ``pi(pattern, intensity | s) = pi_d(pattern | s) * pi_c(intensity | pattern, s)``
其中：
- 离散分支 ``pi_d`` 为 Categorical 分布，在 ``{NO_JAM, 压制, 欺骗, 复合}`` 中选择干扰样式；
- 连续分支 ``pi_c`` 为条件 Beta 分布，为每种非 ``NO_JAM`` 干扰样式输出归一化连续强度
  ``intensity in (0, 1)``；当选择 ``NO_JAM``（``pattern == 0``）时无连续参数，仅计入离散对数概率；
- PPO 截断代理目标直接作用在两个分支的联合对数概率 ``log pi_d + I(pattern > 0) * log pi_c`` 上。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical
from torch.nn import functional as F

from algorithms.common.config import linear_lr_schedule, load_protocol_section
from algorithms.common.paths import protocol_path
from algorithms.common.reporting import file_sha256

DEFAULT_HYBRID_PPO_CONFIG_PATH = protocol_path("hybrid_ppo.yaml")


@dataclass(frozen=True)
class HybridPPOConfig:
    """Flat Hybrid-PPO 超参数配置（对应 ``protocols/hybrid_ppo.yaml``）。"""

    hidden_sizes: tuple[int, int]   # 共享骨干隐层宽度（冻结为 (128, 128)）
    total_steps: int                # 总环境交互步数
    rollout_steps: int              # 每次采样轨迹长度
    learning_rate: float            # Adam 学习率
    gamma: float                    # 折扣因子 γ
    gae_lambda: float               # GAE 系数 λ
    clip_coef: float                # PPO 截断阈值 ε
    update_epochs: int              # 每批更新轮数
    minibatch_size: int             # 小批量大小
    entropy_coef: float             # 联合策略熵正则权重
    value_coef: float               # 价值损失权重
    max_grad_norm: float            # 梯度范数裁剪上限
    normalize_advantage: bool       # 是否对优势做标准化
    evaluation_interval: int        # 验证间隔步数
    validation_episodes: int        # 验证回合数
    beta_min_concentration: float   # Beta 分布浓度参数下界（>=1 保证单峰/凹性）
    intensity_epsilon: float        # 连续强度裁剪边距，避免 Beta 在 0/1 边界对数发散


EXPECTED_HYBRID_PPO_VALUES: Mapping[str, object] = {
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
    "beta_min_concentration": 1.0,
    "intensity_epsilon": 1e-4,
}


def load_hybrid_ppo_config(path: str | Path | None = None) -> HybridPPOConfig:
    """加载并严格校验 ``protocols/hybrid_ppo.yaml`` 冻结超参数协议。"""

    source = Path(path) if path is not None else DEFAULT_HYBRID_PPO_CONFIG_PATH
    values = load_protocol_section(
        source,
        section="hybrid_ppo",
        expected_version="hybrid_ppo_v0.1",
        expected_values=EXPECTED_HYBRID_PPO_VALUES,
        label="Hybrid-PPO",
    )
    return HybridPPOConfig(**values)  # type: ignore[arg-type]


def hybrid_ppo_config_sha256(path: str | Path | None = None) -> str:
    """计算 Hybrid-PPO YAML 协议文件的 SHA-256 摘要。"""

    return file_sha256(Path(path) if path is not None else DEFAULT_HYBRID_PPO_CONFIG_PATH)


class HybridActorCritic(nn.Module):
    """独立骨干 Actor-Critic 网络：Actor 骨干驱动离散样式与 Beta 强度头，Critic 骨干独立估计状态价值。"""

    def __init__(
        self,
        observation_dim: int,
        pattern_dim: int,
        *,
        hidden_sizes: tuple[int, int] = (128, 128),
        beta_min_concentration: float = 1.0,
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or pattern_dim < 2:
            raise ValueError("Hybrid-PPO dimensions must be positive with >=2 patterns")
        if tuple(hidden_sizes) != (128, 128):
            raise ValueError("Hybrid-PPO hidden sizes must be exactly (128, 128)")
        if beta_min_concentration <= 0.0:
            raise ValueError("beta_min_concentration must be positive")
        self.observation_dim = int(observation_dim)
        self.pattern_dim = int(pattern_dim)
        self.beta_min_concentration = float(beta_min_concentration)
        # 策略网络与价值网络分离骨干，减少混合动作梯度与价值回归梯度的耦合震荡
        self.actor_backbone = nn.Sequential(
            nn.Linear(self.observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.critic_backbone = nn.Sequential(
            nn.Linear(self.observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        # 离散样式 logits 维度为 pattern_dim（索引 0 为 NO_JAM）
        self.pattern_head = nn.Linear(128, self.pattern_dim)
        # 仅为 pattern_dim - 1 种激活干扰样式各输出一组 Beta 浓度参数 (alpha, beta)
        self.alpha_head = nn.Linear(128, self.pattern_dim - 1)
        self.beta_head = nn.Linear(128, self.pattern_dim - 1)
        self.value_head = nn.Linear(128, 1)

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播：输入 ``(B, obs_dim)``，返回 ``(pattern_logits, alpha, beta, value)``。

        输出形状：
        - ``pattern_logits``: ``(B, pattern_dim)``
        - ``alpha``, ``beta``: ``(B, pattern_dim - 1)``，经 ``softplus + beta_min`` 保证严格正定
        - ``value``: ``(B,)``
        """

        actor_features = self.actor_backbone(observation)
        critic_features = self.critic_backbone(observation)
        pattern_logits = self.pattern_head(actor_features)
        alpha = F.softplus(self.alpha_head(actor_features)) + self.beta_min_concentration
        beta = F.softplus(self.beta_head(actor_features)) + self.beta_min_concentration
        value = self.value_head(critic_features).squeeze(-1)
        return pattern_logits, alpha, beta, value


@dataclass(frozen=True)
class HybridRolloutBatch:
    """扁平混合动作 PPO 的一次 on-policy 轨迹批次。"""

    observations: np.ndarray  # (N, obs_dim)
    patterns: np.ndarray      # (N,) 离散干扰样式索引（0=NO_JAM）
    intensities: np.ndarray   # (N,) 归一化连续强度（NO_JAM 时为 0.0）
    log_probs: np.ndarray     # (N,) 采样时的联合对数概率
    advantages: np.ndarray    # (N,) GAE 优势
    returns: np.ndarray       # (N,) 价值目标回报

    def __post_init__(self) -> None:
        count = len(self.patterns)
        if count < 1:
            raise ValueError("Hybrid-PPO rollout batch must be non-empty")
        if self.observations.ndim != 2 or self.observations.shape[0] != count:
            raise ValueError("Hybrid-PPO observation/pattern length mismatch")
        for name in ("intensities", "log_probs", "advantages", "returns"):
            if np.asarray(getattr(self, name)).shape != (count,):
                raise ValueError(f"Hybrid-PPO {name} shape mismatch")


class HybridPPOAgent:
    """扁平混合动作 PPO 智能体：联合对数概率截断优化 + 条件期望熵正则。"""

    def __init__(
        self,
        observation_dim: int,
        pattern_dim: int,
        config: HybridPPOConfig,
        device: torch.device,
    ) -> None:
        """构建混合动作 Actor-Critic 网络与 Adam 优化器。"""

        self.observation_dim = int(observation_dim)
        self.pattern_dim = int(pattern_dim)
        self.config = config
        self.device = device
        self.model = HybridActorCritic(
            self.observation_dim,
            self.pattern_dim,
            hidden_sizes=config.hidden_sizes,
            beta_min_concentration=config.beta_min_concentration,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

    def _tensor_observation(self, observation: np.ndarray) -> torch.Tensor:
        """将单步观测向量转为 ``(1, obs_dim)`` float32 张量。"""

        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError("Hybrid-PPO observation dimension mismatch")
        return torch.from_numpy(array).to(self.device).unsqueeze(0)

    def _bounded_intensity(self, value: float) -> float:
        """将连续强度裁剪到 ``[eps, 1 - eps]``，避免 Beta 密度在边界处溢出。"""

        epsilon = float(self.config.intensity_epsilon)
        return float(np.clip(value, epsilon, 1.0 - epsilon))

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float, float]:
        """根据观测输出 ``(pattern, intensity, joint_log_prob, value)``。

        - 评估模式（``deterministic=True``）：离散分支取 argmax，连续分支取 Beta 分布均值
          ``alpha / (alpha + beta)``；
        - 训练模式：分别按 Categorical 与 Beta 分布从独立 ``rng`` 采样。
        """

        with torch.no_grad():
            logits, alpha, beta, value = self.model(
                self._tensor_observation(observation)
            )
            log_pattern = torch.log_softmax(logits, dim=-1)
            if deterministic:
                pattern = int(torch.argmax(logits, dim=-1).item())
            else:
                probabilities = (
                    torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                )
                pattern = int(rng.choice(self.pattern_dim, p=probabilities))
            joint_log_probability = float(log_pattern[0, pattern].item())

            if pattern == 0:
                # NO_JAM 不发射干扰功率，连续分支不产生对数概率
                intensity = 0.0
            else:
                selected_alpha = float(alpha[0, pattern - 1].item())
                selected_beta = float(beta[0, pattern - 1].item())
                if deterministic:
                    intensity = selected_alpha / (selected_alpha + selected_beta)
                else:
                    intensity = float(rng.beta(selected_alpha, selected_beta))
                intensity = self._bounded_intensity(intensity)
                distribution = Beta(alpha[0, pattern - 1], beta[0, pattern - 1])
                intensity_tensor = torch.tensor(
                    intensity, dtype=torch.float32, device=self.device
                )
                joint_log_probability += float(
                    distribution.log_prob(intensity_tensor).item()
                )
        return pattern, intensity, joint_log_probability, float(value.item())

    def value(self, observation: np.ndarray) -> float:
        """前向估计状态价值 ``V(s)``，用于 rollout 末端 GAE 引导。"""

        with torch.no_grad():
            _logits, _alpha, _beta, value = self.model(
                self._tensor_observation(observation)
            )
        return float(value.item())

    def _update_minibatch(
        self,
        *,
        observations: torch.Tensor,
        patterns: torch.Tensor,
        intensities: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        mb: torch.Tensor,
        epsilon: float,
    ) -> tuple[float, float, float, float, float, float]:
        """对单个小批量执行一次联合混合动作 PPO-Clip 反向传播更新。"""

        logits, alpha, beta, values = self.model(observations[mb])
        pattern_distribution = Categorical(logits=logits)
        mb_patterns = patterns[mb]
        new_log_probs = pattern_distribution.log_prob(mb_patterns)

        # 1. 仅为选择主动干扰（pattern > 0）的样本叠加对应样式的 Beta 对数概率
        active = mb_patterns > 0
        if torch.any(active):
            active_rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
            active_columns = mb_patterns[active] - 1
            active_alpha = alpha[active_rows, active_columns]
            active_beta = beta[active_rows, active_columns]
            active_intensities = intensities[mb][active].clamp(
                epsilon, 1.0 - epsilon
            )
            continuous_distribution = Beta(active_alpha, active_beta)
            new_log_probs = new_log_probs.clone()
            new_log_probs[active] += continuous_distribution.log_prob(
                active_intensities
            )

        # 2. 按链式法则计算混合分布总熵：H(d, c) = H(d) + sum_{k>=1} P(d=k) * H(c | d=k)
        pattern_entropy = pattern_distribution.entropy()
        all_continuous_entropy = Beta(alpha, beta).entropy()
        pattern_probabilities = torch.softmax(logits, dim=-1)[:, 1:]
        expected_continuous_entropy = (
            pattern_probabilities * all_continuous_entropy
        ).sum(dim=-1)
        entropy = (pattern_entropy + expected_continuous_entropy).mean()

        # 3. 联合重要性比率截断损失 + 价值 MSE 损失 + 熵正则
        log_ratio = new_log_probs - old_log_probs[mb]
        ratio = log_ratio.exp()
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

        # 4. 梯度回传、范数裁剪并更新参数
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()

        with torch.no_grad():
            approximate_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = (
                (torch.abs(ratio - 1.0) > self.config.clip_coef).float().mean()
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
            raise FloatingPointError("non-finite Hybrid-PPO optimization result")
        return tuple(float(value.item()) for value in metrics)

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
        batch: HybridRolloutBatch,
        minibatch_rng: np.random.Generator,
    ) -> dict[str, float]:
        """对整批混合动作轨迹执行多轮小批量 PPO 优化并返回平均训练指标。"""

        observations = torch.as_tensor(
            batch.observations, dtype=torch.float32, device=self.device
        )
        patterns = torch.as_tensor(
            batch.patterns, dtype=torch.int64, device=self.device
        )
        intensities = torch.as_tensor(
            batch.intensities, dtype=torch.float32, device=self.device
        )
        old_log_probs = torch.as_tensor(
            batch.log_probs, dtype=torch.float32, device=self.device
        )
        advantages = torch.as_tensor(
            batch.advantages, dtype=torch.float32, device=self.device
        )
        returns = torch.as_tensor(
            batch.returns, dtype=torch.float32, device=self.device
        )
        if torch.any((patterns < 0) | (patterns >= self.pattern_dim)):
            raise ValueError("Hybrid-PPO pattern index outside configured range")
        if self.config.normalize_advantage and len(batch.patterns) > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        total_losses: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approximate_kls: list[float] = []
        clip_fractions: list[float] = []
        count = len(batch.patterns)
        epsilon = float(self.config.intensity_epsilon)

        for _epoch in range(self.config.update_epochs):
            permutation = minibatch_rng.permutation(count)
            for start in range(0, count, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                mb = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
                (
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approximate_kl,
                    clip_fraction,
                ) = self._update_minibatch(
                    observations=observations,
                    patterns=patterns,
                    intensities=intensities,
                    old_log_probs=old_log_probs,
                    advantages=advantages,
                    returns=returns,
                    mb=mb,
                    epsilon=epsilon,
                )
                total_losses.append(loss)
                policy_losses.append(policy_loss)
                value_losses.append(value_loss)
                entropies.append(entropy)
                approximate_kls.append(approximate_kl)
                clip_fractions.append(clip_fraction)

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
        """保存 Flat Hybrid-PPO 模型参数、优化器状态及协议溯源信息。"""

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
                "hybrid_ppo_config": asdict(self.config),
                "observation_dim": self.observation_dim,
                "pattern_dim": self.pattern_dim,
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
        pattern_dim: int,
        config: HybridPPOConfig,
        algorithm_seed: int,
        experiment_config_sha256: str,
        frozen_environment_commit: str,
        device: torch.device,
    ) -> tuple["HybridPPOAgent", Mapping[str, Any]]:
        """加载并严格校验 Flat Hybrid-PPO checkpoint 的维度、配置与协议哈希。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if int(payload["observation_dim"]) != int(observation_dim):
            raise ValueError("Hybrid-PPO checkpoint observation dimension mismatch")
        if int(payload["pattern_dim"]) != int(pattern_dim):
            raise ValueError("Hybrid-PPO checkpoint pattern dimension mismatch")
        if int(payload["algorithm_seed"]) != int(algorithm_seed):
            raise ValueError("Hybrid-PPO checkpoint algorithm seed mismatch")
        if payload["experiment_config_sha256"] != experiment_config_sha256:
            raise ValueError("Hybrid-PPO checkpoint experiment config hash mismatch")
        if payload["frozen_environment_commit"] != frozen_environment_commit:
            raise ValueError("Hybrid-PPO checkpoint frozen environment mismatch")
        expected_config = asdict(config)
        checkpoint_config = dict(payload["hybrid_ppo_config"])
        checkpoint_config["hidden_sizes"] = tuple(checkpoint_config["hidden_sizes"])
        if checkpoint_config != expected_config:
            raise ValueError("Hybrid-PPO checkpoint configuration mismatch")
        agent = cls(observation_dim, pattern_dim, config, device)
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload

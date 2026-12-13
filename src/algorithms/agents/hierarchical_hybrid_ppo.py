"""分层混合动作空间 PPO（Hierarchical Hybrid-PPO，论文第4/5章结构化三分支改进算法）。

将雷达干扰决策显式分解为三个条件层次分支：
1. ``gate``（干扰门控分支）：二分类决策 ``NO_JAM (0)`` vs ``JAM (1)``；
2. ``type``（干扰样式分支）：仅在 ``JAM`` 条件下，从压制/欺骗/复合 3 种主动样式中选择；
3. ``intensity``（连续强度分支）：仅在 ``JAM`` 条件下，由对应样式的 Beta 分布输出归一化功率强度。

相比扁平 Hybrid-PPO 的核心改进：
- 三个分支分别独立计算 PPO-Clip 比率与截断损失，``type`` 与 ``intensity`` 仅在 ``gate == 1`` 的
  激活样本上回传梯度，避免被大量 ``NO_JAM`` 样本稀释；
- 通过零权重先验初始化使训练初期的 ``P(JAM)=0.75`` 且三种主动样式各占 ``0.25``，与扁平基线
  保持公平的初始探索先验。
"""

from __future__ import annotations

import math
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

DEFAULT_HIERARCHICAL_HYBRID_PPO_CONFIG_PATH = protocol_path("hierarchical_ppo.yaml")

_METRIC_KEYS = (
    "loss",
    "policy_loss",
    "gate_policy_loss",
    "type_policy_loss",
    "intensity_policy_loss",
    "value_loss",
    "gate_entropy",
    "type_entropy",
    "intensity_entropy",
    "gate_approx_kl",
    "type_approx_kl",
    "intensity_approx_kl",
    "gate_clip_fraction",
    "type_clip_fraction",
    "intensity_clip_fraction",
    "active_fraction",
)


@dataclass(frozen=True)
class HierarchicalHybridPPOConfig:
    """Hierarchical Hybrid-PPO 超参数配置（对应 ``protocols/hierarchical_ppo.yaml``）。"""

    hidden_sizes: tuple[int, int]   # 共享骨干 MLP 隐层宽度（冻结为 (128, 128)）
    total_steps: int                # 总环境交互步数
    rollout_steps: int              # 每次采样轨迹长度
    learning_rate: float            # Adam 学习率
    gamma: float                    # 折扣因子 γ
    gae_lambda: float               # GAE 系数 λ
    clip_coef: float                # 三分支共用的 PPO 截断阈值 ε
    update_epochs: int              # 每批更新轮数
    minibatch_size: int             # 小批量大小
    gate_entropy_coef: float        # 门控分支熵正则系数
    type_entropy_coef: float        # 样式分支熵正则系数
    intensity_entropy_coef: float   # 连续强度分支熵正则系数
    value_coef: float               # 共享价值头 MSE 损失权重
    max_grad_norm: float            # 梯度范数裁剪上限
    normalize_advantage: bool       # 是否对整批优势做标准化
    evaluation_interval: int        # 验证间隔步数
    validation_episodes: int        # 验证回合数
    beta_min_concentration: float   # Beta 分布浓度下界（>= 1.0）
    intensity_epsilon: float        # 连续强度边界裁剪边距
    initial_jam_probability: float  # 门控头初始先验干扰概率（0.75 与扁平基线对齐）


EXPECTED_HIERARCHICAL_HYBRID_PPO_VALUES: Mapping[str, object] = {
    "hidden_sizes": [128, 128],
    "total_steps": 60_000,
    "rollout_steps": 1_024,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_coef": 0.20,
    "update_epochs": 10,
    "minibatch_size": 256,
    "gate_entropy_coef": 0.01,
    "type_entropy_coef": 0.01,
    "intensity_entropy_coef": 0.01,
    "value_coef": 0.50,
    "max_grad_norm": 0.50,
    "normalize_advantage": True,
    "evaluation_interval": 10_000,
    "validation_episodes": 50,
    "beta_min_concentration": 1.0,
    "intensity_epsilon": 1e-4,
    "initial_jam_probability": 0.75,
}


def load_hierarchical_hybrid_ppo_config(
    path: str | Path | None = None,
) -> HierarchicalHybridPPOConfig:
    """加载并严格校验 ``protocols/hierarchical_ppo.yaml`` 冻结超参数协议。"""

    source = (
        Path(path)
        if path is not None
        else DEFAULT_HIERARCHICAL_HYBRID_PPO_CONFIG_PATH
    )
    values = load_protocol_section(
        source,
        section="hierarchical_hybrid_ppo",
        expected_version="hierarchical_hybrid_ppo_v0.1",
        expected_values=EXPECTED_HIERARCHICAL_HYBRID_PPO_VALUES,
        label="Hierarchical Hybrid-PPO",
    )
    return HierarchicalHybridPPOConfig(**values)  # type: ignore[arg-type]


def hierarchical_hybrid_ppo_config_sha256(path: str | Path | None = None) -> str:
    """计算 Hierarchical Hybrid-PPO YAML 协议文件的 SHA-256 摘要。"""

    source = (
        Path(path)
        if path is not None
        else DEFAULT_HIERARCHICAL_HYBRID_PPO_CONFIG_PATH
    )
    return file_sha256(source)


class HierarchicalHybridActorCritic(nn.Module):
    """独立骨干分层混合动作网络：Actor 骨干驱动门控/样式/Beta 强度头，Critic 骨干独立估计价值。"""

    def __init__(
        self,
        observation_dim: int,
        type_dim: int,
        *,
        hidden_sizes: tuple[int, int] = (128, 128),
        beta_min_concentration: float = 1.0,
        initial_jam_probability: float = 0.75,
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or type_dim < 1:
            raise ValueError("Hierarchical Hybrid-PPO dimensions must be positive")
        if tuple(hidden_sizes) != (128, 128):
            raise ValueError(
                "Hierarchical Hybrid-PPO hidden sizes must be exactly (128, 128)"
            )
        if beta_min_concentration <= 0.0:
            raise ValueError("beta_min_concentration must be positive")
        if not 0.0 < initial_jam_probability < 1.0:
            raise ValueError("initial_jam_probability must be in (0, 1)")
        self.observation_dim = int(observation_dim)
        self.type_dim = int(type_dim)
        self.beta_min_concentration = float(beta_min_concentration)
        self.initial_jam_probability = float(initial_jam_probability)

        # 策略网络与价值网络分离骨干，避免三分支策略梯度与价值回归梯度相互拉扯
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
        self.gate_head = nn.Linear(128, 2)             # 输出 [NO_JAM, JAM] logits
        self.type_head = nn.Linear(128, self.type_dim)  # 输出 3 种主动干扰样式 logits
        self.alpha_head = nn.Linear(128, self.type_dim)
        self.beta_head = nn.Linear(128, self.type_dim)
        self.value_head = nn.Linear(128, 1)

        # 对齐扁平基线初始先验：权重清零、bias 设为 log(p/(1-p))，
        # 使训练开始前 P(NO_JAM)=0.25 且三种主动样式均匀各占 0.25，与状态无关。
        with torch.no_grad():
            self.gate_head.weight.zero_()
            self.gate_head.bias[0] = 0.0
            self.gate_head.bias[1] = math.log(
                self.initial_jam_probability / (1.0 - self.initial_jam_probability)
            )
            self.type_head.weight.zero_()
            self.type_head.bias.zero_()

    def forward(
        self, observation: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """前向传播：输入 ``(B, obs_dim)``，返回 ``(gate_logits, type_logits, alpha, beta, value)``。

        输出形状：
        - ``gate_logits``: ``(B, 2)``
        - ``type_logits``, ``alpha``, ``beta``: ``(B, type_dim)``
        - ``value``: ``(B,)``
        """

        actor_features = self.actor_backbone(observation)
        critic_features = self.critic_backbone(observation)
        gate_logits = self.gate_head(actor_features)
        type_logits = self.type_head(actor_features)
        alpha = F.softplus(self.alpha_head(actor_features)) + self.beta_min_concentration
        beta = F.softplus(self.beta_head(actor_features)) + self.beta_min_concentration
        value = self.value_head(critic_features).squeeze(-1)
        return gate_logits, type_logits, alpha, beta, value


@dataclass(frozen=True)
class HierarchicalHybridRolloutBatch:
    """分层三分支混合动作 PPO 的一次 on-policy 轨迹批次（分分支保存旧策略对数概率）。"""

    observations: np.ndarray         # (N, obs_dim)
    gates: np.ndarray                # (N,) 门控动作 0/1
    types: np.ndarray                # (N,) 主动干扰样式 0..type_dim-1（gate=0 时置 0）
    intensities: np.ndarray          # (N,) 连续干扰强度（gate=0 时置 0.0）
    gate_log_probs: np.ndarray       # (N,) 门控分支旧对数概率
    type_log_probs: np.ndarray       # (N,) 样式分支旧对数概率
    intensity_log_probs: np.ndarray  # (N,) 强度分支旧对数概率
    advantages: np.ndarray           # (N,) GAE 优势
    returns: np.ndarray              # (N,) 价值目标回报

    def __post_init__(self) -> None:
        count = len(self.gates)
        if count < 1:
            raise ValueError("Hierarchical Hybrid-PPO rollout batch must be non-empty")
        if self.observations.ndim != 2 or self.observations.shape[0] != count:
            raise ValueError(
                "Hierarchical Hybrid-PPO observation/gate length mismatch"
            )
        for name in (
            "types",
            "intensities",
            "gate_log_probs",
            "type_log_probs",
            "intensity_log_probs",
            "advantages",
            "returns",
        ):
            if np.asarray(getattr(self, name)).shape != (count,):
                raise ValueError(f"Hierarchical Hybrid-PPO {name} shape mismatch")


def _ppo_loss(
    *,
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算单个策略分支的 PPO-Clip 截断代理损失、近似 KL 散度与截断比例。"""

    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(
        ratio,
        1.0 - clip_coef,
        1.0 + clip_coef,
    )
    loss = torch.maximum(unclipped, clipped).mean()
    with torch.no_grad():
        approximate_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = (torch.abs(ratio - 1.0) > clip_coef).float().mean()
    return loss, approximate_kl, clip_fraction


class HierarchicalHybridPPOAgent:
    """三分支分层混合动作 PPO 智能体（独立分支截断目标 + 共享状态价值函数）。"""

    def __init__(
        self,
        observation_dim: int,
        pattern_dim: int,
        config: HierarchicalHybridPPOConfig,
        device: torch.device,
    ) -> None:
        """构建分层三分支 Actor-Critic 网络与 Adam 优化器。"""

        if pattern_dim < 2:
            raise ValueError("pattern_dim must include NO_JAM and at least one JAM type")
        self.observation_dim = int(observation_dim)
        self.pattern_dim = int(pattern_dim)
        self.type_dim = self.pattern_dim - 1
        self.config = config
        self.device = device
        self.model = HierarchicalHybridActorCritic(
            self.observation_dim,
            self.type_dim,
            hidden_sizes=config.hidden_sizes,
            beta_min_concentration=config.beta_min_concentration,
            initial_jam_probability=config.initial_jam_probability,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

    def _tensor_observation(self, observation: np.ndarray) -> torch.Tensor:
        """将单步一维观测转为 ``(1, obs_dim)`` float32 张量。"""

        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError("Hierarchical Hybrid-PPO observation dimension mismatch")
        return torch.from_numpy(array).to(self.device).unsqueeze(0)

    def _bounded_intensity(self, value: float) -> float:
        """将连续强度裁剪到 ``[eps, 1 - eps]``，避免 Beta 密度在边界处发散。"""

        epsilon = float(self.config.intensity_epsilon)
        return float(np.clip(value, epsilon, 1.0 - epsilon))

    def act(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float, float, float, float]:
        """按 gate -> type -> intensity 层次顺序决策，返回 6 元组。

        返回：``(pattern, intensity, gate_log_prob, type_log_prob, intensity_log_prob, value)``。
        """

        with torch.no_grad():
            gate_logits, type_logits, alpha, beta, value = self.model(
                self._tensor_observation(observation)
            )

            # 第 1 层：门控分支决定是否发射干扰（0=NO_JAM, 1=JAM）
            gate_distribution = Categorical(logits=gate_logits)
            if deterministic:
                gate = int(torch.argmax(gate_logits, dim=-1).item())
            else:
                gate_probabilities = (
                    torch.softmax(gate_logits, dim=-1).squeeze(0).cpu().numpy()
                )
                gate = int(rng.choice(2, p=gate_probabilities))
            gate_tensor = torch.tensor(gate, dtype=torch.int64, device=self.device)
            gate_log_probability = float(
                gate_distribution.log_prob(gate_tensor.unsqueeze(0)).item()
            )

            type_log_probability = 0.0
            intensity_log_probability = 0.0
            if gate == 0:
                pattern = 0
                intensity = 0.0
            else:
                # 第 2 层：主动干扰样式分支（压制/欺骗/复合）
                type_distribution = Categorical(logits=type_logits)
                if deterministic:
                    active_type = int(torch.argmax(type_logits, dim=-1).item())
                else:
                    type_probabilities = (
                        torch.softmax(type_logits, dim=-1).squeeze(0).cpu().numpy()
                    )
                    active_type = int(
                        rng.choice(self.type_dim, p=type_probabilities)
                    )
                type_tensor = torch.tensor(
                    active_type, dtype=torch.int64, device=self.device
                )
                type_log_probability = float(
                    type_distribution.log_prob(type_tensor.unsqueeze(0)).item()
                )

                # 第 3 层：条件 Beta 连续强度分支
                selected_alpha = float(alpha[0, active_type].item())
                selected_beta = float(beta[0, active_type].item())
                if deterministic:
                    intensity = selected_alpha / (selected_alpha + selected_beta)
                else:
                    intensity = float(rng.beta(selected_alpha, selected_beta))
                intensity = self._bounded_intensity(intensity)
                intensity_distribution = Beta(
                    alpha[0, active_type], beta[0, active_type]
                )
                intensity_tensor = torch.tensor(
                    intensity, dtype=torch.float32, device=self.device
                )
                intensity_log_probability = float(
                    intensity_distribution.log_prob(intensity_tensor).item()
                )
                # 映射回环境动作编号（1..pattern_dim-1）
                pattern = active_type + 1

        return (
            int(pattern),
            float(intensity),
            gate_log_probability,
            type_log_probability,
            intensity_log_probability,
            float(value.item()),
        )

    def value(self, observation: np.ndarray) -> float:
        """前向估计状态价值 ``V(s)``，用于 rollout 末尾 GAE 引导。"""

        with torch.no_grad():
            _gate, _type, _alpha, _beta, value = self.model(
                self._tensor_observation(observation)
            )
        return float(value.item())

    def _update_minibatch(
        self,
        *,
        observations: torch.Tensor,
        gates: torch.Tensor,
        types: torch.Tensor,
        intensities: torch.Tensor,
        old_gate_log_probs: torch.Tensor,
        old_type_log_probs: torch.Tensor,
        old_intensity_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        mb: torch.Tensor,
        epsilon: float,
    ) -> dict[str, float]:
        """对单个小批量分别计算 gate/type/intensity 三分支截断损失并执行一次梯度步。"""

        gate_logits, type_logits, alpha, beta, values = self.model(observations[mb])
        mb_gates = gates[mb]
        mb_advantages = advantages[mb]

        # 1. 门控分支在全部小批量样本上计算 PPO-Clip 损失与熵
        gate_distribution = Categorical(logits=gate_logits)
        new_gate_log_probs = gate_distribution.log_prob(mb_gates)
        gate_policy_loss, gate_approx_kl, gate_clip_fraction = _ppo_loss(
            new_log_probs=new_gate_log_probs,
            old_log_probs=old_gate_log_probs[mb],
            advantages=mb_advantages,
            clip_coef=self.config.clip_coef,
        )
        gate_entropy = gate_distribution.entropy().mean()

        # 2. 样式分支与强度分支仅在主动干扰样本（gate == 1）上计算损失，避免梯度稀释
        active = mb_gates == 1
        active_fraction = active.float().mean()
        zero = gate_policy_loss.new_zeros(())
        type_policy_loss = zero
        intensity_policy_loss = zero
        type_entropy = zero
        intensity_entropy = zero
        type_approx_kl = zero
        intensity_approx_kl = zero
        type_clip_fraction = zero
        intensity_clip_fraction = zero

        if torch.any(active):
            active_rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
            active_types = types[mb][active]
            active_advantages = mb_advantages[active]
            # 对主动干扰子集单独重标准化优势，消除子集均值漂移给 type/intensity 两分支同时引入的假偏置尖峰
            if self.config.normalize_advantage and active_advantages.numel() > 1:
                active_advantages = (
                    active_advantages - active_advantages.mean()
                ) / (active_advantages.std(unbiased=False) + 1e-8)

            type_distribution = Categorical(logits=type_logits[active])
            new_type_log_probs = type_distribution.log_prob(active_types)
            type_policy_loss, type_approx_kl, type_clip_fraction = _ppo_loss(
                new_log_probs=new_type_log_probs,
                old_log_probs=old_type_log_probs[mb][active],
                advantages=active_advantages,
                clip_coef=self.config.clip_coef,
            )
            type_entropy = type_distribution.entropy().mean()

            selected_alpha = alpha[active_rows, active_types]
            selected_beta = beta[active_rows, active_types]
            active_intensities = intensities[mb][active].clamp(
                epsilon, 1.0 - epsilon
            )
            intensity_distribution = Beta(selected_alpha, selected_beta)
            new_intensity_log_probs = intensity_distribution.log_prob(
                active_intensities
            )
            (
                intensity_policy_loss,
                intensity_approx_kl,
                intensity_clip_fraction,
            ) = _ppo_loss(
                new_log_probs=new_intensity_log_probs,
                old_log_probs=old_intensity_log_probs[mb][active],
                advantages=active_advantages,
                clip_coef=self.config.clip_coef,
            )
            intensity_entropy = intensity_distribution.entropy().mean()

        # 3. 汇总三分支策略损失、共享价值损失与各分支独立熵正则项
        policy_loss = gate_policy_loss + type_policy_loss + intensity_policy_loss
        value_loss = 0.5 * torch.mean((values - returns[mb]) ** 2)
        loss = (
            policy_loss
            + self.config.value_coef * value_loss
            - self.config.gate_entropy_coef * gate_entropy
            - self.config.type_entropy_coef * type_entropy
            - self.config.intensity_entropy_coef * intensity_entropy
        )

        # 4. 反向传播、梯度裁剪并更新参数
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()

        tensors = {
            "loss": loss,
            "policy_loss": policy_loss,
            "gate_policy_loss": gate_policy_loss,
            "type_policy_loss": type_policy_loss,
            "intensity_policy_loss": intensity_policy_loss,
            "value_loss": value_loss,
            "gate_entropy": gate_entropy,
            "type_entropy": type_entropy,
            "intensity_entropy": intensity_entropy,
            "gate_approx_kl": gate_approx_kl,
            "type_approx_kl": type_approx_kl,
            "intensity_approx_kl": intensity_approx_kl,
            "gate_clip_fraction": gate_clip_fraction,
            "type_clip_fraction": type_clip_fraction,
            "intensity_clip_fraction": intensity_clip_fraction,
            "active_fraction": active_fraction,
        }
        if not all(torch.isfinite(value) for value in tensors.values()):
            raise FloatingPointError(
                "non-finite Hierarchical Hybrid-PPO optimization result"
            )
        return {key: float(value.item()) for key, value in tensors.items()}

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
        batch: HierarchicalHybridRolloutBatch,
        minibatch_rng: np.random.Generator,
    ) -> dict[str, float]:
        """对整批轨迹执行多轮分层三分支小批量 PPO 更新并返回全量分支诊断指标均值。"""

        observations = torch.as_tensor(
            batch.observations, dtype=torch.float32, device=self.device
        )
        gates = torch.as_tensor(batch.gates, dtype=torch.int64, device=self.device)
        types = torch.as_tensor(batch.types, dtype=torch.int64, device=self.device)
        intensities = torch.as_tensor(
            batch.intensities, dtype=torch.float32, device=self.device
        )
        old_gate_log_probs = torch.as_tensor(
            batch.gate_log_probs, dtype=torch.float32, device=self.device
        )
        old_type_log_probs = torch.as_tensor(
            batch.type_log_probs, dtype=torch.float32, device=self.device
        )
        old_intensity_log_probs = torch.as_tensor(
            batch.intensity_log_probs, dtype=torch.float32, device=self.device
        )
        advantages = torch.as_tensor(
            batch.advantages, dtype=torch.float32, device=self.device
        )
        returns = torch.as_tensor(
            batch.returns, dtype=torch.float32, device=self.device
        )

        if torch.any((gates < 0) | (gates > 1)):
            raise ValueError("Hierarchical Hybrid-PPO gate index outside {0, 1}")
        active_all = gates == 1
        if torch.any((types[active_all] < 0) | (types[active_all] >= self.type_dim)):
            raise ValueError(
                "Hierarchical Hybrid-PPO type index outside configured range"
            )
        if self.config.normalize_advantage and len(batch.gates) > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        metric_lists: dict[str, list[float]] = {key: [] for key in _METRIC_KEYS}
        count = len(batch.gates)
        epsilon = float(self.config.intensity_epsilon)

        for _epoch in range(self.config.update_epochs):
            permutation = minibatch_rng.permutation(count)
            for start in range(0, count, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                mb = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
                step_metrics = self._update_minibatch(
                    observations=observations,
                    gates=gates,
                    types=types,
                    intensities=intensities,
                    old_gate_log_probs=old_gate_log_probs,
                    old_type_log_probs=old_type_log_probs,
                    old_intensity_log_probs=old_intensity_log_probs,
                    advantages=advantages,
                    returns=returns,
                    mb=mb,
                    epsilon=epsilon,
                )
                for key, value in step_metrics.items():
                    metric_lists[key].append(value)

        return {key: float(np.mean(values)) for key, values in metric_lists.items()}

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
        validation_jam_fraction: float,
    ) -> None:
        """保存分层混合动作 PPO 权重、优化器状态与完整架构/协议审计元数据。"""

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
                "hierarchical_hybrid_ppo_config": asdict(self.config),
                "observation_dim": self.observation_dim,
                "pattern_dim": self.pattern_dim,
                "architecture": "gate_type_intensity_shared_critic_v0.1",
                "validation_mean_return": float(validation_mean_return),
                "validation_success_rate": float(validation_success_rate),
                "validation_jam_fraction": float(validation_jam_fraction),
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
        config: HierarchicalHybridPPOConfig,
        algorithm_seed: int,
        experiment_config_sha256: str,
        frozen_environment_commit: str,
        device: torch.device,
    ) -> tuple["HierarchicalHybridPPOAgent", Mapping[str, object]]:
        """加载并严格校验分层混合动作 PPO checkpoint 的字段结构、架构标识与协议哈希。"""

        source = Path(path)
        payload = torch.load(source, map_location=device, weights_only=False)
        required = {
            "model_state_dict",
            "optimizer_state_dict",
            "global_step",
            "algorithm_seed",
            "experiment_config_sha256",
            "frozen_environment_commit",
            "hierarchical_hybrid_ppo_config",
            "observation_dim",
            "pattern_dim",
            "architecture",
            "validation_mean_return",
            "validation_success_rate",
            "validation_jam_fraction",
        }
        if set(payload) != required:
            raise ValueError("unexpected Hierarchical Hybrid-PPO checkpoint schema")
        if int(payload["algorithm_seed"]) != int(algorithm_seed):
            raise ValueError("Hierarchical Hybrid-PPO algorithm seed mismatch")
        if str(payload["experiment_config_sha256"]) != str(experiment_config_sha256):
            raise ValueError("Hierarchical Hybrid-PPO experiment config hash mismatch")
        if str(payload["frozen_environment_commit"]) != str(
            frozen_environment_commit
        ):
            raise ValueError("Hierarchical Hybrid-PPO frozen environment mismatch")
        if int(payload["observation_dim"]) != int(observation_dim):
            raise ValueError("Hierarchical Hybrid-PPO observation dimension mismatch")
        if int(payload["pattern_dim"]) != int(pattern_dim):
            raise ValueError("Hierarchical Hybrid-PPO pattern dimension mismatch")
        if payload["hierarchical_hybrid_ppo_config"] != asdict(config):
            raise ValueError("Hierarchical Hybrid-PPO config mismatch")
        if payload["architecture"] != "gate_type_intensity_shared_critic_v0.1":
            raise ValueError("unexpected Hierarchical Hybrid-PPO architecture")

        agent = cls(observation_dim, pattern_dim, config, device)
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        metadata = {
            key: payload[key]
            for key in (
                "global_step",
                "algorithm_seed",
                "experiment_config_sha256",
                "frozen_environment_commit",
                "architecture",
                "validation_mean_return",
                "validation_success_rate",
                "validation_jam_fraction",
            )
        }
        return agent, metadata

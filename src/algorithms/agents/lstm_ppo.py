"""循环记忆型 LSTM-PPO 核心算法（论文第5章 POMDP 时序记忆基线，亦支持 MDP 对比）。

设计要点：
- 与前馈 MLP-PPO 一致，策略网络（Actor）与价值网络（Critic）采用完全独立的编码与循环骨干
  （各自为 ``Linear(obs_dim, 128) + Tanh -> 1层 LSTM(128) -> Policy/Value Head``），
  防止价值回归梯度扰动策略的时序隐状态表达；
- 训练时将轨迹按定长 ``sequence_length=32`` 切片打包为 ``[T, S, ...]``，并在
  ``episode_starts`` 边界同步清零 Actor/Critic 隐藏状态 ``(h, c)``，通过 ``valid_mask`` 屏蔽末尾补齐步，
  防止跨回合记忆泄漏。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from algorithms.common.config import linear_lr_schedule, load_protocol_section
from algorithms.common.paths import protocol_path
from algorithms.common.reporting import file_sha256

DEFAULT_LSTM_PPO_CONFIG_PATH = protocol_path("lstm_ppo.yaml")


@dataclass(frozen=True)
class LSTMPPOConfig:
    """LSTM-PPO 超参数配置（对应 ``protocols/lstm_ppo.yaml``）。"""

    input_size: int          # LSTM 前置线性投影维度（冻结为 128）
    lstm_hidden_size: int    # LSTM 隐状态维度（冻结为 128）
    lstm_layers: int         # LSTM 层数（冻结为 1）
    sequence_length: int     # 截断反向传播序列长度 T（冻结为 32）
    total_steps: int         # 总训练环境步数
    rollout_steps: int       # 每次 rollout 步数
    learning_rate: float     # Adam 学习率
    gamma: float             # 折扣因子 γ
    gae_lambda: float        # GAE 系数 λ
    clip_coef: float         # PPO 截断阈值 ε
    update_epochs: int       # 更新轮数
    minibatch_size: int      # 小批量总步数（按 sequence_length 换算为序列数）
    entropy_coef: float      # 熵正则系数
    value_coef: float        # 价值损失权重
    max_grad_norm: float     # 梯度范数裁剪上限
    normalize_advantage: bool  # 是否对优势做标准化
    evaluation_interval: int  # 验证间隔步数
    validation_episodes: int  # 验证回合数


EXPECTED_LSTM_PPO_VALUES: Mapping[str, object] = {
    "input_size": 128,
    "lstm_hidden_size": 128,
    "lstm_layers": 1,
    "sequence_length": 32,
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


def load_lstm_ppo_config(path: str | Path | None = None) -> LSTMPPOConfig:
    """加载并严格校验 ``protocols/lstm_ppo.yaml`` 冻结超参数协议。"""

    source = Path(path) if path is not None else DEFAULT_LSTM_PPO_CONFIG_PATH
    values = load_protocol_section(
        source,
        section="lstm_ppo",
        expected_version="lstm_ppo_v0.1",
        expected_values=EXPECTED_LSTM_PPO_VALUES,
        label="LSTM-PPO",
    )
    return LSTMPPOConfig(**values)  # type: ignore[arg-type]


def lstm_ppo_config_sha256(path: str | Path | None = None) -> str:
    """计算 LSTM-PPO YAML 协议文件的 SHA-256 哈希摘要。"""

    return file_sha256(Path(path) if path is not None else DEFAULT_LSTM_PPO_CONFIG_PATH)


# 拼接后的双骨干 LSTM 隐状态元组：(h_t, c_t)，形状均为 (lstm_layers, batch_size, 2 * lstm_hidden_size)
# 前半维度 [..., :H] 为 Actor LSTM 状态，后半维度 [..., H:] 为 Critic LSTM 状态
RecurrentState = tuple[torch.Tensor, torch.Tensor]


class RecurrentActorCritic(nn.Module):
    """独立循环骨干 Actor-Critic 网络：Actor 与 Critic 各自拥有独立投影 + 单层 LSTM。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        input_size: int = 128,
        lstm_hidden_size: int = 128,
        lstm_layers: int = 1,
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("LSTM-PPO dimensions must be positive")
        if input_size != 128 or lstm_hidden_size != 128 or lstm_layers != 1:
            raise ValueError("LSTM-PPO recurrent architecture is frozen at 128/128/1")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.input_size = int(input_size)
        self.lstm_hidden_size = int(lstm_hidden_size)
        self.lstm_layers = int(lstm_layers)
        # 策略网络与价值网络采用各自独立的线性投影 + LSTM 骨干，避免价值回归梯度干扰策略记忆
        self.actor_projection = nn.Sequential(
            nn.Linear(self.observation_dim, self.input_size),
            nn.Tanh(),
        )
        self.actor_lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_layers,
        )
        self.critic_projection = nn.Sequential(
            nn.Linear(self.observation_dim, self.input_size),
            nn.Tanh(),
        )
        self.critic_lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_layers,
        )
        self.policy_head = nn.Linear(self.lstm_hidden_size, self.action_dim)
        self.value_head = nn.Linear(self.lstm_hidden_size, 1)

    def _split_state(
        self, state: RecurrentState, batch_size: int
    ) -> tuple[RecurrentState, RecurrentState]:
        """校验并拆分拼接后的隐状态为独立 Actor 与 Critic 隐状态元组。"""

        hidden, cell = state
        expected_shape = (
            self.lstm_layers,
            int(batch_size),
            2 * self.lstm_hidden_size,
        )
        if hidden.shape != expected_shape or cell.shape != expected_shape:
            raise ValueError("LSTM-PPO recurrent state shape mismatch")
        half = self.lstm_hidden_size
        actor_state = (hidden[..., :half].contiguous(), cell[..., :half].contiguous())
        critic_state = (hidden[..., half:].contiguous(), cell[..., half:].contiguous())
        return actor_state, critic_state

    @staticmethod
    def _merge_state(
        actor_state: RecurrentState, critic_state: RecurrentState
    ) -> RecurrentState:
        """将 Actor 与 Critic 的隐状态沿隐维拼接为统一的 ``RecurrentState``。"""

        return (
            torch.cat((actor_state[0], critic_state[0]), dim=-1),
            torch.cat((actor_state[1], critic_state[1]), dim=-1),
        )

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device,
    ) -> RecurrentState:
        """创建全零初始隐状态 ``(h_0, c_0)``，形状 ``(layers, B, 2 * H)``。"""

        if batch_size <= 0:
            raise ValueError("recurrent batch size must be positive")
        shape = (self.lstm_layers, int(batch_size), 2 * self.lstm_hidden_size)
        return (
            torch.zeros(shape, dtype=torch.float32, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
        )

    def step(
        self,
        observation: torch.Tensor,
        state: RecurrentState,
    ) -> tuple[torch.Tensor, torch.Tensor, RecurrentState]:
        """单步推理：输入 ``(B, obs_dim)`` 与当前 ``(h, c)``，返回 ``(logits, value, next_state)``。"""

        if observation.ndim != 2 or observation.shape[-1] != self.observation_dim:
            raise ValueError("LSTM-PPO step observation shape mismatch")
        actor_state, critic_state = self._split_state(state, observation.shape[0])
        # 扩展时间维为 (1, B, input_size) 供双路 nn.LSTM 各自推进隐状态
        actor_proj = self.actor_projection(observation).unsqueeze(0)
        critic_proj = self.critic_projection(observation).unsqueeze(0)
        actor_rec, next_actor_state = self.actor_lstm(actor_proj, actor_state)
        critic_rec, next_critic_state = self.critic_lstm(critic_proj, critic_state)
        return (
            self.policy_head(actor_rec.squeeze(0)),
            self.value_head(critic_rec.squeeze(0)).squeeze(-1),
            self._merge_state(next_actor_state, next_critic_state),
        )

    def forward_sequence(
        self,
        observations: torch.Tensor,
        initial_state: RecurrentState,
        episode_starts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, RecurrentState]:
        """按时间步展开处理序列 ``[T, B, obs_dim]``，并在 ``episode_starts`` 处同步清零双路隐状态。"""

        if observations.ndim != 3 or observations.shape[-1] != self.observation_dim:
            raise ValueError("LSTM-PPO sequence observation shape mismatch")
        time_steps, batch_size, _ = observations.shape
        if episode_starts.shape != (time_steps, batch_size):
            raise ValueError("LSTM-PPO episode-start mask shape mismatch")
        (actor_h, actor_c), (critic_h, critic_c) = self._split_state(
            initial_state, batch_size
        )

        actor_proj = self.actor_projection(observations)    # (T, B, input_size)
        critic_proj = self.critic_projection(observations)  # (T, B, input_size)
        actor_outputs: list[torch.Tensor] = []
        critic_outputs: list[torch.Tensor] = []
        for index in range(time_steps):
            # 若当前步为新回合首步（episode_starts=True），同步将 Actor/Critic 对应样本的 (h, c) 置零
            keep = (~episode_starts[index].bool()).to(actor_proj.dtype)
            keep = keep.view(1, batch_size, 1)
            actor_h = actor_h * keep
            actor_c = actor_c * keep
            critic_h = critic_h * keep
            critic_c = critic_c * keep
            actor_rec, (actor_h, actor_c) = self.actor_lstm(
                actor_proj[index : index + 1],
                (actor_h, actor_c),
            )
            critic_rec, (critic_h, critic_c) = self.critic_lstm(
                critic_proj[index : index + 1],
                (critic_h, critic_c),
            )
            actor_outputs.append(actor_rec)
            critic_outputs.append(critic_rec)
        actor_features = torch.cat(actor_outputs, dim=0)    # (T, B, H)
        critic_features = torch.cat(critic_outputs, dim=0)  # (T, B, H)
        return (
            self.policy_head(actor_features),               # (T, B, action_dim)
            self.value_head(critic_features).squeeze(-1),   # (T, B)
            self._merge_state((actor_h, actor_c), (critic_h, critic_c)),
        )


@dataclass(frozen=True)
class RecurrentRolloutBatch:
    """循环策略一次 rollout 采集的扁平轨迹数据（包含每步进入前的双路 LSTM 隐状态快照）。"""

    observations: np.ndarray    # (N, obs_dim)
    actions: np.ndarray         # (N,)
    log_probs: np.ndarray       # (N,)
    advantages: np.ndarray      # (N,)
    returns: np.ndarray         # (N,)
    episode_starts: np.ndarray  # (N,) 布尔/0-1 标记，表示该步是否为新回合第 1 步
    hidden_states: np.ndarray   # (N, 2 * H) 每步前向计算前的 Actor/Critic h 状态拼接
    cell_states: np.ndarray     # (N, 2 * H) 每步前向计算前的 Actor/Critic c 状态拼接

    def __post_init__(self) -> None:
        count = len(self.actions)
        if count < 1:
            raise ValueError("LSTM-PPO rollout batch must be non-empty")
        if self.observations.ndim != 2 or self.observations.shape[0] != count:
            raise ValueError("LSTM-PPO observation/action length mismatch")
        for name in (
            "log_probs",
            "advantages",
            "returns",
            "episode_starts",
        ):
            if np.asarray(getattr(self, name)).shape != (count,):
                raise ValueError(f"LSTM-PPO {name} shape mismatch")
        if self.hidden_states.ndim != 2 or self.hidden_states.shape[0] != count:
            raise ValueError("LSTM-PPO hidden-state shape mismatch")
        if self.cell_states.shape != self.hidden_states.shape:
            raise ValueError("LSTM-PPO cell-state shape mismatch")


@dataclass(frozen=True)
class _PackedSequences:
    """按定长 ``T = sequence_length`` 切分并右侧补零打包后的序列张量集合 ``(T, S, ...)``。"""

    observations: np.ndarray    # (T, S, obs_dim)
    actions: np.ndarray         # (T, S)
    log_probs: np.ndarray       # (T, S)
    advantages: np.ndarray      # (T, S)
    returns: np.ndarray         # (T, S)
    episode_starts: np.ndarray  # (T, S)
    valid_mask: np.ndarray      # (T, S) 有效步掩码（尾部不足 T 的填充位为 False）
    initial_hidden: np.ndarray  # (S, H) 每段序列首步的初始 h
    initial_cell: np.ndarray    # (S, H) 每段序列首步的初始 c

    @property
    def sequence_count(self) -> int:
        """返回打包后的序列总条数 ``S``。"""

        return int(self.observations.shape[1])


def _pack_sequences(
    batch: RecurrentRolloutBatch,
    *,
    sequence_length: int,
    advantages: np.ndarray,
) -> _PackedSequences:
    """将连续的 ``N`` 步轨迹按步长 ``T`` 打包为 ``S = ceil(N / T)`` 条定长序列。"""

    if sequence_length <= 0:
        raise ValueError("LSTM-PPO sequence length must be positive")
    count, observation_dim = batch.observations.shape
    hidden_size = batch.hidden_states.shape[1]
    sequence_count = (count + sequence_length - 1) // sequence_length

    observations = np.zeros(
        (sequence_length, sequence_count, observation_dim), dtype=np.float32
    )
    actions = np.zeros((sequence_length, sequence_count), dtype=np.int64)
    log_probs = np.zeros((sequence_length, sequence_count), dtype=np.float32)
    packed_advantages = np.zeros(
        (sequence_length, sequence_count), dtype=np.float32
    )
    returns = np.zeros((sequence_length, sequence_count), dtype=np.float32)
    # 填充位默认置 episode_starts=True 且 valid_mask=False，防止污染隐状态与损失
    episode_starts = np.ones((sequence_length, sequence_count), dtype=np.bool_)
    valid_mask = np.zeros((sequence_length, sequence_count), dtype=np.bool_)
    initial_hidden = np.zeros((sequence_count, hidden_size), dtype=np.float32)
    initial_cell = np.zeros((sequence_count, hidden_size), dtype=np.float32)

    for sequence_index in range(sequence_count):
        start = sequence_index * sequence_length
        end = min(start + sequence_length, count)
        length = end - start
        observations[:length, sequence_index] = batch.observations[start:end]
        actions[:length, sequence_index] = batch.actions[start:end]
        log_probs[:length, sequence_index] = batch.log_probs[start:end]
        packed_advantages[:length, sequence_index] = advantages[start:end]
        returns[:length, sequence_index] = batch.returns[start:end]
        episode_starts[:length, sequence_index] = batch.episode_starts[
            start:end
        ].astype(np.bool_)
        valid_mask[:length, sequence_index] = True
        # 记录每段序列起始步对应的 (h, c) 作为截断 BPTT 初始记忆
        initial_hidden[sequence_index] = batch.hidden_states[start]
        initial_cell[sequence_index] = batch.cell_states[start]

    return _PackedSequences(
        observations=observations,
        actions=actions,
        log_probs=log_probs,
        advantages=packed_advantages,
        returns=returns,
        episode_starts=episode_starts,
        valid_mask=valid_mask,
        initial_hidden=initial_hidden,
        initial_cell=initial_cell,
    )


class LSTMPPOAgent:
    """循环记忆型 LSTM-PPO 智能体（序列级小批量更新 + 显式隐状态传递）。"""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: LSTMPPOConfig,
        device: torch.device,
    ) -> None:
        """构建循环 Actor-Critic 网络与 Adam 优化器。"""

        if config.minibatch_size < config.sequence_length:
            raise ValueError("LSTM-PPO minibatch must hold at least one sequence")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = config
        self.device = device
        self.model = RecurrentActorCritic(
            self.observation_dim,
            self.action_dim,
            input_size=config.input_size,
            lstm_hidden_size=config.lstm_hidden_size,
            lstm_layers=config.lstm_layers,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

    def initial_state(self, batch_size: int = 1) -> RecurrentState:
        """返回指定批量大小的全零初始 LSTM 隐状态 ``(h_0, c_0)``。"""

        return self.model.initial_state(batch_size, device=self.device)

    def _tensor_observation(self, observation: np.ndarray) -> torch.Tensor:
        """将单步一维观测转为 ``(1, obs_dim)`` 张量。"""

        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError("LSTM-PPO observation dimension mismatch")
        return torch.from_numpy(array).to(self.device).unsqueeze(0)

    @staticmethod
    def state_to_numpy(state: RecurrentState) -> tuple[np.ndarray, np.ndarray]:
        """将 PyTorch 隐状态脱离计算图并深拷贝为 NumPy 数组，便于写入 rollout 缓存。"""

        hidden, cell = state
        return (
            hidden.detach().cpu().numpy().copy(),
            cell.detach().cpu().numpy().copy(),
        )

    def act(
        self,
        observation: np.ndarray,
        state: RecurrentState,
        rng: np.random.Generator,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float, RecurrentState]:
        """推进单步循环记忆，返回 ``(action, log_prob, value, next_state)``。"""

        with torch.no_grad():
            logits, value, next_state = self.model.step(
                self._tensor_observation(observation), state
            )
            log_probabilities = torch.log_softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(logits, dim=-1).item())
            else:
                probabilities = (
                    torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                )
                action = int(rng.choice(self.action_dim, p=probabilities))
            log_probability = float(log_probabilities[0, action].item())
        return action, log_probability, float(value.item()), next_state

    def value(self, observation: np.ndarray, state: RecurrentState) -> float:
        """在给定隐状态下前向估计状态价值 ``V(s, h)``（不修改外部隐状态）。"""

        with torch.no_grad():
            _logits, value, _next_state = self.model.step(
                self._tensor_observation(observation), state
            )
        return float(value.item())

    def state_from_history(
        self, observations: Sequence[np.ndarray]
    ) -> RecurrentState:
        """按当前网络参数从头重放当前未结束回合的历史观测，重建最新隐状态。"""

        state = self.initial_state()
        with torch.no_grad():
            for observation in observations:
                _logits, _value, state = self.model.step(
                    self._tensor_observation(np.asarray(observation)), state
                )
        return state

    def _update_sequence_minibatch(
        self, packed: _PackedSequences, sequence_indices: np.ndarray
    ) -> tuple[float, float, float, float, float, float]:
        """对选中的若干条定长序列执行一次带掩码的 PPO-Clip 反向传播更新。"""

        # 提取子批序列张量，时间维在前：(T, B_seq, ...)
        observations = torch.as_tensor(
            packed.observations[:, sequence_indices],
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            packed.actions[:, sequence_indices],
            dtype=torch.int64,
            device=self.device,
        )
        old_log_probs = torch.as_tensor(
            packed.log_probs[:, sequence_indices],
            dtype=torch.float32,
            device=self.device,
        )
        advantages = torch.as_tensor(
            packed.advantages[:, sequence_indices],
            dtype=torch.float32,
            device=self.device,
        )
        returns = torch.as_tensor(
            packed.returns[:, sequence_indices],
            dtype=torch.float32,
            device=self.device,
        )
        episode_starts = torch.as_tensor(
            packed.episode_starts[:, sequence_indices],
            dtype=torch.bool,
            device=self.device,
        )
        valid_mask = torch.as_tensor(
            packed.valid_mask[:, sequence_indices],
            dtype=torch.float32,
            device=self.device,
        )
        # 恢复 (1, B_seq, H) 初始记忆状态
        initial_hidden = torch.as_tensor(
            packed.initial_hidden[sequence_indices],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        initial_cell = torch.as_tensor(
            packed.initial_cell[sequence_indices],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        # 1. 序列前向计算新策略 logits 与价值估计
        logits, values, _state = self.model.forward_sequence(
            observations,
            (initial_hidden, initial_cell),
            episode_starts,
        )
        distribution = Categorical(logits=logits)
        new_log_probs = distribution.log_prob(actions)
        log_ratio = new_log_probs - old_log_probs
        ratio = log_ratio.exp()

        # 2. 按 valid_mask 仅对真实有效步求平均，屏蔽尾部填充步
        unclipped = -advantages * ratio
        clipped = -advantages * torch.clamp(
            ratio,
            1.0 - self.config.clip_coef,
            1.0 + self.config.clip_coef,
        )
        denominator = valid_mask.sum().clamp_min(1.0)
        policy_loss = (
            torch.maximum(unclipped, clipped) * valid_mask
        ).sum() / denominator
        value_loss = (
            0.5 * (((values - returns) ** 2) * valid_mask).sum() / denominator
        )
        entropy = (distribution.entropy() * valid_mask).sum() / denominator
        loss = (
            policy_loss
            + self.config.value_coef * value_loss
            - self.config.entropy_coef * entropy
        )

        # 3. 反向传播与梯度裁剪
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()

        with torch.no_grad():
            approximate_kl = (
                (((ratio - 1.0) - log_ratio) * valid_mask).sum() / denominator
            )
            clip_fraction = (
                (
                    (torch.abs(ratio - 1.0) > self.config.clip_coef).float()
                    * valid_mask
                ).sum()
                / denominator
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
            raise FloatingPointError("non-finite LSTM-PPO optimization result")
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
        batch: RecurrentRolloutBatch,
        minibatch_rng: np.random.Generator,
    ) -> dict[str, float]:
        """对整批轨迹进行优势标准化、序列打包，并执行多轮序列级 PPO 优化。"""

        normalized_advantages = np.asarray(batch.advantages, dtype=np.float32).copy()
        if self.config.normalize_advantage and len(normalized_advantages) > 1:
            normalized_advantages = (
                normalized_advantages - float(normalized_advantages.mean())
            ) / (float(normalized_advantages.std()) + 1e-8)

        packed = _pack_sequences(
            batch,
            sequence_length=self.config.sequence_length,
            advantages=normalized_advantages,
        )
        sequences_per_minibatch = max(
            1, self.config.minibatch_size // self.config.sequence_length
        )

        total_losses: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approximate_kls: list[float] = []
        clip_fractions: list[float] = []

        for _epoch in range(self.config.update_epochs):
            permutation = minibatch_rng.permutation(packed.sequence_count)
            for start in range(0, packed.sequence_count, sequences_per_minibatch):
                sequence_indices = permutation[
                    start : start + sequences_per_minibatch
                ]
                (
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approximate_kl,
                    clip_fraction,
                ) = self._update_sequence_minibatch(packed, sequence_indices)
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
        """保存 LSTM-PPO 权重、优化器状态与完整实验溯源元数据。"""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "LSTM_PPO",
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": int(global_step),
                "algorithm_seed": int(algorithm_seed),
                "experiment_config_sha256": str(experiment_config_sha256),
                "frozen_environment_commit": str(frozen_environment_commit),
                "lstm_ppo_config": asdict(self.config),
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
        config: LSTMPPOConfig,
        algorithm_seed: int,
        experiment_config_sha256: str,
        frozen_environment_commit: str,
        device: torch.device,
    ) -> tuple["LSTMPPOAgent", Mapping[str, Any]]:
        """加载并严格校验 LSTM-PPO checkpoint 的算法标识、维度、配置与协议哈希。"""

        payload = torch.load(Path(path), map_location=device, weights_only=False)
        if payload.get("algorithm") != "LSTM_PPO":
            raise ValueError("not an LSTM-PPO checkpoint")
        if int(payload["observation_dim"]) != observation_dim:
            raise ValueError("LSTM-PPO checkpoint observation dimension mismatch")
        if int(payload["action_dim"]) != action_dim:
            raise ValueError("LSTM-PPO checkpoint action dimension mismatch")
        if int(payload["algorithm_seed"]) != int(algorithm_seed):
            raise ValueError("LSTM-PPO checkpoint algorithm seed mismatch")
        if payload["experiment_config_sha256"] != experiment_config_sha256:
            raise ValueError("LSTM-PPO checkpoint experiment config hash mismatch")
        if payload["frozen_environment_commit"] != frozen_environment_commit:
            raise ValueError("LSTM-PPO checkpoint frozen environment mismatch")
        if dict(payload["lstm_ppo_config"]) != asdict(config):
            raise ValueError("LSTM-PPO checkpoint configuration mismatch")
        agent = cls(observation_dim, action_dim, config, device)
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return agent, payload

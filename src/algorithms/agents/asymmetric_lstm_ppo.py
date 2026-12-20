"""极简非对称循环网络 PPO（Asymmetric Actor-Critic LSTM-PPO，专为 POSG 设计）。

核心架构（CTDE / Asymmetric Actor-Critic）：
- **Actor（部署合法，仅吃私密局部观测）**：
  ``Linear(obs_dim, 128) + Tanh -> 1层 LSTM(128) -> Policy Head(action_dim)``
  在回合内持续维护隐藏状态 ``(h_t, c_t)``，从历史交互序列中隐式推断对手隐藏底牌；
- **Critic（仅训练期使用，吃全局上帝状态）**：
  ``Linear(state_dim, 128) + Tanh -> Linear(128, 128) + Tanh -> Value Head(1)``
  利用完全马尔可夫的全局真值状态做低方差价值估计，加速不完全信息博弈收敛；
  推理/评估阶段（``global_state=None``）完全不调用 Critic。
- **序列训练（Truncated BPTT）**：
  按定长 ``sequence_length=32`` 切片并记录每段首步隐状态，在 ``episode_starts`` 边界严格清零
  ``(h_t, c_t)``，并用 ``valid_mask`` 屏蔽补齐步，彻底杜绝跨回合记忆泄漏。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

HiddenState = tuple[torch.Tensor, torch.Tensor]  # (h, c), shape (1, B, H)


@dataclass(frozen=True)
class AsymmetricLSTMPPOConfig:
    """极简非对称 LSTM-PPO 超参数配置。"""

    hidden_size: int = 128
    sequence_length: int = 32
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    update_epochs: int = 8
    minibatch_sequences: int = 8  # 每次小批量更新的序列条数（8 * 32 = 256 步）
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    max_grad_norm: float = 0.50
    normalize_advantage: bool = True


class AsymmetricRecurrentActorCritic(nn.Module):
    """非对称 Actor-Critic：Actor 为局部观测 LSTM，Critic 为全局状态 MLP。"""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        *,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        if obs_dim <= 0 or state_dim <= 0 or action_dim <= 0 or hidden_size <= 0:
            raise ValueError("AsymmetricRecurrentActorCritic dimensions must be positive")
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_size = int(hidden_size)

        # Actor：仅接收己方私密观测，依靠 LSTM 隐状态积累历史上下文
        self.actor_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_size),
            nn.Tanh(),
        )
        self.actor_lstm = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=1,
        )
        self.policy_head = nn.Linear(self.hidden_size, self.action_dim)

        # Critic：仅训练期使用，直接接收完整马尔可夫全局状态
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, 1),
        )

    def initial_state(self, batch_size: int = 1, *, device: torch.device) -> HiddenState:
        zeros = torch.zeros((1, int(batch_size), self.hidden_size), dtype=torch.float32, device=device)
        return (zeros, zeros.clone())

    def actor_step(
        self, obs: torch.Tensor, hidden: HiddenState
    ) -> tuple[torch.Tensor, HiddenState]:
        """单步 Actor 前向：``obs`` 形状 ``(B, obs_dim)`` -> ``logits (B, action_dim)``。"""

        encoded = self.actor_encoder(obs).unsqueeze(0)  # (1, B, H)
        out, next_hidden = self.actor_lstm(encoded, hidden)
        logits = self.policy_head(out.squeeze(0))
        return logits, next_hidden

    def actor_sequence(
        self,
        obs_seq: torch.Tensor,         # (T, S, obs_dim)
        episode_starts: torch.Tensor,  # (T, S), float32 (1.0 表示新回合首步)
        init_hidden: HiddenState,      # (1, S, H)
    ) -> torch.Tensor:
        """序列 Actor 前向：在 ``episode_starts[t] == 1`` 处精确清零隐状态，返回 ``(T, S, action_dim)``。"""

        t_steps = obs_seq.shape[0]
        encoded = self.actor_encoder(obs_seq)  # (T, S, H)
        h, c = init_hidden
        outputs: list[torch.Tensor] = []
        for t in range(t_steps):
            # 若该步为新回合起点，则将对应样本的 (h, c) 置零，防止跨回合记忆串扰
            not_start = (1.0 - episode_starts[t]).view(1, -1, 1)
            h = h * not_start
            c = c * not_start
            out_t, (h, c) = self.actor_lstm(encoded[t : t + 1], (h, c))
            outputs.append(out_t)
        stacked = torch.cat(outputs, dim=0)  # (T, S, H)
        return self.policy_head(stacked)

    def critic_value(self, global_state: torch.Tensor) -> torch.Tensor:
        """全局状态估值：支持 ``(..., state_dim)`` -> ``(...)``。"""

        return self.critic(global_state).squeeze(-1)


@dataclass
class AsymmetricRecurrentRollout:
    """一次 Rollout 收集的连续轨迹缓冲（用于定长序列切片 BPTT 更新）。"""

    observations: np.ndarray     # (N, obs_dim)
    global_states: np.ndarray    # (N, state_dim)
    actions: np.ndarray          # (N,)
    log_probs: np.ndarray        # (N,)
    advantages: np.ndarray       # (N,)
    returns: np.ndarray          # (N,)
    episode_starts: np.ndarray   # (N,) float32 (1.0 表示该步为回合首步)
    hidden_h: np.ndarray         # (N, H) 执行该步之前的 Actor h_t
    hidden_c: np.ndarray         # (N, H) 执行该步之前的 Actor c_t


class AsymmetricLSTMPPOAgent:
    """极简非对称 LSTM-PPO 智能体（支持训练、推理、检查点保存与加载）。"""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        config: AsymmetricLSTMPPOConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.config = config or AsymmetricLSTMPPOConfig()
        self.device = torch.device(device)

        self.model = AsymmetricRecurrentActorCritic(
            self.obs_dim,
            self.state_dim,
            self.action_dim,
            hidden_size=self.config.hidden_size,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            eps=1e-5,
        )

    def initial_state(self, batch_size: int = 1) -> HiddenState:
        return self.model.initial_state(batch_size=batch_size, device=self.device)

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        hidden: HiddenState,
        *,
        global_state: np.ndarray | None = None,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float, float, HiddenState]:
        """单步动作采样；当 ``global_state=None``（部署/评估）时严禁触碰 Critic。"""

        obs_t = torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(1, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )
        logits, next_hidden = self.model.actor_step(obs_t, hidden)
        dist = Categorical(logits=logits)
        if deterministic:
            action_int = int(torch.argmax(logits, dim=-1).item())
            log_prob = float(
                dist.log_prob(torch.tensor([action_int], device=self.device)).item()
            )
        else:
            if rng is not None:
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                probs = np.clip(probs, 0.0, 1.0)
                probs = probs / float(probs.sum())
                action_int = int(rng.choice(self.action_dim, p=probs))
                log_prob = float(
                    dist.log_prob(torch.tensor([action_int], device=self.device)).item()
                )
            else:
                action_t = dist.sample()
                action_int = int(action_t.item())
                log_prob = float(dist.log_prob(action_t).item())

        value = 0.0
        if global_state is not None:
            state_t = torch.as_tensor(
                np.asarray(global_state, dtype=np.float32).reshape(1, self.state_dim),
                dtype=torch.float32,
                device=self.device,
            )
            value = float(self.model.critic_value(state_t).item())
        return action_int, log_prob, value, next_hidden

    @torch.no_grad()
    def value(self, global_state: np.ndarray) -> float:
        state_t = torch.as_tensor(
            np.asarray(global_state, dtype=np.float32).reshape(1, self.state_dim),
            dtype=torch.float32,
            device=self.device,
        )
        return float(self.model.critic_value(state_t).item())

    def update(
        self,
        rollout: AsymmetricRecurrentRollout,
        *,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """按定长序列切片执行截断 BPTT 的 PPO 裁剪更新。"""

        n_steps = int(rollout.actions.shape[0])
        seq_len = max(1, min(int(self.config.sequence_length), n_steps))
        n_seqs = int(np.ceil(n_steps / seq_len))
        padded_len = n_seqs * seq_len

        def _pad(arr: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
            if padded_len == n_steps:
                return arr
            pad_shape = (padded_len - n_steps,) + arr.shape[1:]
            return np.concatenate(
                [arr, np.full(pad_shape, pad_val, dtype=arr.dtype)], axis=0
            )

        obs_pad = _pad(rollout.observations).reshape(n_seqs, seq_len, self.obs_dim)
        state_pad = _pad(rollout.global_states).reshape(n_seqs, seq_len, self.state_dim)
        act_pad = _pad(rollout.actions).reshape(n_seqs, seq_len)
        old_lp_pad = _pad(rollout.log_probs).reshape(n_seqs, seq_len)
        adv_pad = _pad(rollout.advantages).reshape(n_seqs, seq_len)
        ret_pad = _pad(rollout.returns).reshape(n_seqs, seq_len)
        starts_pad = _pad(rollout.episode_starts, pad_val=1.0).reshape(n_seqs, seq_len)
        mask_pad = np.zeros(padded_len, dtype=np.float32)
        mask_pad[:n_steps] = 1.0
        mask_pad = mask_pad.reshape(n_seqs, seq_len)

        # 每条序列首步对应的初始隐状态 (n_seqs, H)
        init_h_indices = np.arange(0, n_seqs * seq_len, seq_len)
        init_h_indices = np.minimum(init_h_indices, n_steps - 1)
        init_h_all = rollout.hidden_h[init_h_indices]  # (n_seqs, H)
        init_c_all = rollout.hidden_c[init_h_indices]  # (n_seqs, H)

        if self.config.normalize_advantage and n_steps > 1:
            valid_adv = rollout.advantages
            adv_mean = float(np.mean(valid_adv))
            adv_std = float(np.std(valid_adv))
            adv_pad = (adv_pad - adv_mean) / (adv_std + 1e-8)

        # 转为 (T, S, ...) 供 LSTM 批量计算
        obs_t = torch.as_tensor(np.transpose(obs_pad, (1, 0, 2)), dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(np.transpose(state_pad, (1, 0, 2)), dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_pad.T, dtype=torch.long, device=self.device)
        old_lp_t = torch.as_tensor(old_lp_pad.T, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv_pad.T, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret_pad.T, dtype=torch.float32, device=self.device)
        starts_t = torch.as_tensor(starts_pad.T, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask_pad.T, dtype=torch.float32, device=self.device)
        init_h_t = torch.as_tensor(init_h_all, dtype=torch.float32, device=self.device).unsqueeze(0)
        init_c_t = torch.as_tensor(init_c_all, dtype=torch.float32, device=self.device).unsqueeze(0)

        mb_seqs = max(1, min(int(self.config.minibatch_sequences), n_seqs))
        losses: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []

        self.model.train()
        for _ in range(int(self.config.update_epochs)):
            perm = rng.permutation(n_seqs)
            for start in range(0, n_seqs, mb_seqs):
                idx = perm[start : start + mb_seqs]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)

                mb_obs = obs_t[:, idx_t, :]
                mb_state = state_t[:, idx_t, :]
                mb_act = act_t[:, idx_t]
                mb_old_lp = old_lp_t[:, idx_t]
                mb_adv = adv_t[:, idx_t]
                mb_ret = ret_t[:, idx_t]
                mb_starts = starts_t[:, idx_t]
                mb_mask = mask_t[:, idx_t]
                mb_init = (init_h_t[:, idx_t, :].contiguous(), init_c_t[:, idx_t, :].contiguous())

                logits = self.model.actor_sequence(mb_obs, mb_starts, mb_init)
                values = self.model.critic_value(mb_state)

                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)
                entropy = dist.entropy()

                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(
                    ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                ) * mb_adv

                denom = mb_mask.sum().clamp_min(1.0)
                policy_loss = -(torch.minimum(surr1, surr2) * mb_mask).sum() / denom
                value_loss = (0.5 * ((values - mb_ret) ** 2) * mb_mask).sum() / denom
                entropy_mean = (entropy * mb_mask).sum() / denom
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                losses.append(float(loss.item()))
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))

        return {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "agent_type": "asymmetric_lstm_ppo",
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
        }
        if extra is not None:
            payload["extra"] = dict(extra)
        torch.save(payload, target)
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        device: torch.device | str = "cpu",
    ) -> "AsymmetricLSTMPPOAgent":
        payload = torch.load(Path(path), map_location=torch.device(device), weights_only=False)
        if int(payload["obs_dim"]) != int(obs_dim):
            raise ValueError("AsymmetricLSTMPPO obs_dim mismatch")
        if int(payload["state_dim"]) != int(state_dim):
            raise ValueError("AsymmetricLSTMPPO state_dim mismatch")
        if int(payload["action_dim"]) != int(action_dim):
            raise ValueError("AsymmetricLSTMPPO action_dim mismatch")
        cfg = AsymmetricLSTMPPOConfig(**dict(payload["config"]))
        agent = cls(obs_dim, state_dim, action_dim, config=cfg, device=device)
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.model.eval()
        return agent

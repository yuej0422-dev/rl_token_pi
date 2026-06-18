"""
Actor and Critic heads for RL Token policy.

GaussianChunkActor: 输入 [z_rl, proprio, a_ref]，输出 refined action chunk
TwinQCritic: 双 Q 网络评估 action chunk 的价值
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ActorConfig:
    hidden_dim: int = 256
    num_layers: int = 2
    activation: str = "gelu"
    fixed_std: float = 0.05
    dropout: float = 0.0


@dataclass
class CriticConfig:
    hidden_dim: int = 256
    num_layers: int = 2
    activation: str = "gelu"
    dropout: float = 0.0


class GaussianChunkActor(nn.Module):
    """
    Actor head: 输入 [z_rl, proprio, a_ref]，输出 delta action chunk。
    最终 action = a_ref + Δa 由调用方在外部完成。

    支持 reference action dropout 防止 actor 过度依赖 reference。
    """

    def __init__(
        self,
        rl_token_dim: int,
        proprio_dim: int,
        action_dim: int,
        chunk_len: int,
        config: ActorConfig | None = None,
    ):
        super().__init__()
        if config is None:
            config = ActorConfig()
        self.config = config
        self.rl_token_dim = rl_token_dim
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.fixed_std = config.fixed_std

        in_dim = rl_token_dim + proprio_dim + action_dim * chunk_len
        out_dim = action_dim * chunk_len

        layers = []
        dim = in_dim
        for _ in range(config.num_layers):
            layers.append(nn.Linear(dim, config.hidden_dim))
            layers.append(nn.LayerNorm(config.hidden_dim))
            if config.activation == "gelu":
                layers.append(nn.GELU())
            else:
                layers.append(nn.ReLU())
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            dim = config.hidden_dim

        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        z_rl: torch.Tensor,
        proprio: torch.Tensor,
        a_ref: torch.Tensor,
        deterministic: bool = False,
        return_distribution: bool = True,
    ) -> tuple[torch.Tensor, torch.distributions.Normal | None]:
        """
        Args:
            z_rl: [B, rl_token_dim] RL token
            proprio: [B, proprio_dim] 机器人本体状态
            a_ref: [B, chunk_len, action_dim] VLA reference action chunk
            deterministic: True 时返回 mean，False 时采样

        Returns:
            action: [B, chunk_len, action_dim] 完整 action chunk
            dist: Normal distribution or None
        """
        b = z_rl.shape[0]
        x = torch.cat([z_rl, proprio, a_ref.flatten(1)], dim=-1)
        delta = self.net(x).view(b, self.chunk_len, self.action_dim)
        mean = delta + a_ref

        if deterministic:
            action = mean
            dist = None
        else:
            std = torch.ones_like(mean) * self.fixed_std
            dist = torch.distributions.Normal(mean, std)
            action = dist.rsample()

        return action, dist

    def apply_reference_dropout(
        self, a_ref: torch.Tensor, dropout_prob: float, device: torch.device
    ) -> torch.Tensor:
        """
        在训练时随机将 reference action 置零，防止 actor 过度依赖 reference。

        Args:
            a_ref: [B, chunk_len, action_dim]
            dropout_prob: 置零概率
            device: 计算设备

        Returns:
            处理后的 a_ref
        """
        drop_mask = torch.rand(
            size=(a_ref.shape[0], 1, 1),
            device=device,
        ) < dropout_prob
        return torch.where(drop_mask, torch.zeros_like(a_ref), a_ref)


class TwinQCritic(nn.Module):
    """
    Twin Q Critic: 两个独立的 Q 网络，取最小值。
    输入 [z_rl, proprio, action_chunk]，输出 Q value。
    """

    def __init__(
        self,
        rl_token_dim: int,
        proprio_dim: int,
        action_dim: int,
        chunk_len: int,
        config: CriticConfig | None = None,
    ):
        super().__init__()
        if config is None:
            config = CriticConfig()
        self.config = config

        in_dim = rl_token_dim + proprio_dim + action_dim * chunk_len

        def make_q() -> nn.Sequential:
            layers = []
            dim = in_dim
            for _ in range(config.num_layers):
                layers.append(nn.Linear(dim, config.hidden_dim))
                layers.append(nn.LayerNorm(config.hidden_dim))
                if config.activation == "gelu":
                    layers.append(nn.GELU())
                else:
                    layers.append(nn.ReLU())
                if config.dropout > 0:
                    layers.append(nn.Dropout(config.dropout))
                dim = config.hidden_dim

            layers.append(nn.Linear(dim, 1))
            return nn.Sequential(*layers)

        self.q1 = make_q()
        self.q2 = make_q()

        self._init_weights()

    def _init_weights(self):
        for net in [self.q1, self.q2]:
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=1.0)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(
        self, z_rl: torch.Tensor, proprio: torch.Tensor, action_chunk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z_rl: [B, rl_token_dim]
            proprio: [B, proprio_dim]
            action_chunk: [B, chunk_len, action_dim]

        Returns:
            q1, q2: [B, 1] 两个 Q 值
        """
        x = torch.cat([z_rl, proprio, action_chunk.flatten(1)], dim=-1)
        return self.q1(x), self.q2(x)

    def Q_single(
        self, z_rl: torch.Tensor, proprio: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """返回 min(q1, q2)"""
        q1, q2 = self.forward(z_rl, proprio, action_chunk)
        return torch.min(q1, q2)


class TargetNetworkWrapper(nn.Module):
    """
    Target network wrapper，实现 soft update。
    """

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network
        self._copy_to_target()

    def _copy_to_target(self):
        self.target_network = type(network)(network) if (network := self.network) else None
        if self.target_network is not None:
            self.target_network.load_state_dict(self.network.state_dict())
            self.target_network.eval()

    def sync(self, source: nn.Module, tau: float):
        """Soft update: target = tau * source + (1 - tau) * target"""
        with torch.no_grad():
            for target_param, param in zip(
                self.target_network.parameters(), source.parameters()
            ):
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + param.data * tau
                )


class GaussianActorWithTarget(nn.Module):
    """
    Actor + Target Actor，用于 TD3-style 更新。
    """

    def __init__(self, actor: GaussianChunkActor):
        super().__init__()
        self.actor = actor
        self.target_actor = GaussianChunkActor(
            rl_token_dim=actor.rl_token_dim,
            proprio_dim=actor.proprio_dim,
            action_dim=actor.action_dim,
            chunk_len=actor.chunk_len,
            config=actor.config,
        )
        self.target_actor.load_state_dict(actor.state_dict())
        self.target_actor.eval()

    @property
    def rl_token_dim(self):
        return self.actor.rl_token_dim

    @property
    def proprio_dim(self):
        return self.actor.proprio_dim

    @property
    def action_dim(self):
        return self.actor.action_dim

    @property
    def chunk_len(self):
        return self.actor.chunk_len

    def forward(self, *args, **kwargs):
        return self.actor.forward(*args, **kwargs)

    def target_forward(
        self, z_rl: torch.Tensor, proprio: torch.Tensor, a_ref: torch.Tensor
    ) -> torch.Tensor:
        """Target actor 始终输出 deterministic action"""
        with torch.no_grad():
            a_target, _ = self.target_actor(z_rl, proprio, a_ref, deterministic=True)
        return a_target

    def sync(self, tau: float):
        """Soft update target actor"""
        self.target_actor.sync(self.actor, tau)


class TwinCriticWithTarget(nn.Module):
    """
    Twin Critic + Target Twin Critic，用于 TD3-style 更新。
    """

    def __init__(
        self,
        critic: TwinQCritic,
        rl_token_dim: int,
        proprio_dim: int,
        action_dim: int,
        chunk_len: int,
        config: CriticConfig | None = None,
    ):
        super().__init__()
        self.critic = critic
        self.target_critic = TwinQCritic(
            rl_token_dim=rl_token_dim,
            proprio_dim=proprio_dim,
            action_dim=action_dim,
            chunk_len=chunk_len,
            config=config,
        )
        self.target_critic.load_state_dict(critic.state_dict())
        self.target_critic.eval()

    def forward(self, *args, **kwargs):
        return self.critic.forward(*args, **kwargs)

    def target_forward(
        self, z_rl: torch.Tensor, proprio: torch.Tensor, action_chunk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 target Q values"""
        with torch.no_grad():
            return self.target_critic(z_rl, proprio, action_chunk)

    def sync(self, tau: float):
        """Soft update target critic"""
        with torch.no_grad():
            for target_param, param in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + param.data * tau
                )

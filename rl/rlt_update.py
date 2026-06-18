"""
TD3-style RLT Update Logic.

实现 critic update 和 actor update。
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RLTUpdateConfig:
    """RL Update 配置"""
    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    utd_ratio: int = 4
    lambda_bc: float = 0.1
    reference_dropout: float = 0.5
    target_policy_noise: float = 0.05
    target_noise_clip: float = 0.15
    grad_clip: float = 10.0


class RLTUpdater:
    """
    TD3-style RLT updater。

    实现：
    - Twin Critic update
    - Actor update (带 BC regularization 和 reference dropout)
    - Target network soft update
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        target_actor: nn.Module,
        target_critic: nn.Module,
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        config: RLTUpdateConfig | dict | None = None,
        device: torch.device | str = "cuda",
    ):
        if config is None:
            config = RLTUpdateConfig()
        elif isinstance(config, dict):
            config = RLTUpdateConfig(**config)

        self.config = config
        self.device = torch.device(device)

        self.actor = actor
        self.critic = critic
        self.target_actor = target_actor
        self.target_critic = target_critic
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer

        self.update_step = 0

    def update_critic(
        self,
        batch: dict[str, torch.Tensor],
        vla_model: nn.Module | None = None,
        rl_token_encoder: nn.Module | None = None,
    ) -> dict[str, float]:
        """
        更新 Critic。

        Args:
            batch: batch dict 包含 obs, next_obs, proprio, next_proprio,
                   executed_action_chunk, reward, done, discount_steps
            vla_model: VLA 模型（用于计算 RL token）
            rl_token_encoder: RL Token encoder

        Returns:
            metrics dict
        """
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        proprio = batch["proprio"]
        next_proprio = batch["next_proprio"]
        a_exec = batch["executed_action_chunk"]
        reward = batch["reward"]
        done = batch["done"]
        discount_steps = batch.get("discount_steps", torch.ones_like(reward))

        if a_exec.ndim == 2:
            a_exec = a_exec.unsqueeze(1)

        gamma_n = self.config.gamma ** discount_steps.float()

        with torch.no_grad():
            if vla_model is not None and rl_token_encoder is not None:
                z = self._compute_rl_token(obs, vla_model, rl_token_encoder)
                z_next = self._compute_rl_token(next_obs, vla_model, rl_token_encoder)
            else:
                z_dim = getattr(self.actor, "rl_token_dim", 1024)
                z = torch.randn(a_exec.shape[0], z_dim, device=self.device)
                z_next = torch.randn(a_exec.shape[0], z_dim, device=self.device)

            a_ref_next = batch.get("reference_action_chunk", a_exec)
            if a_ref_next.ndim == 2:
                a_ref_next = a_ref_next.unsqueeze(1)

            a_next, _ = self.target_actor(z_next, next_proprio, a_ref_next, deterministic=True)

            noise = torch.randn_like(a_next) * self.config.target_policy_noise
            noise = noise.clamp(-self.config.target_noise_clip, self.config.target_noise_clip)
            a_next = (a_next + noise).clamp(-1.0, 1.0)

            tq1, tq2 = self.target_critic(z_next, next_proprio, a_next)
            target_q = reward.unsqueeze(-1) + (1.0 - done.unsqueeze(-1).float()) * gamma_n.unsqueeze(-1) * torch.min(tq1, tq2)

        q1, q2 = self.critic(z, proprio, a_exec)

        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
        self.critic_optimizer.step()

        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1.mean().item(),
            "q2_mean": q2.mean().item(),
            "q1_std": q1.std().item(),
            "q2_std": q2.std().item(),
            "target_q_mean": target_q.mean().item(),
            "target_q_std": target_q.std().item(),
        }

        return metrics

    def update_actor(
        self,
        batch: dict[str, torch.Tensor],
        vla_model: nn.Module | None = None,
        rl_token_encoder: nn.Module | None = None,
    ) -> dict[str, float]:
        """
        更新 Actor。

        Args:
            batch: batch dict
            vla_model: VLA 模型
            rl_token_encoder: RL Token encoder

        Returns:
            metrics dict
        """
        obs = batch["obs"]
        proprio = batch["proprio"]
        a_ref = batch["reference_action_chunk"]
        is_intervention = batch.get("is_intervention", torch.zeros(batch["reward"].shape[0], dtype=torch.bool))

        if a_ref.ndim == 2:
            a_ref = a_ref.unsqueeze(1)

        with torch.no_grad():
            if vla_model is not None and rl_token_encoder is not None:
                z = self._compute_rl_token(obs, vla_model, rl_token_encoder)
            else:
                z_dim = getattr(self.actor, "rl_token_dim", 1024)
                z = torch.randn(proprio.shape[0], z_dim, device=self.device)

        if self.config.reference_dropout > 0:
            drop_mask = torch.rand(
                size=(a_ref.shape[0], 1, 1),
                device=a_ref.device,
            ) < self.config.reference_dropout

            is_intervention_expanded = is_intervention.unsqueeze(-1).unsqueeze(-1)
            drop_mask = drop_mask & ~is_intervention_expanded

            a_ref_input = torch.where(
                drop_mask,
                torch.zeros_like(a_ref),
                a_ref,
            )
        else:
            a_ref_input = a_ref

        a_pi, _ = self.actor(z, proprio, a_ref_input, deterministic=False)

        q1_pi, q2_pi = self.critic(z, proprio, a_pi)
        q_pi = torch.min(q1_pi, q2_pi)

        bc_reg = ((a_pi - a_ref) ** 2).mean()

        actor_loss = -q_pi.mean() + self.config.lambda_bc * bc_reg

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
        self.actor_optimizer.step()

        with torch.no_grad():
            action_l2_to_ref = ((a_pi - a_ref) ** 2).sum(-1).mean().item()
            action_l2_to_ref_intervention = float('nan')
            if is_intervention.any():
                action_l2_to_ref_intervention = ((a_pi - a_ref) ** 2).sum(-1)[is_intervention].mean().item()

        metrics = {
            "actor_loss": actor_loss.item(),
            "q_pi_mean": q_pi.mean().item(),
            "bc_reg": bc_reg.item(),
            "action_l2_to_reference": action_l2_to_ref,
            "action_l2_to_human_when_intervention": action_l2_to_ref_intervention,
            "reference_dropout_rate": drop_mask.float().mean().item() if self.config.reference_dropout > 0 else 0.0,
        }

        return metrics

    def step(
        self,
        batch: dict[str, torch.Tensor],
        vla_model: nn.Module | None = None,
        rl_token_encoder: nn.Module | None = None,
    ) -> dict[str, float]:
        """
        执行一步更新（可能包含多个 sub-steps）。

        Args:
            batch: batch dict
            vla_model: VLA 模型
            rl_token_encoder: RL Token encoder

        Returns:
            combined metrics dict
        """
        metrics = {}

        for _ in range(self.config.utd_ratio):
            critic_metrics = self.update_critic(batch, vla_model, rl_token_encoder)
            for k, v in critic_metrics.items():
                metrics[f"critic/{k}"] = v

        should_update_actor = self.update_step % self.config.policy_delay == 0
        if should_update_actor:
            actor_metrics = self.update_actor(batch, vla_model, rl_token_encoder)
            for k, v in actor_metrics.items():
                metrics[f"actor/{k}"] = v

            self.soft_update_target_networks()

        self.update_step += 1
        return metrics

    def soft_update_target_networks(self):
        """软更新 target networks"""
        self._soft_update(self.target_critic, self.critic, self.config.tau)
        self._soft_update(self.target_actor, self.actor, self.config.tau)

    def _soft_update(self, target: nn.Module, source: nn.Module, tau: float):
        """执行一次 soft update"""
        with torch.no_grad():
            for target_param, param in zip(target.parameters(), source.parameters()):
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + param.data * tau
                )

    def _compute_rl_token(
        self,
        obs: dict | torch.Tensor,
        vla_model: nn.Module,
        rl_token_encoder: nn.Module,
    ) -> torch.Tensor:
        """计算 RL token"""
        with torch.no_grad():
            if isinstance(obs, dict):
                vla_emb = vla_model.get_token_embeddings(obs)
            else:
                vla_emb = obs
            z_rl = rl_token_encoder(vla_emb)
        return z_rl


def create_rlt_updater(
    actor: nn.Module,
    critic: nn.Module,
    target_actor: nn.Module,
    target_critic: nn.Module,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    config: dict | None = None,
    device: str = "cuda",
) -> RLTUpdater:
    """创建 RLT updater 的便捷函数"""
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)

    return RLTUpdater(
        actor=actor,
        critic=critic,
        target_actor=target_actor,
        target_critic=target_critic,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        config=config,
        device=device,
    )

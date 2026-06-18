"""
PI0-RLT Model Implementation.

基于 PI0 VLA 的 RL Token 在线微调策略。
PI0 与 PI05 的主要区别：
- PI0 有更大的 hidden dim (1536 vs 1024)
- PI0 可能使用不同的 VLA 架构
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..common import (
    RLTokenConfig,
    RLTokenEncoder,
    ActorConfig,
    CriticConfig,
    GaussianChunkActor,
    TwinQCritic,
    ActionProcessor,
    ActionConfig,
)
from ..pi05_rlt.modeling_pi05_rlt import PI05RLTOutput


@dataclass
class PI0RLTOutput:
    """PI0RLT 模型输出"""

    action_chunk: torch.Tensor  # [B, rl_chunk_len, action_dim]
    rl_token: torch.Tensor | None = None  # [B, rl_token_dim]
    reference_action_chunk: torch.Tensor | None = None  # [B, rl_chunk_len, action_dim]
    q_value: torch.Tensor | None = None  # [B, 1]


class PI0RLTPolicy(nn.Module):
    """
    PI0 RL Token Policy.

    冻结 PI0 VLA 主干 + RL Token Encoder，
    只训练 actor / critic head。

    与 PI05RLT 的主要区别是 VLA hidden dim 和模型路径。
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        device: torch.device | str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.config = config or {}

        self._parse_config()

        self.vla = self._load_vla()
        self.rl_token_encoder = self._load_rl_token_encoder()

        self.actor = self._build_actor()
        self.critic = self._build_critic()

        self.action_processor = ActionProcessor(ActionConfig(
            action_dim=self.action_dim,
            rl_chunk_len=self.rl_chunk_len,
            max_delta_xyz=self.config.get("max_delta_xyz", 0.02),
            max_delta_rot=self.config.get("max_delta_rot", 0.05),
            max_gripper_delta=self.config.get("max_gripper_delta", 1.0),
        ))

    def _parse_config(self):
        """解析配置"""
        self.pretrained_path = self.config.get("pretrained_path")
        self.rl_token_encoder_path = self.config.get("rl_token_encoder_path")
        self.freeze_vla = self.config.get("freeze_vla", True)
        self.freeze_rl_token_encoder = self.config.get("freeze_rl_token_encoder", True)

        self.vla_hidden_dim = self.config.get("vla_hidden_dim", 1536)
        self.vla_action_dim = self.config.get("vla_action_dim", 7)
        self.vla_horizon = self.config.get("vla_horizon", 16)

        self.rl_token_dim = self.config.get("rl_token_dim", 256)
        self.action_dim = self.config.get("action_dim", 7)
        self.proprio_dim = self.config.get("proprio_dim", 14)
        self.rl_chunk_len = self.config.get("rl_chunk_len", 50)
        self.execute_prefix = self.config.get("execute_prefix", 4)

        self.actor_hidden_dim = self.config.get("actor_hidden_dim", 256)
        self.actor_fixed_std = self.config.get("actor_fixed_std", 0.05)
        self.critic_hidden_dim = self.config.get("critic_hidden_dim", 256)

        self.max_delta_xyz = self.config.get("max_delta_xyz", 0.02)
        self.max_delta_rot = self.config.get("max_delta_rot", 0.05)
        self.max_gripper_delta = self.config.get("max_gripper_delta", 1.0)

    def _load_vla(self) -> nn.Module:
        """加载 PI0 VLA 模型"""
        vla = self._create_mock_vla()
        vla = vla.to(self.device)
        vla.eval()

        if self.freeze_vla:
            for p in vla.parameters():
                p.requires_grad = False

        return vla

    def _create_mock_vla(self) -> nn.Module:
        """创建 mock VLA 用于测试，实际部署时替换为真实 PI0 加载"""
        from ..common.vla_feature_utils import MockVLA

        return MockVLA(
            hidden_dim=self.vla_hidden_dim,
            action_dim=self.vla_action_dim,
            vla_horizon=self.vla_horizon,
        )

    def _load_rl_token_encoder(self) -> RLTokenEncoder:
        """加载 RL Token Encoder"""
        config = RLTokenConfig(
            hidden_dim=self.vla_hidden_dim,
            token_dim=self.rl_token_dim,
            num_layers=self.config.get("rl_token_num_layers", 2),
            num_heads=self.config.get("rl_token_num_heads", 4),
            target_token_std=self.config.get("rl_token_target_std", 0.5),
            lambda_std=self.config.get("rl_token_lambda_std", 0.01),
        )
        encoder = RLTokenEncoder(config)

        if self.rl_token_encoder_path:
            try:
                state_dict = torch.load(self.rl_token_encoder_path, map_location=self.device)
                encoder.load_state_dict(state_dict)
            except FileNotFoundError:
                print(f"Warning: RL Token encoder not found at {self.rl_token_encoder_path}, using random init")

        encoder = encoder.to(self.device)
        encoder.eval()

        if self.freeze_rl_token_encoder:
            for p in encoder.parameters():
                p.requires_grad = False

        return encoder

    def _build_actor(self) -> GaussianChunkActor:
        """构建 Actor"""
        actor_config = ActorConfig(
            hidden_dim=self.actor_hidden_dim,
            fixed_std=self.actor_fixed_std,
        )
        actor = GaussianChunkActor(
            rl_token_dim=self.rl_token_dim,
            proprio_dim=self.proprio_dim,
            action_dim=self.action_dim,
            chunk_len=self.rl_chunk_len,
            config=actor_config,
        )
        return actor.to(self.device)

    def _build_critic(self) -> TwinQCritic:
        """构建 Twin Q Critic"""
        critic_config = CriticConfig(
            hidden_dim=self.critic_hidden_dim,
        )
        critic = TwinQCritic(
            rl_token_dim=self.rl_token_dim,
            proprio_dim=self.proprio_dim,
            action_dim=self.action_dim,
            chunk_len=self.rl_chunk_len,
            config=critic_config,
        )
        return critic.to(self.device)

    @torch.no_grad()
    def get_rl_token(self, obs: dict[str, Any]) -> torch.Tensor:
        """
        获取 RL token。

        Args:
            obs: observation dict

        Returns:
            z_rl: [B, rl_token_dim]
        """
        vla_emb = self.vla.get_token_embeddings(obs)
        z_rl = self.rl_token_encoder(vla_emb)
        return z_rl

    @torch.no_grad()
    def get_reference_action_chunk(self, obs: dict[str, Any]) -> torch.Tensor:
        """
        获取 VLA reference action chunk。

        Args:
            obs: observation dict

        Returns:
            reference_action_chunk: [B, rl_chunk_len, action_dim]
        """
        full_chunk = self.vla.sample_action_chunk(obs)
        return full_chunk[:, : self.rl_chunk_len, :]

    def clamp_action_chunk(self, action_chunk: torch.Tensor) -> torch.Tensor:
        """
        对 action chunk 进行 clamp。

        Args:
            action_chunk: [B, chunk_len, action_dim]

        Returns:
            clamped action_chunk
        """
        clamped = action_chunk.clone()
        clamped[..., 0:3] = clamped[..., 0:3].clamp(
            -self.max_delta_xyz, self.max_delta_xyz
        )
        clamped[..., 3:6] = clamped[..., 3:6].clamp(-self.max_delta_rot, self.max_delta_rot)
        clamped[..., 6:7] = clamped[..., 6:7].clamp(
            -self.max_gripper_delta, self.max_gripper_delta
        )
        return clamped

    def act(
        self,
        obs: dict[str, Any],
        deterministic: bool = True,
        return_rl_token: bool = False,
    ) -> PI0RLTOutput | torch.Tensor:
        """
        获取 action。

        Args:
            obs: observation dict
            deterministic: True 时返回 mean
            return_rl_token: 是否返回 RL token

        Returns:
            action_chunk: [B, rl_chunk_len, action_dim]
            或 PI0RLTOutput (如果 return_rl_token=True)
        """
        with torch.no_grad():
            z_rl = self.get_rl_token(obs)
            proprio = self._get_proprio(obs)
            a_ref = self.get_reference_action_chunk(obs)

            a_pi, _ = self.actor(z_rl, proprio, a_ref, deterministic=deterministic)
            a_pi = self.clamp_action_chunk(a_pi)

        if return_rl_token:
            return PI0RLTOutput(
                action_chunk=a_pi,
                rl_token=z_rl,
                reference_action_chunk=a_ref,
            )
        return a_pi

    def _get_proprio(self, obs: dict[str, Any]) -> torch.Tensor:
        """从 obs 中提取 proprio"""
        if "proprio" in obs:
            proprio = obs["proprio"]
            if isinstance(proprio, torch.Tensor):
                return proprio.to(self.device)
            return torch.tensor(proprio, device=self.device)
        return torch.zeros(1, self.proprio_dim, device=self.device)

    def evaluate(
        self,
        obs: dict[str, Any],
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """
        评估给定 action chunk 的 Q value。

        Args:
            obs: observation dict
            action_chunk: [B, rl_chunk_len, action_dim]

        Returns:
            q_value: [B, 1]
        """
        with torch.no_grad():
            z_rl = self.get_rl_token(obs)
            proprio = self._get_proprio(obs)

            q1, q2 = self.critic(z_rl, proprio, action_chunk)
            return torch.min(q1, q2)

    def forward(
        self,
        obs: dict[str, Any],
        a_ref: torch.Tensor | None = None,
        deterministic: bool = True,
    ) -> PI0RLTOutput:
        """
        前向传播。

        Args:
            obs: observation dict
            a_ref: 可选的 reference action chunk（如果不提供则自动从 VLA 获取）
            deterministic: 是否 deterministic

        Returns:
            PI0RLTOutput
        """
        z_rl = self.get_rl_token(obs)
        proprio = self._get_proprio(obs)

        if a_ref is None:
            a_ref = self.get_reference_action_chunk(obs)

        a_pi, dist = self.actor(z_rl, proprio, a_ref, deterministic=deterministic)
        a_pi = self.clamp_action_chunk(a_pi)

        return PI0RLTOutput(
            action_chunk=a_pi,
            rl_token=z_rl,
            reference_action_chunk=a_ref,
        )

    def act_single_step(
        self,
        obs: dict[str, Any],
        step_idx: int = 0,
    ) -> torch.Tensor:
        """
        获取单个 step 的 action（从 action chunk 中提取）。

        Args:
            obs: observation dict
            step_idx: 从 chunk 中提取的 step 索引

        Returns:
            action: [action_dim]
        """
        action_chunk = self.act(obs, deterministic=True)
        return action_chunk[0, step_idx]

    def get_actor_params(self) -> dict[str, torch.Tensor]:
        """获取 actor 参数"""
        return self.actor.state_dict()

    def load_actor_params(self, state_dict: dict[str, torch.Tensor]):
        """加载 actor 参数"""
        self.actor.load_state_dict(state_dict)

    def get_critic_params(self) -> dict[str, torch.Tensor]:
        """获取 critic 参数"""
        return self.critic.state_dict()

    def load_critic_params(self, state_dict: dict[str, torch.Tensor]):
        """加载 critic 参数"""
        self.critic.load_state_dict(state_dict)


def create_pi0_rlt_policy(config: dict[str, Any], device: str = "cuda") -> PI0RLTPolicy:
    """创建 PI0RLT 策略的便捷函数"""
    return PI0RLTPolicy(config=config, device=device)

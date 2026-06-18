"""
PI0-RLT Configuration.

Configuration dataclass for PI0 RL Token policy.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PI0RLTConfig:
    # Model paths
    pretrained_path: str | None = None
    rl_token_encoder_path: str | None = None

    # VLA settings
    freeze_vla: bool = True
    vla_hidden_dim: int = 1536  # PI0 has larger hidden dim
    vla_action_dim: int = 7
    vla_horizon: int = 16

    # RL Token settings
    freeze_rl_token_encoder: bool = True
    rl_token_hidden_dim: int = 1536
    rl_token_dim: int = 256
    rl_token_num_layers: int = 2
    rl_token_num_heads: int = 4
    rl_token_target_std: float = 0.5
    rl_token_lambda_std: float = 0.01

    # Action settings
    action_dim: int = 7
    proprio_dim: int = 14  # eef_pose(7) + gripper_width(1) + joint_pos(6) = 14
    rl_chunk_len: int = 8
    execute_prefix: int = 4
    store_stride: int = 1

    # Actor settings
    actor_type: str = "gaussian_chunk_actor"
    actor_hidden_dim: int = 256
    actor_num_layers: int = 2
    actor_fixed_std: float = 0.05

    # Critic settings
    critic_type: str = "twin_q_chunk_critic"
    critic_hidden_dim: int = 256
    critic_num_layers: int = 2

    # RL settings
    algorithm: str = "td3_style_rlt"
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    utd_ratio: int = 4
    lambda_bc: float = 0.1
    reference_dropout: float = 0.5
    target_policy_noise: float = 0.05
    target_noise_clip: float = 0.15
    grad_clip: float = 10.0

    # Replay buffer
    replay_capacity: int = 100000
    replay_min_size: int = 500

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "PI0RLTConfig":
        """从字典创建配置"""
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

"""
RL Tokenizer: RLTokenEncoder and RLTokenDecoder

将 VLA token embeddings 压缩为 compact RL token (encoder)，
以及用 RL token 重建 VLA embeddings (decoder，仅用于预训练)。
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RLTokenConfig:
    hidden_dim: int = 1024
    num_layers: int = 2
    num_heads: int = 4
    dim_feedforward_mult: int = 4
    activation: str = "gelu"
    target_token_std: float = 0.5
    lambda_std: float = 0.01


class RLTokenEncoder(nn.Module):
    """
    输入 frozen VLA token embeddings，append learnable <rl> token，
    通过轻量 Transformer encoder 得到 RL token。

    预训练完成后保留，在线 RL 阶段冻结。
    输出维度 = hidden_dim = 1024。
    """

    def __init__(self, config: RLTokenConfig):
        super().__init__()
        self.config = config

        self.rl_query = nn.Parameter(torch.randn(1, 1, config.hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * config.dim_feedforward_mult,
            batch_first=True,
            activation=config.activation,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.rl_query)

    def forward(self, vla_token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vla_token_embeddings: [B, N, hidden_dim] VLA 内部 token embeddings

        Returns:
            z_rl: [B, hidden_dim] RL token
        """
        b = vla_token_embeddings.shape[0]
        rl_query = self.rl_query.expand(b, -1, -1)

        x = torch.cat([vla_token_embeddings, rl_query], dim=1)
        h = self.encoder(x)

        z_rl = h[:, -1]  # rl_query 对应位置的输出，不做投影
        return z_rl

    def forward_with_stats(
        self, vla_token_embeddings: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """返回 forward 结果及统计信息，用于日志。"""
        z_rl = self.forward(vla_token_embeddings)

        return {
            "z_rl": z_rl,
            "z_mean": z_rl.mean(dim=0),
            "z_std": z_rl.std(dim=0).mean(),
            "z_norm": z_rl.norm(dim=-1).mean(),
        }


class RLTokenDecoder(nn.Module):
    """
    仅用于 RL token 预训练阶段。
    用 z_rl 重建 frozen VLA token embeddings。
    在线 RL 阶段丢弃。
    """

    def __init__(self, config: RLTokenConfig):
        super().__init__()
        self.config = config

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * config.dim_feedforward_mult,
            batch_first=True,
            activation=config.activation,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_layers)
        self.out = nn.Linear(config.hidden_dim, config.hidden_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        z_rl: torch.Tensor,
        target_queries: Optional[torch.Tensor] = None,
        target_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            z_rl: [B, hidden_dim] RL token
            target_queries: [B, N, hidden_dim] 可学习的 query tokens
            target_embeddings: [B, N, hidden_dim] 用于 shifted reconstruction 的 target

        Returns:
            pred_embeddings: [B, N, hidden_dim] 重建的 embeddings
        """
        memory = z_rl.unsqueeze(1)  # [B, 1, hidden_dim]，直接用不做投影

        if target_queries is not None:
            h = self.decoder(tgt=target_queries, memory=memory)
        elif target_embeddings is not None:
            h = self.decoder(tgt=target_embeddings, memory=memory)
        else:
            raise ValueError("Must provide either target_queries or target_embeddings")

        return self.out(h)


class RLTokenPretrainModel(nn.Module):
    """
    预训练阶段使用的完整模型：Encoder + Decoder。
    预训练完成后只保留 encoder。
    """

    def __init__(self, config: RLTokenConfig):
        super().__init__()
        self.encoder = RLTokenEncoder(config)
        self.decoder = RLTokenDecoder(config)
        self.config = config

    def forward(self, vla_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            vla_embeddings: [B, N, hidden_dim]

        Returns:
            z_rl: [B, hidden_dim]
            pred_embeddings: [B, N, hidden_dim]
        """
        z_rl = self.encoder(vla_embeddings)
        pred_embeddings = self.decoder(z_rl, target_embeddings=vla_embeddings)
        return z_rl, pred_embeddings

    def compute_pretrain_loss(
        self, vla_embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """
        计算预训练 loss。

        Args:
            vla_embeddings: [B, N, hidden_dim] frozen VLA embeddings

        Returns:
            loss: 总 loss
            metrics: 日志字典
        """
        with torch.no_grad():
            target_emb = vla_embeddings.detach()

        z_rl = self.encoder(vla_embeddings)
        pred_emb = self.decoder(z_rl, target_embeddings=vla_embeddings)

        recon_loss = F.mse_loss(pred_emb, target_emb)

        z_std = z_rl.std(dim=0).mean()
        std_reg = F.relu(torch.tensor(self.config.target_token_std, device=z_rl.device) - z_std)

        loss = recon_loss + self.config.lambda_std * std_reg

        metrics = {
            "rl_token_recon_loss": recon_loss.item(),
            "rl_token_std": z_std.item(),
            "rl_token_mean": z_rl.mean().item(),
            "rl_token_norm": z_rl.norm(dim=-1).mean().item(),
            "pred_embedding_norm": pred_emb.norm(dim=-1).mean().item(),
            "target_embedding_norm": target_emb.norm(dim=-1).mean().item(),
            "std_reg": std_reg.item(),
        }

        return loss, metrics

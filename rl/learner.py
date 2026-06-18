"""
RL Token Learner Process.

在线训练进程，负责：
- 从 Actor 接收 transitions
- 混合采样 replay buffer
- TD3-style RLT 更新
- 参数同步到 Actor
"""

import time
from dataclasses import dataclass
from multiprocessing import Queue
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class LearnerConfig:
    """Learner 配置"""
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

    batch_size: int = 256
    start_learning_after_steps: int = 500

    sync_interval: int = 10
    max_queue_size: int = 100

    save_interval: int = 1000
    log_interval: int = 10


class RLTokenLearnerProcess:
    """
    RL Token Learner Process。

    职责：
    1. 从 Actor 接收 transitions
    2. 存入 replay buffer
    3. 混合采样
    4. TD3-style 更新
    5. 参数同步到 Actor
    6. 日志记录
    """

    def __init__(
        self,
        policy: nn.Module,
        replay_buffer: Any,
        transition_queue: Queue | None = None,
        parameters_queue: Queue | None = None,
        config: LearnerConfig | dict | None = None,
        vla_model: nn.Module | None = None,
        rl_token_encoder: nn.Module | None = None,
        device: str = "cuda",
        output_dir: str = "outputs/learner",
    ):
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.replay_buffer = replay_buffer
        self.transition_queue = transition_queue
        self.parameters_queue = parameters_queue
        self.vla_model = vla_model.to(self.device) if vla_model is not None else None
        self.rl_token_encoder = rl_token_encoder.to(self.device) if rl_token_encoder is not None else None
        self.output_dir = output_dir

        if config is None:
            config = LearnerConfig()
        elif isinstance(config, dict):
            config = LearnerConfig(**config)
        self.config = config

        self._setup_optimizers()
        self._setup_updater()

        self.global_update_step = 0
        self._running = False

        self._stats = {
            "updates": 0,
            "transitions_received": 0,
            "transitions_rejected": 0,
            "synced_to_actor": 0,
            "save_count": 0,
        }

        self._metrics_history = []

    def _setup_optimizers(self):
        """设置优化器"""
        self.actor_optimizer = torch.optim.Adam(
            self.policy.actor.parameters(),
            lr=self.config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.policy.critic.parameters(),
            lr=self.config.critic_lr,
        )

    def _setup_updater(self):
        """设置 updater"""
        from .rlt_update import RLTUpdater, RLTUpdateConfig

        update_config = RLTUpdateConfig(
            gamma=self.config.gamma,
            tau=self.config.tau,
            policy_delay=self.config.policy_delay,
            utd_ratio=self.config.utd_ratio,
            lambda_bc=self.config.lambda_bc,
            reference_dropout=self.config.reference_dropout,
            target_policy_noise=self.config.target_policy_noise,
            target_noise_clip=self.config.target_noise_clip,
            grad_clip=self.config.grad_clip,
        )

        self.updater = RLTUpdater(
            actor=self.policy.actor,
            critic=self.policy.critic,
            target_actor=self.policy.target_actor,
            target_critic=self.policy.target_critic,
            actor_optimizer=self.actor_optimizer,
            critic_optimizer=self.critic_optimizer,
            config=update_config,
            device=self.device,
        )

    def run(self):
        """主循环"""
        self._running = True
        print("[Learner] Starting learner process...")

        last_log_time = time.time()

        while self._running:
            self._receive_transitions_from_actor()

            if self.replay_buffer.size < self.config.start_learning_after_steps:
                if self.global_update_step % self.config.log_interval == 0:
                    print(f"[Learner] Buffer size: {self.replay_buffer.size} / {self.config.start_learning_after_steps}")
                time.sleep(0.1)
                continue

            metrics = self._train_step()

            self.global_update_step += 1
            self._stats["updates"] += 1

            if self.global_update_step % self.config.sync_interval == 0:
                self._sync_params_to_actor()

            if self.global_update_step % self.config.log_interval == 0:
                self._log_metrics(metrics)

            if self.global_update_step % self.config.save_interval == 0:
                self._save_checkpoint()

            elapsed = time.time() - last_log_time
            if elapsed > 1.0:
                last_log_time = time.time()

        print("[Learner] Learner process stopped.")

    def _receive_transitions_from_actor(self):
        """从 Actor 接收 transitions"""
        if self.transition_queue is None:
            return

        received = 0
        while not self.transition_queue.empty() and received < self.config.max_queue_size:
            try:
                transition = self.transition_queue.get_nowait()
                self.replay_buffer.add(transition)
                received += 1
                self._stats["transitions_received"] += 1
            except Exception:
                break

    def _train_step(self) -> dict:
        """执行一次训练步骤"""
        batch = self.replay_buffer.sample_mixed(self.config.batch_size)

        batch = self._to_device(batch)

        metrics = self.updater.step(
            batch=batch,
            vla_model=self.vla_model,
            rl_token_encoder=self.rl_token_encoder,
        )

        batch_size = batch["reward"].shape[0]
        metrics["batch_size"] = batch_size
        metrics["replay_size"] = self.replay_buffer.size
        metrics["global_step"] = self.global_update_step

        self._metrics_history.append(metrics)
        if len(self._metrics_history) > 100:
            self._metrics_history.pop(0)

        return metrics

    def _to_device(self, batch: dict) -> dict:
        """将 batch 移到 device"""
        result = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            elif isinstance(v, list):
                result[k] = v
            else:
                result[k] = v
        return result

    def _sync_params_to_actor(self):
        """同步参数到 Actor"""
        if self.parameters_queue is None:
            return

        payload = {
            "actor_state_dict": self.policy.get_actor_params(),
            "version": self.global_update_step,
        }

        try:
            if self.parameters_queue.full():
                try:
                    self.parameters_queue.get_nowait()
                except Exception:
                    pass
            self.parameters_queue.put_nowait(payload)
            self._stats["synced_to_actor"] += 1
        except Exception as e:
            print(f"[Learner] Failed to sync params: {e}")

    def _log_metrics(self, metrics: dict):
        """记录 metrics"""
        msg = f"[Step {self.global_update_step}] "
        for key, value in metrics.items():
            if isinstance(value, float):
                msg += f"{key}={value:.4f} "
        print(msg)

    def _save_checkpoint(self):
        """保存 checkpoint"""
        import os
        os.makedirs(self.output_dir, exist_ok=True)

        checkpoint = {
            "global_step": self.global_update_step,
            "actor_state_dict": self.policy.get_actor_params(),
            "critic_state_dict": self.policy.get_critic_params(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "stats": self._stats,
        }

        path = os.path.join(self.output_dir, f"checkpoint_{self.global_update_step}.pt")
        torch.save(checkpoint, path)

        latest_path = os.path.join(self.output_dir, "latest.pt")
        torch.save(checkpoint, latest_path)

        self._stats["save_count"] += 1
        print(f"[Learner] Saved checkpoint to {path}")

    def stop(self):
        """停止 learner"""
        self._running = False

    def get_stats(self) -> dict:
        """获取统计信息"""
        stats = self._stats.copy()
        stats["global_update_step"] = self.global_update_step
        stats["replay_size"] = self.replay_buffer.size
        stats["ready_for_training"] = self.replay_buffer.ready_for_training

        if self._metrics_history:
            recent = self._metrics_history[-10:]
            stats["avg_critic_loss"] = np.mean([m.get("critic/critic_loss", 0) for m in recent])
            stats["avg_actor_loss"] = np.mean([m.get("actor/actor_loss", 0) for m in recent])
            stats["avg_q"] = np.mean([m.get("actor/q_pi_mean", 0) for m in recent])

        return stats


def create_learner_process(
    policy: nn.Module,
    replay_buffer: Any,
    config: dict,
    vla_model: nn.Module | None = None,
    rl_token_encoder: nn.Module | None = None,
    transition_queue: Queue | None = None,
    parameters_queue: Queue | None = None,
    device: str = "cuda",
) -> RLTokenLearnerProcess:
    """创建 learner process 的便捷函数"""
    return RLTokenLearnerProcess(
        policy=policy,
        replay_buffer=replay_buffer,
        transition_queue=transition_queue,
        parameters_queue=parameters_queue,
        config=config,
        vla_model=vla_model,
        rl_token_encoder=rl_token_encoder,
        device=device,
    )

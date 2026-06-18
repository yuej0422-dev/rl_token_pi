"""
RL Metrics Tracking.

用于记录和报告 RL 训练的各种指标。
"""

from dataclasses import dataclass, field
from typing import Any
import time

import numpy as np


@dataclass
class MetricsTracker:
    """
    Metrics 跟踪器。

    记录和汇总各种 RL 指标。
    """

    window_size: int = 100
    log_interval: int = 10

    _metrics: dict[str, list] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    _start_time: float = field(default_factory=time.time)
    _step: int = 0

    def record(self, name: str, value: float | int):
        """记录一个指标值"""
        if name not in self._metrics:
            self._metrics[name] = []
        self._metrics[name].append(value)

        if len(self._metrics[name]) > self.window_size:
            self._metrics[name].pop(0)

    def increment(self, name: str, amount: int = 1):
        """递增一个计数器"""
        if name not in self._counters:
            self._counters[name] = 0
        self._counters[name] += amount

    def get(self, name: str) -> dict[str, float]:
        """获取指标的统计信息"""
        if name not in self._metrics or len(self._metrics[name]) == 0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}

        values = np.array(self._metrics[name])
        return {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "count": len(values),
        }

    def get_counter(self, name: str) -> int:
        """获取计数器值"""
        return self._counters.get(name, 0)

    def step(self):
        """步进"""
        self._step += 1

    def should_log(self) -> bool:
        """是否应该记录日志"""
        return self._step % self.log_interval == 0

    def get_summary(self) -> dict[str, Any]:
        """获取所有指标的摘要"""
        summary = {
            "step": self._step,
            "elapsed_time": time.time() - self._start_time,
        }

        for name in self._metrics:
            stats = self.get(name)
            summary[f"{name}_mean"] = stats["mean"]
            summary[f"{name}_std"] = stats["std"]
            summary[f"{name}_min"] = stats["min"]
            summary[f"{name}_max"] = stats["max"]

        for name, value in self._counters.items():
            summary[name] = value

        return summary

    def reset(self):
        """重置所有指标"""
        self._metrics.clear()
        self._counters.clear()
        self._start_time = time.time()
        self._step = 0


class RLMetricsCalculator:
    """
    RL 指标计算器。

    计算 episode-level 和 step-level 的指标。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """重置"""
        self.episode_rewards = []
        self.episode_lengths = []
        self.critic_losses = []
        self.actor_losses = []
        self.q_values = []
        self.interventions = []
        self.successes = []
        self.failures = []

        self._current_episode_reward = 0.0
        self._current_episode_length = 0

    def step(self, reward: float, done: bool = False, **kwargs):
        """记录一步"""
        self._current_episode_reward += reward
        self._current_episode_length += 1

        if done:
            self.episode_rewards.append(self._current_episode_reward)
            self.episode_lengths.append(self._current_episode_length)
            self._current_episode_reward = 0.0
            self._current_episode_length = 0

        if "critic_loss" in kwargs:
            self.critic_losses.append(kwargs["critic_loss"])
        if "actor_loss" in kwargs:
            self.actor_losses.append(kwargs["actor_loss"])
        if "q_value" in kwargs:
            self.q_values.append(kwargs["q_value"])
        if "intervention" in kwargs:
            self.interventions.append(kwargs["intervention"])
        if "success" in kwargs:
            self.successes.append(kwargs["success"])
        if "failure" in kwargs:
            self.failures.append(kwargs["failure"])

    def get_episode_stats(self) -> dict[str, float]:
        """获取 episode 统计"""
        if not self.episode_rewards:
            return {
                "episode_reward_mean": 0.0,
                "episode_reward_std": 0.0,
                "episode_length_mean": 0.0,
                "episode_length_std": 0.0,
                "num_episodes": 0,
            }

        return {
            "episode_reward_mean": float(np.mean(self.episode_rewards)),
            "episode_reward_std": float(np.std(self.episode_rewards)),
            "episode_length_mean": float(np.mean(self.episode_lengths)),
            "episode_length_std": float(np.std(self.episode_lengths)),
            "num_episodes": len(self.episode_rewards),
        }

    def get_training_stats(self) -> dict[str, float]:
        """获取训练统计"""
        stats = {}

        if self.critic_losses:
            stats["critic_loss_mean"] = float(np.mean(self.critic_losses[-100:]))
        if self.actor_losses:
            stats["actor_loss_mean"] = float(np.mean(self.actor_losses[-100:]))
        if self.q_values:
            stats["q_value_mean"] = float(np.mean(self.q_values[-100:]))

        return stats

    def get_success_rate(self) -> float:
        """计算成功率"""
        if not self.successes:
            return 0.0
        labeled = self.successes + self.failures
        if not labeled:
            return 0.0
        return sum(self.successes) / len(labeled)

    def get_intervention_rate(self) -> float:
        """计算干预率"""
        if not self.interventions:
            return 0.0
        total_steps = len(self.interventions)
        if total_steps == 0:
            return 0.0
        return sum(self.interventions) / total_steps

    def get_full_stats(self) -> dict[str, float]:
        """获取所有统计"""
        stats = self.get_episode_stats()
        stats.update(self.get_training_stats())
        stats["success_rate"] = self.get_success_rate()
        stats["intervention_rate"] = self.get_intervention_rate()
        return stats


def format_metrics(metrics: dict[str, Any], prefix: str = "") -> str:
    """格式化 metrics 为可读字符串"""
    lines = []
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            if abs(value) < 0.001:
                lines.append(f"{prefix}{key}: {value:.2e}")
            else:
                lines.append(f"{prefix}{key}: {value:.4f}")
        else:
            lines.append(f"{prefix}{key}: {value}")
    return "\n".join(lines)


class WandbLogger:
    """Wandb logger wrapper"""

    def __init__(self, project: str, name: str | None = None, config: dict | None = None):
        self.project = project
        self.name = name
        self.config = config
        self._enabled = False

        try:
            import wandb
            wandb.init(project=project, name=name, config=config)
            self._enabled = True
            self._wandb = wandb
        except ImportError:
            print("[WandbLogger] wandb not installed, logging disabled")

    def log(self, metrics: dict[str, Any], step: int | None = None):
        """记录 metrics"""
        if not self._enabled:
            return

        if step is not None:
            self._wandb.log(metrics, step=step)
        else:
            self._wandb.log(metrics)

    def finish(self):
        """结束 logging"""
        if self._enabled:
            self._wandb.finish()

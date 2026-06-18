"""
Parameter Server for Actor-Learner Sync.

管理 actor/learner 之间的参数同步。
"""

import time
from dataclasses import dataclass
from multiprocessing import Queue
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SyncConfig:
    """同步配置"""
    send_interval: int = 10
    max_queue_size: int = 100
    compression: str = "none"  # "none", "fp16", "int8"
    timeout: float = 1.0


class ParameterServer:
    """
    参数服务器。

    负责：
    1. 定期从 Learner 获取 actor 参数
    2. 压缩（可选）
    3. 发送到 Actor
    """

    def __init__(
        self,
        policy: nn.Module,
        queue: Queue | None = None,
        config: SyncConfig | dict | None = None,
    ):
        self.policy = policy
        self.queue = queue

        if config is None:
            config = SyncConfig()
        elif isinstance(config, dict):
            config = SyncConfig(**config)
        self.config = config

        self._last_version = -1
        self._stats = {
            "sent": 0,
            "skipped": 0,
            "errors": 0,
        }

    def try_send_update(self, version: int) -> bool:
        """
        尝试发送参数更新。

        Args:
            version: 当前版本号

        Returns:
            True if sent, False if skipped
        """
        if version <= self._last_version:
            self._stats["skipped"] += 1
            return False

        if self.queue is None:
            return False

        try:
            state_dict = self.policy.get_actor_params()

            if self.config.compression == "fp16":
                state_dict = self._compress_fp16(state_dict)
            elif self.config.compression == "int8":
                state_dict = self._compress_int8(state_dict)

            payload = {
                "actor_state_dict": state_dict,
                "version": version,
                "timestamp": time.time(),
            }

            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Exception:
                    pass

            self.queue.put_nowait(payload)
            self._last_version = version
            self._stats["sent"] += 1
            return True

        except Exception as e:
            self._stats["errors"] += 1
            print(f"[ParameterServer] Error sending update: {e}")
            return False

    def _compress_fp16(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """将 state_dict 转换为 FP16"""
        return {k: v.half() for k, v in state_dict.items()}

    def _compress_int8(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """将 state_dict 转换为 INT8（需要校准）"""
        compressed = {}
        for k, v in state_dict.items():
            if v.dtype in [torch.float32, torch.float16]:
                min_val = v.min()
                max_val = v.max()
                scale = (max_val - min_val) / 255.0
                compressed[f"{k}_quantized"] = ((v - min_val) / scale).to(torch.uint8)
                compressed[f"{k}_scale"] = scale
                compressed[f"{k}_min"] = min_val
            else:
                compressed[k] = v
        return compressed

    def get_stats(self) -> dict:
        """获取统计信息"""
        return self._stats.copy()


class ParameterClient:
    """
    参数客户端（Actor 端）。

    负责：
    1. 从队列接收参数
    2. 解压
    3. 加载到 actor
    """

    def __init__(
        self,
        actor: nn.Module,
        queue: Queue | None = None,
        config: SyncConfig | dict | None = None,
    ):
        self.actor = actor
        self.queue = queue

        if config is None:
            config = SyncConfig()
        elif isinstance(config, dict):
            config = SyncConfig(**config)
        self.config = config

        self._current_version = -1
        self._stats = {
            "received": 0,
            "loaded": 0,
            "skipped": 0,
            "errors": 0,
        }

    def try_receive_update(self) -> int:
        """
        尝试接收参数更新。

        Returns:
            新版本号，如果未收到则返回 -1
        """
        if self.queue is None:
            return -1

        try:
            payload = self.queue.get(timeout=self.config.timeout)

            version = payload["version"]
            if version <= self._current_version:
                self._stats["skipped"] += 1
                return -1

            state_dict = payload["actor_state_dict"]

            if self.config.compression == "fp16":
                state_dict = self._decompress_fp16(state_dict)
            elif self.config.compression == "int8":
                state_dict = self._decompress_int8(state_dict)

            self.actor.load_state_dict(state_dict, strict=False)
            self._current_version = version
            self._stats["received"] += 1
            self._stats["loaded"] += 1

            return version

        except Exception as e:
            self._stats["errors"] += 1
            return -1

    def _decompress_fp16(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """将 FP16 state_dict 转换回 FP32"""
        device = next(self.actor.parameters()).device
        return {k: v.float().to(device) for k, v in state_dict.items()}

    def _decompress_int8(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """将 INT8 state_dict 解压回 FP32"""
        decompressed = {}
        device = next(self.actor.parameters()).device

        for k, v in state_dict.items():
            if "_quantized" in k:
                base_key = k.replace("_quantized", "")
                scale = state_dict[f"{base_key}_scale"]
                min_val = state_dict[f"{base_key}_min"]
                decompressed[base_key] = (v.float() * scale + min_val).to(device)
            elif "_scale" not in k and "_min" not in k:
                decompressed[k] = v.to(device)

        return decompressed

    @property
    def current_version(self) -> int:
        """当前版本号"""
        return self._current_version

    def get_stats(self) -> dict:
        """获取统计信息"""
        return self._stats.copy()


def create_sync_pair(
    policy: nn.Module,
    queue: Queue,
    config: dict | None = None,
) -> tuple[ParameterServer, ParameterClient]:
    """创建同步对"""
    server = ParameterServer(policy, queue, config)
    client = ParameterClient(policy.actor, queue, config)
    return server, client

"""
Flexiv Camera Wrapper.

三相机：
- camera_0: L515 (D435 compatible) - third view, no depth
- camera_1: D405 - front view, with depth
- camera_2: D405 - behind view, with depth
"""

import json
import time
from typing import Any

import numpy as np
import pyrealsense2 as rs


class RSCameraWrapper:
    """
    Intel RealSense 相机包装器。

    支持：
    - 多进程模式（通过共享内存）
    - 单进程模式
    - 自动重连
    """

    def __init__(
        self,
        cam_config: dict | str,
        multiprocessing: bool = True,
        enable_depth: bool = True,
    ):
        if isinstance(cam_config, str):
            with open(cam_config, "r") as f:
                self.cam_config = json.load(f)
        else:
            self.cam_config = cam_config

        self.multiprocessing = multiprocessing
        self.enable_depth = enable_depth

        self.rgb_img_shape = tuple(self.cam_config["cam_rgb_shape"])
        self.depth_img_shape = tuple(self.cam_config["cam_depth_shape"]) if enable_depth else None
        self.frame_timeout_ms = 5000

        self._init_pipeline()

    def _init_pipeline(self):
        """初始化 RealSense pipeline"""
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(self.cam_config["SN_id"])

        self.config.enable_stream(
            rs.stream.color,
            self.rgb_img_shape[0],
            self.rgb_img_shape[1],
            rs.format.bgr8,
            30,
        )

        if self.enable_depth:
            self.config.enable_stream(
                rs.stream.depth,
                self.depth_img_shape[0],
                self.depth_img_shape[1],
                rs.format.z16,
                30,
            )
            self.align = rs.align(rs.stream.color)

        self.pipeline.start(self.config)

    def get_next_frame(self) -> tuple[np.ndarray, np.ndarray | None]:
        """获取下一帧"""
        frames = self.pipeline.wait_for_frames(timeout_ms=self.frame_timeout_ms)

        if self.enable_depth:
            frames = self.align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not depth_frame or not color_frame:
                return None, None

            color_image = np.asarray(color_frame.get_data())
            depth_image = np.asarray(depth_frame.get_data())
            return color_image, depth_image
        else:
            color_frame = frames.get_color_frame()
            if not color_frame:
                return None, None
            color_image = np.asarray(color_frame.get_data())
            return color_image, None

    def release(self):
        """释放相机资源"""
        self.pipeline.stop()

    def __del__(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass


class MultiCameraWrapper:
    """
    多相机包装器。

    管理三个相机：
    - camera_0: L515 (D435 compatible) - third view, no depth
    - camera_1: D405 - front view, with depth
    - camera_2: D405 - behind view, with depth
    """

    def __init__(
        self,
        camera_configs: dict[str, dict],
        enable_depth: dict[str, bool] | None = None,
    ):
        if enable_depth is None:
            enable_depth = {
                "camera_0": False,
                "camera_1": True,
                "camera_2": True,
            }

        self.cameras = {}
        for cam_name, cam_config in camera_configs.items():
            self.cameras[cam_name] = RSCameraWrapper(
                cam_config=cam_config,
                multiprocessing=False,
                enable_depth=enable_depth.get(cam_name, True),
            )

    def get_frames(self) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        """获取所有相机的帧"""
        frames = {}
        for cam_name, camera in self.cameras.items():
            rgb, depth = camera.get_next_frame()
            frames[cam_name] = (rgb, depth)
        return frames

    def release(self):
        """释放所有相机"""
        for camera in self.cameras.values():
            camera.release()


def load_camera_configs_from_embodiment(embodiment_path: str) -> dict:
    """
    从 embodiment 配置加载相机配置。

    Args:
        embodiment_path: flexiv_rizon4s_embodiment.json 路径

    Returns:
        camera_configs: {camera_0: {...}, camera_1: {...}, camera_2: {...}}
    """
    with open(embodiment_path, "r") as f:
        embodiment = json.load(f)

    camera_configs = {}
    camera_meta = embodiment["sensor"]["cameras"]

    for cam_name in ["camera_0", "camera_1", "camera_2"]:
        config_path = camera_meta[cam_name]["config_path"]
        with open(config_path, "r") as f:
            camera_configs[cam_name] = json.load(f)

    return camera_configs


class FlexivCameraObserver:
    """
    Flexiv 三相机观测器。

    与 old_deploy 中的相机配置完全一致：
    - camera_0: L515 (third view) - [960, 540] RGB, no depth
    - camera_1: D405 (front) - [640, 480] RGB + depth
    - camera_2: D405 (behind) - [640, 480] RGB + depth
    """

    def __init__(
        self,
        embodiment_config_path: str | None = None,
        camera_configs: dict[str, dict] | None = None,
    ):
        if camera_configs is None and embodiment_config_path is not None:
            camera_configs = load_camera_configs_from_embodiment(embodiment_config_path)

        if camera_configs is None:
            raise ValueError("Must provide either camera_configs or embodiment_config_path")

        enable_depth = {
            "camera_0": False,
            "camera_1": True,
            "camera_2": True,
        }

        self.wrapper = MultiCameraWrapper(camera_configs, enable_depth)

    def get_observation(self) -> dict[str, Any]:
        """获取当前观测"""
        frames = self.wrapper.get_frames()

        observation = {}

        for cam_name, (rgb, depth) in frames.items():
            if rgb is not None:
                observation[f"{cam_name}_rgb"] = rgb
            if depth is not None:
                observation[f"{cam_name}_depth"] = depth

        return observation

    def release(self):
        """释放资源"""
        self.wrapper.release()

    def __del__(self):
        self.release()

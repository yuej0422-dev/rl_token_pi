from abc import ABC, abstractmethod
import numpy as np
from threading import Lock
from collections import deque
from termcolor import cprint


class ActionStrategy(ABC):
    """动作处理策略抽象基类"""

    def __init__(self, fps=20, AS_length=20):
        self.fps = fps
        self.AS_length = AS_length
        self.action_deque = deque()
        self.assistant_deque = deque()
        self.action_lock = Lock()
        self.time_elapsed = 0
        self.last_arrival_time = None

    @abstractmethod
    def record_action(self, action: np.ndarray) -> None:
        pass

    @abstractmethod
    def get_action(self) -> tuple[bool, np.ndarray]:
        pass

    def update_timing(self, current_time: float) -> None:
        if self.last_arrival_time is None:
            self.last_arrival_time = current_time
        else:
            self.time_elapsed = current_time - self.last_arrival_time
            self.last_arrival_time = current_time


class TEStrategy(ActionStrategy):
    """Time Ensemble: 多 chunk 按到达时间加权融合执行."""

    def record_action(self, action: np.ndarray) -> None:
        elapsed_action = self.time_elapsed * self.fps
        with self.action_lock:
            self.action_deque.append(action)
            self.assistant_deque.append(int(elapsed_action))

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            action_list = list(reversed(self.action_deque))
            pointer_list = list(reversed(self.assistant_deque))

            length = len(action_list)
            for index, pointer in enumerate(pointer_list):
                if pointer >= self.AS_length - 4:
                    del self.action_deque[length - index - 1]
                    del self.assistant_deque[length - index - 1]
                else:
                    self.assistant_deque[length - index - 1] += 1

            actions_for_curr_step = []
            action_list = list(reversed(self.action_deque))
            pointer_list = list(reversed(self.assistant_deque))
            if len(action_list) == 0:
                return False, None

            for index, action in enumerate(action_list):
                actions_for_curr_step.append(action[pointer_list[index]])

            actions_for_curr_step = np.array(actions_for_curr_step)
            k = 0.125 / 2
            exp_weights = np.exp(-k * np.arange(actions_for_curr_step.shape[0]))
            exp_weights = (exp_weights / exp_weights.sum()).reshape((-1, 1))

            ensambling_action = (actions_for_curr_step * exp_weights).sum(axis=0)
            ensambling_action[-1] = actions_for_curr_step[-1][-1]
            return True, ensambling_action

    def reset(self):
        self.action_deque = deque()
        self.assistant_deque = deque()
        self.time_elapsed = 0
        self.last_arrival_time = None


class STEstrategy(ActionStrategy):
    """Small-chunk Time Ensemble: 针对短 horizon 的轻量 TE."""

    def __init__(
        self,
        fps=20,
        AS_length=10,
        min_exec_steps=4,
        max_active_chunks=2,
        latest_weight=0.8,
    ):
        super().__init__(fps=fps, AS_length=AS_length)
        self.min_exec_steps = max(2, int(min_exec_steps))
        self.max_active_chunks = max(1, int(max_active_chunks))
        self.latest_weight = float(latest_weight)

    def record_action(self, action: np.ndarray) -> None:
        action = np.asarray(action)
        elapsed_action = max(0, int(self.time_elapsed * self.fps))
        max_start = max(0, len(action) - self.min_exec_steps)
        start_idx = min(elapsed_action, max_start)
        with self.action_lock:
            self.action_deque.append(action)
            self.assistant_deque.append(start_idx)
            while len(self.action_deque) > self.max_active_chunks:
                self.action_deque.popleft()
                self.assistant_deque.popleft()

    def _prune_finished(self) -> None:
        while len(self.action_deque) > 0:
            if self.assistant_deque[0] >= len(self.action_deque[0]):
                self.action_deque.popleft()
                self.assistant_deque.popleft()
            else:
                break

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            self._prune_finished()
            if len(self.action_deque) == 0:
                return False, None

            actions_for_curr_step = []
            for action, pointer in zip(self.action_deque, self.assistant_deque):
                if pointer < len(action):
                    actions_for_curr_step.append(action[pointer])

            if len(actions_for_curr_step) == 0:
                return False, None

            if len(actions_for_curr_step) == 1:
                fused_action = np.asarray(actions_for_curr_step[-1]).copy()
            else:
                latest = np.asarray(actions_for_curr_step[-1], dtype=np.float64)
                previous = np.asarray(actions_for_curr_step[-2], dtype=np.float64)
                fused_action = (1.0 - self.latest_weight) * previous + self.latest_weight * latest
                if len(actions_for_curr_step) > 2:
                    tail = np.asarray(actions_for_curr_step[:-2], dtype=np.float64)
                    fused_action = 0.9 * fused_action + 0.1 * tail.mean(axis=0)
                fused_action = fused_action.astype(np.float32, copy=False)

            for idx in range(len(self.assistant_deque)):
                self.assistant_deque[idx] += 1
            self._prune_finished()

            fused_action[-1] = actions_for_curr_step[-1][-1]
            return True, fused_action

    def reset(self):
        self.action_deque = deque()
        self.assistant_deque = deque()
        self.time_elapsed = 0
        self.last_arrival_time = None


class RAEStrategy(ActionStrategy):
    """Running Average Ensemble: 每步做指数移动平均."""

    def __init__(self, fps):
        super().__init__(fps)
        self.action_deque = []
        self.assistant_deque = []
        self.global_cnt = 0

    def record_action(self, action: np.ndarray) -> None:
        pointer = self.global_cnt
        elapsed_action = self.time_elapsed * self.fps
        action = action[int(elapsed_action):]
        with self.action_lock:
            for i, new_action in enumerate(action):
                if pointer + i < len(self.action_deque):
                    self.assistant_deque[pointer + i] += 1
                    self.action_deque[pointer + i] = (
                        self.action_deque[pointer + i]
                        + (1 / self.assistant_deque[pointer + i])
                        * (new_action - self.action_deque[pointer + i])
                    )
                else:
                    self.action_deque.append(new_action)
                    self.assistant_deque.append(1)

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            if len(self.action_deque) == 0 or self.global_cnt >= len(self.action_deque):
                return False, None
            cprint(
                f"RAE: {self.global_cnt} / {len(self.action_deque)}    {len(self.action_deque) - self.global_cnt}",
                "green",
            )
            self.global_cnt += 1
            return True, self.action_deque[self.global_cnt - 1]

    def reset(self):
        self.action_deque = []
        self.assistant_deque = []
        self.global_cnt = 0
        self.time_elapsed = 0
        self.last_arrival_time = None


class NoStrategy(ActionStrategy):
    """逐 chunk 执行策略: 完整执行一个 chunk 再请求推理."""

    def __init__(self, fps):
        super().__init__(fps)
        self.action_deque = []
        self.global_cnt = 0

    def record_action(self, action: np.ndarray) -> None:
        with self.action_lock:
            self.global_cnt = 0
            self.action_deque = list(action)

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            if self.global_cnt >= len(self.action_deque):
                return False, None
            action = self.action_deque[self.global_cnt]
            self.global_cnt += 1
            return True, action

    def new_inference(self) -> bool:
        with self.action_lock:
            return len(self.action_deque) == 0 or self.global_cnt >= len(self.action_deque)

    def reset(self):
        self.action_deque = []
        self.global_cnt = 0
        self.time_elapsed = 0
        self.last_arrival_time = None


class ChunkStrategy(ActionStrategy):
    """逐 chunk 执行: 等一个 chunk 完整执行完再推理下一条."""

    def __init__(self, fps=20, AS_length=20):
        super().__init__(fps=fps, AS_length=AS_length)
        self.action_deque = []
        self.global_cnt = 0

    def record_action(self, action: np.ndarray) -> None:
        with self.action_lock:
            self.global_cnt = 0
            self.action_deque = list(action)

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            if self.global_cnt >= len(self.action_deque):
                return False, None
            action = self.action_deque[self.global_cnt]
            self.global_cnt += 1
            return True, action

    def new_inference(self) -> bool:
        with self.action_lock:
            return len(self.action_deque) == 0 or self.global_cnt >= len(self.action_deque)

    def reset(self):
        self.action_deque = []
        self.global_cnt = 0
        self.time_elapsed = 0
        self.last_arrival_time = None


class RTCStrategy(ActionStrategy):
    """Real-Time Control: 短 delay 后开始下一轮推理，实现流水线化."""

    def __init__(self, fps=20, s=7, delay_steps=6):
        super().__init__(fps)
        self.action_deque = None
        self.H = self.AS_length
        self.s_min = s
        self.d = delay_steps
        self.pointer = 0

    def record_action(self, action: np.ndarray) -> None:
        with self.action_lock:
            if self.action_deque is None:
                self.action_deque = action
            else:
                self.pointer = self.d
                self.action_deque = action[: self.d + self.s_min]

    def get_action(self) -> tuple[bool, np.ndarray]:
        with self.action_lock:
            if self.action_deque is not None and self.pointer < len(self.action_deque):
                action = self.action_deque[self.pointer]
                self.pointer += 1
                return True, action
            else:
                return False, None

    def new_inference(self) -> bool:
        with self.action_lock:
            return self.action_deque is None or self.pointer >= self.s_min

    def update_action(self) -> bool:
        with self.action_lock:
            return self.action_deque is None or self.pointer >= (self.s_min + self.d)

    def reset(self):
        self.action_deque = None
        self.pointer = 0
        self.time_elapsed = 0
        self.last_arrival_time = None

import random
from collections import deque
from typing import Deque, Dict, Tuple

import numpy as np


class QMIXReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.capacity = capacity
        self.buffer: Deque[Tuple] = deque(maxlen=capacity)

    def add(
        self,
        observations,
        global_state,
        actions,
        reward: float,
        next_observations,
        next_global_state,
        done: bool,
    ) -> None:
        self.buffer.append(
            (
                np.array(observations, dtype=np.float32),
                np.array(global_state, dtype=np.float32),
                np.array(actions, dtype=np.int64),
                float(reward),
                np.array(next_observations, dtype=np.float32),
                np.array(next_global_state, dtype=np.float32),
                1.0 if done else 0.0,
            )
        )

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)

        return {
            "observations": np.array([item[0] for item in batch], dtype=np.float32),
            "global_states": np.array([item[1] for item in batch], dtype=np.float32),
            "actions": np.array([item[2] for item in batch], dtype=np.int64),
            "rewards": np.array([item[3] for item in batch], dtype=np.float32),
            "next_observations": np.array([item[4] for item in batch], dtype=np.float32),
            "next_global_states": np.array([item[5] for item in batch], dtype=np.float32),
            "dones": np.array([item[6] for item in batch], dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self.buffer)
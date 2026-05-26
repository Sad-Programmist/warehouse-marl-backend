import random
from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.capacity = capacity
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=capacity)

    def add(
        self,
        observation,
        action: int,
        reward: float,
        next_observation,
        done: bool,
    ) -> None:
        obs_array = np.array(observation, dtype=np.float32)
        next_obs_array = np.array(next_observation, dtype=np.float32)
        done_value = 1.0 if done else 0.0

        self.buffer.append(
            (
                obs_array,
                int(action),
                float(reward),
                next_obs_array,
                done_value,
            )
        )

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)

        observations = np.array([item[0] for item in batch], dtype=np.float32)
        actions = np.array([item[1] for item in batch], dtype=np.int64)
        rewards = np.array([item[2] for item in batch], dtype=np.float32)
        next_observations = np.array([item[3] for item in batch], dtype=np.float32)
        dones = np.array([item[4] for item in batch], dtype=np.float32)

        return {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "dones": dones,
        }

    def __len__(self) -> int:
        return len(self.buffer)
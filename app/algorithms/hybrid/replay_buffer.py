import random
from collections import deque
from typing import Deque, Dict, Tuple

import numpy as np


class HybridReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.capacity = capacity
        self.buffer: Deque[Tuple] = deque(maxlen=capacity)

    def add(
        self,
        observation,
        action_index: int,
        reward: float,
        next_observation,
        done: bool,
        action_mask,
        next_action_mask,
        guidance_action_index: int,
        guidance_weight: float,
    ) -> None:
        self.buffer.append(
            (
                np.array(observation, dtype=np.float32),
                int(action_index),
                float(reward),
                np.array(next_observation, dtype=np.float32),
                1.0 if done else 0.0,
                np.array(action_mask, dtype=np.float32),
                np.array(next_action_mask, dtype=np.float32),
                int(guidance_action_index),
                float(guidance_weight),
            )
        )

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)

        return {
            "observations": np.array([item[0] for item in batch], dtype=np.float32),
            "actions": np.array([item[1] for item in batch], dtype=np.int64),
            "rewards": np.array([item[2] for item in batch], dtype=np.float32),
            "next_observations": np.array([item[3] for item in batch], dtype=np.float32),
            "dones": np.array([item[4] for item in batch], dtype=np.float32),
            "action_masks": np.array([item[5] for item in batch], dtype=np.float32),
            "next_action_masks": np.array([item[6] for item in batch], dtype=np.float32),
            "guidance_actions": np.array([item[7] for item in batch], dtype=np.int64),
            "guidance_weights": np.array([item[8] for item in batch], dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self.buffer)
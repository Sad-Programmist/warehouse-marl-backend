import random
from typing import Dict, List

import numpy as np
import torch

from app.algorithms.common.action_space import INDEX_TO_ACTION


class EpsilonGreedyPolicy:
    def __init__(self, q_network, device: str = "cpu", seed: int = 42):
        self.q_network = q_network
        self.device = torch.device(device)
        self.random = random.Random(seed)

    def select_action_index(self, observation: List[float], epsilon: float) -> int:
        if self.random.random() < epsilon:
            return self.random.randint(0, len(INDEX_TO_ACTION) - 1)

        with torch.no_grad():
            obs_tensor = torch.tensor(
                np.array(observation, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)

            q_values = self.q_network(obs_tensor)
            action_index = int(torch.argmax(q_values, dim=1).item())
            return action_index

    def select_actions(
        self,
        observations: Dict[str, List[float]],
        epsilon: float,
    ) -> Dict[str, int]:
        actions = {}
        for agent_id, observation in observations.items():
            actions[agent_id] = self.select_action_index(observation, epsilon)
        return actions

    def select_action_strings(
        self,
        observations: Dict[str, List[float]],
        epsilon: float,
    ) -> Dict[str, str]:
        indexed_actions = self.select_actions(observations, epsilon)
        return {agent_id: INDEX_TO_ACTION[action_idx] for agent_id, action_idx in indexed_actions.items()}
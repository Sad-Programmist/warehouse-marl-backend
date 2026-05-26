from typing import Dict

import torch
import torch.nn as nn


class IDQNLearner:
    def __init__(
        self,
        q_network,
        target_network,
        optimizer,
        gamma: float = 0.99,
        device: str = "cpu",
    ):
        self.q_network = q_network
        self.target_network = target_network
        self.optimizer = optimizer
        self.gamma = gamma
        self.device = torch.device(device)
        self.loss_fn = nn.MSELoss()

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        observations = batch["observations"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_observations = batch["next_observations"].to(self.device)
        dones = batch["dones"].to(self.device)

        q_values = self.q_network(observations)
        chosen_q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(next_observations)
            max_next_q_values = torch.max(next_q_values, dim=1)[0]
            targets = rewards + self.gamma * max_next_q_values * (1.0 - dones)

        loss = self.loss_fn(chosen_q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())
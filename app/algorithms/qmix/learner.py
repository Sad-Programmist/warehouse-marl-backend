from typing import Dict

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_


class QMIXLearner:
    def __init__(
        self,
        agent_network,
        target_agent_network,
        mixer,
        target_mixer,
        optimizer,
        gamma: float = 0.99,
        device: str = "cpu",
        grad_clip_norm: float = 10.0,
    ):
        self.agent_network = agent_network
        self.target_agent_network = target_agent_network
        self.mixer = mixer
        self.target_mixer = target_mixer
        self.optimizer = optimizer
        self.gamma = gamma
        self.device = torch.device(device)
        self.grad_clip_norm = float(grad_clip_norm)

        # Более стабильная функция потерь для QMIX
        self.loss_fn = nn.SmoothL1Loss()

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        observations = batch["observations"].to(self.device)
        global_states = batch["global_states"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_observations = batch["next_observations"].to(self.device)
        next_global_states = batch["next_global_states"].to(self.device)
        dones = batch["dones"].to(self.device)

        # observations: [B, N, obs_dim]
        # actions: [B, N]

        agent_q_values = self.agent_network(observations)  # [B, N, A]
        chosen_agent_qs = agent_q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # [B, N]

        q_total = self.mixer(chosen_agent_qs, global_states)  # [B]

        with torch.no_grad():
            target_agent_q_values = self.target_agent_network(next_observations)  # [B, N, A]
            max_next_agent_qs = torch.max(target_agent_q_values, dim=-1)[0]  # [B, N]
            target_q_total = self.target_mixer(max_next_agent_qs, next_global_states)  # [B]
            targets = rewards + self.gamma * target_q_total * (1.0 - dones)

        loss = self.loss_fn(q_total, targets)

        self.optimizer.zero_grad()
        loss.backward()

        # gradient clipping для стабилизации
        parameters = list(self.agent_network.parameters()) + list(self.mixer.parameters())
        clip_grad_norm_(parameters, max_norm=self.grad_clip_norm)

        self.optimizer.step()

        return float(loss.item())
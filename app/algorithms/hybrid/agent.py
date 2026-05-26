from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

from app.algorithms.common.action_space import INDEX_TO_ACTION, NUM_ACTIONS
from app.algorithms.hybrid.network import HybridQNetwork
from app.algorithms.hybrid.replay_buffer import HybridReplayBuffer


class HybridAgent:
    def __init__(
        self,
        observation_dim: int,
        hidden_dim: int = 128,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_interval: int = 1000,
        grad_clip_norm: float = 10.0,
        imitation_coef: float = 0.2,
        td_loss_coef: float = 1.0,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.grad_clip_norm = float(grad_clip_norm)
        self.imitation_coef = float(imitation_coef)
        self.td_loss_coef = float(td_loss_coef)
        self.device = torch.device(device)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)

        self.q_network = HybridQNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_network = HybridQNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = HybridReplayBuffer(capacity=buffer_size)

        self.update_counter = 0

    def _sorted_agent_ids(self, observations_dict: Dict[str, List[float]]) -> List[str]:
        return sorted(observations_dict.keys())

    def _valid_action_indices_from_mask(self, action_mask) -> np.ndarray:
        mask_array = np.array(action_mask, dtype=np.float32)
        valid_indices = np.where(mask_array > 0.5)[0]

        if len(valid_indices) == 0:
            return np.arange(NUM_ACTIONS)

        return valid_indices

    def select_action_indices(
        self,
        observations: Dict[str, List[float]],
        action_masks: Dict[str, List[float]],
        epsilon: float,
        deterministic: bool = False,
    ) -> Dict[str, int]:
        action_indices = {}

        for agent_id in self._sorted_agent_ids(observations):
            observation = observations[agent_id]
            action_mask = action_masks.get(agent_id, [1.0] * NUM_ACTIONS)

            valid_indices = self._valid_action_indices_from_mask(action_mask)

            obs_tensor = torch.tensor(
                np.array(observation, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)

            with torch.no_grad():
                q_values = self.q_network(obs_tensor).squeeze(0).cpu().numpy()

            masked_q_values = np.full_like(q_values, -1e9, dtype=np.float32)
            masked_q_values[valid_indices] = q_values[valid_indices]

            if deterministic:
                chosen_idx = int(np.argmax(masked_q_values))
            else:
                if self.rng.random() < epsilon:
                    chosen_idx = int(self.rng.choice(valid_indices))
                else:
                    chosen_idx = int(np.argmax(masked_q_values))

            action_indices[agent_id] = chosen_idx

        return action_indices

    def action_indices_to_strings(self, action_indices: Dict[str, int]) -> Dict[str, str]:
        return {
            agent_id: INDEX_TO_ACTION[action_idx]
            for agent_id, action_idx in action_indices.items()
        }

    def store_transition(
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
        self.replay_buffer.add(
            observation=observation,
            action_index=action_index,
            reward=reward,
            next_observation=next_observation,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask,
            guidance_action_index=guidance_action_index,
            guidance_weight=guidance_weight,
        )

    def can_update(self) -> bool:
        return len(self.replay_buffer) >= self.batch_size

    def update(self):
        if not self.can_update():
            return None

        batch_np = self.replay_buffer.sample(self.batch_size)

        observations = torch.tensor(batch_np["observations"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch_np["actions"], dtype=torch.long, device=self.device)
        rewards = torch.tensor(batch_np["rewards"], dtype=torch.float32, device=self.device)
        next_observations = torch.tensor(batch_np["next_observations"], dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch_np["dones"], dtype=torch.float32, device=self.device)
        action_masks = torch.tensor(batch_np["action_masks"], dtype=torch.float32, device=self.device)
        next_action_masks = torch.tensor(batch_np["next_action_masks"], dtype=torch.float32, device=self.device)
        guidance_actions = torch.tensor(batch_np["guidance_actions"], dtype=torch.long, device=self.device)
        guidance_weights = torch.tensor(batch_np["guidance_weights"], dtype=torch.float32, device=self.device)

        q_values = self.q_network(observations)

        masked_q_values = q_values.clone()
        masked_q_values[action_masks < 0.5] = -1e9
        chosen_q = masked_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(next_observations)

            masked_next_q = next_q_values.clone()
            masked_next_q[next_action_masks < 0.5] = -1e9

            max_next_q = torch.max(masked_next_q, dim=1)[0]
            targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        td_loss = F.smooth_l1_loss(chosen_q, targets)

        imitation_loss_per_sample = F.cross_entropy(
            masked_q_values,
            guidance_actions,
            reduction="none",
        )

        weighted_imitation_loss = (imitation_loss_per_sample * guidance_weights).mean()

        total_loss = self.td_loss_coef * td_loss + self.imitation_coef * weighted_imitation_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        clip_grad_norm_(self.q_network.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        self.update_counter += 1
        if self.update_counter % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return float(total_loss.item())

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "update_counter": self.update_counter,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update_counter = checkpoint.get("update_counter", 0)
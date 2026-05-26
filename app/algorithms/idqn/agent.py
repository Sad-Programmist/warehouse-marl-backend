from typing import Dict, List

import torch
import torch.optim as optim

from app.algorithms.common.action_space import INDEX_TO_ACTION, NUM_ACTIONS
from app.algorithms.idqn.learner import IDQNLearner
from app.algorithms.idqn.network import IDQNNetwork
from app.algorithms.idqn.policy import EpsilonGreedyPolicy
from app.algorithms.idqn.replay_buffer import ReplayBuffer


class IDQNAgent:
    def __init__(
        self,
        observation_dim: int,
        hidden_dim: int = 128,
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_interval: int = 500,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.device = torch.device(device)

        self.q_network = IDQNNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_network = IDQNNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(capacity=buffer_size)
        self.policy = EpsilonGreedyPolicy(self.q_network, device=device, seed=seed)
        self.learner = IDQNLearner(
            q_network=self.q_network,
            target_network=self.target_network,
            optimizer=self.optimizer,
            gamma=gamma,
            device=device,
        )

        self.update_counter = 0

    def select_action_indices(
        self,
        observations: Dict[str, List[float]],
        epsilon: float,
    ) -> Dict[str, int]:
        return self.policy.select_actions(observations, epsilon)

    def select_action_strings(
        self,
        observations: Dict[str, List[float]],
        epsilon: float,
    ) -> Dict[str, str]:
        indexed_actions = self.select_action_indices(observations, epsilon)
        return {agent_id: INDEX_TO_ACTION[action_idx] for agent_id, action_idx in indexed_actions.items()}

    def store_transition(
        self,
        observation,
        action_index: int,
        reward: float,
        next_observation,
        done: bool,
    ) -> None:
        self.replay_buffer.add(
            observation=observation,
            action=action_index,
            reward=reward,
            next_observation=next_observation,
            done=done,
        )

    def can_update(self) -> bool:
        return len(self.replay_buffer) >= self.batch_size

    def update(self):
        if not self.can_update():
            return None

        batch_np = self.replay_buffer.sample(self.batch_size)

        batch_torch = {
            "observations": torch.tensor(batch_np["observations"], dtype=torch.float32),
            "actions": torch.tensor(batch_np["actions"], dtype=torch.long),
            "rewards": torch.tensor(batch_np["rewards"], dtype=torch.float32),
            "next_observations": torch.tensor(batch_np["next_observations"], dtype=torch.float32),
            "dones": torch.tensor(batch_np["dones"], dtype=torch.float32),
        }

        loss = self.learner.train_step(batch_torch)

        self.update_counter += 1
        if self.update_counter % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss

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
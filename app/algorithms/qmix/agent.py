from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim

from app.algorithms.common.action_space import INDEX_TO_ACTION, NUM_ACTIONS
from app.algorithms.qmix.agent_network import QMIXAgentNetwork
from app.algorithms.qmix.learner import QMIXLearner
from app.algorithms.qmix.mixer import QMIXMixer
from app.algorithms.qmix.replay_buffer import QMIXReplayBuffer


class QMIXAgent:
    def __init__(
        self,
        observation_dim: int,
        state_dim: int,
        n_agents: int,
        hidden_dim: int = 128,
        mixer_embed_dim: int = 32,
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_interval: int = 500,
        warmup_min_size: int = 2000,
        grad_clip_norm: float = 10.0,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.observation_dim = observation_dim
        self.state_dim = state_dim
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.warmup_min_size = int(warmup_min_size)
        self.device = torch.device(device)

        self.agent_network = QMIXAgentNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.target_agent_network = QMIXAgentNetwork(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.mixer = QMIXMixer(
            n_agents=n_agents,
            state_dim=state_dim,
            embed_dim=mixer_embed_dim,
        ).to(self.device)

        self.target_mixer = QMIXMixer(
            n_agents=n_agents,
            state_dim=state_dim,
            embed_dim=mixer_embed_dim,
        ).to(self.device)

        self.target_agent_network.load_state_dict(self.agent_network.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        self.target_agent_network.eval()
        self.target_mixer.eval()

        params = list(self.agent_network.parameters()) + list(self.mixer.parameters())
        self.optimizer = optim.Adam(params, lr=learning_rate)

        self.replay_buffer = QMIXReplayBuffer(capacity=buffer_size)
        self.learner = QMIXLearner(
            agent_network=self.agent_network,
            target_agent_network=self.target_agent_network,
            mixer=self.mixer,
            target_mixer=self.target_mixer,
            optimizer=self.optimizer,
            gamma=gamma,
            device=device,
            grad_clip_norm=grad_clip_norm,
        )

        self.update_counter = 0
        self.rng = np.random.default_rng(seed)

    def _sorted_agent_ids(self, observations_dict: Dict[str, List[float]]) -> List[str]:
        return sorted(observations_dict.keys())

    def select_action_indices(
        self,
        observations_dict: Dict[str, List[float]],
        epsilon: float,
    ) -> Dict[str, int]:
        agent_ids = self._sorted_agent_ids(observations_dict)
        obs_array = np.array([observations_dict[agent_id] for agent_id in agent_ids], dtype=np.float32)

        with torch.no_grad():
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=self.device)
            q_values = self.agent_network(obs_tensor)  # [N, A]
            greedy_actions = torch.argmax(q_values, dim=-1).cpu().numpy()

        action_indices = {}
        for index, agent_id in enumerate(agent_ids):
            if self.rng.random() < epsilon:
                action_indices[agent_id] = int(self.rng.integers(0, NUM_ACTIONS))
            else:
                action_indices[agent_id] = int(greedy_actions[index])

        return action_indices

    def action_indices_to_strings(self, action_indices: Dict[str, int]) -> Dict[str, str]:
        return {
            agent_id: INDEX_TO_ACTION[action_index]
            for agent_id, action_index in action_indices.items()
        }

    def store_transition(
        self,
        observations_dict: Dict[str, List[float]],
        global_state: List[float],
        action_indices: Dict[str, int],
        team_reward: float,
        next_observations_dict: Dict[str, List[float]],
        next_global_state: List[float],
        done: bool,
    ) -> None:
        agent_ids = self._sorted_agent_ids(observations_dict)

        observations = [observations_dict[agent_id] for agent_id in agent_ids]
        actions = [action_indices[agent_id] for agent_id in agent_ids]
        next_observations = [next_observations_dict[agent_id] for agent_id in agent_ids]

        self.replay_buffer.add(
            observations=observations,
            global_state=global_state,
            actions=actions,
            reward=team_reward,
            next_observations=next_observations,
            next_global_state=next_global_state,
            done=done,
        )

    def can_update(self) -> bool:
        # warmup: сначала накапливаем достаточно опыта
        min_required = max(self.batch_size, self.warmup_min_size)
        return len(self.replay_buffer) >= min_required

    def update(self):
        if not self.can_update():
            return None

        batch_np = self.replay_buffer.sample(self.batch_size)

        batch_torch = {
            "observations": torch.tensor(batch_np["observations"], dtype=torch.float32),
            "global_states": torch.tensor(batch_np["global_states"], dtype=torch.float32),
            "actions": torch.tensor(batch_np["actions"], dtype=torch.long),
            "rewards": torch.tensor(batch_np["rewards"], dtype=torch.float32),
            "next_observations": torch.tensor(batch_np["next_observations"], dtype=torch.float32),
            "next_global_states": torch.tensor(batch_np["next_global_states"], dtype=torch.float32),
            "dones": torch.tensor(batch_np["dones"], dtype=torch.float32),
        }

        loss = self.learner.train_step(batch_torch)

        self.update_counter += 1
        if self.update_counter % self.target_update_interval == 0:
            self.target_agent_network.load_state_dict(self.agent_network.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())

        return loss

    def save(self, path: str) -> None:
        torch.save(
            {
                "agent_network": self.agent_network.state_dict(),
                "target_agent_network": self.target_agent_network.state_dict(),
                "mixer": self.mixer.state_dict(),
                "target_mixer": self.target_mixer.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "update_counter": self.update_counter,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.agent_network.load_state_dict(checkpoint["agent_network"])
        self.target_agent_network.load_state_dict(checkpoint["target_agent_network"])
        self.mixer.load_state_dict(checkpoint["mixer"])
        self.target_mixer.load_state_dict(checkpoint["target_mixer"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update_counter = checkpoint.get("update_counter", 0)
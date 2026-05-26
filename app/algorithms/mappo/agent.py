from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from torch.nn.utils import clip_grad_norm_

from app.algorithms.common.action_space import INDEX_TO_ACTION, NUM_ACTIONS
from app.algorithms.mappo.actor import MAPPOActor
from app.algorithms.mappo.critic import MAPPOCritic
from app.algorithms.mappo.rollout_buffer import MAPPORolloutBuffer


class MAPPOAgent:
    def __init__(
        self,
        observation_dim: int,
        state_dim: int,
        hidden_dim: int = 128,
        actor_learning_rate: float = 3e-4,
        critic_learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        ppo_epochs: int = 4,
        mini_batch_size: int = 256,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.observation_dim = observation_dim
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)

        self.actor = MAPPOActor(
            input_dim=observation_dim,
            num_actions=NUM_ACTIONS,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.critic = MAPPOCritic(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_learning_rate)

        self.rollout_buffer = MAPPORolloutBuffer()

    def _sorted_agent_ids(self, observations_dict: Dict[str, List[float]]) -> List[str]:
        return sorted(observations_dict.keys())

    def select_actions(
        self,
        observations_dict: Dict[str, List[float]],
        global_state: List[float],
        deterministic: bool = False,
    ):
        agent_ids = self._sorted_agent_ids(observations_dict)

        obs_array = np.array([observations_dict[agent_id] for agent_id in agent_ids], dtype=np.float32)
        obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.actor(obs_tensor)
            dist = Categorical(logits=logits)

            if deterministic:
                actions_tensor = torch.argmax(logits, dim=-1)
            else:
                actions_tensor = dist.sample()

            log_probs_tensor = dist.log_prob(actions_tensor)

            global_state_tensor = torch.tensor(
                np.array(global_state, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            state_value = float(self.critic(global_state_tensor).squeeze().item())

        action_indices = {}
        action_strings = {}
        action_log_probs = {}

        for idx, agent_id in enumerate(agent_ids):
            action_idx = int(actions_tensor[idx].item())
            action_indices[agent_id] = action_idx
            action_strings[agent_id] = INDEX_TO_ACTION[action_idx]
            action_log_probs[agent_id] = float(log_probs_tensor[idx].item())

        return action_indices, action_strings, action_log_probs, state_value

    def select_action_strings(
        self,
        observations_dict: Dict[str, List[float]],
        global_state: List[float],
        deterministic: bool = False,
    ) -> Dict[str, str]:
        _, action_strings, _, _ = self.select_actions(
            observations_dict=observations_dict,
            global_state=global_state,
            deterministic=deterministic,
        )
        return action_strings

    def store_transition(
        self,
        observations_dict: Dict[str, List[float]],
        global_state: List[float],
        action_indices: Dict[str, int],
        action_log_probs: Dict[str, float],
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.rollout_buffer.add(
            observations_dict=observations_dict,
            global_state=global_state,
            action_indices=action_indices,
            action_log_probs=action_log_probs,
            reward=reward,
            done=done,
            value=value,
        )

    def can_update(self) -> bool:
        return len(self.rollout_buffer) > 0

    def update(self, last_value: float = 0.0):
        if not self.can_update():
            return None

        returns, advantages = self.rollout_buffer.compute_returns_and_advantages(
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            last_value=last_value,
        )

        batch_np = self.rollout_buffer.build_training_batch(returns, advantages)
        if len(batch_np["observations"]) == 0:
            self.rollout_buffer.clear()
            return None

        observations = torch.tensor(batch_np["observations"], dtype=torch.float32, device=self.device)
        global_states = torch.tensor(batch_np["global_states"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch_np["actions"], dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(batch_np["old_log_probs"], dtype=torch.float32, device=self.device)
        returns_t = torch.tensor(batch_np["returns"], dtype=torch.float32, device=self.device)
        advantages_t = torch.tensor(batch_np["advantages"], dtype=torch.float32, device=self.device)

        if advantages_t.numel() > 1:
            advantages_std = advantages_t.std(unbiased=False)
            if torch.isfinite(advantages_std) and float(advantages_std.item()) > 1e-8:
                advantages_t = (advantages_t - advantages_t.mean()) / (advantages_std + 1e-8)
            else:
                advantages_t = advantages_t - advantages_t.mean()
        else:
            advantages_t = advantages_t * 0.0

        dataset_size = observations.shape[0]
        if dataset_size == 0:
            self.rollout_buffer.clear()
            return None

        total_loss_value = 0.0
        num_updates = 0

        for _ in range(self.ppo_epochs):
            indices = self.rng.permutation(dataset_size)

            for start in range(0, dataset_size, self.mini_batch_size):
                end = min(start + self.mini_batch_size, dataset_size)
                batch_idx = indices[start:end]

                obs_mb = observations[batch_idx]
                state_mb = global_states[batch_idx]
                actions_mb = actions[batch_idx]
                old_log_probs_mb = old_log_probs[batch_idx]
                returns_mb = returns_t[batch_idx]
                advantages_mb = advantages_t[batch_idx]

                logits = self.actor(obs_mb)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_mb)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs_mb)
                surr1 = ratio * advantages_mb
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * advantages_mb

                actor_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(state_mb).squeeze(-1)
                critic_loss = F.mse_loss(values, returns_mb)

                total_loss = actor_loss + self.value_loss_coef * critic_loss - self.entropy_coef * entropy

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()

                clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                total_loss_value += float(total_loss.item())
                num_updates += 1

        self.rollout_buffer.clear()

        if num_updates == 0:
            return None

        return total_loss_value / num_updates

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
from typing import Dict, List, Optional

import numpy as np


class MAPPORolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.agent_order: Optional[List[str]] = None
        self.observations: List[np.ndarray] = []
        self.global_states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []
        self.values: List[float] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def _resolve_agent_order(self, observations_dict: Dict[str, List[float]]) -> List[str]:
        if self.agent_order is None:
            self.agent_order = sorted(observations_dict.keys())
        return self.agent_order

    def add(
        self,
        observations_dict: Dict[str, List[float]],
        global_state: List[float],
        action_indices: Dict[str, int],
        action_log_probs: Dict[str, float],
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        agent_order = self._resolve_agent_order(observations_dict)

        observations = np.array(
            [observations_dict[agent_id] for agent_id in agent_order],
            dtype=np.float32,
        )
        actions = np.array(
            [action_indices[agent_id] for agent_id in agent_order],
            dtype=np.int64,
        )
        log_probs = np.array(
            [action_log_probs[agent_id] for agent_id in agent_order],
            dtype=np.float32,
        )

        self.observations.append(observations)
        self.global_states.append(np.array(global_state, dtype=np.float32))
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.rewards.append(float(reward))
        self.dones.append(1.0 if done else 0.0)
        self.values.append(float(value))

    def compute_returns_and_advantages(
        self,
        gamma: float,
        gae_lambda: float,
        last_value: float = 0.0,
    ):
        num_steps = len(self.rewards)

        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)

        advantages = np.zeros(num_steps, dtype=np.float32)
        returns = np.zeros(num_steps, dtype=np.float32)

        gae = 0.0
        for step in reversed(range(num_steps)):
            if step == num_steps - 1:
                next_value = float(last_value)
            else:
                next_value = float(values[step + 1])

            non_terminal = 1.0 - float(dones[step])
            delta = rewards[step] + gamma * next_value * non_terminal - values[step]
            gae = delta + gamma * gae_lambda * non_terminal * gae

            advantages[step] = gae
            returns[step] = advantages[step] + values[step]

        return returns, advantages

    def build_training_batch(
        self,
        returns: np.ndarray,
        advantages: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        if len(self.observations) == 0:
            return {
                "observations": np.zeros((0, 1), dtype=np.float32),
                "global_states": np.zeros((0, 1), dtype=np.float32),
                "actions": np.zeros((0,), dtype=np.int64),
                "old_log_probs": np.zeros((0,), dtype=np.float32),
                "returns": np.zeros((0,), dtype=np.float32),
                "advantages": np.zeros((0,), dtype=np.float32),
            }

        obs_list = []
        global_state_list = []
        actions_list = []
        old_log_probs_list = []
        returns_list = []
        advantages_list = []

        for t in range(len(self.observations)):
            obs_t = self.observations[t]
            actions_t = self.actions[t]
            log_probs_t = self.log_probs[t]
            global_state_t = self.global_states[t]

            num_agents = obs_t.shape[0]

            for agent_idx in range(num_agents):
                obs_list.append(obs_t[agent_idx])
                global_state_list.append(global_state_t)
                actions_list.append(actions_t[agent_idx])
                old_log_probs_list.append(log_probs_t[agent_idx])
                returns_list.append(returns[t])
                advantages_list.append(advantages[t])

        return {
            "observations": np.array(obs_list, dtype=np.float32),
            "global_states": np.array(global_state_list, dtype=np.float32),
            "actions": np.array(actions_list, dtype=np.int64),
            "old_log_probs": np.array(old_log_probs_list, dtype=np.float32),
            "returns": np.array(returns_list, dtype=np.float32),
            "advantages": np.array(advantages_list, dtype=np.float32),
        }
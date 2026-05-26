from typing import Dict


class RewardCalculator:
    def __init__(
        self,
        delivery_reward: float = 20.0,
        pickup_reward: float = 2.0,
        step_penalty: float = -0.05,
        wait_penalty: float = -0.02,
        collision_penalty: float = -2.0,
        invalid_action_penalty: float = -0.5,
        progress_reward: float = 0.2,
        regress_penalty: float = -0.2,
    ):
        self.delivery_reward = float(delivery_reward)
        self.pickup_reward = float(pickup_reward)
        self.step_penalty = float(step_penalty)
        self.wait_penalty = float(wait_penalty)
        self.collision_penalty = float(collision_penalty)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.progress_reward = float(progress_reward)
        self.regress_penalty = float(regress_penalty)

    def _dense_progress_component(self, events: Dict) -> float:
        distance_before = events.get("distance_before")
        distance_after = events.get("distance_after")
        had_target_before_step = bool(events.get("had_target_before_step", False))

        if not had_target_before_step:
            return 0.0

        if distance_before is None or distance_after is None:
            return 0.0

        delta = float(distance_before) - float(distance_after)

        if delta > 0:
            return self.progress_reward * delta

        if delta < 0:
            return abs(self.regress_penalty) * delta

        return 0.0

    def calculate_agent_reward(self, events: Dict) -> float:
        reward = 0.0

        if events.get("delivered", False):
            reward += self.delivery_reward

        # В simulation_controller событие называется "picked"
        if events.get("picked", False):
            reward += self.pickup_reward

        if events.get("collision", False):
            reward += self.collision_penalty

        # В simulation_controller событие называется "invalid"
        if events.get("invalid", False):
            reward += self.invalid_action_penalty

        if events.get("waited", False):
            reward += self.wait_penalty
        else:
            reward += self.step_penalty

        reward += self._dense_progress_component(events)

        return float(reward)

    def calculate_rewards(self, events_by_agent: Dict[str, Dict]) -> Dict[str, float]:
        rewards = {}

        for agent_id, events in events_by_agent.items():
            rewards[agent_id] = self.calculate_agent_reward(events)

        return rewards

    # Алиас для совместимости с simulation_controller.py
    def calculate_step_rewards(self, events_by_agent: Dict[str, Dict]) -> Dict[str, float]:
        return self.calculate_rewards(events_by_agent)
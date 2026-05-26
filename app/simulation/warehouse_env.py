from typing import Dict, Optional

from app.simulation.collision_engine import CollisionEngine
from app.simulation.order_dispatcher import OrderDispatcher
from app.simulation.reward_calculator import RewardCalculator
from app.simulation.simulation_controller import SimulationController
from app.simulation.warehouse_grid_manager import WarehouseGridManager


class WarehouseEnv:
    def __init__(
        self,
        warehouse_map_model,
        num_agents: int,
        max_steps_per_episode: int = 500,
        env_config: Optional[Dict] = None,
    ):
        env_config = env_config or {}

        resolved_num_agents = int(env_config.get("num_agents", num_agents))
        resolved_max_steps = int(env_config.get("max_steps_per_episode", max_steps_per_episode))

        order_generation_config = env_config.get("order_generation", {}) or {}
        reward_config = env_config.get("reward", {}) or {}

        spawn_interval = int(order_generation_config.get("interval", 5))
        max_active_orders = int(order_generation_config.get("max_active_orders", 5))
        order_seed = int(order_generation_config.get("seed", 42))

        delivery_reward = float(reward_config.get("delivery_reward", 20.0))
        pickup_reward = float(reward_config.get("pickup_reward", 2.0))
        step_penalty = float(reward_config.get("step_penalty", -0.05))
        wait_penalty = float(reward_config.get("wait_penalty", -0.02))
        collision_penalty = float(reward_config.get("collision_penalty", -2.0))
        invalid_action_penalty = float(reward_config.get("invalid_action_penalty", -0.5))
        progress_reward = float(reward_config.get("progress_reward", 0.2))
        regress_penalty = float(reward_config.get("regress_penalty", -0.2))

        self.grid_manager = WarehouseGridManager(warehouse_map_model)
        self.order_dispatcher = OrderDispatcher(
            self.grid_manager,
            spawn_interval=spawn_interval,
            max_active_orders=max_active_orders,
            seed=order_seed,
        )
        self.reward_calculator = RewardCalculator(
            delivery_reward=delivery_reward,
            pickup_reward=pickup_reward,
            step_penalty=step_penalty,
            wait_penalty=wait_penalty,
            collision_penalty=collision_penalty,
            invalid_action_penalty=invalid_action_penalty,
            progress_reward=progress_reward,
            regress_penalty=regress_penalty,
        )
        self.collision_engine = CollisionEngine()
        self.controller = SimulationController(
            grid_manager=self.grid_manager,
            order_dispatcher=self.order_dispatcher,
            reward_calculator=self.reward_calculator,
            collision_engine=self.collision_engine,
            num_agents=resolved_num_agents,
            max_steps_per_episode=resolved_max_steps,
        )

    def reset(self):
        return self.controller.reset()

    def reset_for_rl(self):
        state = self.controller.reset()
        observations = self.controller.get_observations()
        global_state = self.controller.get_global_state()

        return {
            "observations": observations,
            "global_state": global_state,
            "state": state,
        }

    def step(self):
        return self.controller.step_auto()

    def step_with_actions(self, actions):
        return self.controller.step_with_actions(actions)

    def render_state(self):
        return self.controller.serialize_state()

    def get_observations(self):
        return self.controller.get_observations()

    def get_global_state(self):
        return self.controller.get_global_state()

    def is_done(self) -> bool:
        return self.controller.is_done()
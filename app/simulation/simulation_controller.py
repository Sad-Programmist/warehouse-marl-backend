from typing import Dict, Optional, Tuple

from app.domain.action import Actions
from app.domain.agent import Agent
from app.domain.simulation_state import SimulationState
from app.simulation.observation_generator import ObservationGenerator


class SimulationController:
    def __init__(
        self,
        grid_manager,
        order_dispatcher,
        reward_calculator,
        collision_engine,
        num_agents: int,
        max_steps_per_episode: int = 500,
    ):
        self.grid_manager = grid_manager
        self.order_dispatcher = order_dispatcher
        self.reward_calculator = reward_calculator
        self.collision_engine = collision_engine
        self.num_agents = int(num_agents)
        self.max_steps_per_episode = int(max_steps_per_episode)

        self.observation_generator = ObservationGenerator(
            grid_manager=self.grid_manager,
            order_dispatcher=self.order_dispatcher,
        )

        self.agents: Dict[str, Agent] = {}
        self.step_count = 0
        self.collisions_total = 0
        self.total_reward = 0.0

    def reset(self) -> Dict:
        spawn_points = self.grid_manager.get_spawn_points()

        if len(spawn_points) < self.num_agents:
            raise ValueError("Not enough spawn points for {} agents".format(self.num_agents))

        self.agents = {}
        self.step_count = 0
        self.collisions_total = 0
        self.total_reward = 0.0
        self.order_dispatcher.clear()

        for idx in range(self.num_agents):
            x, y = spawn_points[idx]
            agent_id = "agent_{}".format(idx + 1)
            self.agents[agent_id] = Agent(agent_id=agent_id, x=x, y=y)

        self.order_dispatcher.spawn_order()
        return self.serialize_state()

    def is_done(self) -> bool:
        return self.step_count >= self.max_steps_per_episode

    def _build_empty_events(self) -> Dict[str, Dict]:
        events = {}

        for agent_id in self.agents.keys():
            events[agent_id] = {
                "waited": False,
                "picked": False,
                "delivered": False,
                "collision": False,
                "invalid": False,
                "distance_before": None,
                "distance_after": None,
                "had_target_before_step": False,
            }

        return events

    def _normalize_actions(self, actions: Optional[Dict[str, str]]) -> Dict[str, str]:
        normalized = {}
        actions = actions or {}

        for agent_id in self.agents.keys():
            action = actions.get(agent_id, Actions.WAIT)

            if action not in Actions.ALL:
                action = Actions.WAIT

            normalized[agent_id] = action

        return normalized

    def _get_current_order_for_agent(self, agent: Agent):
        if not agent.current_order_id:
            return None

        return self.order_dispatcher.get_order_by_id(agent.current_order_id)

    def _get_agent_target_distance(self, agent: Agent):
        order = self._get_current_order_for_agent(agent)

        if order is None:
            return None

        if bool(getattr(agent, "carrying", False)):
            target_x = getattr(order, "dropoff_x", None)
            target_y = getattr(order, "dropoff_y", None)
        else:
            target_x = getattr(order, "pickup_x", None)
            target_y = getattr(order, "pickup_y", None)

        if target_x is None or target_y is None:
            return None

        return abs(int(agent.x) - int(target_x)) + abs(int(agent.y) - int(target_y))

    def _find_pickable_order_for_agent(self, agent: Agent):
        active_orders = self.order_dispatcher.get_active_orders()

        if agent.current_order_id:
            current_order = self.order_dispatcher.get_order_by_id(agent.current_order_id)

            if (
                current_order
                and current_order.status in ("pending", "assigned")
                and self.grid_manager.is_adjacent(agent.x, agent.y, current_order.pickup_x, current_order.pickup_y)
            ):
                return current_order

        for order in active_orders:
            if order.status in ("pending", "assigned") and (
                order.assigned_agent_id is None or order.assigned_agent_id == agent.agent_id
            ):
                if self.grid_manager.is_adjacent(agent.x, agent.y, order.pickup_x, order.pickup_y):
                    return order

        return None

    def _handle_pick_actions(self, actions: Dict[str, str], events_by_agent: Dict[str, Dict]) -> None:
        for agent_id, action in actions.items():
            if action != Actions.PICK:
                continue

            agent = self.agents[agent_id]

            if agent.carrying:
                events_by_agent[agent_id]["invalid"] = True
                continue

            order = self._find_pickable_order_for_agent(agent)

            if order is None:
                events_by_agent[agent_id]["invalid"] = True
                continue

            self.order_dispatcher.mark_picked(order.order_id, agent.agent_id)
            agent.carrying = True
            agent.current_order_id = order.order_id
            events_by_agent[agent_id]["picked"] = True

    def _handle_drop_actions(self, actions: Dict[str, str], events_by_agent: Dict[str, Dict]) -> None:
        for agent_id, action in actions.items():
            if action != Actions.DROP:
                continue

            agent = self.agents[agent_id]

            if not agent.carrying or not agent.current_order_id:
                events_by_agent[agent_id]["invalid"] = True
                continue

            order = self.order_dispatcher.get_order_by_id(agent.current_order_id)

            if order is None or order.status != "picked":
                events_by_agent[agent_id]["invalid"] = True
                continue

            if (agent.x, agent.y) != (order.dropoff_x, order.dropoff_y):
                events_by_agent[agent_id]["invalid"] = True
                continue

            self.order_dispatcher.complete_order(order.order_id)
            agent.carrying = False
            agent.current_order_id = None
            events_by_agent[agent_id]["delivered"] = True

    def _apply_move_resolution(self, actions: Dict[str, str], events_by_agent: Dict[str, Dict]) -> None:
        intended_moves = {}

        for agent_id, action in actions.items():
            agent = self.agents[agent_id]
            agent.last_action = action

            if action in Actions.MOVE_DELTAS:
                dx, dy = Actions.MOVE_DELTAS[action]
                intended_moves[agent_id] = (agent.x + dx, agent.y + dy)
            elif action == Actions.WAIT:
                events_by_agent[agent_id]["waited"] = True
                agent.idle_steps += 1

        if not intended_moves:
            return

        final_positions, collisions, invalid_moves = self.collision_engine.resolve_moves(
            self.agents,
            intended_moves,
            self.grid_manager,
        )

        for agent_id, new_position in final_positions.items():
            agent = self.agents[agent_id]
            old_position = (agent.x, agent.y)

            if agent_id in collisions or agent_id in invalid_moves:
                agent.collisions += 1
                self.collisions_total += 1
                events_by_agent[agent_id]["collision"] = True

            agent.x, agent.y = new_position

            if old_position == new_position and agent_id not in collisions and agent_id not in invalid_moves:
                agent.idle_steps += 1

    def _assign_order_for_auto_agent(self, agent: Agent):
        if agent.carrying and agent.current_order_id:
            return self.order_dispatcher.get_order_by_id(agent.current_order_id)

        if agent.current_order_id:
            current = self.order_dispatcher.get_order_by_id(agent.current_order_id)

            if current and current.status in ("pending", "assigned", "picked"):
                return current

            agent.current_order_id = None

        order = self.order_dispatcher.get_first_available_order_for_agent(agent.agent_id)

        if order is not None:
            self.order_dispatcher.assign_order(order.order_id, agent.agent_id)
            agent.current_order_id = order.order_id

        return order

    def _compute_auto_actions(self) -> Dict[str, str]:
        actions = {}
        occupied_positions = set((a.x, a.y) for a in self.agents.values())

        for agent_id, agent in self.agents.items():
            order = self._assign_order_for_auto_agent(agent)

            if order is None:
                actions[agent_id] = Actions.WAIT
                continue

            blocked_for_path = set(occupied_positions)

            if (agent.x, agent.y) in blocked_for_path:
                blocked_for_path.remove((agent.x, agent.y))

            if not agent.carrying:
                if self.grid_manager.is_adjacent(agent.x, agent.y, order.pickup_x, order.pickup_y):
                    actions[agent_id] = Actions.PICK
                    continue

                pickup_goals = self.grid_manager.get_adjacent_walkable_positions(order.pickup_x, order.pickup_y)
                next_step = self.grid_manager.get_next_step_towards(
                    (agent.x, agent.y),
                    pickup_goals,
                    blocked_positions=blocked_for_path,
                )
                actions[agent_id] = self._action_from_next_step((agent.x, agent.y), next_step)
            else:
                if (agent.x, agent.y) == (order.dropoff_x, order.dropoff_y):
                    actions[agent_id] = Actions.DROP
                    continue

                drop_goals = [(order.dropoff_x, order.dropoff_y)]
                next_step = self.grid_manager.get_next_step_towards(
                    (agent.x, agent.y),
                    drop_goals,
                    blocked_positions=blocked_for_path,
                )
                actions[agent_id] = self._action_from_next_step((agent.x, agent.y), next_step)

        return actions

    def _action_from_next_step(
        self,
        current: Tuple[int, int],
        next_step: Optional[Tuple[int, int]],
    ) -> str:
        if next_step is None or next_step == current:
            return Actions.WAIT

        dx = next_step[0] - current[0]
        dy = next_step[1] - current[1]

        if dx == 1 and dy == 0:
            return Actions.RIGHT

        if dx == -1 and dy == 0:
            return Actions.LEFT

        if dx == 0 and dy == 1:
            return Actions.DOWN

        if dx == 0 and dy == -1:
            return Actions.UP

        return Actions.WAIT

    def _execute_actions(self, actions: Dict[str, str]) -> Dict:
        events_by_agent = self._build_empty_events()

        distance_before_by_agent = {}

        for agent_id, agent in self.agents.items():
            distance_before_by_agent[agent_id] = self._get_agent_target_distance(agent)

        self._apply_move_resolution(actions, events_by_agent)
        self._handle_pick_actions(actions, events_by_agent)
        self._handle_drop_actions(actions, events_by_agent)

        distance_after_by_agent = {}

        for agent_id, agent in self.agents.items():
            distance_after_by_agent[agent_id] = self._get_agent_target_distance(agent)

        for agent_id, events in events_by_agent.items():
            distance_before = distance_before_by_agent.get(agent_id)
            distance_after = distance_after_by_agent.get(agent_id)

            events["distance_before"] = distance_before
            events["distance_after"] = distance_after
            events["had_target_before_step"] = distance_before is not None

        rewards = self.reward_calculator.calculate_step_rewards(events_by_agent)

        for agent_id, reward in rewards.items():
            self.agents[agent_id].reward_total += reward
            self.total_reward += reward

        self.step_count += 1
        self.order_dispatcher.maybe_spawn_order(self.step_count)

        done = self.is_done()

        return {
            "events_by_agent": events_by_agent,
            "rewards": rewards,
            "done": done,
        }

    def step_with_actions(self, actions: Optional[Dict[str, str]]) -> Dict:
        actions = self._normalize_actions(actions)
        result = self._execute_actions(actions)

        observations = self.observation_generator.build_all_observations(self.agents)
        global_state = self.get_global_state()
        state = self.serialize_state()

        return {
            "observations": observations,
            "global_state": global_state,
            "rewards": result["rewards"],
            "done": result["done"],
            "info": {
                "events_by_agent": result["events_by_agent"],
            },
            "state": state,
        }

    def step_auto(self) -> Dict:
        actions = self._compute_auto_actions()
        self._execute_actions(actions)
        return self.serialize_state()

    def step(self) -> Dict:
        return self.step_auto()

    def get_observations(self) -> Dict[str, list]:
        return self.observation_generator.build_all_observations(self.agents)

    def get_global_state(self) -> list:
        return self.observation_generator.build_global_state(self.agents)

    def serialize_state(self) -> Dict:
        agents = [agent.to_dict() for agent in self.agents.values()]
        active_orders = [order.to_dict() for order in self.order_dispatcher.get_active_orders()]

        state = SimulationState(
            step=self.step_count,
            agents=agents,
            active_orders=active_orders,
            completed_orders=self.order_dispatcher.completed_orders_count,
            collisions_total=self.collisions_total,
            total_reward=self.total_reward,
        ).to_dict()

        state["map"] = self.grid_manager.get_map_snapshot()

        return state
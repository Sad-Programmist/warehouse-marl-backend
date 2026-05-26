import re
from typing import Dict, List, Optional


class ObservationGenerator:
    def __init__(self, grid_manager, order_dispatcher):
        self.grid_manager = grid_manager
        self.order_dispatcher = order_dispatcher

    def _normalize(self, value: float, denom: float) -> float:
        if denom <= 0:
            return 0.0

        return float(value) / float(denom)

    def _extract_agent_objects(self, agents) -> List:
        if isinstance(agents, dict):
            return list(agents.values())

        return list(agents)

    def _sorted_agents(self, agents) -> List:
        agent_objects = self._extract_agent_objects(agents)

        def agent_sort_key(agent):
            agent_id = str(getattr(agent, "agent_id", ""))
            match = re.search(r"(\d+)$", agent_id)

            if match:
                return (0, int(match.group(1)), agent_id)

            return (1, 0, agent_id)

        return sorted(agent_objects, key=agent_sort_key)

    def _build_agent_index_map(self, agents) -> Dict[str, int]:
        sorted_agents = self._sorted_agents(agents)

        return {
            str(agent.agent_id): index
            for index, agent in enumerate(sorted_agents)
        }

    def _one_hot_agent_id(self, agent, agents) -> List[float]:
        index_map = self._build_agent_index_map(agents)
        num_agents = len(index_map)

        vector = [0.0 for _ in range(num_agents)]
        agent_key = str(agent.agent_id)

        if agent_key in index_map:
            vector[index_map[agent_key]] = 1.0

        return vector

    def _get_current_order_for_agent(self, agent):
        order_id = getattr(agent, "current_order_id", None)

        if not order_id:
            return None

        return self.order_dispatcher.get_order_by_id(order_id)

    def _nearest_other_agent_features(self, agent, agents) -> List[float]:
        width = max(1, int(getattr(self.grid_manager, "width", 1)))
        height = max(1, int(getattr(self.grid_manager, "height", 1)))

        nearest = None
        best_distance: Optional[float] = None

        for other in self._extract_agent_objects(agents):
            if str(other.agent_id) == str(agent.agent_id):
                continue

            dx = float(other.x - agent.x)
            dy = float(other.y - agent.y)
            distance = abs(dx) + abs(dy)

            if best_distance is None or distance < best_distance:
                best_distance = distance
                nearest = other

        if nearest is None:
            return [0.0, 0.0, 0.0]

        dx = self._normalize(float(nearest.x - agent.x), width)
        dy = self._normalize(float(nearest.y - agent.y), height)
        carrying = 1.0 if bool(getattr(nearest, "carrying", False)) else 0.0

        return [dx, dy, carrying]

    def _current_order_features(self, agent) -> List[float]:
        width = max(1, int(getattr(self.grid_manager, "width", 1)))
        height = max(1, int(getattr(self.grid_manager, "height", 1)))

        order = self._get_current_order_for_agent(agent)

        if order is None:
            return [0.0, 0.0, 0.0, 0.0]

        if bool(getattr(agent, "carrying", False)):
            target_x = float(getattr(order, "dropoff_x", agent.x))
            target_y = float(getattr(order, "dropoff_y", agent.y))
        else:
            target_x = float(getattr(order, "pickup_x", agent.x))
            target_y = float(getattr(order, "pickup_y", agent.y))

        dx = self._normalize(target_x - float(agent.x), width)
        dy = self._normalize(target_y - float(agent.y), height)

        pickup_distance = abs(float(getattr(order, "pickup_x", agent.x)) - float(agent.x)) + abs(
            float(getattr(order, "pickup_y", agent.y)) - float(agent.y)
        )
        dropoff_distance = abs(float(getattr(order, "dropoff_x", agent.x)) - float(agent.x)) + abs(
            float(getattr(order, "dropoff_y", agent.y)) - float(agent.y)
        )

        pickup_distance = self._normalize(pickup_distance, width + height)
        dropoff_distance = self._normalize(dropoff_distance, width + height)

        return [dx, dy, pickup_distance, dropoff_distance]

    def _agent_base_features(self, agent, agents) -> List[float]:
        width = max(1, int(getattr(self.grid_manager, "width", 1)))
        height = max(1, int(getattr(self.grid_manager, "height", 1)))

        x_norm = self._normalize(float(agent.x), width)
        y_norm = self._normalize(float(agent.y), height)

        carrying = 1.0 if bool(getattr(agent, "carrying", False)) else 0.0
        collisions = self._normalize(float(getattr(agent, "collisions", 0)), 20.0)
        reward_total = self._normalize(float(getattr(agent, "reward_total", 0.0)), 100.0)

        order_features = self._current_order_features(agent)
        nearest_other_features = self._nearest_other_agent_features(agent, agents)
        agent_id_features = self._one_hot_agent_id(agent, agents)

        return [
            x_norm,
            y_norm,
            carrying,
            collisions,
            reward_total,
            *order_features,
            *nearest_other_features,
            *agent_id_features,
        ]

    def build_observation(self, agent, agents) -> List[float]:
        return self._agent_base_features(agent, agents)

    def build_all_observations(self, agents) -> Dict[str, List[float]]:
        sorted_agents = self._sorted_agents(agents)

        return {
            str(agent.agent_id): self.build_observation(agent, sorted_agents)
            for agent in sorted_agents
        }

    def build_global_state(self, agents) -> List[float]:
        sorted_agents = self._sorted_agents(agents)

        state: List[float] = []

        for agent in sorted_agents:
            state.extend(self._agent_base_features(agent, sorted_agents))

        active_orders = self.order_dispatcher.get_active_orders()
        completed_orders = float(getattr(self.order_dispatcher, "completed_orders_count", 0))
        current_step = float(getattr(self.order_dispatcher, "current_step", 0))

        width = max(1, int(getattr(self.grid_manager, "width", 1)))
        height = max(1, int(getattr(self.grid_manager, "height", 1)))

        state.extend(
            [
                self._normalize(float(len(active_orders)), 10.0),
                self._normalize(completed_orders, 100.0),
                self._normalize(current_step, 1000.0),
                self._normalize(float(width), 50.0),
                self._normalize(float(height), 50.0),
            ]
        )

        return state
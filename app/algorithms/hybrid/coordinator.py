import re
from typing import Dict, List, Optional, Tuple

from app.algorithms.common.action_space import INDEX_TO_ACTION, NUM_ACTIONS
from app.domain.action import Actions

ACTION_TO_INDEX = {action_name: action_idx for action_idx, action_name in INDEX_TO_ACTION.items()}


class HybridCoordinator:
    def __init__(
        self,
        grid_manager,
        order_dispatcher,
        force_pick_drop: bool = True,
        follow_assigned_path: bool = True,
        override_wait_action: bool = True,
        override_regressive_moves: bool = True,
        resolve_conflicts_before_step: bool = True,
    ):
        self.grid_manager = grid_manager
        self.order_dispatcher = order_dispatcher

        self.force_pick_drop = bool(force_pick_drop)
        self.follow_assigned_path = bool(follow_assigned_path)
        self.override_wait_action = bool(override_wait_action)
        self.override_regressive_moves = bool(override_regressive_moves)
        self.resolve_conflicts_before_step = bool(resolve_conflicts_before_step)

    def _empty_mask(self) -> List[float]:
        return [0.0 for _ in range(NUM_ACTIONS)]

    def _enable_action(self, mask: List[float], action_name: str) -> None:
        mask[ACTION_TO_INDEX[action_name]] = 1.0

    def _sorted_agent_ids(self, agents: Dict[str, object]) -> List[str]:
        def sort_key(agent_id: str):
            match = re.search(r"(\d+)$", str(agent_id))
            if match:
                return (0, int(match.group(1)), str(agent_id))
            return (1, 0, str(agent_id))

        return sorted(list(agents.keys()), key=sort_key)

    def _agent_priority(self, agent) -> Tuple[int, int, int]:
        carrying_priority = 1 if bool(getattr(agent, "carrying", False)) else 0
        order_priority = 1 if bool(getattr(agent, "current_order_id", None)) else 0

        agent_id = str(getattr(agent, "agent_id", ""))
        match = re.search(r"(\d+)$", agent_id)
        numeric_id = int(match.group(1)) if match else 999999

        return (carrying_priority, order_priority, -numeric_id)

    def _sort_agent_ids_by_priority(self, agent_ids, agents):
        return sorted(
            list(agent_ids),
            key=lambda agent_id: self._agent_priority(agents[agent_id]),
            reverse=True,
        )

    def _get_order_for_agent(self, agent):
        order_id = getattr(agent, "current_order_id", None)
        if not order_id:
            return None
        return self.order_dispatcher.get_order_by_id(order_id)

    def _cleanup_invalid_assignments(self, agents: Dict[str, object]) -> None:
        for agent in agents.values():
            order = self._get_order_for_agent(agent)
            if order is None:
                agent.current_order_id = None
                continue

            if order.status not in ("pending", "assigned", "picked"):
                agent.current_order_id = None
                continue

    def _distance_to_pickup(self, agent, order) -> int:
        pickup_goals = self.grid_manager.get_adjacent_walkable_positions(order.pickup_x, order.pickup_y)
        if not pickup_goals:
            return 999999

        return min(
            abs(int(agent.x) - int(goal_x)) + abs(int(agent.y) - int(goal_y))
            for goal_x, goal_y in pickup_goals
        )

    def assign_orders(self, agents: Dict[str, object]) -> None:
        self._cleanup_invalid_assignments(agents)

        active_orders = self.order_dispatcher.get_active_orders()

        for order in active_orders:
            if order.status != "pending":
                continue

            if getattr(order, "assigned_agent_id", None):
                continue

            candidate_agents = []
            for agent in agents.values():
                if bool(getattr(agent, "carrying", False)):
                    continue
                if getattr(agent, "current_order_id", None):
                    continue
                candidate_agents.append(agent)

            if not candidate_agents:
                continue

            candidate_agents.sort(
                key=lambda agent: (
                    self._distance_to_pickup(agent, order),
                    -self._agent_priority(agent)[0],
                    -self._agent_priority(agent)[1],
                    -self._agent_priority(agent)[2],
                )
            )

            best_agent = candidate_agents[0]
            self.order_dispatcher.assign_order(order.order_id, best_agent.agent_id)
            best_agent.current_order_id = order.order_id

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

    def _target_for_agent(self, agent, order):
        if order is None:
            return None

        if bool(getattr(agent, "carrying", False)):
            return (int(order.dropoff_x), int(order.dropoff_y))

        return (int(order.pickup_x), int(order.pickup_y))

    def _heuristic_action_for_agent(self, agent, agents: Dict[str, object]) -> str:
        order = self._get_order_for_agent(agent)
        if order is None:
            return Actions.WAIT

        occupied_positions = set((a.x, a.y) for a in agents.values())
        if (agent.x, agent.y) in occupied_positions:
            occupied_positions.remove((agent.x, agent.y))

        if not bool(getattr(agent, "carrying", False)):
            if self.grid_manager.is_adjacent(agent.x, agent.y, order.pickup_x, order.pickup_y):
                return Actions.PICK

            pickup_goals = self.grid_manager.get_adjacent_walkable_positions(order.pickup_x, order.pickup_y)
            next_step = self.grid_manager.get_next_step_towards(
                (agent.x, agent.y),
                pickup_goals,
                blocked_positions=occupied_positions,
            )
            return self._action_from_next_step((agent.x, agent.y), next_step)

        if (int(agent.x), int(agent.y)) == (int(order.dropoff_x), int(order.dropoff_y)):
            return Actions.DROP

        drop_goals = [(order.dropoff_x, order.dropoff_y)]
        next_step = self.grid_manager.get_next_step_towards(
            (agent.x, agent.y),
            drop_goals,
            blocked_positions=occupied_positions,
        )
        return self._action_from_next_step((agent.x, agent.y), next_step)

    def _distance_after_action(self, agent, action_name: str, target: Optional[Tuple[int, int]]) -> Optional[int]:
        if target is None:
            return None

        if action_name in Actions.MOVE_DELTAS:
            dx, dy = Actions.MOVE_DELTAS[action_name]
            next_x = int(agent.x) + int(dx)
            next_y = int(agent.y) + int(dy)
        else:
            next_x = int(agent.x)
            next_y = int(agent.y)

        return abs(next_x - int(target[0])) + abs(next_y - int(target[1]))

    def _distance_now(self, agent, target: Optional[Tuple[int, int]]) -> Optional[int]:
        if target is None:
            return None
        return abs(int(agent.x) - int(target[0])) + abs(int(agent.y) - int(target[1]))

    def _pick_first_valid_action(self, mask: List[float]) -> str:
        for action_idx, value in enumerate(mask):
            if value > 0.5:
                return INDEX_TO_ACTION[action_idx]
        return Actions.WAIT

    def _build_single_agent_mask_and_guidance(
        self,
        agent,
        agents: Dict[str, object],
    ) -> Tuple[List[float], str, float]:
        order = self._get_order_for_agent(agent)

        if order is None:
            mask = self._empty_mask()
            self._enable_action(mask, Actions.WAIT)
            return mask, Actions.WAIT, 0.0

        guidance_weight = 1.0
        mask = self._empty_mask()

        if (
            self.force_pick_drop
            and (not bool(getattr(agent, "carrying", False)))
            and self.grid_manager.is_adjacent(agent.x, agent.y, order.pickup_x, order.pickup_y)
        ):
            self._enable_action(mask, Actions.PICK)
            return mask, Actions.PICK, guidance_weight

        if (
            self.force_pick_drop
            and bool(getattr(agent, "carrying", False))
            and (int(agent.x), int(agent.y)) == (int(order.dropoff_x), int(order.dropoff_y))
        ):
            self._enable_action(mask, Actions.DROP)
            return mask, Actions.DROP, guidance_weight

        target = self._target_for_agent(agent, order)
        current_dist = self._distance_now(agent, target)

        occupied_positions = set((a.x, a.y) for a in agents.values())
        if (agent.x, agent.y) in occupied_positions:
            occupied_positions.remove((agent.x, agent.y))

        for action_name, (dx, dy) in Actions.MOVE_DELTAS.items():
            next_x = int(agent.x) + int(dx)
            next_y = int(agent.y) + int(dy)

            if not self.grid_manager.is_walkable(next_x, next_y):
                continue

            if self.resolve_conflicts_before_step and (next_x, next_y) in occupied_positions:
                continue

            if self.override_regressive_moves and current_dist is not None:
                after_dist = abs(next_x - int(target[0])) + abs(next_y - int(target[1]))
                if after_dist > current_dist:
                    continue

            self._enable_action(mask, action_name)

        if not self.override_wait_action:
            self._enable_action(mask, Actions.WAIT)

        if sum(mask) <= 0:
            self._enable_action(mask, Actions.WAIT)

        heuristic_action = self._heuristic_action_for_agent(agent, agents)
        if mask[ACTION_TO_INDEX[heuristic_action]] > 0.5:
            guided_action = heuristic_action
        else:
            guided_action = self._pick_first_valid_action(mask)

        return mask, guided_action, guidance_weight

    def _guided_target_of_action(self, agent, action_name: str):
        if action_name not in Actions.MOVE_DELTAS:
            return None

        dx, dy = Actions.MOVE_DELTAS[action_name]
        return (int(agent.x) + int(dx), int(agent.y) + int(dy))

    def _filter_masks_by_priority_conflicts(
        self,
        agents: Dict[str, object],
        action_masks: Dict[str, List[float]],
        guided_actions: Dict[str, str],
    ) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
        corrected_masks = {agent_id: list(mask) for agent_id, mask in action_masks.items()}
        corrected_guided = dict(guided_actions)

        priority_ids = self._sort_agent_ids_by_priority(self._sorted_agent_ids(agents), agents)

        reserved_targets = set()

        for agent_id in priority_ids:
            agent = agents[agent_id]
            guided_action = corrected_guided[agent_id]
            target = self._guided_target_of_action(agent, guided_action)

            if target is None:
                continue

            conflict = False

            # конфликт с уже зарезервированной целью
            if target in reserved_targets:
                conflict = True

            # конфликт со стоящим агентом
            for other_id, other in agents.items():
                if other_id == agent_id:
                    continue

                other_guided = corrected_guided[other_id]
                other_target = self._guided_target_of_action(other, other_guided)

                if other_target is None and (int(other.x), int(other.y)) == target:
                    conflict = True
                    break

                if (
                    other_target is not None
                    and other_target == (int(agent.x), int(agent.y))
                    and target == (int(other.x), int(other.y))
                ):
                    # head-on swap: у lower-priority запрещаем guided move
                    higher_priority = self._sort_agent_ids_by_priority([agent_id, other_id], agents)[0]
                    if higher_priority != agent_id:
                        conflict = True
                        break

            if conflict:
                corrected_masks[agent_id][ACTION_TO_INDEX[guided_action]] = 0.0
                if sum(corrected_masks[agent_id]) <= 0:
                    corrected_masks[agent_id][ACTION_TO_INDEX[Actions.WAIT]] = 1.0

                corrected_guided[agent_id] = self._pick_first_valid_action(corrected_masks[agent_id])
                new_target = self._guided_target_of_action(agent, corrected_guided[agent_id])
                if new_target is not None:
                    reserved_targets.add(new_target)
            else:
                reserved_targets.add(target)

        return corrected_masks, corrected_guided

    def build_coordination_signals(
        self,
        agents: Dict[str, object],
    ):
        self.assign_orders(agents)

        action_masks = {}
        guided_actions = {}
        guidance_weights = {}

        for agent_id in self._sorted_agent_ids(agents):
            agent = agents[agent_id]
            mask, guided_action, guidance_weight = self._build_single_agent_mask_and_guidance(agent, agents)

            action_masks[agent_id] = mask
            guided_actions[agent_id] = guided_action
            guidance_weights[agent_id] = guidance_weight

        if self.resolve_conflicts_before_step:
            action_masks, guided_actions = self._filter_masks_by_priority_conflicts(
                agents=agents,
                action_masks=action_masks,
                guided_actions=guided_actions,
            )

        return action_masks, guided_actions, guidance_weights
import re
from typing import Dict, Set, Tuple


class CollisionEngine:
    def _agent_priority(self, agent) -> Tuple[int, int, int]:
        """
        Чем больше tuple, тем выше приоритет.
        Логика:
        1. carrying агент важнее
        2. агент с текущим заказом важнее
        3. меньший numeric agent_id важнее (agent_1 > agent_2 по приоритету)
        """
        carrying_priority = 1 if bool(getattr(agent, "carrying", False)) else 0
        order_priority = 1 if bool(getattr(agent, "current_order_id", None)) else 0

        agent_id = str(getattr(agent, "agent_id", ""))
        match = re.search(r"(\d+)$", agent_id)
        numeric_id = int(match.group(1)) if match else 999999

        # меньший номер агента -> выше приоритет
        return (carrying_priority, order_priority, -numeric_id)

    def _sort_by_priority_desc(self, agent_ids, agents):
        return sorted(
            agent_ids,
            key=lambda agent_id: self._agent_priority(agents[agent_id]),
            reverse=True,
        )

    def resolve_moves(self, agents, intended_moves, grid_manager):
        final_positions = {}
        collisions: Set[str] = set()
        invalid_moves: Set[str] = set()

        current_positions = {}
        for agent_id, agent in agents.items():
            current_positions[agent_id] = (agent.x, agent.y)

        # 1. Отбрасываем заведомо невалидные ходы
        valid_targets = {}
        for agent_id, target in intended_moves.items():
            tx, ty = target

            if not grid_manager.is_walkable(tx, ty):
                invalid_moves.add(agent_id)
                final_positions[agent_id] = current_positions[agent_id]
                continue

            valid_targets[agent_id] = target

        # 2. Конфликт "несколько агентов хотят в одну клетку":
        #    пропускаем одного по приоритету, остальные ждут
        target_to_agents: Dict[Tuple[int, int], list] = {}
        for agent_id, target in valid_targets.items():
            target_to_agents.setdefault(target, []).append(agent_id)

        blocked_agents: Set[str] = set()
        winners_by_target: Dict[Tuple[int, int], str] = {}

        for target, agent_ids in target_to_agents.items():
            if len(agent_ids) == 1:
                winners_by_target[target] = agent_ids[0]
                continue

            sorted_ids = self._sort_by_priority_desc(agent_ids, agents)
            winner = sorted_ids[0]
            winners_by_target[target] = winner

            for loser in sorted_ids[1:]:
                blocked_agents.add(loser)

        candidate_moves = {}
        for target, winner_id in winners_by_target.items():
            if winner_id not in blocked_agents:
                candidate_moves[winner_id] = target

        # 3. Повторно фильтруем кандидатов:
        #    если агент хочет войти в клетку агента, который в итоге не уходит,
        #    он должен остаться на месте.
        #
        #    Также head-on swap считаем collision для обоих.
        changed = True
        while changed:
            changed = False

            candidate_ids = list(candidate_moves.keys())

            # 3a. Проверка head-on swap
            to_remove = set()
            for i in range(len(candidate_ids)):
                a_id = candidate_ids[i]
                for j in range(i + 1, len(candidate_ids)):
                    b_id = candidate_ids[j]

                    a_from = current_positions[a_id]
                    b_from = current_positions[b_id]
                    a_to = candidate_moves[a_id]
                    b_to = candidate_moves[b_id]

                    if a_to == b_from and b_to == a_from:
                        to_remove.add(a_id)
                        to_remove.add(b_id)
                        collisions.add(a_id)
                        collisions.add(b_id)

            if to_remove:
                for agent_id in to_remove:
                    if agent_id in candidate_moves:
                        del candidate_moves[agent_id]
                        blocked_agents.add(agent_id)
                        changed = True

            # 3b. Проверка входа в занятую клетку, если ее владелец не уходит
            candidate_ids = list(candidate_moves.keys())
            to_remove = set()

            occupied_by_agent = {}
            for agent_id, pos in current_positions.items():
                occupied_by_agent[pos] = agent_id

            for agent_id in candidate_ids:
                target = candidate_moves[agent_id]
                occupant_id = occupied_by_agent.get(target)

                if occupant_id is None:
                    continue

                if occupant_id == agent_id:
                    continue

                # если агент-occupant не двигается, либо уже заблокирован,
                # то в его клетку заходить нельзя
                if occupant_id not in candidate_moves:
                    to_remove.add(agent_id)

            if to_remove:
                for agent_id in to_remove:
                    if agent_id in candidate_moves:
                        del candidate_moves[agent_id]
                        blocked_agents.add(agent_id)
                        changed = True

        # 4. Формируем финальные позиции
        for agent_id in intended_moves.keys():
            if agent_id in invalid_moves:
                final_positions[agent_id] = current_positions[agent_id]
            elif agent_id in candidate_moves:
                final_positions[agent_id] = candidate_moves[agent_id]
            else:
                final_positions[agent_id] = current_positions[agent_id]

        return final_positions, collisions, invalid_moves
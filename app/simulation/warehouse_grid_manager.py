from collections import deque
from typing import Dict, List, Optional, Set, Tuple


class WarehouseGridManager:
    def __init__(self, warehouse_map_model):
        self.width = warehouse_map_model.width
        self.height = warehouse_map_model.height

        self.cells = warehouse_map_model.cells or []
        self.spawn_points = warehouse_map_model.spawn_points or []
        self.packing_stations = warehouse_map_model.packing_stations or []

        self._cell_lookup = {}
        for cell in self.cells:
            self._cell_lookup[(cell["x"], cell["y"])] = cell["type"]

        self._spawn_lookup = set()
        for point in self.spawn_points:
            self._spawn_lookup.add((point["x"], point["y"]))

        self._packing_lookup = set()
        for point in self.packing_stations:
            self._packing_lookup.add((point["x"], point["y"]))

    def is_within_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def get_cell_type(self, x: int, y: int) -> str:
        if not self.is_within_bounds(x, y):
            return "blocked"

        if (x, y) in self._spawn_lookup:
            return "spawn"

        if (x, y) in self._packing_lookup:
            return "packing_station"

        return self._cell_lookup.get((x, y), "empty")

    def is_walkable(self, x: int, y: int) -> bool:
        cell_type = self.get_cell_type(x, y)
        return cell_type not in ("blocked", "shelf")

    def get_spawn_points(self) -> List[Tuple[int, int]]:
        return [(p["x"], p["y"]) for p in self.spawn_points]

    def get_packing_stations(self) -> List[Tuple[int, int]]:
        return [(p["x"], p["y"]) for p in self.packing_stations]

    def get_shelf_positions(self) -> List[Tuple[int, int]]:
        positions = []
        for cell in self.cells:
            if cell["type"] == "shelf":
                positions.append((cell["x"], cell["y"]))
        return positions

    def get_adjacent_positions(self, x: int, y: int) -> List[Tuple[int, int]]:
        candidates = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]
        return [(cx, cy) for (cx, cy) in candidates if self.is_within_bounds(cx, cy)]

    def get_adjacent_walkable_positions(self, x: int, y: int) -> List[Tuple[int, int]]:
        return [
            (cx, cy)
            for (cx, cy) in self.get_adjacent_positions(x, y)
            if self.is_walkable(cx, cy)
        ]

    def is_adjacent(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        return abs(x1 - x2) + abs(y1 - y2) == 1

    def get_map_snapshot(self) -> Dict:
        return {
            "width": self.width,
            "height": self.height,
            "cells": self.cells,
            "spawn_points": self.spawn_points,
            "packing_stations": self.packing_stations,
        }

    def get_next_step_towards(
        self,
        start: Tuple[int, int],
        goals: List[Tuple[int, int]],
        blocked_positions: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[Tuple[int, int]]:
        if not goals:
            return None

        goals_set = set(goals)
        if start in goals_set:
            return start

        blocked_positions = blocked_positions or set()

        queue = deque([start])
        visited = set([start])
        parents = {}

        while queue:
            current = queue.popleft()

            for nxt in self.get_adjacent_positions(current[0], current[1]):
                if nxt in visited:
                    continue

                if nxt in blocked_positions and nxt not in goals_set:
                    continue

                if not self.is_walkable(nxt[0], nxt[1]) and nxt not in goals_set:
                    continue

                visited.add(nxt)
                parents[nxt] = current

                if nxt in goals_set:
                    node = nxt
                    while parents.get(node) != start and node in parents:
                        node = parents[node]
                    return node

                queue.append(nxt)

        return None
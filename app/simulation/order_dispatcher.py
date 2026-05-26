import random
from typing import Dict, List, Optional

from app.domain.order import Order


class OrderDispatcher:
    def __init__(
        self,
        grid_manager,
        spawn_interval: int = 5,
        max_active_orders: int = 5,
        seed: int = 42,
    ):
        self.grid_manager = grid_manager
        self.spawn_interval = max(1, int(spawn_interval))
        self.max_active_orders = max(1, int(max_active_orders))
        self.random = random.Random(seed)

        self._orders: Dict[str, Order] = {}
        self._order_counter = 0
        self.completed_orders_count = 0
        self.current_step = 0

    def clear(self) -> None:
        self._orders = {}
        self._order_counter = 0
        self.completed_orders_count = 0
        self.current_step = 0

    def _next_order_id(self) -> str:
        self._order_counter += 1
        return "order_{}".format(self._order_counter)

    def spawn_order(self) -> Optional[Order]:
        shelf_positions = self.grid_manager.get_shelf_positions()
        packing_stations = self.grid_manager.get_packing_stations()

        if not shelf_positions or not packing_stations:
            return None

        if len(self.get_active_orders()) >= self.max_active_orders:
            return None

        pickup_x, pickup_y = self.random.choice(shelf_positions)
        dropoff_x, dropoff_y = self.random.choice(packing_stations)

        order = Order(
            order_id=self._next_order_id(),
            pickup_x=pickup_x,
            pickup_y=pickup_y,
            dropoff_x=dropoff_x,
            dropoff_y=dropoff_y,
            status="pending",
            assigned_agent_id=None,
        )

        self._orders[order.order_id] = order
        return order

    def maybe_spawn_order(self, step: int) -> Optional[Order]:
        self.current_step = int(step)

        if len(self.get_active_orders()) == 0:
            return self.spawn_order()

        if step > 0 and step % self.spawn_interval == 0:
            return self.spawn_order()

        return None

    def get_active_orders(self) -> List[Order]:
        return [
            order
            for order in self._orders.values()
            if order.status != "delivered"
        ]

    def get_order_by_id(self, order_id: str) -> Optional[Order]:
        return self._orders.get(order_id)

    def assign_order(self, order_id: str, agent_id: str) -> Optional[Order]:
        order = self.get_order_by_id(order_id)

        if order is None or order.status == "delivered":
            return None

        if order.assigned_agent_id is None:
            order.assigned_agent_id = agent_id

            if order.status == "pending":
                order.status = "assigned"

        return order

    def mark_picked(self, order_id: str, agent_id: str) -> Optional[Order]:
        order = self.get_order_by_id(order_id)

        if order is None or order.status == "delivered":
            return None

        order.assigned_agent_id = agent_id
        order.status = "picked"

        return order

    def complete_order(self, order_id: str) -> Optional[Order]:
        order = self.get_order_by_id(order_id)

        if order is None:
            return None

        if order.status != "delivered":
            order.status = "delivered"
            self.completed_orders_count += 1

        return order

    def get_first_available_order_for_agent(self, agent_id: str) -> Optional[Order]:
        active_orders = self.get_active_orders()

        for order in active_orders:
            if order.assigned_agent_id == agent_id and order.status in ("assigned", "pending", "picked"):
                return order

        for order in active_orders:
            if order.assigned_agent_id is None and order.status in ("pending", "assigned"):
                return order

        return None
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class Order:
    order_id: str
    pickup_x: int
    pickup_y: int
    dropoff_x: int
    dropoff_y: int
    status: str = "pending"
    assigned_agent_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "pickup_x": self.pickup_x,
            "pickup_y": self.pickup_y,
            "dropoff_x": self.dropoff_x,
            "dropoff_y": self.dropoff_y,
            "status": self.status,
            "assigned_agent_id": self.assigned_agent_id,
        }
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class Agent:
    agent_id: str
    x: int
    y: int
    carrying: bool = False
    current_order_id: Optional[str] = None
    reward_total: float = 0.0
    collisions: int = 0
    idle_steps: int = 0
    last_action: str = "wait"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "x": self.x,
            "y": self.y,
            "carrying": self.carrying,
            "current_order_id": self.current_order_id,
            "reward_total": self.reward_total,
            "collisions": self.collisions,
            "idle_steps": self.idle_steps,
            "last_action": self.last_action,
        }
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class SimulationState:
    step: int
    agents: List[Dict[str, Any]] = field(default_factory=list)
    active_orders: List[Dict[str, Any]] = field(default_factory=list)
    completed_orders: int = 0
    collisions_total: int = 0
    total_reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "agents": self.agents,
            "active_orders": self.active_orders,
            "completed_orders": self.completed_orders,
            "collisions_total": self.collisions_total,
            "total_reward": self.total_reward,
        }
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class SimulationStartDTO(BaseModel):
    map_id: int
    num_agents: int = Field(..., gt=0, le=50)


class AgentStateDTO(BaseModel):
    agent_id: str
    x: int
    y: int
    carrying: bool
    current_order_id: Optional[str] = None
    reward_total: float
    collisions: int
    idle_steps: int
    last_action: str

    model_config = ConfigDict(from_attributes=True)


class OrderStateDTO(BaseModel):
    order_id: str
    pickup_x: int
    pickup_y: int
    dropoff_x: int
    dropoff_y: int
    status: str
    assigned_agent_id: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class MapSnapshotDTO(BaseModel):
    width: int
    height: int
    cells: List[dict]
    spawn_points: List[dict]
    packing_stations: List[dict]


class SimulationStateDTO(BaseModel):
    step: int
    agents: List[AgentStateDTO]
    active_orders: List[OrderStateDTO]
    completed_orders: int
    collisions_total: int
    total_reward: float
    map: MapSnapshotDTO
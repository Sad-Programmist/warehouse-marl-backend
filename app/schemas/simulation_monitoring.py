from typing import List
from pydantic import BaseModel, Field


class SimulationPlayDTO(BaseModel):
    step_interval_seconds: float = Field(default=0.7, gt=0.05, le=10.0)


class SimulationControlResponseDTO(BaseModel):
    message: str
    is_playing: bool


class MetricPointDTO(BaseModel):
    x: int
    y: float


class SimulationMetricsSummaryDTO(BaseModel):
    current_step: int
    active_orders: int
    completed_orders: int
    collisions_total: int
    total_reward: float
    num_agents: int
    mean_agent_reward: float


class SimulationMetricsTimeSeriesDTO(BaseModel):
    active_orders: List[MetricPointDTO]
    completed_orders: List[MetricPointDTO]
    collisions_total: List[MetricPointDTO]
    total_reward: List[MetricPointDTO]
    mean_agent_reward: List[MetricPointDTO]
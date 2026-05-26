from typing import List
from pydantic import BaseModel, Field


class RunMetricPointDTO(BaseModel):
    x: int
    y: float


class RunMetricsResponseDTO(BaseModel):
    episode_reward: List[RunMetricPointDTO] = Field(default_factory=list)
    loss: List[RunMetricPointDTO] = Field(default_factory=list)
    epsilon: List[RunMetricPointDTO] = Field(default_factory=list)
    completed_orders: List[RunMetricPointDTO] = Field(default_factory=list)
    collisions: List[RunMetricPointDTO] = Field(default_factory=list)
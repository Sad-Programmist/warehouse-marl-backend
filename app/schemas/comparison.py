from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.run_metrics import RunMetricsResponseDTO


class CompareRunsRequestDTO(BaseModel):
    run_ids: List[int] = Field(..., min_length=2, max_length=20)


class ComparedRunSummaryDTO(BaseModel):
    episodes_completed: Optional[int] = None

    mean_episode_reward: Optional[float] = None
    last_episode_reward: Optional[float] = None
    best_episode_reward: Optional[float] = None

    mean_completed_orders: Optional[float] = None
    last_completed_orders: Optional[float] = None
    best_completed_orders: Optional[float] = None

    mean_collisions: Optional[float] = None
    last_collisions: Optional[float] = None
    min_collisions: Optional[float] = None

    mean_loss: Optional[float] = None
    last_loss: Optional[float] = None

    final_epsilon: Optional[float] = None


class ComparedRunDTO(BaseModel):
    run_id: int
    experiment_id: int
    experiment_name: str
    algorithm_name: str
    map_id: int

    seed: int
    status: str

    training_config: Dict[str, Any] = Field(default_factory=dict)
    evaluation_config: Dict[str, Any] = Field(default_factory=dict)

    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    summary: ComparedRunSummaryDTO
    raw_summary_json: Dict[str, Any] = Field(default_factory=dict)
    metrics: RunMetricsResponseDTO


class CompareRunsResponseDTO(BaseModel):
    items: List[ComparedRunDTO]
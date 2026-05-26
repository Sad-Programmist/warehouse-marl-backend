from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


RunStatus = Literal["created", "queued", "running", "completed", "failed", "stopped"]


class TrainingConfigDTO(BaseModel):
    num_episodes: int = Field(..., gt=0, le=10000000)
    eval_every: int = Field(..., gt=0, le=100000)
    checkpoint_every: int = Field(..., gt=0, le=100000)
    seed: int = Field(default=42)
    device: str = Field(default="cpu")


class EvaluationConfigDTO(BaseModel):
    num_eval_episodes: int = Field(..., gt=0, le=100000)
    deterministic: bool = Field(default=True)
    benchmark_scenarios: List[str] = Field(default_factory=list)


class RunCreateDTO(BaseModel):
    experiment_id: int
    seed: Optional[int] = None
    training_config: TrainingConfigDTO
    evaluation_config: EvaluationConfigDTO


class RunProgressDTO(BaseModel):
    current_episode: int = Field(..., ge=0)
    current_step: int = Field(..., ge=0)


class RunCompleteDTO(BaseModel):
    summary_json: Dict[str, Any] = Field(default_factory=dict)
    best_checkpoint_path: Optional[str] = None


class RunFailDTO(BaseModel):
    error_message: str = Field(..., min_length=1)


class RunResponseDTO(BaseModel):
    id: int
    experiment_id: int
    seed: int
    training_config: Dict[str, Any]
    evaluation_config: Dict[str, Any]
    status: RunStatus
    current_episode: int
    current_step: int
    best_checkpoint_path: Optional[str] = None
    summary_json: Dict[str, Any]
    error_message: Optional[str] = None
    is_demo: bool
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class RunListItemDTO(BaseModel):
    id: int
    experiment_id: int
    seed: int
    status: RunStatus
    current_episode: int
    current_step: int
    summary_json: Dict[str, Any] = Field(default_factory=dict)
    is_demo: bool
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)
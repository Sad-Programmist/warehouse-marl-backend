from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


AlgorithmName = Literal["heuristic", "idqn", "qmix", "mappo", "hybrid"]


class EnvConfigDTO(BaseModel):
    max_steps_per_episode: int = Field(..., gt=0, le=100000)
    num_agents: int = Field(..., gt=0, le=100)
    observation_radius: int = Field(..., ge=1, le=20)
    order_generation: Dict[str, Any] = Field(default_factory=dict)
    reward: Dict[str, Any] = Field(default_factory=dict)
    collision: Dict[str, Any] = Field(default_factory=dict)
    termination: Dict[str, Any] = Field(default_factory=dict)


class AlgorithmConfigDTO(BaseModel):
    name: AlgorithmName
    params: Dict[str, Any] = Field(default_factory=dict)


class ExperimentBaseDTO(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    map_id: int
    env_config: EnvConfigDTO
    algorithm_config: AlgorithmConfigDTO
    tags: List[str] = Field(default_factory=list)


class ExperimentCreateDTO(ExperimentBaseDTO):
    pass


class ExperimentUpdateDTO(ExperimentBaseDTO):
    pass


class ExperimentResponseDTO(ExperimentBaseDTO):
    id: int
    algorithm_name: str
    is_demo: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ExperimentListItemDTO(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    map_id: int
    algorithm_name: str
    is_demo: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
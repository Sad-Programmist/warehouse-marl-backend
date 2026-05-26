from typing import Optional, Literal
from pydantic import BaseModel


TrainingAlgorithmName = Literal["idqn", "qmix", "mappo", "hybrid"]


class TrainingStatusDTO(BaseModel):
    is_training: bool
    algorithm: Optional[TrainingAlgorithmName] = None
    run_id: Optional[int] = None
    current_episode: int = 0
    current_step: int = 0
    message: str = ""


class TrainingStartResponseDTO(BaseModel):
    message: str
    run_id: int
    algorithm: TrainingAlgorithmName


class TrainingStopResponseDTO(BaseModel):
    message: str
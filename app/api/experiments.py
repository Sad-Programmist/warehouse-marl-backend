from typing import Optional

from fastapi import APIRouter, Depends, status, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_optional_current_user
from app.models.user import UserModel
from app.schemas.experiment import (
    ExperimentCreateDTO,
    ExperimentListItemDTO,
    ExperimentResponseDTO,
    ExperimentUpdateDTO,
)
from app.schemas.pagination import PaginatedResponseDTO, build_paginated_response
from app.services import experiment_service


router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post(
    "",
    response_model=ExperimentResponseDTO,
    status_code=status.HTTP_201_CREATED,
)
def create_experiment(
    payload: ExperimentCreateDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_experiment = experiment_service.create_experiment(
        db,
        payload,
        current_user,
    )
    return ExperimentResponseDTO.model_validate(db_experiment)


@router.get("", response_model=PaginatedResponseDTO[ExperimentListItemDTO])
def list_experiments(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=6, ge=1, le=50),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    experiments, total = experiment_service.get_available_experiments(
        db,
        current_user=current_user,
        page=page,
        page_size=page_size,
        search=search,
    )

    items = [ExperimentListItemDTO.model_validate(item) for item in experiments]

    return build_paginated_response(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{experiment_id}", response_model=ExperimentResponseDTO)
def get_experiment(
    experiment_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    db_experiment = experiment_service.get_available_experiment_by_id(
        db,
        experiment_id,
        current_user,
    )
    return ExperimentResponseDTO.model_validate(db_experiment)


@router.put("/{experiment_id}", response_model=ExperimentResponseDTO)
def update_experiment(
    experiment_id: int,
    payload: ExperimentUpdateDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_experiment = experiment_service.update_experiment(
        db,
        experiment_id,
        payload,
        current_user,
    )
    return ExperimentResponseDTO.model_validate(db_experiment)


@router.delete("/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(
    experiment_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    experiment_service.delete_experiment(db, experiment_id, current_user)
    return None
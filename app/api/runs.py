from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_optional_current_user
from app.models.user import UserModel
from app.schemas.comparison import CompareRunsRequestDTO, CompareRunsResponseDTO
from app.schemas.pagination import PaginatedResponseDTO, build_paginated_response
from app.schemas.run import (
    RunCompleteDTO,
    RunCreateDTO,
    RunFailDTO,
    RunListItemDTO,
    RunProgressDTO,
    RunResponseDTO,
)
from app.schemas.run_metrics import RunMetricsResponseDTO
from app.services import comparison_service
from app.services import run_metrics_service
from app.services import run_service


router = APIRouter(prefix="/runs", tags=["runs"])


@router.post(
    "",
    response_model=RunResponseDTO,
    status_code=status.HTTP_201_CREATED,
)
def create_run(
    payload: RunCreateDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.create_run(db, payload, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.post("/compare", response_model=CompareRunsResponseDTO)
def compare_selected_runs(
    payload: CompareRunsRequestDTO,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    items = comparison_service.compare_runs(db, payload.run_ids, current_user)
    return CompareRunsResponseDTO(items=items)


@router.get("", response_model=PaginatedResponseDTO[RunListItemDTO])
def list_runs(
    experiment_id: Optional[int] = Query(default=None),
    status: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=6, ge=1, le=50),
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    runs, total = run_service.get_available_runs(
        db,
        current_user=current_user,
        experiment_id=experiment_id,
        status=status,
        search=search,
        page=page,
        page_size=page_size,
    )

    items = [RunListItemDTO.model_validate(item) for item in runs]

    return build_paginated_response(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{run_id}", response_model=RunResponseDTO)
def get_run(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    db_run = run_service.get_available_run_by_id(db, run_id, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.get("/{run_id}/metrics", response_model=RunMetricsResponseDTO)
def get_run_metrics(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    metrics = run_metrics_service.get_run_metrics(
        db,
        run_id,
        current_user=current_user,
        check_access=True,
    )
    return RunMetricsResponseDTO(**metrics)


@router.post("/{run_id}/start", response_model=RunResponseDTO)
def start_run(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.mark_run_started(db, run_id, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.post("/{run_id}/progress", response_model=RunResponseDTO)
def update_progress(
    run_id: int,
    payload: RunProgressDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.update_run_progress(db, run_id, payload, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.post("/{run_id}/complete", response_model=RunResponseDTO)
def complete_run(
    run_id: int,
    payload: RunCompleteDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.mark_run_completed(db, run_id, payload, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.post("/{run_id}/fail", response_model=RunResponseDTO)
def fail_run(
    run_id: int,
    payload: RunFailDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.mark_run_failed(db, run_id, payload, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.post("/{run_id}/stop", response_model=RunResponseDTO)
def stop_run(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    db_run = run_service.mark_run_stopped(db, run_id, current_user)
    return RunResponseDTO.model_validate(db_run)


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_run(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    run_service.delete_run(db, run_id, current_user)
    return None
import os
from datetime import datetime, timezone
from typing import Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.run import RunModel
from app.models.run_metric import RunMetricModel
from app.models.user import UserModel
from app.schemas.run import RunCompleteDTO, RunCreateDTO, RunFailDTO, RunProgressDTO
from app.services import experiment_service
from app.services.access_control import (
    apply_visibility_filter,
    ensure_can_modify_object,
    ensure_can_read_object,
)
from app.services.account_service import ensure_user_limit_not_exceeded


def _get_run_or_404(db: Session, run_id: int) -> RunModel:
    db_run = db.query(RunModel).filter(RunModel.id == run_id).first()

    if db_run is None:
        raise HTTPException(status_code=404, detail="Run not found")

    return db_run


def _is_path_inside_directory(path: str, directory: str) -> bool:
    try:
        path_abs = os.path.abspath(path)
        directory_abs = os.path.abspath(directory)

        return os.path.commonpath([path_abs, directory_abs]) == directory_abs
    except ValueError:
        return False


def _is_checkpoint_path_allowed(path: Optional[str]) -> bool:
    if not path:
        return False

    allowed_directories = [
        settings.STORAGE_DIR,
        settings.CHECKPOINTS_DIR,
    ]

    return any(
        _is_path_inside_directory(path, directory)
        for directory in allowed_directories
        if directory
    )


def _remove_checkpoint_file(path: Optional[str]) -> None:
    if not path:
        return

    if not _is_checkpoint_path_allowed(path):
        return

    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def create_run(
    db: Session,
    payload: RunCreateDTO,
    current_user: UserModel,
) -> RunModel:
    ensure_user_limit_not_exceeded(db, current_user, "runs")

    experiment_service.get_available_experiment_by_id(
        db,
        payload.experiment_id,
        current_user,
    )

    training_config = payload.training_config.model_dump()
    evaluation_config = payload.evaluation_config.model_dump()

    default_seed = training_config.get("seed", 42)
    seed = payload.seed if payload.seed is not None else default_seed

    db_run = RunModel(
        experiment_id=payload.experiment_id,
        seed=seed,
        training_config=training_config,
        evaluation_config=evaluation_config,
        status="created",
        current_episode=0,
        current_step=0,
        summary_json={},
        owner_id=current_user.id,
        is_demo=False,
    )

    db.add(db_run)
    db.commit()
    db.refresh(db_run)

    return db_run


def get_available_runs(
    db: Session,
    current_user: Optional[UserModel] = None,
    experiment_id: Optional[int] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    page: int = 1,
    page_size: int = 6,
):
    query = db.query(RunModel)
    query = apply_visibility_filter(query, RunModel, current_user)

    if experiment_id is not None:
        query = query.filter(RunModel.experiment_id == experiment_id)

    if status:
        query = query.filter(RunModel.status == status.strip().lower())

    if search:
        normalized_search = search.strip()

        if normalized_search.isdigit():
            query = query.filter(RunModel.id == int(normalized_search))
        elif normalized_search:
            query = query.filter(RunModel.status.ilike("%{}%".format(normalized_search)))

    total = query.count()

    items = (
        query
        .order_by(RunModel.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return items, total


def get_available_run_by_id(
    db: Session,
    run_id: int,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)
    ensure_can_read_object(db_run, current_user, "Run not found")

    return db_run


def get_run_by_id(db: Session, run_id: int) -> RunModel:
    return _get_run_or_404(db, run_id)


def mark_run_started(
    db: Session,
    run_id: int,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)

    if current_user is not None:
        ensure_can_modify_object(db_run, current_user, "Run not found")

    db_run.status = "running"
    db_run.started_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(db_run)

    return db_run


def update_run_progress(
    db: Session,
    run_id: int,
    payload: RunProgressDTO,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)

    if current_user is not None:
        ensure_can_modify_object(db_run, current_user, "Run not found")

    db_run.current_episode = payload.current_episode
    db_run.current_step = payload.current_step

    db.commit()
    db.refresh(db_run)

    return db_run


def mark_run_completed(
    db: Session,
    run_id: int,
    payload: RunCompleteDTO,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)

    if current_user is not None:
        ensure_can_modify_object(db_run, current_user, "Run not found")

    db_run.status = "completed"
    db_run.finished_at = datetime.now(timezone.utc)
    db_run.summary_json = payload.summary_json
    db_run.best_checkpoint_path = payload.best_checkpoint_path

    db.commit()
    db.refresh(db_run)

    return db_run


def mark_run_failed(
    db: Session,
    run_id: int,
    payload: RunFailDTO,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)

    if current_user is not None:
        ensure_can_modify_object(db_run, current_user, "Run not found")

    db_run.status = "failed"
    db_run.finished_at = datetime.now(timezone.utc)
    db_run.error_message = payload.error_message

    db.commit()
    db.refresh(db_run)

    return db_run


def mark_run_stopped(
    db: Session,
    run_id: int,
    current_user: Optional[UserModel] = None,
) -> RunModel:
    db_run = _get_run_or_404(db, run_id)

    if current_user is not None:
        ensure_can_modify_object(db_run, current_user, "Run not found")

    db_run.status = "stopped"
    db_run.finished_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(db_run)

    return db_run


def delete_run(
    db: Session,
    run_id: int,
    current_user: UserModel,
) -> None:
    db_run = _get_run_or_404(db, run_id)
    ensure_can_modify_object(db_run, current_user, "Run not found")

    checkpoint_path = db_run.best_checkpoint_path

    db.query(RunMetricModel).filter(RunMetricModel.run_id == run_id).delete(
        synchronize_session=False
    )

    db.delete(db_run)
    db.commit()

    _remove_checkpoint_file(checkpoint_path)
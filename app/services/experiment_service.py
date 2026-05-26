import os
from typing import List, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.experiment import ExperimentModel
from app.models.run import RunModel
from app.models.run_metric import RunMetricModel
from app.models.user import UserModel
from app.schemas.experiment import ExperimentCreateDTO, ExperimentUpdateDTO
from app.services import map_service
from app.services.access_control import (
    apply_visibility_filter,
    ensure_can_modify_object,
    ensure_can_read_object,
)
from app.services.account_service import ensure_user_limit_not_exceeded


def _get_experiment_or_404(db: Session, experiment_id: int) -> ExperimentModel:
    db_experiment = (
        db.query(ExperimentModel)
        .filter(ExperimentModel.id == experiment_id)
        .first()
    )

    if db_experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")

    return db_experiment


def _is_path_inside_directory(path: str, directory: str) -> bool:
    try:
        path_abs = os.path.abspath(path)
        directory_abs = os.path.abspath(directory)

        return os.path.commonpath([path_abs, directory_abs]) == directory_abs
    except ValueError:
        return False


def _is_checkpoint_path_allowed(path: str) -> bool:
    allowed_directories = [
        settings.STORAGE_DIR,
        settings.CHECKPOINTS_DIR,
    ]

    return any(
        _is_path_inside_directory(path, directory)
        for directory in allowed_directories
        if directory
    )


def _remove_checkpoint_files(paths: List[str]) -> None:
    for path in paths:
        if not path:
            continue

        if not _is_checkpoint_path_allowed(path):
            continue

        try:
            if os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass


def create_experiment(
    db: Session,
    payload: ExperimentCreateDTO,
    current_user: UserModel,
) -> ExperimentModel:
    ensure_user_limit_not_exceeded(db, current_user, "experiments")
    map_service.get_available_map_by_id(db, payload.map_id, current_user)

    db_experiment = ExperimentModel(
        name=payload.name,
        description=payload.description,
        map_id=payload.map_id,
        algorithm_name=payload.algorithm_config.name,
        env_config=payload.env_config.model_dump(),
        algorithm_config=payload.algorithm_config.model_dump(),
        tags=payload.tags,
        owner_id=current_user.id,
        is_demo=False,
    )

    db.add(db_experiment)
    db.commit()
    db.refresh(db_experiment)

    return db_experiment


def get_available_experiments(
    db: Session,
    current_user: Optional[UserModel] = None,
    page: int = 1,
    page_size: int = 6,
    search: Optional[str] = None,
):
    query = db.query(ExperimentModel)
    query = apply_visibility_filter(query, ExperimentModel, current_user)

    if search:
        normalized_search = search.strip()

        if normalized_search:
            query = query.filter(ExperimentModel.name.ilike("%{}%".format(normalized_search)))

    total = query.count()

    items = (
        query
        .order_by(ExperimentModel.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return items, total


def get_available_experiment_by_id(
    db: Session,
    experiment_id: int,
    current_user: Optional[UserModel] = None,
) -> ExperimentModel:
    db_experiment = _get_experiment_or_404(db, experiment_id)
    ensure_can_read_object(db_experiment, current_user, "Experiment not found")

    return db_experiment


def get_experiment_by_id(db: Session, experiment_id: int) -> ExperimentModel:
    return _get_experiment_or_404(db, experiment_id)


def update_experiment(
    db: Session,
    experiment_id: int,
    payload: ExperimentUpdateDTO,
    current_user: UserModel,
) -> ExperimentModel:
    db_experiment = _get_experiment_or_404(db, experiment_id)
    ensure_can_modify_object(db_experiment, current_user, "Experiment not found")

    map_service.get_available_map_by_id(db, payload.map_id, current_user)

    db_experiment.name = payload.name
    db_experiment.description = payload.description
    db_experiment.map_id = payload.map_id
    db_experiment.algorithm_name = payload.algorithm_config.name
    db_experiment.env_config = payload.env_config.model_dump()
    db_experiment.algorithm_config = payload.algorithm_config.model_dump()
    db_experiment.tags = payload.tags

    db.commit()
    db.refresh(db_experiment)

    return db_experiment


def delete_experiment(
    db: Session,
    experiment_id: int,
    current_user: UserModel,
) -> None:
    db_experiment = _get_experiment_or_404(db, experiment_id)
    ensure_can_modify_object(db_experiment, current_user, "Experiment not found")

    user_run_rows = (
        db.query(RunModel.id, RunModel.best_checkpoint_path)
        .filter(
            RunModel.experiment_id == experiment_id,
            RunModel.owner_id == current_user.id,
            RunModel.is_demo.is_(False),
        )
        .all()
    )

    run_ids = [row[0] for row in user_run_rows]
    checkpoint_paths = [row[1] for row in user_run_rows if row[1]]

    if run_ids:
        db.query(RunMetricModel).filter(RunMetricModel.run_id.in_(run_ids)).delete(
            synchronize_session=False
        )

        db.query(RunModel).filter(
            RunModel.id.in_(run_ids),
            RunModel.owner_id == current_user.id,
            RunModel.is_demo.is_(False),
        ).delete(
            synchronize_session=False
        )

    db.delete(db_experiment)
    db.commit()

    _remove_checkpoint_files(checkpoint_paths)
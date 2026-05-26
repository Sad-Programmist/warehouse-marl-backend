import os
from typing import Dict, List

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.experiment import ExperimentModel
from app.models.run import RunModel
from app.models.run_metric import RunMetricModel
from app.models.user import UserModel
from app.models.warehouse_map import WarehouseMapModel
from app.services.simulation_runtime import runtime


def _get_account_limits() -> Dict[str, int]:
    return settings.ACCOUNT_LIMITS


def _count_user_maps(db: Session, user_id: int) -> int:
    return (
        db.query(WarehouseMapModel)
        .filter(
            WarehouseMapModel.owner_id == user_id,
            WarehouseMapModel.is_demo.is_(False),
        )
        .count()
    )


def _count_user_experiments(db: Session, user_id: int) -> int:
    return (
        db.query(ExperimentModel)
        .filter(
            ExperimentModel.owner_id == user_id,
            ExperimentModel.is_demo.is_(False),
        )
        .count()
    )


def _count_user_runs(db: Session, user_id: int) -> int:
    return (
        db.query(RunModel)
        .filter(
            RunModel.owner_id == user_id,
            RunModel.is_demo.is_(False),
        )
        .count()
    )


def get_account_summary(db: Session, current_user: UserModel) -> Dict:
    limits = _get_account_limits()

    return {
        "user": current_user,
        "limits": {
            "maps": {
                "used": _count_user_maps(db, current_user.id),
                "limit": limits["maps"],
            },
            "experiments": {
                "used": _count_user_experiments(db, current_user.id),
                "limit": limits["experiments"],
            },
            "runs": {
                "used": _count_user_runs(db, current_user.id),
                "limit": limits["runs"],
            },
        },
    }


def ensure_user_limit_not_exceeded(
    db: Session,
    current_user: UserModel,
    resource_name: str,
) -> None:
    limits = _get_account_limits()

    if resource_name == "maps":
        used = _count_user_maps(db, current_user.id)
        limit = limits["maps"]
        label = "карт"

    elif resource_name == "experiments":
        used = _count_user_experiments(db, current_user.id)
        limit = limits["experiments"]
        label = "экспериментов"

    elif resource_name == "runs":
        used = _count_user_runs(db, current_user.id)
        limit = limits["runs"]
        label = "запусков"

    else:
        raise ValueError("Unknown resource limit: {}".format(resource_name))

    if used >= limit:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Достигнут лимит {}: {}/{}".format(label, used, limit),
        )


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


async def _clear_active_runtime_if_needed(
    run_ids: List[int],
    experiment_ids: List[int],
) -> None:
    current_run_id = runtime.get_run_id()
    current_experiment_id = runtime.get_experiment_id()

    if current_run_id is not None and current_run_id in run_ids:
        await runtime.clear_env()
        return

    if current_run_id is None and current_experiment_id is not None and current_experiment_id in experiment_ids:
        await runtime.clear_env()


async def reset_account_data(db: Session, current_user: UserModel) -> Dict:
    user_id = current_user.id

    user_run_rows = (
        db.query(RunModel.id, RunModel.best_checkpoint_path)
        .filter(
            RunModel.owner_id == user_id,
            RunModel.is_demo.is_(False),
        )
        .all()
    )

    user_experiment_rows = (
        db.query(ExperimentModel.id)
        .filter(
            ExperimentModel.owner_id == user_id,
            ExperimentModel.is_demo.is_(False),
        )
        .all()
    )

    run_ids = [row[0] for row in user_run_rows]
    experiment_ids = [row[0] for row in user_experiment_rows]
    checkpoint_paths = [row[1] for row in user_run_rows if row[1]]

    await _clear_active_runtime_if_needed(run_ids, experiment_ids)

    deleted_run_metrics = 0
    deleted_runs = 0

    if run_ids:
        deleted_run_metrics = (
            db.query(RunMetricModel)
            .filter(RunMetricModel.run_id.in_(run_ids))
            .delete(synchronize_session=False)
        )

        deleted_runs = (
            db.query(RunModel)
            .filter(
                RunModel.id.in_(run_ids),
                RunModel.owner_id == user_id,
                RunModel.is_demo.is_(False),
            )
            .delete(synchronize_session=False)
        )

    deleted_experiments = (
        db.query(ExperimentModel)
        .filter(
            ExperimentModel.owner_id == user_id,
            ExperimentModel.is_demo.is_(False),
        )
        .delete(synchronize_session=False)
    )

    deleted_maps = (
        db.query(WarehouseMapModel)
        .filter(
            WarehouseMapModel.owner_id == user_id,
            WarehouseMapModel.is_demo.is_(False),
        )
        .delete(synchronize_session=False)
    )

    db.commit()

    _remove_checkpoint_files(checkpoint_paths)

    return {
        "deleted_maps": deleted_maps,
        "deleted_experiments": deleted_experiments,
        "deleted_runs": deleted_runs,
        "deleted_run_metrics": deleted_run_metrics,
    }
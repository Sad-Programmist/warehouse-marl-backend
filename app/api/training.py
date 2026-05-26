import threading

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.models.user import UserModel
from app.schemas.training import (
    TrainingStartResponseDTO,
    TrainingStatusDTO,
    TrainingStopResponseDTO,
)
from app.services import experiment_service
from app.services import run_service
from app.services.training_runtime import training_runtime
from app.training.hybrid_trainer import HybridTrainer
from app.training.idqn_trainer import IDQNTrainer
from app.training.mappo_trainer import MAPPOTrainer
from app.training.qmix_trainer import QMIXTrainer


router = APIRouter(prefix="/training", tags=["training"])


def _run_idqn_training(run_id: int) -> None:
    trainer = IDQNTrainer(run_id=run_id)
    trainer.train()


def _run_qmix_training(run_id: int) -> None:
    trainer = QMIXTrainer(run_id=run_id)
    trainer.train()


def _run_mappo_training(run_id: int) -> None:
    trainer = MAPPOTrainer(run_id=run_id)
    trainer.train()


def _run_hybrid_training(run_id: int) -> None:
    trainer = HybridTrainer(run_id=run_id)
    trainer.train()


def _run_training_safely(run_id: int, target) -> None:
    try:
        target(run_id)
    except Exception as exc:
        training_runtime.finish("Training failed: {}".format(exc))
        raise
    finally:
        status_data = training_runtime.status_dict()

        if status_data.get("is_training") and status_data.get("run_id") == run_id:
            training_runtime.finish("Training finished")


def _start_training(algorithm: str, run_id: int, target) -> TrainingStartResponseDTO:
    started = training_runtime.start(algorithm=algorithm, run_id=run_id)

    if not started:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another training is already running",
        )

    thread = threading.Thread(
        target=_run_training_safely,
        args=(run_id, target),
        daemon=True,
    )

    training_runtime.set_thread(thread)
    thread.start()

    return TrainingStartResponseDTO(
        message="{} training started".format(algorithm.upper()),
        run_id=run_id,
        algorithm=algorithm,
    )


def _ensure_run_can_be_trained(
    db: Session,
    run_id: int,
    current_user: UserModel,
    expected_algorithm: str,
):
    db_run = run_service.get_available_run_by_id(db, run_id, current_user)

    if db_run.status in {"running", "completed"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Запуск в статусе '{}' нельзя отправить на обучение".format(db_run.status),
        )

    db_experiment = experiment_service.get_available_experiment_by_id(
        db,
        db_run.experiment_id,
        current_user,
    )

    actual_algorithm = str(db_experiment.algorithm_name or "").lower()

    if actual_algorithm != expected_algorithm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Для этого запуска выбран алгоритм '{}', а не '{}'".format(
                actual_algorithm,
                expected_algorithm,
            ),
        )

    return db_run


def _ensure_current_user_can_access_active_training(
    db: Session,
    current_user: UserModel,
):
    status_data = training_runtime.status_dict()
    run_id = status_data.get("run_id")

    if not run_id:
        return status_data

    run_service.get_available_run_by_id(db, run_id, current_user)
    return status_data


@router.post(
    "/idqn/start/{run_id}",
    response_model=TrainingStartResponseDTO,
    status_code=status.HTTP_200_OK,
)
def start_idqn_training(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    _ensure_run_can_be_trained(db, run_id, current_user, "idqn")
    return _start_training("idqn", run_id, _run_idqn_training)


@router.post(
    "/qmix/start/{run_id}",
    response_model=TrainingStartResponseDTO,
    status_code=status.HTTP_200_OK,
)
def start_qmix_training(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    _ensure_run_can_be_trained(db, run_id, current_user, "qmix")
    return _start_training("qmix", run_id, _run_qmix_training)


@router.post(
    "/mappo/start/{run_id}",
    response_model=TrainingStartResponseDTO,
    status_code=status.HTTP_200_OK,
)
def start_mappo_training(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    _ensure_run_can_be_trained(db, run_id, current_user, "mappo")
    return _start_training("mappo", run_id, _run_mappo_training)


@router.post(
    "/hybrid/start/{run_id}",
    response_model=TrainingStartResponseDTO,
    status_code=status.HTTP_200_OK,
)
def start_hybrid_training(
    run_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    _ensure_run_can_be_trained(db, run_id, current_user, "hybrid")
    return _start_training("hybrid", run_id, _run_hybrid_training)


@router.post("/stop", response_model=TrainingStopResponseDTO)
def stop_training(
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    status_data = _ensure_current_user_can_access_active_training(db, current_user)

    if not status_data.get("is_training"):
        return TrainingStopResponseDTO(message="No active training")

    training_runtime.request_stop()
    return TrainingStopResponseDTO(message="Stop requested")


@router.get("/status", response_model=TrainingStatusDTO)
def get_training_status(
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    status_data = _ensure_current_user_can_access_active_training(db, current_user)
    return TrainingStatusDTO(**status_data)
from typing import Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models.experiment import ExperimentModel
from app.models.run import RunModel
from app.models.user import UserModel
from app.schemas.comparison import ComparedRunSummaryDTO
from app.services import run_metrics_service
from app.services.access_control import ensure_can_read_object


def _last_y(points: List[Dict]) -> Optional[float]:
    if not points:
        return None
    return float(points[-1]["y"])


def _max_y(points: List[Dict]) -> Optional[float]:
    if not points:
        return None
    return float(max(point["y"] for point in points))


def _min_y(points: List[Dict]) -> Optional[float]:
    if not points:
        return None
    return float(min(point["y"] for point in points))


def _build_summary(run_obj: RunModel, metrics: Dict[str, List[Dict]]) -> ComparedRunSummaryDTO:
    raw_summary = run_obj.summary_json or {}

    episode_reward_points = metrics.get("episode_reward", [])
    completed_orders_points = metrics.get("completed_orders", [])
    collisions_points = metrics.get("collisions", [])
    loss_points = metrics.get("loss", [])
    epsilon_points = metrics.get("epsilon", [])

    episodes_completed = raw_summary.get("episodes_completed")

    if episodes_completed is None:
        episodes_completed = run_obj.current_episode

    return ComparedRunSummaryDTO(
        episodes_completed=episodes_completed,
        mean_episode_reward=raw_summary.get("mean_episode_reward"),
        last_episode_reward=_last_y(episode_reward_points),
        best_episode_reward=_max_y(episode_reward_points),
        mean_completed_orders=raw_summary.get("mean_completed_orders"),
        last_completed_orders=_last_y(completed_orders_points),
        best_completed_orders=_max_y(completed_orders_points),
        mean_collisions=raw_summary.get("mean_collisions"),
        last_collisions=_last_y(collisions_points),
        min_collisions=_min_y(collisions_points),
        mean_loss=raw_summary.get("mean_loss"),
        last_loss=_last_y(loss_points),
        final_epsilon=raw_summary.get("final_epsilon", _last_y(epsilon_points)),
    )


def compare_runs(
    db: Session,
    run_ids: List[int],
    current_user: Optional[UserModel] = None,
) -> List[Dict]:
    unique_run_ids = list(dict.fromkeys(run_ids))

    run_rows = (
        db.query(RunModel)
        .filter(RunModel.id.in_(unique_run_ids))
        .all()
    )

    if len(run_rows) != len(unique_run_ids):
        found_ids = {run.id for run in run_rows}
        missing_ids = [run_id for run_id in unique_run_ids if run_id not in found_ids]

        raise HTTPException(
            status_code=404,
            detail="Runs not found: {}".format(
                ", ".join(str(item) for item in missing_ids)
            ),
        )

    for run_obj in run_rows:
        ensure_can_read_object(run_obj, current_user, "Run not found")

    runs_by_id = {run.id: run for run in run_rows}

    experiment_ids = list({run.experiment_id for run in run_rows})
    experiment_rows = (
        db.query(ExperimentModel)
        .filter(ExperimentModel.id.in_(experiment_ids))
        .all()
    )
    experiments_by_id = {experiment.id: experiment for experiment in experiment_rows}

    result = []

    for run_id in unique_run_ids:
        run_obj = runs_by_id[run_id]
        experiment = experiments_by_id.get(run_obj.experiment_id)

        if experiment is None:
            raise HTTPException(
                status_code=404,
                detail="Experiment not found for run {}".format(run_id),
            )

        metrics = run_metrics_service.get_run_metrics(db, run_id)
        summary = _build_summary(run_obj, metrics)

        result.append(
            {
                "run_id": run_obj.id,
                "experiment_id": run_obj.experiment_id,
                "experiment_name": experiment.name,
                "algorithm_name": experiment.algorithm_name,
                "map_id": experiment.map_id,
                "seed": run_obj.seed,
                "status": run_obj.status,
                "training_config": run_obj.training_config or {},
                "evaluation_config": run_obj.evaluation_config or {},
                "started_at": run_obj.started_at,
                "finished_at": run_obj.finished_at,
                "summary": summary,
                "raw_summary_json": run_obj.summary_json or {},
                "metrics": metrics,
            }
        )

    return result
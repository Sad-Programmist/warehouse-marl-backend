from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.models.run import RunModel
from app.models.run_metric import RunMetricModel
from app.models.user import UserModel
from app.services.access_control import ensure_can_read_object


RUN_METRIC_NAMES = [
    "episode_reward",
    "loss",
    "epsilon",
    "completed_orders",
    "collisions",
]


def clear_run_metrics(db: Session, run_id: int) -> None:
    db.query(RunMetricModel).filter(RunMetricModel.run_id == run_id).delete(
        synchronize_session=False
    )
    db.commit()


def add_metric_points(db: Session, run_id: int, metric_points: List[Dict]) -> None:
    objects = []

    for point in metric_points:
        metric_name = point["metric_name"]
        x = int(point["x"])
        y = float(point["y"])

        objects.append(
            RunMetricModel(
                run_id=run_id,
                metric_name=metric_name,
                x=x,
                y=y,
            )
        )

    if objects:
        db.add_all(objects)
        db.commit()


def get_run_metrics(
    db: Session,
    run_id: int,
    current_user: Optional[UserModel] = None,
    check_access: bool = False,
) -> Dict[str, List[Dict]]:
    if check_access:
        db_run = db.query(RunModel).filter(RunModel.id == run_id).first()
        ensure_can_read_object(db_run, current_user, "Run not found")

    result = {
        "episode_reward": [],
        "loss": [],
        "epsilon": [],
        "completed_orders": [],
        "collisions": [],
    }

    rows = (
        db.query(RunMetricModel)
        .filter(RunMetricModel.run_id == run_id)
        .order_by(
            RunMetricModel.metric_name.asc(),
            RunMetricModel.x.asc(),
            RunMetricModel.id.asc(),
        )
        .all()
    )

    for row in rows:
        if row.metric_name not in result:
            continue

        result[row.metric_name].append(
            {
                "x": row.x,
                "y": row.y,
            }
        )

    return result
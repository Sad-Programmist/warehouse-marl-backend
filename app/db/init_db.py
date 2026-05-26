from app.db.session import Base, engine

from app.models.experiment import ExperimentModel  # noqa: F401
from app.models.run import RunModel  # noqa: F401
from app.models.run_metric import RunMetricModel  # noqa: F401
from app.models.user import UserModel  # noqa: F401
from app.models.warehouse_map import WarehouseMapModel  # noqa: F401


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
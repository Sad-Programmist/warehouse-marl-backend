from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, func
from app.db.session import Base


class RunMetricModel(Base):
    __tablename__ = "run_metrics"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False, index=True)
    metric_name = Column(String, nullable=False, index=True)
    x = Column(Integer, nullable=False)
    y = Column(Float, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
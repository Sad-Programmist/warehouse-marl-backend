from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, JSON, String, Text, func

from app.db.session import Base


class RunModel(Base):
    __tablename__ = "runs"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    is_demo = Column(Boolean, nullable=False, default=False, index=True)

    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)

    seed = Column(Integer, nullable=False, default=42)
    training_config = Column(JSON, nullable=False, default=dict)
    evaluation_config = Column(JSON, nullable=False, default=dict)

    status = Column(String, nullable=False, default="created")

    current_episode = Column(Integer, nullable=False, default=0)
    current_step = Column(Integer, nullable=False, default=0)

    best_checkpoint_path = Column(String, nullable=True)
    summary_json = Column(JSON, nullable=False, default=dict)
    error_message = Column(Text, nullable=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

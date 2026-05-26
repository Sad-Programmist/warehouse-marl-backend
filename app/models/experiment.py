from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, JSON, String, func

from app.db.session import Base


class ExperimentModel(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    is_demo = Column(Boolean, nullable=False, default=False, index=True)

    name = Column(String, nullable=False)
    description = Column(String, nullable=True)

    map_id = Column(Integer, ForeignKey("warehouse_maps.id"), nullable=False)

    algorithm_name = Column(String, nullable=False)

    env_config = Column(JSON, nullable=False, default=dict)
    algorithm_config = Column(JSON, nullable=False, default=dict)
    tags = Column(JSON, nullable=False, default=list)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

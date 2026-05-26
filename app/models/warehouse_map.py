from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, JSON, String, func

from app.db.session import Base


class WarehouseMapModel(Base):
    __tablename__ = "warehouse_maps"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    is_demo = Column(Boolean, nullable=False, default=False, index=True)

    name = Column(String, nullable=False)
    description = Column(String, nullable=True)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)

    cells = Column(JSON, nullable=False, default=list)
    spawn_points = Column(JSON, nullable=False, default=list)
    packing_stations = Column(JSON, nullable=False, default=list)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

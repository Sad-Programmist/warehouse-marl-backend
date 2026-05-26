from typing import Dict, List, Optional, Tuple, Union

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models.experiment import ExperimentModel
from app.models.user import UserModel
from app.models.warehouse_map import WarehouseMapModel
from app.schemas.warehouse_map import (
    WarehouseMapCreateDTO,
    WarehouseMapUpdateDTO,
)
from app.services.access_control import (
    apply_visibility_filter,
    ensure_can_modify_object,
    ensure_can_read_object,
)
from app.services.account_service import ensure_user_limit_not_exceeded


def _validate_coordinates(
    width: int,
    height: int,
    cells: List[dict],
    spawn_points: List[dict],
    packing_stations: List[dict],
) -> None:
    def in_bounds(x: int, y: int) -> bool:
        return 0 <= x < width and 0 <= y < height

    for cell in cells:
        if not in_bounds(cell["x"], cell["y"]):
            raise HTTPException(
                status_code=400,
                detail="Cell coordinates out of bounds: ({}, {})".format(
                    cell["x"],
                    cell["y"],
                ),
            )

    for point in spawn_points:
        if not in_bounds(point["x"], point["y"]):
            raise HTTPException(
                status_code=400,
                detail="Spawn coordinates out of bounds: ({}, {})".format(
                    point["x"],
                    point["y"],
                ),
            )

    for point in packing_stations:
        if not in_bounds(point["x"], point["y"]):
            raise HTTPException(
                status_code=400,
                detail="Packing station coordinates out of bounds: ({}, {})".format(
                    point["x"],
                    point["y"],
                ),
            )


def _validate_map_payload(
    payload: Union[WarehouseMapCreateDTO, WarehouseMapUpdateDTO],
) -> None:
    cells = [cell.model_dump() for cell in payload.cells]
    spawn_points = [point.model_dump() for point in payload.spawn_points]
    packing_stations = [point.model_dump() for point in payload.packing_stations]

    _validate_coordinates(
        width=payload.width,
        height=payload.height,
        cells=cells,
        spawn_points=spawn_points,
        packing_stations=packing_stations,
    )

    if len(payload.spawn_points) == 0:
        raise HTTPException(
            status_code=400,
            detail="At least one spawn point is required",
        )

    if len(payload.packing_stations) == 0:
        raise HTTPException(
            status_code=400,
            detail="At least one packing station is required",
        )

    occupied: Dict[Tuple[int, int], str] = {}

    for cell in payload.cells:
        key = (cell.x, cell.y)
        occupied[key] = cell.type

    for point in payload.spawn_points:
        key = (point.x, point.y)

        if key in occupied:
            raise HTTPException(
                status_code=400,
                detail="Spawn point overlaps with another special cell at {}".format(key),
            )

        occupied[key] = "spawn"

    for point in payload.packing_stations:
        key = (point.x, point.y)

        if key in occupied:
            raise HTTPException(
                status_code=400,
                detail="Packing station overlaps with another special cell at {}".format(key),
            )

        occupied[key] = "packing_station"


def _get_map_or_404(db: Session, map_id: int) -> WarehouseMapModel:
    db_map = (
        db.query(WarehouseMapModel)
        .filter(WarehouseMapModel.id == map_id)
        .first()
    )

    if db_map is None:
        raise HTTPException(status_code=404, detail="Map not found")

    return db_map


def create_map(
    db: Session,
    payload: WarehouseMapCreateDTO,
    current_user: UserModel,
) -> WarehouseMapModel:
    ensure_user_limit_not_exceeded(db, current_user, "maps")
    _validate_map_payload(payload)

    db_map = WarehouseMapModel(
        name=payload.name,
        description=payload.description,
        width=payload.width,
        height=payload.height,
        cells=[cell.model_dump() for cell in payload.cells],
        spawn_points=[point.model_dump() for point in payload.spawn_points],
        packing_stations=[point.model_dump() for point in payload.packing_stations],
        owner_id=current_user.id,
        is_demo=False,
    )

    db.add(db_map)
    db.commit()
    db.refresh(db_map)

    return db_map


def get_available_maps(
    db: Session,
    current_user: Optional[UserModel] = None,
    page: int = 1,
    page_size: int = 6,
    search: Optional[str] = None,
):
    query = db.query(WarehouseMapModel)
    query = apply_visibility_filter(query, WarehouseMapModel, current_user)

    if search:
        normalized_search = search.strip()

        if normalized_search:
            query = query.filter(WarehouseMapModel.name.ilike("%{}%".format(normalized_search)))

    total = query.count()

    items = (
        query
        .order_by(WarehouseMapModel.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return items, total


def get_available_map_by_id(
    db: Session,
    map_id: int,
    current_user: Optional[UserModel] = None,
) -> WarehouseMapModel:
    db_map = _get_map_or_404(db, map_id)
    ensure_can_read_object(db_map, current_user, "Map not found")

    return db_map


def get_map_by_id(db: Session, map_id: int) -> WarehouseMapModel:
    return _get_map_or_404(db, map_id)


def update_map(
    db: Session,
    map_id: int,
    payload: WarehouseMapUpdateDTO,
    current_user: UserModel,
) -> WarehouseMapModel:
    _validate_map_payload(payload)

    db_map = _get_map_or_404(db, map_id)
    ensure_can_modify_object(db_map, current_user, "Map not found")

    db_map.name = payload.name
    db_map.description = payload.description
    db_map.width = payload.width
    db_map.height = payload.height
    db_map.cells = [cell.model_dump() for cell in payload.cells]
    db_map.spawn_points = [point.model_dump() for point in payload.spawn_points]
    db_map.packing_stations = [point.model_dump() for point in payload.packing_stations]

    db.commit()
    db.refresh(db_map)

    return db_map


def delete_map(
    db: Session,
    map_id: int,
    current_user: UserModel,
) -> None:
    db_map = _get_map_or_404(db, map_id)
    ensure_can_modify_object(db_map, current_user, "Map not found")

    linked_experiments_count = (
        db.query(ExperimentModel)
        .filter(ExperimentModel.map_id == map_id)
        .count()
    )

    if linked_experiments_count > 0:
        raise HTTPException(
            status_code=409,
            detail="Карту нельзя удалить, потому что она используется в экспериментах",
        )

    db.delete(db_map)
    db.commit()
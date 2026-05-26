from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_optional_current_user
from app.models.user import UserModel
from app.schemas.warehouse_map import (
    WarehouseMapCreateDTO,
    WarehouseMapListItemDTO,
    WarehouseMapResponseDTO,
    WarehouseMapUpdateDTO,
)
from app.services import map_service
from app.schemas.pagination import PaginatedResponseDTO, build_paginated_response


router = APIRouter(prefix="/maps", tags=["maps"])


@router.post(
    "",
    response_model=WarehouseMapResponseDTO,
    status_code=status.HTTP_201_CREATED,
)
def create_map(
    payload: WarehouseMapCreateDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
) -> WarehouseMapResponseDTO:
    db_map = map_service.create_map(db, payload, current_user)
    return WarehouseMapResponseDTO.model_validate(db_map)


@router.get("", response_model=PaginatedResponseDTO[WarehouseMapListItemDTO])
def list_maps(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=6, ge=1, le=50),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
):
    maps, total = map_service.get_available_maps(
        db,
        current_user=current_user,
        page=page,
        page_size=page_size,
        search=search,
    )

    items = [WarehouseMapListItemDTO.model_validate(item) for item in maps]

    return build_paginated_response(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{map_id}", response_model=WarehouseMapResponseDTO)
def get_map(
    map_id: int,
    db: Session = Depends(get_db),
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
) -> WarehouseMapResponseDTO:
    db_map = map_service.get_available_map_by_id(db, map_id, current_user)
    return WarehouseMapResponseDTO.model_validate(db_map)


@router.put("/{map_id}", response_model=WarehouseMapResponseDTO)
def update_map(
    map_id: int,
    payload: WarehouseMapUpdateDTO,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
) -> WarehouseMapResponseDTO:
    db_map = map_service.update_map(db, map_id, payload, current_user)
    return WarehouseMapResponseDTO.model_validate(db_map)


@router.delete("/{map_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_map(
    map_id: int,
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
) -> None:
    map_service.delete_map(db, map_id, current_user)
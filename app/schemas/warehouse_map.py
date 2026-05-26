from datetime import datetime
from typing import List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


CellType = Literal["empty", "shelf", "packing_station", "blocked", "spawn"]


class CellDTO(BaseModel):
    x: int
    y: int
    type: CellType


class PointDTO(BaseModel):
    x: int
    y: int


class WarehouseMapBaseDTO(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    width: int = Field(..., gt=0, le=200)
    height: int = Field(..., gt=0, le=200)
    cells: List[CellDTO] = Field(default_factory=list)
    spawn_points: List[PointDTO] = Field(default_factory=list)
    packing_stations: List[PointDTO] = Field(default_factory=list)

    @field_validator("cells")
    @classmethod
    def validate_cells_unique(cls, cells: List[CellDTO]) -> List[CellDTO]:
        seen: Set[Tuple[int, int]] = set()

        for cell in cells:
            key = (cell.x, cell.y)

            if key in seen:
                raise ValueError("Duplicate cell coordinates: {}".format(key))

            seen.add(key)

        return cells

    @field_validator("spawn_points")
    @classmethod
    def validate_spawn_points_unique(cls, points: List[PointDTO]) -> List[PointDTO]:
        seen: Set[Tuple[int, int]] = set()

        for point in points:
            key = (point.x, point.y)

            if key in seen:
                raise ValueError("Duplicate spawn point coordinates: {}".format(key))

            seen.add(key)

        return points

    @field_validator("packing_stations")
    @classmethod
    def validate_packing_points_unique(cls, points: List[PointDTO]) -> List[PointDTO]:
        seen: Set[Tuple[int, int]] = set()

        for point in points:
            key = (point.x, point.y)

            if key in seen:
                raise ValueError("Duplicate packing station coordinates: {}".format(key))

            seen.add(key)

        return points


class WarehouseMapCreateDTO(WarehouseMapBaseDTO):
    pass


class WarehouseMapUpdateDTO(WarehouseMapBaseDTO):
    pass


class WarehouseMapResponseDTO(WarehouseMapBaseDTO):
    id: int
    is_demo: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class WarehouseMapListItemDTO(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    width: int
    height: int
    is_demo: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
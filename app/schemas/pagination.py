from math import ceil
from typing import Generic, List, TypeVar

from pydantic import BaseModel


T = TypeVar("T")


class PaginatedResponseDTO(BaseModel, Generic[T]):
    items: List[T]
    total: int
    page: int
    page_size: int
    pages: int


def build_paginated_response(items, total: int, page: int, page_size: int):
    pages = ceil(total / page_size) if total > 0 else 0

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": pages,
    }
from typing import Optional, Type

from fastapi import HTTPException, status
from sqlalchemy import or_
from sqlalchemy.orm import Query

from app.models.user import UserModel


def apply_visibility_filter(
    query: Query,
    model: Type,
    current_user: Optional[UserModel],
) -> Query:
    if current_user is None:
        return query.filter(model.is_demo.is_(True))

    return query.filter(
        or_(
            model.is_demo.is_(True),
            model.owner_id == current_user.id,
        )
    )


def ensure_can_read_object(
    obj,
    current_user: Optional[UserModel],
    not_found_message: str = "Объект не найден",
) -> None:
    if obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=not_found_message,
        )

    if bool(getattr(obj, "is_demo", False)):
        return

    if current_user is not None and getattr(obj, "owner_id", None) == current_user.id:
        return

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=not_found_message,
    )


def ensure_can_modify_object(
    obj,
    current_user: Optional[UserModel],
    not_found_message: str = "Объект не найден",
) -> None:
    if obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=not_found_message,
        )

    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация",
        )

    if bool(getattr(obj, "is_demo", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Демо-объекты нельзя изменять",
        )

    if getattr(obj, "owner_id", None) != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=not_found_message,
        )
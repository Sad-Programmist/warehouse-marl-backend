from collections.abc import Generator
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from app.db.session import SessionLocal
from app.models.user import UserModel
from app.services.user_service import get_user_by_id


bearer_scheme = HTTPBearer(auto_error=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[UserModel]:
    if credentials is None:
        return None

    user_id = decode_access_token(credentials.credentials)

    if user_id is None:
        return None

    try:
        user_id_int = int(user_id)
    except ValueError:
        return None

    user = get_user_by_id(db, user_id_int)

    if user is None or not user.is_active:
        return None

    return user


def get_current_user(
    current_user: Optional[UserModel] = Depends(get_optional_current_user),
) -> UserModel:
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация",
        )

    return current_user
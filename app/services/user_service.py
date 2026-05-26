from typing import Optional

from sqlalchemy.orm import Session

from app.core.security import get_password_hash, verify_password
from app.models.user import UserModel
from app.schemas.auth import UserRegisterDTO


def normalize_email(email: str) -> str:
    return str(email or "").strip().lower()


def normalize_display_name(display_name: Optional[str]) -> Optional[str]:
    if display_name is None:
        return None

    value = str(display_name).strip()
    return value or None


def get_user_by_id(db: Session, user_id: int) -> Optional[UserModel]:
    return db.query(UserModel).filter(UserModel.id == user_id).first()


def get_user_by_email(db: Session, email: str) -> Optional[UserModel]:
    return db.query(UserModel).filter(UserModel.email == normalize_email(email)).first()


def create_user(db: Session, data: UserRegisterDTO) -> UserModel:
    user = UserModel(
        email=normalize_email(data.email),
        display_name=normalize_display_name(data.display_name),
        password_hash=get_password_hash(data.password),
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


def authenticate_user(db: Session, email: str, password: str) -> Optional[UserModel]:
    user = get_user_by_email(db, email)

    if user is None:
        return None

    if not user.is_active:
        return None

    if not verify_password(password, user.password_hash):
        return None

    return user
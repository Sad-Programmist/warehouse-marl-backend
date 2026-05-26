from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.core.security import create_access_token
from app.models.user import UserModel
from app.schemas.auth import TokenResponseDTO, UserLoginDTO, UserRegisterDTO, UserResponseDTO
from app.services.user_service import authenticate_user, create_user, get_user_by_email


router = APIRouter(prefix="/auth", tags=["auth"])


def _build_token_response(user: UserModel) -> TokenResponseDTO:
    access_token = create_access_token(
        subject=user.id,
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
    )

    return TokenResponseDTO(access_token=access_token, user=user)


@router.post("/register", response_model=TokenResponseDTO)
def register(data: UserRegisterDTO, db: Session = Depends(get_db)):
    existing_user = get_user_by_email(db, data.email)

    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Пользователь с таким email уже существует",
        )

    try:
        user = create_user(db, data)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Пользователь с таким email уже существует",
        )

    return _build_token_response(user)


@router.post("/login", response_model=TokenResponseDTO)
def login(data: UserLoginDTO, db: Session = Depends(get_db)):
    user = authenticate_user(db, data.email, data.password)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный email или пароль",
        )

    return _build_token_response(user)


@router.get("/me", response_model=UserResponseDTO)
def get_me(current_user: UserModel = Depends(get_current_user)):
    return current_user
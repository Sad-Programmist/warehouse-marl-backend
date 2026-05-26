from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.models.user import UserModel
from app.schemas.account import AccountResetResultDTO, AccountSummaryDTO
from app.services import account_service


router = APIRouter(prefix="/account", tags=["account"])


@router.get("/summary", response_model=AccountSummaryDTO)
def get_account_summary(
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    return account_service.get_account_summary(db, current_user)


@router.delete("/data", response_model=AccountResetResultDTO)
async def reset_account_data(
    db: Session = Depends(get_db),
    current_user: UserModel = Depends(get_current_user),
):
    return await account_service.reset_account_data(db, current_user)
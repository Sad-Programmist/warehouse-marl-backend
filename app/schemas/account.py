from datetime import datetime
from typing import Optional
from pydantic import BaseModel

try:
    from pydantic import ConfigDict
except ImportError:
    ConfigDict = None


class AccountUserDTO(BaseModel):
    email: str
    display_name: Optional[str] = None
    created_at: datetime

    if ConfigDict:
        model_config = ConfigDict(from_attributes=True)
    else:
        class Config:
            orm_mode = True


class AccountUsageItemDTO(BaseModel):
    used: int
    limit: int


class AccountLimitsDTO(BaseModel):
    maps: AccountUsageItemDTO
    experiments: AccountUsageItemDTO
    runs: AccountUsageItemDTO


class AccountSummaryDTO(BaseModel):
    user: AccountUserDTO
    limits: AccountLimitsDTO


class AccountResetResultDTO(BaseModel):
    deleted_maps: int
    deleted_experiments: int
    deleted_runs: int
    deleted_run_metrics: int
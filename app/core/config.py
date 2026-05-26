import os
from typing import Dict, List, Optional

from dotenv import load_dotenv


load_dotenv()


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_int(value: Optional[str], default: int) -> int:
    if value is None or value == "":
        return default

    return int(value)


def _parse_csv(value: Optional[str], default: List[str]) -> List[str]:
    if value is None or value.strip() == "":
        return default

    return [item.strip() for item in value.split(",") if item.strip()]


class Settings:
    APP_NAME = os.getenv("APP_NAME", "Warehouse MARL Platform")
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
    DEBUG = _parse_bool(os.getenv("DEBUG"), default=False)

    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "warehouse_platform")
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
    DB_URL = os.getenv("DATABASE_URL")

    SECRET_KEY = os.getenv("SECRET_KEY", "")
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES = _parse_int(
        os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES"),
        default=1440,
    )

    CORS_ORIGINS = _parse_csv(
        os.getenv("CORS_ORIGINS"),
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
    )

    INIT_DB_ON_STARTUP = _parse_bool(
        os.getenv("INIT_DB_ON_STARTUP"),
        default=False,
    )

    STORAGE_DIR = os.getenv("STORAGE_DIR", "storage")
    CHECKPOINTS_DIR = os.getenv("CHECKPOINTS_DIR", os.path.join(STORAGE_DIR, "checkpoints"))

    MAX_USER_MAPS = _parse_int(os.getenv("MAX_USER_MAPS"), default=50)
    MAX_USER_EXPERIMENTS = _parse_int(os.getenv("MAX_USER_EXPERIMENTS"), default=50)
    MAX_USER_RUNS = _parse_int(os.getenv("MAX_USER_RUNS"), default=50)

    def __init__(self) -> None:
        self._validate()

    @property
    def DATABASE_URL(self) -> str:
        if self.DB_URL:
            return self._normalize_database_url(self.DB_URL)

        return (
            "postgresql+psycopg2://{}:{}@{}:{}/{}".format(
                self.DB_USER,
                self.DB_PASSWORD,
                self.DB_HOST,
                self.DB_PORT,
                self.DB_NAME,
            )
        )

    @property
    def ACCOUNT_LIMITS(self) -> Dict[str, int]:
        return {
            "maps": self.MAX_USER_MAPS,
            "experiments": self.MAX_USER_EXPERIMENTS,
            "runs": self.MAX_USER_RUNS,
        }

    def _normalize_database_url(self, value: str) -> str:
        if value.startswith("postgresql+psycopg2://"):
            return value

        if value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+psycopg2://", 1)

        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+psycopg2://", 1)

        return value

    def _validate(self) -> None:
        if self.ENVIRONMENT in {"production", "prod"}:
            if not self.SECRET_KEY or self.SECRET_KEY == "replace-with-long-random-secret-key":
                raise RuntimeError("SECRET_KEY must be set to a secure value in production")

            if "*" in self.CORS_ORIGINS:
                raise RuntimeError("CORS_ORIGINS must not contain '*' in production")

        if not self.SECRET_KEY:
            self.SECRET_KEY = "dev-only-secret-key-change-before-production"

        os.makedirs(self.STORAGE_DIR, exist_ok=True)
        os.makedirs(self.CHECKPOINTS_DIR, exist_ok=True)


settings = Settings()
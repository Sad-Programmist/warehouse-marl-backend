from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import account, auth
from app.api.experiments import router as experiments_router
from app.api.maps import router as maps_router
from app.api.runs import router as runs_router
from app.api.simulation import router as simulation_router
from app.api.training import router as training_router
from app.core.config import settings
from app.db.init_db import init_db


app = FastAPI(title=settings.APP_NAME, debug=settings.DEBUG)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    if settings.INIT_DB_ON_STARTUP:
        init_db()


@app.get("/")
def root():
    return {"message": "Warehouse MARL backend is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(maps_router, prefix="/api")
app.include_router(experiments_router, prefix="/api")
app.include_router(runs_router, prefix="/api")
app.include_router(training_router, prefix="/api")
app.include_router(simulation_router, prefix="/api")
app.include_router(auth.router, prefix="/api")
app.include_router(account.router, prefix="/api")

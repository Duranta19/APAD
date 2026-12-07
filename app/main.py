import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import database, scheduler
from app.routes.cycle import router as cycle_router
from app.routes.drive import router as drive_router
from app.routes.movies import router as movies_router
from app.routes.papers import router as papers_router
from app.routes.task import router as task_router


def _scheduler_enabled() -> bool:
    """Whether to run the in-process APScheduler.

    Enabled by default (always-on hosts like Fly.io). Disable it with
    ENABLE_SCHEDULER=0 on hosts that sleep the app (Render free tier, Cloud Run
    scaling to zero), where the in-process cron would silently miss its window
    — drive POST /run-cycle from an external cron there instead.
    """
    return os.getenv("ENABLE_SCHEDULER", "1").lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database.init_db()
    if _scheduler_enabled():
        scheduler.start_scheduler()
    yield
    scheduler.shutdown_scheduler()
    database.close_client()


app = FastAPI(
    title="APAD",
    description="A paper a day. Blogs Summary and Story",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(drive_router)
app.include_router(papers_router)
app.include_router(task_router)
app.include_router(cycle_router)
app.include_router(movies_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to APAD - A paper a day"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

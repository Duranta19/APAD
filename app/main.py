from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import database, scheduler
from app.routes.drive import router as drive_router
from app.routes.papers import router as papers_router
from app.routes.task import router as task_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database.init_db()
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


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to APAD - A paper a day"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

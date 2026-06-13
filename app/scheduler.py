"""APScheduler setup for the daily "a paper a day" cycle.

A single background scheduler is started with the app and runs the full
cycle once a day: sync Drive → process the next pending paper → email the
digest. The hour (24h, server local time) is configurable via SYNC_HOUR;
set RUN_SYNC_ON_STARTUP=1 to also run the cycle immediately when the app
boots (handy in development).

Each step is isolated: a failure in one is logged and the next still runs
(e.g. a Drive-sync hiccup shouldn't stop a paper already queued from being
processed and emailed).
"""

import asyncio
import logging
import os

from apscheduler.schedulers.background import BackgroundScheduler

from app.services import pipeline
from app.services.digest import send_pending_digest
from app.services.sync import sync_drive_folder

logger = logging.getLogger(__name__)

SYNC_HOUR = int(os.getenv("SYNC_HOUR", "6"))
DAILY_JOB_ID = "daily-paper-cycle"

_scheduler: BackgroundScheduler | None = None


def _run_daily_cycle() -> None:
    """Sync Drive, process one pending paper, then send the digest.

    Runs in the scheduler's worker thread, so each step is wrapped — the job
    must never raise and crash that thread.
    """
    try:
        sync_drive_folder()
    except Exception:  # noqa: BLE001
        logger.exception("Daily cycle: Drive sync failed")

    try:
        pipeline.process_next()
    except Exception:  # noqa: BLE001
        logger.exception("Daily cycle: paper processing failed")

    try:
        # send_pending_digest is async; the worker thread has no running loop.
        asyncio.run(send_pending_digest())
    except Exception:  # noqa: BLE001
        logger.exception("Daily cycle: digest send failed")


def start_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        _run_daily_cycle,
        trigger="cron",
        hour=SYNC_HOUR,
        minute=0,
        id=DAILY_JOB_ID,
        replace_existing=True,
        coalesce=True,  # collapse missed runs into one
        max_instances=1,  # never overlap two cycles
    )
    scheduler.start()
    _scheduler = scheduler
    logger.info("Scheduler started: daily paper cycle at %02d:00", SYNC_HOUR)

    if os.getenv("RUN_SYNC_ON_STARTUP", "").lower() in ("1", "true", "yes"):
        scheduler.add_job(_run_daily_cycle, id="startup-paper-cycle")

    return scheduler


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None

"""APScheduler setup for the daily Drive sync.

A single background scheduler is started with the app and runs
sync_drive_folder once a day. The hour (24h, server local time) is
configurable via SYNC_HOUR; set RUN_SYNC_ON_STARTUP=1 to also run it
immediately when the app boots (handy in development).
"""

import logging
import os

from apscheduler.schedulers.background import BackgroundScheduler

from app.services.sync import sync_drive_folder

logger = logging.getLogger(__name__)

SYNC_HOUR = int(os.getenv("SYNC_HOUR", "6"))
SYNC_JOB_ID = "daily-drive-sync"

_scheduler: BackgroundScheduler | None = None


def _run_sync() -> None:
    try:
        sync_drive_folder()
    except Exception:  # noqa: BLE001 - job must never crash the scheduler thread
        logger.exception("Scheduled Drive sync failed")


def start_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        _run_sync,
        trigger="cron",
        hour=SYNC_HOUR,
        minute=0,
        id=SYNC_JOB_ID,
        replace_existing=True,
        coalesce=True,  # collapse missed runs into one
        max_instances=1,  # never overlap two syncs
    )
    scheduler.start()
    _scheduler = scheduler
    logger.info("Scheduler started: daily Drive sync at %02d:00", SYNC_HOUR)

    if os.getenv("RUN_SYNC_ON_STARTUP", "").lower() in ("1", "true", "yes"):
        scheduler.add_job(_run_sync, id="startup-drive-sync")

    return scheduler


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None

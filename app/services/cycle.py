"""The full "a paper a day" cycle: sync Drive → process next paper → send digest.

Each step is isolated — a failure in one is captured and the rest still run.
Used by both the APScheduler job and the POST /run-cycle endpoint.
"""

import asyncio
import logging
from typing import Any

from app.models import ProcessingStatus
from app.services import pipeline
from app.services.digest import send_pending_digest
from app.services.sync import sync_drive_folder

logger = logging.getLogger(__name__)


async def run_cycle() -> dict[str, Any]:
    """Run one full cycle and return a per-step summary; failures go under "errors"."""
    result: dict[str, Any] = {
        "sync": None,
        "processed": None,
        "digest": None,
        "errors": {},
    }

    try:
        result["sync"] = await asyncio.to_thread(sync_drive_folder)
    except Exception as error:  # noqa: BLE001 - record, keep going
        logger.exception("Cycle: Drive sync failed")
        result["errors"]["sync"] = str(error)

    processed = None
    try:
        # process_next is blocking (sync LLM + Mongo); keep the loop free.
        processed = await asyncio.to_thread(pipeline.process_next)
        result["processed"] = (
            processed.model_dump(mode="json") if processed else None
        )
    except Exception as error:  # noqa: BLE001
        logger.exception("Cycle: paper processing failed")
        result["errors"]["process"] = str(error)

    # Only bother with the digest if something completed this run or earlier
    # runs left unsent papers — send_pending_digest handles the empty case.
    try:
        sent = await send_pending_digest()
        result["digest"] = sent.model_dump(mode="json") if sent else None
    except Exception as error:  # noqa: BLE001 - includes missing SMTP config
        logger.exception("Cycle: digest send failed")
        result["errors"]["digest"] = str(error)

    # A small convenience flag for cron logs / dashboards.
    result["completed_paper"] = bool(
        processed and processed.status == ProcessingStatus.COMPLETED
    )
    return result

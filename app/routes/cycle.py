"""HTTP trigger for the daily paper cycle (for external cron on sleep-prone hosts).

Guarded by a shared secret: if CRON_SECRET is set, callers must send it as the
X-Cron-Secret header.
"""

import logging
import os

from fastapi import APIRouter, Header, HTTPException
from typing import Any

from app.services import cycle

logger = logging.getLogger(__name__)

router = APIRouter(tags=["cycle"])

CRON_SECRET = os.getenv("CRON_SECRET", "")


@router.post("/run-cycle")
async def run_cycle(
    x_cron_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Run one full paper cycle; 200 with a per-step summary, or 401 on bad secret."""
    if CRON_SECRET and x_cron_secret != CRON_SECRET:
        raise HTTPException(
            status_code=401, detail="Missing or invalid X-Cron-Secret header"
        )

    logger.info("Cycle triggered via POST /run-cycle")
    return await cycle.run_cycle()

"""HTTP trigger for movie release alerts (meant for an external cron).

Guarded by the same shared secret as /run-cycle: if CRON_SECRET is set,
callers must send it as the X-Cron-Secret header.
"""

import logging
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException, Query

from app.routes.cycle import CRON_SECRET
from app.services import movies

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/movies", tags=["movies"])


@router.post("/check-releases")
async def check_releases(
    dry_run: bool = Query(
        default=False, description="Report matches without emailing or recording"
    ),
    x_cron_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Email any watched movie that is now released (once per movie)."""
    if CRON_SECRET and x_cron_secret != CRON_SECRET:
        raise HTTPException(
            status_code=401, detail="Missing or invalid X-Cron-Secret header"
        )
    try:
        return await movies.check_releases(dry_run=dry_run)
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("Movie catalog fetch failed: %s", error)
        raise HTTPException(status_code=502, detail=f"Catalog fetch failed: {error}")
    except RuntimeError as error:  # missing SMTP / recipient config
        raise HTTPException(status_code=400, detail=str(error))

from __future__ import annotations

"""Health check endpoint with settings info."""

from fastapi import APIRouter

from app.core.settings import settings

router = APIRouter()


@router.get("/health")
def health():
    """
    Health check endpoint.

    Returns:
        - status: "ok" if service is running
        - settings: public configuration (no secrets)
    """
    return {
        "status": "ok",
        "version": "2.4.0",
        "settings": settings.get_public_settings(),
    }


@router.get("/health/simple")
def health_simple():
    """Simple health check (for load balancers)."""
    return {"status": "ok"}


@router.get("/health/ready")
def health_ready():
    """
    Readiness probe — returns 200 only if critical deps reachable.

    `prices_until` is the newest stored day of the stock the site opens with; when it is older than the site's own
    recording, the site shows the recording (quant-ai-ui/src/api/server.js).
    """
    from fastapi import HTTPException
    from sqlalchemy import text

    from app.db.engine import get_engine
    from app.db.prices_repo import newest_day

    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="database unreachable")
    return {"status": "ready", "prices_until": newest_day()}

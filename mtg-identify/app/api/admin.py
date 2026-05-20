import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from fastapi.requests import Request
from pydantic import BaseModel

from app.db import queries

router = APIRouter()


def _require_api_key(x_api_key: str | None, expected: str) -> None:
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


class RefreshResponse(BaseModel):
    status: str
    message: str = ""


class StatusResponse(BaseModel):
    indexed_printings: int
    faiss_vectors: int
    phash_indexed: int
    ocr_loaded: bool
    embedder_loaded: bool
    last_scryfall_refresh: str | None
    uptime_note: str = "See /health for server uptime"


@router.get("/status", response_model=StatusResponse)
async def get_status(request: Request) -> StatusResponse:
    state = request.app.state.app_state
    total = await queries.count_printings(state.db)
    meta_path = Path("data/bulk_data_meta.json")
    last_refresh = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        last_refresh = meta.get("last_refresh_ts")
    return StatusResponse(
        indexed_printings=total,
        faiss_vectors=state.faiss_searcher.total_vectors(),
        phash_indexed=len(state.phash_searcher._ids) if state.phash_searcher.loaded else 0,
        ocr_loaded=state.ocr_searcher.loaded,
        embedder_loaded=state.embedder.loaded,
        last_scryfall_refresh=last_refresh,
    )


@router.post("/refresh", response_model=RefreshResponse)
async def trigger_refresh(
    request: Request,
    background_tasks: BackgroundTasks,
    x_api_key: str | None = Header(default=None),
) -> RefreshResponse:
    state = request.app.state.app_state
    _require_api_key(x_api_key, state.settings.admin_api_key)

    from app.scheduler.refresh_job import run_refresh

    async def _run():
        await run_refresh(state)

    background_tasks.add_task(_run)
    return RefreshResponse(status="accepted", message="Refresh started in background")


@router.get("/health")
async def health(request: Request) -> dict:
    state = request.app.state.app_state
    total = await queries.count_printings(state.db)
    return {
        "status": "ok",
        "indexed_printings": total,
        "faiss_loaded": state.faiss_searcher.loaded,
        "embedder_loaded": state.embedder.loaded,
        "ocr_loaded": state.ocr_searcher.loaded,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

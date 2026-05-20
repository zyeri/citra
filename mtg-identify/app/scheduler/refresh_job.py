import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)


async def _fetch_scryfall_bulk_meta(user_agent: str) -> dict | None:
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    async with httpx.AsyncClient(headers=headers, timeout=30) as client:
        resp = await client.get("https://api.scryfall.com/bulk-data")
        resp.raise_for_status()
        data = resp.json()
    for entry in data.get("data", []):
        if entry.get("type") == "default_cards":
            return entry
    return None


async def run_refresh(state) -> dict:
    """
    Incremental Scryfall index refresh. Returns a summary dict.
    """
    from app.db import queries

    settings = state.settings
    meta_path = Path("data/bulk_data_meta.json")
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    bulk_entry = await _fetch_scryfall_bulk_meta(settings.scryfall_user_agent)
    if not bulk_entry:
        return {"status": "error", "message": "Could not find default_cards bulk entry"}

    new_updated_at = bulk_entry.get("updated_at", "")
    if new_updated_at == meta.get("last_updated_at"):
        logger.info("Scryfall bulk data unchanged, skipping refresh")
        return {"status": "skipped", "reason": "no_update"}

    logger.info("Scryfall bulk data updated, downloading...")
    t0 = time.perf_counter()

    async with httpx.AsyncClient(
        headers={"User-Agent": settings.scryfall_user_agent},
        timeout=300,
    ) as client:
        resp = await client.get(bulk_entry["download_uri"])
        resp.raise_for_status()
        cards = resp.json()

    en_cards = [c for c in cards if c.get("lang") == "en" and c.get("image_uris")]
    logger.info("Downloaded %d English printings", len(en_cards))

    existing_ids: set[str] = set()
    async with state.db.execute("SELECT scryfall_id FROM printings") as cur:
        async for row in cur:
            existing_ids.add(row[0])

    new_cards = [c for c in en_cards if c["id"] not in existing_ids]
    logger.info("Found %d new printings to index", len(new_cards))

    added = 0
    for card in new_cards:
        row = {
            "scryfall_id": card["id"],
            "name": card["name"],
            "set_code": card["set"],
            "set_name": card.get("set_name", ""),
            "collector_number": card["collector_number"],
            "oracle_id": card.get("oracle_id", ""),
            "illustration_id": card.get("illustration_id"),
            "image_path": None,
            "art_crop_path": None,
            "rarity": card.get("rarity"),
            "type_line": card.get("type_line"),
            "mana_cost": card.get("mana_cost"),
            "cmc": card.get("cmc"),
            "colors": json.dumps(card.get("colors", [])),
            "legalities": json.dumps(card.get("legalities", {})),
            "prices": json.dumps(card.get("prices", {})),
            "released_at": card.get("released_at"),
        }
        await queries.upsert_printing(state.db, row)
        added += 1

    await state.db.commit()

    # Reload pHash cache
    phashes, ids = await queries.load_all_phashes(state.db)
    if phashes:
        state.phash_searcher.load(phashes, ids)

    # Reload card names for OCR
    card_names = await queries.load_all_card_names(state.db)
    if card_names and state.ocr_searcher.loaded:
        state.ocr_searcher._card_names = card_names

    meta["last_updated_at"] = new_updated_at
    meta["last_refresh_ts"] = datetime.now(timezone.utc).isoformat()
    meta["total_printings"] = len(existing_ids) + added
    meta_path.write_text(json.dumps(meta, indent=2))

    elapsed = round((time.perf_counter() - t0), 1)
    logger.info("Refresh complete: %d added in %.1fs", added, elapsed)
    return {"status": "ok", "added": added, "elapsed_s": elapsed}


def schedule_refresh(state, interval_hours: int) -> None:
    from apscheduler.triggers.interval import IntervalTrigger

    async def job():
        try:
            result = await run_refresh(state)
            logger.info("Scheduled refresh: %s", result)
        except Exception:
            logger.exception("Scheduled refresh failed")

    state.scheduler.add_job(
        job,
        trigger=IntervalTrigger(hours=interval_hours),
        id="scryfall_refresh",
        replace_existing=True,
    )

"""
Download Scryfall default_cards bulk data and filter to English printings.
Run once, then refresh via scripts/07_refresh_index.py or POST /admin/refresh.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

DATA_DIR = Path("data")
USER_AGENT = os.environ.get("SCRYFALL_USER_AGENT", "mtg-identify/1.0 (admin@example.com)")


async def main():
    DATA_DIR.mkdir(exist_ok=True)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    async with httpx.AsyncClient(headers=headers, timeout=60) as client:
        print("Fetching bulk-data catalog...")
        resp = await client.get("https://api.scryfall.com/bulk-data")
        resp.raise_for_status()
        catalog = resp.json()

    bulk_entry = next(
        (e for e in catalog["data"] if e["type"] == "default_cards"), None
    )
    if not bulk_entry:
        print("ERROR: Could not find default_cards entry", file=sys.stderr)
        sys.exit(1)

    size_mb = bulk_entry.get("size", 0) / 1024 / 1024
    print(f"Downloading default_cards ({size_mb:.0f} MB)...")

    async with httpx.AsyncClient(headers=headers, timeout=600) as client:
        resp = await client.get(bulk_entry["download_uri"])
        resp.raise_for_status()
        cards = resp.json()

    print(f"Total printings: {len(cards)}")

    en_cards = [
        c for c in cards
        if c.get("lang") == "en" and c.get("image_uris") and not c.get("digital", False)
    ]
    print(f"English non-digital printings: {len(en_cards)}")

    out_path = DATA_DIR / "english_printings.json"
    with open(out_path, "w") as f:
        json.dump(en_cards, f)
    print(f"Saved to {out_path}")

    meta_path = DATA_DIR / "bulk_data_meta.json"
    with open(meta_path, "w") as f:
        json.dump({"last_updated_at": bulk_entry.get("updated_at"), "total": len(en_cards)}, f)
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())

"""
Download card images from Scryfall CDN for all English printings.
Saves normal (336×469) and art_crop variants to data/images/{normal,art_crop}/.

Usage:
    python scripts/02_download_images.py [--max N] [--concurrency 50]
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import aiofiles
import httpx

DATA_DIR = Path("data")
NORMAL_DIR = DATA_DIR / "images" / "normal"
ART_DIR = DATA_DIR / "images" / "art_crop"
USER_AGENT = os.environ.get("SCRYFALL_USER_AGENT", "mtg-identify/1.0 (admin@example.com)")


async def download_image(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    semaphore: asyncio.Semaphore,
    retries: int = 3,
) -> bool:
    if dest.exists():
        return True
    async with semaphore:
        for attempt in range(retries):
            try:
                resp = await client.get(url, timeout=30)
                if resp.status_code == 404:
                    return False
                resp.raise_for_status()
                async with aiofiles.open(dest, "wb") as f:
                    await f.write(resp.content)
                return True
            except Exception as exc:
                if attempt == retries - 1:
                    print(f"  FAILED {url}: {exc}", file=sys.stderr)
                    return False
                await asyncio.sleep(2 ** attempt)
    return False


async def main(max_cards: int | None, concurrency: int):
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    printings_path = DATA_DIR / "english_printings.json"
    if not printings_path.exists():
        print("Run 01_download_bulk_data.py first", file=sys.stderr)
        sys.exit(1)

    with open(printings_path) as f:
        cards = json.load(f)

    if max_cards:
        cards = cards[:max_cards]

    semaphore = asyncio.Semaphore(concurrency)
    headers = {"User-Agent": USER_AGENT}
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    total = len(cards)
    done = 0
    skipped = 0

    async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
        tasks = []
        for card in cards:
            sid = card["id"]
            image_uris = card.get("image_uris", {})
            normal_url = image_uris.get("normal")
            art_url = image_uris.get("art_crop")
            if normal_url:
                tasks.append(download_image(client, normal_url, NORMAL_DIR / f"{sid}.jpg", semaphore))
            if art_url:
                tasks.append(download_image(client, art_url, ART_DIR / f"{sid}.jpg", semaphore))

        results = []
        batch_size = 500
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i : i + batch_size]
            batch_results = await asyncio.gather(*batch)
            results.extend(batch_results)
            succeeded = sum(batch_results)
            done += len(batch)
            print(f"Progress: {done}/{len(tasks)} tasks, {succeeded}/{len(batch)} succeeded in batch")

    succeeded_total = sum(results)
    print(f"\nDone: {succeeded_total}/{len(tasks)} images downloaded successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None, help="Limit number of cards (for testing)")
    parser.add_argument("--concurrency", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(main(args.max, args.concurrency))

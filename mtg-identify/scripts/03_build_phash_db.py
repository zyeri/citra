"""
Build the SQLite database with card metadata and pHash values.
Reads data/english_printings.json and data/images/normal/*.jpg.

Usage:
    python scripts/03_build_phash_db.py [--full-rebuild]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import aiosqlite
from PIL import Image
import imagehash

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db.models import SCHEMA_SQL

DATA_DIR = Path("data")
NORMAL_DIR = DATA_DIR / "images" / "normal"
DB_PATH = DATA_DIR / "mtg_cards.db"


def compute_hashes(image_path: Path) -> tuple[int, int]:
    img = Image.open(image_path).convert("RGB")
    ph = int(str(imagehash.phash(img, hash_size=8)), 16)
    dh = int(str(imagehash.dhash(img, hash_size=8)), 16)
    return ph, dh


async def main(full_rebuild: bool):
    printings_path = DATA_DIR / "english_printings.json"
    if not printings_path.exists():
        print("Run 01_download_bulk_data.py first", file=sys.stderr)
        sys.exit(1)

    with open(printings_path) as f:
        cards = json.load(f)
    print(f"Loaded {len(cards)} English printings")

    if full_rebuild and DB_PATH.exists():
        DB_PATH.unlink()
        print("Removed existing database for full rebuild")

    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA journal_mode=WAL")
        await db.executescript(SCHEMA_SQL)
        await db.commit()

        # Insert card metadata
        print("Inserting card metadata...")
        inserted = 0
        for card in cards:
            row = {
                "scryfall_id": card["id"],
                "name": card["name"],
                "set_code": card["set"],
                "set_name": card.get("set_name", ""),
                "collector_number": card["collector_number"],
                "oracle_id": card.get("oracle_id", ""),
                "illustration_id": card.get("illustration_id"),
                "image_path": str(NORMAL_DIR / f"{card['id']}.jpg"),
                "art_crop_path": str(DATA_DIR / "images" / "art_crop" / f"{card['id']}.jpg"),
                "rarity": card.get("rarity"),
                "type_line": card.get("type_line"),
                "mana_cost": card.get("mana_cost"),
                "cmc": card.get("cmc"),
                "colors": json.dumps(card.get("colors", [])),
                "legalities": json.dumps(card.get("legalities", {})),
                "prices": json.dumps(card.get("prices", {})),
                "released_at": card.get("released_at"),
            }
            await db.execute(
                """INSERT OR REPLACE INTO printings
                   (scryfall_id, name, set_code, set_name, collector_number, oracle_id,
                    illustration_id, image_path, art_crop_path, rarity, type_line,
                    mana_cost, cmc, colors, legalities, prices, released_at)
                   VALUES (:scryfall_id, :name, :set_code, :set_name, :collector_number, :oracle_id,
                           :illustration_id, :image_path, :art_crop_path, :rarity, :type_line,
                           :mana_cost, :cmc, :colors, :legalities, :prices, :released_at)""",
                row,
            )
            inserted += 1
            if inserted % 5000 == 0:
                await db.commit()
                print(f"  Inserted {inserted}/{len(cards)}")
        await db.commit()
        print(f"Inserted {inserted} card records")

        # Compute pHashes
        print("Computing pHashes...")
        hashed = 0
        missing = 0
        for card in cards:
            sid = card["id"]
            img_path = NORMAL_DIR / f"{sid}.jpg"
            if not img_path.exists():
                missing += 1
                continue
            try:
                ph, dh = compute_hashes(img_path)
                await db.execute(
                    "UPDATE printings SET phash = ?, dhash = ? WHERE scryfall_id = ?",
                    (ph, dh, sid),
                )
                hashed += 1
                if hashed % 5000 == 0:
                    await db.commit()
                    print(f"  Hashed {hashed} ({missing} images missing)")
            except Exception as exc:
                print(f"  Hash failed for {sid}: {exc}", file=sys.stderr)
        await db.commit()
        print(f"pHash complete: {hashed} hashed, {missing} images not found")

    print(f"Database written to {DB_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-rebuild", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.full_rebuild))

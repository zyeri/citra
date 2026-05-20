import json
from typing import Any
import aiosqlite


async def get_printing_by_id(db: aiosqlite.Connection, scryfall_id: str) -> dict | None:
    async with db.execute(
        "SELECT * FROM printings WHERE scryfall_id = ?", (scryfall_id,)
    ) as cur:
        row = await cur.fetchone()
    return dict(row) if row else None


async def get_printing_by_set_number(
    db: aiosqlite.Connection, set_code: str, collector_number: str
) -> dict | None:
    async with db.execute(
        "SELECT * FROM printings WHERE set_code = ? AND collector_number = ?",
        (set_code.lower(), collector_number),
    ) as cur:
        row = await cur.fetchone()
    return dict(row) if row else None


async def get_printings_by_oracle(
    db: aiosqlite.Connection, oracle_id: str
) -> list[dict]:
    async with db.execute(
        "SELECT * FROM printings WHERE oracle_id = ? ORDER BY released_at",
        (oracle_id,),
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def get_printings_by_faiss_ids(
    db: aiosqlite.Connection, faiss_ids: list[int]
) -> list[dict]:
    placeholders = ",".join("?" * len(faiss_ids))
    async with db.execute(
        f"SELECT * FROM printings WHERE faiss_id IN ({placeholders})", faiss_ids
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def load_all_phashes(
    db: aiosqlite.Connection,
) -> tuple[list[int], list[str]]:
    """Return parallel lists of phash integers and scryfall_ids for all indexed cards."""
    async with db.execute(
        "SELECT phash, scryfall_id FROM printings WHERE phash IS NOT NULL"
    ) as cur:
        rows = await cur.fetchall()
    phashes = [r[0] for r in rows]
    ids = [r[1] for r in rows]
    return phashes, ids


async def load_all_card_names(db: aiosqlite.Connection) -> list[str]:
    async with db.execute("SELECT DISTINCT name FROM printings ORDER BY name") as cur:
        rows = await cur.fetchall()
    return [r[0] for r in rows]


async def get_oracle_id(db: aiosqlite.Connection, scryfall_id: str) -> str | None:
    async with db.execute(
        "SELECT oracle_id FROM printings WHERE scryfall_id = ?", (scryfall_id,)
    ) as cur:
        row = await cur.fetchone()
    return row[0] if row else None


async def get_printings_by_oracle_and_number(
    db: aiosqlite.Connection, oracle_id: str, collector_number: str
) -> list[dict]:
    async with db.execute(
        "SELECT * FROM printings WHERE oracle_id = ? AND collector_number = ?",
        (oracle_id, collector_number),
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def get_index_meta(db: aiosqlite.Connection, key: str) -> str | None:
    async with db.execute("SELECT value FROM index_meta WHERE key = ?", (key,)) as cur:
        row = await cur.fetchone()
    return row[0] if row else None


async def set_index_meta(db: aiosqlite.Connection, key: str, value: str) -> None:
    await db.execute(
        "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)", (key, value)
    )
    await db.commit()


async def count_printings(db: aiosqlite.Connection) -> int:
    async with db.execute("SELECT COUNT(*) FROM printings") as cur:
        row = await cur.fetchone()
    return row[0] if row else 0


async def get_mtgjson_metadata(
    db: aiosqlite.Connection, scryfall_id: str
) -> dict | None:
    async with db.execute(
        "SELECT * FROM mtgjson_metadata WHERE scryfall_id = ?", (scryfall_id,)
    ) as cur:
        row = await cur.fetchone()
    return dict(row) if row else None


async def upsert_printing(db: aiosqlite.Connection, card: dict[str, Any]) -> None:
    await db.execute(
        """
        INSERT OR REPLACE INTO printings
            (scryfall_id, name, set_code, set_name, collector_number, oracle_id,
             illustration_id, image_path, art_crop_path, rarity, type_line,
             mana_cost, cmc, colors, legalities, prices, released_at)
        VALUES
            (:scryfall_id, :name, :set_code, :set_name, :collector_number, :oracle_id,
             :illustration_id, :image_path, :art_crop_path, :rarity, :type_line,
             :mana_cost, :cmc, :colors, :legalities, :prices, :released_at)
        """,
        card,
    )


async def update_hashes(
    db: aiosqlite.Connection, scryfall_id: str, phash: int, dhash: int
) -> None:
    await db.execute(
        "UPDATE printings SET phash = ?, dhash = ? WHERE scryfall_id = ?",
        (phash, dhash, scryfall_id),
    )


async def update_faiss_id(
    db: aiosqlite.Connection, scryfall_id: str, faiss_id: int
) -> None:
    await db.execute(
        "UPDATE printings SET faiss_id = ? WHERE scryfall_id = ?",
        (faiss_id, scryfall_id),
    )

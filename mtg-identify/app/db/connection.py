import aiosqlite
from app.db.models import SCHEMA_SQL


_db: aiosqlite.Connection | None = None


async def get_db() -> aiosqlite.Connection:
    return _db


async def init_db(db_path: str) -> aiosqlite.Connection:
    global _db
    conn = await aiosqlite.connect(db_path)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA synchronous=NORMAL")
    await conn.execute("PRAGMA cache_size=-32000")  # 32MB page cache
    await conn.executescript(SCHEMA_SQL)
    await conn.commit()
    _db = conn
    return conn


async def close_db() -> None:
    global _db
    if _db is not None:
        await _db.close()
        _db = None

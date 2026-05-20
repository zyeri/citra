"""
Standalone incremental refresh script. Can be run via cron or manually.
Equivalent to POST /admin/refresh but runs without the server.

Usage:
    python scripts/07_refresh_index.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


async def main():
    from app.config import Settings
    from app.dependencies import init_state
    from app.scheduler.refresh_job import run_refresh

    settings = Settings()
    print(f"Initializing state (DB: {settings.db_path})...")
    state = await init_state()

    print("Running incremental refresh from Scryfall...")
    result = await run_refresh(state)
    print(f"Result: {result}")

    from app.db.connection import close_db
    await close_db()


if __name__ == "__main__":
    asyncio.run(main())

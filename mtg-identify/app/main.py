from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.dependencies import init_state
from app.scheduler.refresh_job import schedule_refresh
from app.api.identify import router as identify_router
from app.api.cards import router as cards_router
from app.api.admin import router as admin_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = await init_state()
    app.state.app_state = state
    schedule_refresh(state, state.settings.refresh_interval_hours)
    state.scheduler.start()
    yield
    state.scheduler.shutdown(wait=False)
    from app.db.connection import close_db
    await close_db()


app = FastAPI(
    title="MTG Card Identifier",
    description="Identifies Magic: The Gathering cards from photos using pHash, CLIP embeddings, and OCR.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(identify_router, prefix="/identify", tags=["identify"])
app.include_router(cards_router, prefix="/card", tags=["cards"])
app.include_router(admin_router, prefix="/admin", tags=["admin"])


@app.get("/health", tags=["admin"])
async def root_health():
    return {"status": "ok"}


def main():
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()

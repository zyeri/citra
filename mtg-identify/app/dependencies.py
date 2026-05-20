import os
import threading
from dataclasses import dataclass, field

import aiosqlite
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.config import Settings
from app.db.connection import init_db
from app.db import queries
from app.services.phash_searcher import PHashSearcher
from app.services.embedder import Embedder
from app.services.faiss_searcher import FaissSearcher
from app.services.ocr_searcher import OcrSearcher
from app.services.disambiguator import Disambiguator


@dataclass
class AppState:
    db: aiosqlite.Connection
    phash_searcher: PHashSearcher
    embedder: Embedder
    faiss_searcher: FaissSearcher
    ocr_searcher: OcrSearcher
    disambiguator: Disambiguator
    scheduler: AsyncIOScheduler
    settings: Settings
    _lock: threading.Lock = field(default_factory=threading.Lock)


_state: AppState | None = None


async def init_state() -> AppState:
    global _state

    settings = Settings()
    db = await init_db(settings.db_path)

    phash_searcher = PHashSearcher()
    phashes, ids = await queries.load_all_phashes(db)
    if phashes:
        phash_searcher.load(phashes, ids)

    embedder = Embedder()
    if os.path.exists(settings.onnx_model_path):
        embedder.load(settings.onnx_model_path, settings.onnx_num_threads)

    faiss_searcher = FaissSearcher()
    if os.path.exists(settings.faiss_index_path) and os.path.exists(settings.faiss_id_map_path):
        faiss_searcher.load(
            settings.faiss_index_path,
            settings.faiss_id_map_path,
            settings.faiss_nprobe,
        )

    ocr_searcher = OcrSearcher()
    card_names = await queries.load_all_card_names(db)
    if card_names:
        ocr_searcher.load(card_names)

    disambiguator = Disambiguator(ocr_searcher, embedder, faiss_searcher, db)

    scheduler = AsyncIOScheduler()

    _state = AppState(
        db=db,
        phash_searcher=phash_searcher,
        embedder=embedder,
        faiss_searcher=faiss_searcher,
        ocr_searcher=ocr_searcher,
        disambiguator=disambiguator,
        scheduler=scheduler,
        settings=settings,
    )
    return _state


def get_state() -> AppState:
    if _state is None:
        raise RuntimeError("AppState not initialized")
    return _state

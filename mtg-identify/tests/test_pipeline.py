"""
Integration tests for the full pipeline. Most require the data index to be built.
Tests that don't need the index exercise the preprocessor and no-match path.
"""
import io
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.services.preprocessor import preprocess


def _make_jpeg_bytes(h: int = 469, w: int = 336) -> bytes:
    try:
        import cv2
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        return bytes(buf)
    except ImportError:
        pytest.skip("opencv not installed")


def test_preprocess_returns_correct_shape():
    img_bytes = _make_jpeg_bytes(600, 400)
    card, found = preprocess(img_bytes)
    assert card.shape == (469, 336, 3)


def test_preprocess_invalid_bytes_raises():
    with pytest.raises(ValueError, match="Could not decode"):
        preprocess(b"not an image")


def test_preprocess_already_card_sized():
    img_bytes = _make_jpeg_bytes(469, 336)
    card, found = preprocess(img_bytes)
    assert card.shape == (469, 336, 3)


def _make_mock_state():
    """Create a minimal AppState mock that returns no results (no-index path)."""
    from app.config import Settings
    from app.services.phash_searcher import PHashSearcher
    from app.services.embedder import Embedder
    from app.services.faiss_searcher import FaissSearcher
    from app.services.ocr_searcher import OcrSearcher

    state = MagicMock()
    state.settings = Settings()
    state.phash_searcher = PHashSearcher()   # not loaded
    state.embedder = Embedder()              # not loaded
    state.faiss_searcher = FaissSearcher()  # not loaded
    state.ocr_searcher = OcrSearcher()       # not loaded
    state.db = MagicMock()
    return state


@pytest.mark.asyncio
async def test_pipeline_no_index_returns_no_match():
    from app.services.pipeline import identify

    state = _make_mock_state()
    img_bytes = _make_jpeg_bytes()
    response = await identify(img_bytes, top_k=5, debug=True, state=state)
    assert not response.match_found
    assert response.match_tier == "none"
    assert response.processing_time_ms > 0
    assert response.stage_timings is not None  # debug=True


@pytest.mark.asyncio
async def test_pipeline_debug_false_no_timings():
    from app.services.pipeline import identify

    state = _make_mock_state()
    img_bytes = _make_jpeg_bytes()
    response = await identify(img_bytes, top_k=5, debug=False, state=state)
    assert response.stage_timings is None


@pytest.mark.asyncio
async def test_pipeline_invalid_image_raises():
    from app.services.pipeline import identify
    from fastapi import HTTPException

    state = _make_mock_state()
    with pytest.raises(ValueError):
        await identify(b"garbage", top_k=5, debug=False, state=state)

import numpy as np
import pytest
from app.services.embedder import Embedder, _preprocess_for_clip


def _make_card() -> np.ndarray:
    return np.random.randint(0, 255, (469, 336, 3), dtype=np.uint8)


def test_preprocess_output_shape():
    card = _make_card()
    out = _preprocess_for_clip(card)
    assert out.shape == (1, 3, 224, 224)
    assert out.dtype == np.float32


def test_preprocess_is_normalized():
    card = _make_card()
    out = _preprocess_for_clip(card)
    # After CLIP normalization, values should be roughly in [-3, 3]
    assert out.min() > -5.0
    assert out.max() < 5.0


def test_embedder_not_loaded_raises():
    embedder = Embedder()
    card = _make_card()
    with pytest.raises(RuntimeError, match="not loaded"):
        embedder.embed(card)


@pytest.mark.skipif(
    not __import__("os").path.exists("data/models/clip_vit_b32_visual.onnx"),
    reason="ONNX model not present — run scripts/05_export_clip_onnx.py first",
)
def test_embedder_produces_normalized_output():
    embedder = Embedder()
    embedder.load("data/models/clip_vit_b32_visual.onnx")
    card = _make_card()
    emb = embedder.embed(card)
    assert emb.shape == (512,)
    norm = np.linalg.norm(emb)
    assert abs(norm - 1.0) < 1e-5, f"Expected unit norm, got {norm}"


@pytest.mark.skipif(
    not __import__("os").path.exists("data/models/clip_vit_b32_visual.onnx"),
    reason="ONNX model not present",
)
def test_embedder_deterministic():
    embedder = Embedder()
    embedder.load("data/models/clip_vit_b32_visual.onnx")
    card = np.random.randint(0, 255, (469, 336, 3), dtype=np.uint8)
    emb1 = embedder.embed(card)
    emb2 = embedder.embed(card)
    np.testing.assert_array_almost_equal(emb1, emb2, decimal=5)

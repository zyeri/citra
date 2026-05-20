import numpy as np
import cv2

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    _ORT_AVAILABLE = False

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_INPUT_SIZE = 224


def _preprocess_for_clip(card_bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(card_bgr, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - _CLIP_MEAN) / _CLIP_STD
    return img.transpose(2, 0, 1)[np.newaxis]  # [1, 3, 224, 224]


class Embedder:
    def __init__(self) -> None:
        self._session = None

    def load(self, model_path: str, num_threads: int = 4) -> None:
        if not _ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def embed(self, card_bgr: np.ndarray) -> np.ndarray:
        """Returns L2-normalized 512-dim embedding."""
        if not self.loaded:
            raise RuntimeError("Embedder not loaded — run scripts/05_export_clip_onnx.py first")
        pixel_values = _preprocess_for_clip(card_bgr)
        outputs = self._session.run(["pooler_output"], {"pixel_values": pixel_values})
        emb = outputs[0][0].astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb

    def embed_batch(self, cards: list[np.ndarray]) -> np.ndarray:
        """Batch embedding; returns [N, 512] normalized array."""
        if not self.loaded:
            raise RuntimeError("Embedder not loaded")
        batch = np.concatenate([_preprocess_for_clip(c) for c in cards], axis=0)
        outputs = self._session.run(["pooler_output"], {"pixel_values": batch})
        embs = outputs[0].astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return embs / norms

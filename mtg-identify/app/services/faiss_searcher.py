import numpy as np
from dataclasses import dataclass

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False


@dataclass
class FaissResult:
    faiss_id: int
    similarity: float


class FaissSearcher:
    def __init__(self) -> None:
        self._index = None
        self._id_map: np.ndarray | None = None  # faiss_id (row) -> scryfall_id

    def load(self, index_path: str, id_map_path: str, nprobe: int = 32) -> None:
        if not _FAISS_AVAILABLE:
            raise RuntimeError("faiss-cpu is not installed")
        self._index = faiss.read_index(index_path)
        self._index.nprobe = nprobe
        self._id_map = np.load(id_map_path, allow_pickle=True)

    @property
    def loaded(self) -> bool:
        return self._index is not None

    def search(self, embedding: np.ndarray, k: int = 10) -> list[FaissResult]:
        if not self.loaded:
            return []
        query = embedding[np.newaxis].astype("float32")
        distances, faiss_ids = self._index.search(query, k)
        results = []
        for dist, fid in zip(distances[0], faiss_ids[0]):
            if fid < 0:
                continue
            results.append(FaissResult(faiss_id=int(fid), similarity=float(dist)))
        return results

    def faiss_id_to_scryfall_id(self, faiss_id: int) -> str | None:
        if self._id_map is None or faiss_id < 0 or faiss_id >= len(self._id_map):
            return None
        val = self._id_map[faiss_id]
        return str(val) if val else None

    def total_vectors(self) -> int:
        if not self.loaded:
            return 0
        return self._index.ntotal

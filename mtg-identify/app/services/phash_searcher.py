import numpy as np
from PIL import Image
import imagehash
import cv2


def compute_phash(card_bgr: np.ndarray) -> int:
    img_rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    return int(str(imagehash.phash(pil, hash_size=8)), 16)


def compute_dhash(card_bgr: np.ndarray) -> int:
    img_rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    return int(str(imagehash.dhash(pil, hash_size=8)), 16)


class PHashSearcher:
    def __init__(self) -> None:
        self._phashes: np.ndarray | None = None  # shape [N] int64
        self._ids: list[str] = []

    def load(self, phashes: list[int], ids: list[str]) -> None:
        # uint64 — pHash values can use the high bit and overflow int64
        self._phashes = np.array(phashes, dtype=np.uint64)
        self._ids = ids

    @property
    def loaded(self) -> bool:
        return self._phashes is not None and len(self._phashes) > 0

    def search(
        self, card_bgr: np.ndarray, threshold: int = 10
    ) -> tuple[str | None, int]:
        """
        Returns (scryfall_id, hamming_distance) for the closest match, or
        (None, 64) if nothing is within threshold.
        """
        if not self.loaded:
            return None, 64

        query = compute_phash(card_bgr)
        xor = self._phashes ^ np.uint64(query)
        distances = np.array([bin(int(x)).count("1") for x in xor])
        min_idx = int(np.argmin(distances))
        min_dist = int(distances[min_idx])
        if min_dist <= threshold:
            return self._ids[min_idx], min_dist
        return None, min_dist

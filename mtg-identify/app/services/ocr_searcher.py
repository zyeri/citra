import re
import numpy as np
import cv2
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import easyocr

try:
    import easyocr as _easyocr
    _EASYOCR_AVAILABLE = True
except ImportError:
    _EASYOCR_AVAILABLE = False

try:
    from rapidfuzz import process as rfprocess, fuzz
    _RAPIDFUZZ_AVAILABLE = True
except ImportError:
    _RAPIDFUZZ_AVAILABLE = False


_COLLECTOR_PATTERN = re.compile(r"(\d{1,4})[/★\s]?(\d{1,4})?")


class OcrSearcher:
    def __init__(self) -> None:
        self._reader = None
        self._card_names: list[str] = []

    def load(self, card_names: list[str]) -> None:
        if not _EASYOCR_AVAILABLE:
            raise RuntimeError("easyocr is not installed")
        self._reader = _easyocr.Reader(["en"], gpu=False)
        self._card_names = card_names

    @property
    def loaded(self) -> bool:
        return self._reader is not None

    def _crop_title_bar(self, card_bgr: np.ndarray) -> np.ndarray:
        h, w = card_bgr.shape[:2]
        return card_bgr[0 : int(h * 0.13), :]

    def _crop_footer(self, card_bgr: np.ndarray) -> np.ndarray:
        h, w = card_bgr.shape[:2]
        return card_bgr[int(h * 0.93) :, : int(w * 0.55)]

    def extract_name(self, card_bgr: np.ndarray) -> tuple[str | None, float]:
        """OCR the title bar and return (best_match_name, confidence)."""
        if not self.loaded or not _RAPIDFUZZ_AVAILABLE:
            return None, 0.0
        crop = self._crop_title_bar(card_bgr)
        results = self._reader.readtext(crop, paragraph=True)
        if not results:
            return None, 0.0
        raw_text = " ".join(r[1] for r in results).strip()
        if not raw_text:
            return None, 0.0
        matches = rfprocess.extract(
            raw_text,
            self._card_names,
            scorer=fuzz.WRatio,
            limit=5,
            score_cutoff=60,
        )
        if not matches:
            return None, 0.0
        best_name, score, _ = matches[0]
        return best_name, score / 100.0

    def extract_collector_number(self, card_bgr: np.ndarray) -> str | None:
        """OCR the footer strip and return collector number string, or None."""
        if not self.loaded:
            return None
        crop = self._crop_footer(card_bgr)
        results = self._reader.readtext(
            crop,
            allowlist="0123456789/★abcdefghijklmnopqrstuvwxyz",
            paragraph=False,
        )
        for _, text, conf in results:
            if conf < 0.5:
                continue
            m = _COLLECTOR_PATTERN.search(text)
            if m:
                return m.group(1)
        return None

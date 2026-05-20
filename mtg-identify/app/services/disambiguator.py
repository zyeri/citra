import numpy as np
import cv2
from dataclasses import dataclass


@dataclass
class DisambigResult:
    scryfall_id: str
    confidence: float
    method: str  # "collector_number" | "art_embedding" | "frame_era"


class Disambiguator:
    """
    Identifies the specific printing when FAISS returns top-k results that
    all share the same oracle_id (i.e. same card, different printings).
    """

    def __init__(self, ocr_searcher, embedder, faiss_searcher, db) -> None:
        self._ocr = ocr_searcher
        self._embedder = embedder
        self._faiss = faiss_searcher
        self._db = db

    async def disambiguate(
        self,
        card_bgr: np.ndarray,
        oracle_id: str,
        candidates: list[dict],
    ) -> DisambigResult | None:
        from app.db import queries

        # Method 1: Collector number OCR
        if self._ocr.loaded:
            collector_num = self._ocr.extract_collector_number(card_bgr)
            if collector_num:
                matches = await queries.get_printings_by_oracle_and_number(
                    self._db, oracle_id, collector_num
                )
                if len(matches) == 1:
                    return DisambigResult(
                        scryfall_id=matches[0]["scryfall_id"],
                        confidence=0.90,
                        method="collector_number",
                    )
                if len(matches) > 1:
                    # Multiple sets share collector number — fall through to art
                    pass

        # Method 2: Art-based sub-search on isolated art box
        if self._embedder.loaded and self._faiss.loaded and candidates:
            art_emb = self._embed_art_box(card_bgr)
            if art_emb is not None:
                candidate_ids = {c["scryfall_id"] for c in candidates}
                # Re-rank candidates by art embedding similarity
                best_id, best_sim = await self._art_rerank(art_emb, candidates)
                if best_id and best_sim >= 0.80:
                    return DisambigResult(
                        scryfall_id=best_id,
                        confidence=round(0.75 + best_sim * 0.15, 3),
                        method="art_embedding",
                    )

        # Method 3: Frame era classification (coarse, last resort)
        era = self._classify_frame_era(card_bgr)
        if era and candidates:
            era_filtered = self._filter_by_era(candidates, era)
            if len(era_filtered) == 1:
                return DisambigResult(
                    scryfall_id=era_filtered[0]["scryfall_id"],
                    confidence=0.72,
                    method="frame_era",
                )

        # Return the highest-similarity candidate with reduced confidence
        if candidates:
            return DisambigResult(
                scryfall_id=candidates[0]["scryfall_id"],
                confidence=0.70,
                method="frame_era",
            )
        return None

    def _embed_art_box(self, card_bgr: np.ndarray) -> np.ndarray | None:
        h, w = card_bgr.shape[:2]
        art = card_bgr[int(h * 0.13) : int(h * 0.57), int(w * 0.04) : int(w * 0.96)]
        if art.size == 0:
            return None
        try:
            return self._embedder.embed(art)
        except Exception:
            return None

    async def _art_rerank(
        self, art_emb: np.ndarray, candidates: list[dict]
    ) -> tuple[str | None, float]:
        from app.db import queries
        import asyncio

        best_id = None
        best_sim = -1.0

        for candidate in candidates:
            faiss_id = candidate.get("faiss_id")
            if faiss_id is None:
                continue
            cand_scryfall_id = self._faiss.faiss_id_to_scryfall_id(faiss_id)
            if not cand_scryfall_id:
                continue
            # Use FAISS search restricted to this candidate's illustration_id group
            cand_emb = self._get_candidate_embedding(faiss_id)
            if cand_emb is None:
                continue
            sim = float(np.dot(art_emb, cand_emb))
            if sim > best_sim:
                best_sim = sim
                best_id = candidate["scryfall_id"]

        return best_id, best_sim

    def _get_candidate_embedding(self, faiss_id: int) -> np.ndarray | None:
        if not self._faiss.loaded:
            return None
        try:
            # Reconstruct the stored embedding for this FAISS id
            emb = np.zeros(512, dtype=np.float32)
            self._faiss._index.reconstruct(faiss_id, emb)
            return emb
        except Exception:
            return None

    def _classify_frame_era(self, card_bgr: np.ndarray) -> str | None:
        """
        Sample border color to classify frame era:
        - 'pre_modern': beige/tan (pre-8th Ed)
        - 'modern': dark gray (8th Ed - M14)
        - 'm15': near-black (M15+)
        """
        h, w = card_bgr.shape[:2]
        # Sample top-left corner region (outside art/text boxes)
        corner = card_bgr[int(h * 0.02) : int(h * 0.08), int(w * 0.02) : int(w * 0.08)]
        if corner.size == 0:
            return None
        mean_bgr = corner.mean(axis=(0, 1))
        b, g, r = mean_bgr
        brightness = (b + g + r) / 3
        if brightness > 160:
            return "pre_modern"
        elif brightness > 80:
            return "modern"
        return "m15"

    def _filter_by_era(self, candidates: list[dict], era: str) -> list[dict]:
        era_cutoffs = {
            "pre_modern": ("1993-01-01", "2003-07-01"),
            "modern": ("2003-07-01", "2014-07-01"),
            "m15": ("2014-07-01", "2099-01-01"),
        }
        start, end = era_cutoffs.get(era, ("1993-01-01", "2099-01-01"))
        return [
            c for c in candidates
            if c.get("released_at") and start <= c["released_at"] < end
        ]

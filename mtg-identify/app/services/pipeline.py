import asyncio
import time
import json
from typing import TYPE_CHECKING

import numpy as np

from app.services.preprocessor import preprocess
from app.schemas.identify import IdentifyResponse, CardCandidate
from app.schemas.card import CardMetadata

if TYPE_CHECKING:
    from app.dependencies import AppState


def _hamming_confidence(distance: int) -> float:
    if distance <= 3:
        return 0.99
    if distance <= 5:
        return 0.97
    if distance <= 8:
        return 0.95
    return 0.92


def _embed_confidence(similarity: float) -> float:
    return round(min(0.99, similarity), 3)


def _build_metadata(row: dict) -> CardMetadata:
    scryfall_id = row["scryfall_id"]
    colors = json.loads(row["colors"]) if row.get("colors") else []
    legalities = json.loads(row["legalities"]) if row.get("legalities") else {}
    prices = json.loads(row["prices"]) if row.get("prices") else {}
    return CardMetadata(
        rarity=row.get("rarity"),
        type_line=row.get("type_line"),
        mana_cost=row.get("mana_cost"),
        cmc=row.get("cmc"),
        colors=colors,
        legalities=legalities,
        prices=prices,
        released_at=row.get("released_at"),
        scryfall_uri=f"https://scryfall.com/card/{row.get('set_code', '')}/{row.get('collector_number', '')}/",
        image_uri_normal=f"https://cards.scryfall.io/normal/front/{scryfall_id[0]}/{scryfall_id[1]}/{scryfall_id}.jpg"
        if scryfall_id
        else None,
        image_uri_art_crop=f"https://cards.scryfall.io/art_crop/front/{scryfall_id[0]}/{scryfall_id[1]}/{scryfall_id}.jpg"
        if scryfall_id
        else None,
    )


def _row_to_candidate(row: dict, confidence: float, similarity: float | None = None, hamming: int | None = None) -> CardCandidate:
    return CardCandidate(
        scryfall_id=row["scryfall_id"],
        name=row["name"],
        set_code=row["set_code"],
        set_name=row["set_name"],
        collector_number=row["collector_number"],
        oracle_id=row["oracle_id"],
        illustration_id=row.get("illustration_id"),
        confidence=confidence,
        similarity_score=similarity,
        hamming_distance=hamming,
    )


def _build_response(
    row: dict,
    tier: str,
    confidence: float,
    timings: dict,
    t0: float,
    debug: bool,
    top_k_candidates: list[CardCandidate],
    similarity: float | None = None,
    hamming: int | None = None,
) -> IdentifyResponse:
    elapsed = (time.perf_counter() - t0) * 1000
    return IdentifyResponse(
        match_found=True,
        scryfall_id=row["scryfall_id"],
        name=row["name"],
        set_code=row["set_code"],
        set_name=row["set_name"],
        collector_number=row["collector_number"],
        oracle_id=row["oracle_id"],
        confidence=confidence,
        match_tier=tier,
        candidates=top_k_candidates,
        metadata=_build_metadata(row),
        processing_time_ms=round(elapsed, 1),
        stage_timings=timings if debug else None,
    )


async def identify(
    image_bytes: bytes,
    top_k: int,
    debug: bool,
    state: "AppState",
) -> IdentifyResponse:
    from app.db import queries

    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    # --- Tier 0: Preprocess ---
    t = time.perf_counter()
    card_bgr, card_found = await asyncio.to_thread(preprocess, image_bytes)
    timings["preprocess_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # --- Tier 1: pHash ---
    t = time.perf_counter()
    phash_id, hamming = await asyncio.to_thread(
        state.phash_searcher.search, card_bgr, state.settings.phash_hamming_threshold
    )
    timings["phash_ms"] = round((time.perf_counter() - t) * 1000, 1)

    if phash_id:
        row = await queries.get_printing_by_id(state.db, phash_id)
        if row:
            conf = _hamming_confidence(hamming)
            return _build_response(
                row, "phash", conf, timings, t0, debug,
                [_row_to_candidate(row, conf, hamming=hamming)],
                hamming=hamming,
            )

    # --- Tier 2: CLIP + FAISS ---
    if not state.embedder.loaded or not state.faiss_searcher.loaded:
        return IdentifyResponse(
            match_found=False,
            confidence=0.0,
            match_tier="none",
            processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
            stage_timings=timings if debug else None,
        )

    t = time.perf_counter()
    embedding = await asyncio.to_thread(state.embedder.embed, card_bgr)
    timings["embed_ms"] = round((time.perf_counter() - t) * 1000, 1)

    t = time.perf_counter()
    faiss_results = state.faiss_searcher.search(embedding, k=max(top_k, 10))
    timings["faiss_ms"] = round((time.perf_counter() - t) * 1000, 1)

    if not faiss_results:
        return IdentifyResponse(
            match_found=False,
            confidence=0.0,
            match_tier="none",
            processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
            stage_timings=timings if debug else None,
        )

    faiss_ids = [r.faiss_id for r in faiss_results]
    rows = await queries.get_printings_by_faiss_ids(state.db, faiss_ids)
    rows_by_faiss = {r["faiss_id"]: r for r in rows if r.get("faiss_id") is not None}

    top_result = faiss_results[0]
    top_row = rows_by_faiss.get(top_result.faiss_id)
    top_sim = top_result.similarity

    candidates = []
    for fr in faiss_results[:top_k]:
        r = rows_by_faiss.get(fr.faiss_id)
        if r:
            candidates.append(_row_to_candidate(r, _embed_confidence(fr.similarity), similarity=fr.similarity))

    # Check if all top-5 results share the same oracle_id → disambiguation needed
    top5_oracle_ids = {
        rows_by_faiss[fr.faiss_id]["oracle_id"]
        for fr in faiss_results[:5]
        if fr.faiss_id in rows_by_faiss
    }
    all_same_oracle = len(top5_oracle_ids) == 1

    if all_same_oracle and top_sim >= 0.88 and top_row:
        oracle_id = top_row["oracle_id"]
        oracle_rows = await queries.get_printings_by_oracle(state.db, oracle_id)
        t = time.perf_counter()
        disambig = await state.disambiguator.disambiguate(card_bgr, oracle_id, oracle_rows)
        timings["disambig_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if disambig:
            drow = await queries.get_printing_by_id(state.db, disambig.scryfall_id)
            if drow:
                return _build_response(
                    drow, "embed", disambig.confidence, timings, t0, debug, candidates,
                    similarity=top_sim,
                )

    threshold = state.settings.embed_confidence_threshold
    if top_sim >= threshold and top_row:
        return _build_response(
            top_row, "embed", _embed_confidence(top_sim), timings, t0, debug,
            candidates, similarity=top_sim,
        )

    # --- Tier 3: OCR fallback ---
    if not state.ocr_searcher.loaded:
        return IdentifyResponse(
            match_found=False,
            confidence=0.0,
            match_tier="none",
            candidates=candidates,
            processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
            stage_timings=timings if debug else None,
        )

    t = time.perf_counter()
    ocr_name, ocr_conf = await asyncio.to_thread(state.ocr_searcher.extract_name, card_bgr)
    timings["ocr_ms"] = round((time.perf_counter() - t) * 1000, 1)

    if ocr_name and ocr_conf >= 0.70:
        # Find best FAISS candidate whose name matches the OCR result
        for fr in faiss_results:
            r = rows_by_faiss.get(fr.faiss_id)
            if r and r["name"].lower() == ocr_name.lower():
                conf = 0.70 + ocr_conf * 0.15
                return _build_response(
                    r, "ocr", round(conf, 3), timings, t0, debug,
                    candidates, similarity=fr.similarity,
                )
        # No FAISS overlap — look up by name in DB
        from app.db.queries import get_printing_by_id
        # Return top FAISS candidate with OCR-adjusted confidence
        if top_row:
            return _build_response(
                top_row, "ocr", round(0.70 + ocr_conf * 0.10, 3),
                timings, t0, debug, candidates, similarity=top_sim,
            )

    # No confident match
    return IdentifyResponse(
        match_found=False,
        confidence=round(top_sim, 3) if top_sim > 0 else 0.0,
        match_tier="none",
        candidates=candidates,
        processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
        stage_timings=timings if debug else None,
    )

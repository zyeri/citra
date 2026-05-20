from typing import Optional, Literal
from pydantic import BaseModel
from app.schemas.card import CardMetadata


class CardCandidate(BaseModel):
    scryfall_id: str
    name: str
    set_code: str
    set_name: str
    collector_number: str
    oracle_id: str
    illustration_id: Optional[str] = None
    confidence: float
    similarity_score: Optional[float] = None
    hamming_distance: Optional[int] = None


class IdentifyResponse(BaseModel):
    match_found: bool
    scryfall_id: Optional[str] = None
    name: Optional[str] = None
    set_code: Optional[str] = None
    set_name: Optional[str] = None
    collector_number: Optional[str] = None
    oracle_id: Optional[str] = None
    confidence: float
    match_tier: Literal["phash", "embed", "ocr", "none"]
    candidates: list[CardCandidate] = []
    metadata: Optional[CardMetadata] = None
    processing_time_ms: float
    stage_timings: Optional[dict[str, float]] = None

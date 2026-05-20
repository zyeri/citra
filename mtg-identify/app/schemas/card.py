from typing import Optional
from pydantic import BaseModel


class CardMetadata(BaseModel):
    rarity: Optional[str] = None
    type_line: Optional[str] = None
    mana_cost: Optional[str] = None
    cmc: Optional[float] = None
    colors: list[str] = []
    legalities: dict[str, str] = {}
    prices: dict[str, Optional[str]] = {}
    released_at: Optional[str] = None
    scryfall_uri: str
    image_uri_normal: Optional[str] = None
    image_uri_art_crop: Optional[str] = None
    rulings: Optional[list[dict]] = None
    purchase_urls: Optional[dict] = None
    keywords: Optional[list[str]] = None
    also_printed_in: Optional[list[str]] = None


class PrintingDetail(BaseModel):
    scryfall_id: str
    name: str
    set_code: str
    set_name: str
    collector_number: str
    oracle_id: str
    illustration_id: Optional[str] = None
    metadata: CardMetadata

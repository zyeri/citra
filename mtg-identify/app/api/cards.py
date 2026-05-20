import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.requests import Request

from app.schemas.card import CardMetadata, PrintingDetail
from app.db import queries

router = APIRouter()


def _build_detail(row: dict, mtgjson: dict | None) -> PrintingDetail:
    sid = row["scryfall_id"]
    colors = json.loads(row["colors"]) if row.get("colors") else []
    legalities = json.loads(row["legalities"]) if row.get("legalities") else {}
    prices = json.loads(row["prices"]) if row.get("prices") else {}
    rulings = json.loads(mtgjson["rulings"]) if mtgjson and mtgjson.get("rulings") else None
    purchase_urls = json.loads(mtgjson["purchase_urls"]) if mtgjson and mtgjson.get("purchase_urls") else None
    keywords = json.loads(mtgjson["keywords"]) if mtgjson and mtgjson.get("keywords") else None
    printings_hist = json.loads(mtgjson["printings_history"]) if mtgjson and mtgjson.get("printings_history") else None

    return PrintingDetail(
        scryfall_id=sid,
        name=row["name"],
        set_code=row["set_code"],
        set_name=row["set_name"],
        collector_number=row["collector_number"],
        oracle_id=row["oracle_id"],
        illustration_id=row.get("illustration_id"),
        metadata=CardMetadata(
            rarity=row.get("rarity"),
            type_line=row.get("type_line"),
            mana_cost=row.get("mana_cost"),
            cmc=row.get("cmc"),
            colors=colors,
            legalities=legalities,
            prices=prices,
            released_at=row.get("released_at"),
            scryfall_uri=f"https://scryfall.com/card/{row['set_code']}/{row['collector_number']}/",
            image_uri_normal=f"https://cards.scryfall.io/normal/front/{sid[0]}/{sid[1]}/{sid}.jpg",
            image_uri_art_crop=f"https://cards.scryfall.io/art_crop/front/{sid[0]}/{sid[1]}/{sid}.jpg",
            rulings=rulings,
            purchase_urls=purchase_urls,
            keywords=keywords,
            also_printed_in=printings_hist,
        ),
    )


@router.get("/{scryfall_id}", response_model=PrintingDetail)
async def get_card_by_id(
    request: Request,
    scryfall_id: str = Path(..., description="Scryfall UUID"),
) -> PrintingDetail:
    db = request.app.state.app_state.db
    row = await queries.get_printing_by_id(db, scryfall_id)
    if not row:
        raise HTTPException(status_code=404, detail="Card not found")
    mtgjson = await queries.get_mtgjson_metadata(db, scryfall_id)
    return _build_detail(row, mtgjson)


@router.get("/printing/{set_code}/{collector_number}", response_model=PrintingDetail)
async def get_card_by_printing(
    request: Request,
    set_code: str = Path(..., description="3-letter set code (e.g. 'm21')"),
    collector_number: str = Path(..., description="Collector number (e.g. '123')"),
) -> PrintingDetail:
    db = request.app.state.app_state.db
    row = await queries.get_printing_by_set_number(db, set_code.lower(), collector_number)
    if not row:
        raise HTTPException(status_code=404, detail="Printing not found")
    mtgjson = await queries.get_mtgjson_metadata(db, row["scryfall_id"])
    return _build_detail(row, mtgjson)

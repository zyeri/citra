SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS printings (
    scryfall_id      TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    set_code         TEXT NOT NULL,
    set_name         TEXT NOT NULL,
    collector_number TEXT NOT NULL,
    oracle_id        TEXT NOT NULL,
    illustration_id  TEXT,
    phash            INTEGER,
    dhash            INTEGER,
    faiss_id         INTEGER UNIQUE,
    image_path       TEXT,
    art_crop_path    TEXT,
    rarity           TEXT,
    type_line        TEXT,
    mana_cost        TEXT,
    cmc              REAL,
    colors           TEXT,
    legalities       TEXT,
    prices           TEXT,
    released_at      TEXT,
    UNIQUE(set_code, collector_number)
);
CREATE INDEX IF NOT EXISTS idx_oracle ON printings(oracle_id);
CREATE INDEX IF NOT EXISTS idx_name   ON printings(name);
CREATE INDEX IF NOT EXISTS idx_phash  ON printings(phash);
CREATE INDEX IF NOT EXISTS idx_illus  ON printings(illustration_id);
CREATE INDEX IF NOT EXISTS idx_faiss  ON printings(faiss_id);

CREATE TABLE IF NOT EXISTS sets (
    set_code    TEXT PRIMARY KEY,
    set_name    TEXT NOT NULL,
    set_type    TEXT,
    released_at TEXT,
    card_count  INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS mtgjson_metadata (
    scryfall_id       TEXT PRIMARY KEY REFERENCES printings(scryfall_id),
    rulings           TEXT,
    purchase_urls     TEXT,
    keywords          TEXT,
    printings_history TEXT
);

CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

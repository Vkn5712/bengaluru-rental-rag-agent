"""PostgreSQL + pgvector: one table holds each listing's fields, its document, its embedding and
a full-text index, so a single SQL query can filter on structure and rank by meaning and words."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rental import embeddings
from rental.data import load_listings, load_localities
from rental.documents import listing_document
from rental.filters import Filters

DEFAULT_DSN = "postgresql://rental:rental-local-only@127.0.0.1:5434/rental"
AGENT_ROLE = "rental_agent_ro"
Mode = Literal["vector", "keyword", "hybrid"]
RRF_K = 60          # reciprocal rank fusion constant (Cormack et al. 2009)
CANDIDATES = 100    # how deep each ranker looks before fusion

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS listings (
    listing_id            integer PRIMARY KEY,
    source                text NOT NULL,
    source_url            text,
    locality              text NOT NULL,
    locality_norm         text NOT NULL,
    bhk                   integer NOT NULL,
    area_sqft             real NOT NULL,
    rent_monthly          integer NOT NULL,
    deposit               integer,
    property_type         text NOT NULL,
    furnishing            text NOT NULL,
    floor_num             integer,
    total_floors          integer,
    first_seen_at         timestamptz,
    predicted_rent        integer,
    value_score           real,
    is_deal               boolean NOT NULL,
    nearest_metro_station text,
    dist_nearest_metro_km real,
    dist_orr_km           real,
    dist_manyata_km       real,
    dist_ecity_km         real,
    dist_whitefield_km    real,
    document              text NOT NULL,
    embedding             vector({embeddings.DIMENSIONS}) NOT NULL,
    tsv                   tsvector GENERATED ALWAYS AS (to_tsvector('english', document)) STORED
);
CREATE INDEX IF NOT EXISTS listings_embedding_hnsw ON listings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS listings_tsv_gin ON listings USING gin (tsv);
CREATE INDEX IF NOT EXISTS listings_filters ON listings (locality_norm, bhk, rent_monthly);

CREATE TABLE IF NOT EXISTS localities (
    locality_norm         text PRIMARY KEY,
    display_name          text NOT NULL,
    n_listings            integer,
    median_rent           real,
    median_rent_per_sqft  real,
    n_deals               integer,
    nearest_metro_station text,
    dist_nearest_metro_km real,
    dist_orr_km           real,
    dist_manyata_km       real,
    dist_ecity_km         real,
    dist_whitefield_km    real
);

-- Which embedding model built the index: searching with a different model gives garbage.
CREATE TABLE IF NOT EXISTS index_meta (
    id          integer PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    model       text NOT NULL,
    dimensions  integer NOT NULL,
    rows        integer NOT NULL,
    built_at    timestamptz NOT NULL DEFAULT now()
);

-- What the agent's SQL tool may read: no URLs, no embeddings.
CREATE OR REPLACE VIEW listings_public AS
SELECT listing_id, locality, locality_norm, bhk, area_sqft, rent_monthly, deposit, property_type,
       furnishing, floor_num, total_floors, predicted_rent, value_score, is_deal,
       nearest_metro_station, dist_nearest_metro_km, dist_orr_km, dist_manyata_km,
       dist_ecity_km, dist_whitefield_km
FROM listings;
"""


def dsn() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DSN)


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or dsn(), row_factory=dict_row, autocommit=True)
    # On a fresh database the extension does not exist yet, and register_vector needs its type.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


@dataclass
class IngestReport:
    listings: int
    dropped: dict[str, int]
    localities: int
    embed_seconds: float
    model: str


def _none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else v


def ingest(conn: psycopg.Connection) -> IngestReport:
    """Rebuilds both tables from data/*.csv. Safe to run again: it replaces the contents."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    with conn.cursor() as cur:
        cur.execute(SCHEMA)

    listings, report = load_listings()
    docs = [listing_document(r) for _, r in listings.iterrows()]
    started = time.perf_counter()
    vectors = embeddings.embed_passages(docs)
    embed_seconds = time.perf_counter() - started

    cols = ["listing_id", "source", "source_url", "locality", "locality_norm", "bhk", "area_sqft",
            "rent_monthly", "deposit", "property_type", "furnishing", "floor_num", "total_floors",
            "first_seen_at", "predicted_rent", "value_score", "is_deal", "nearest_metro_station",
            "dist_nearest_metro_km", "dist_orr_km", "dist_manyata_km", "dist_ecity_km", "dist_whitefield_km"]
    ints = {"rent_monthly", "deposit", "floor_num", "total_floors", "predicted_rent"}
    rows = []
    for (_, r), doc, vec in zip(listings.iterrows(), docs, vectors):
        values = []
        for c in cols:
            v = _none(r[c])
            if v is not None and c in ints:
                v = int(round(float(v)))
            values.append(v)
        rows.append((*values, doc, vec))

    placeholders = ", ".join(["%s"] * (len(cols) + 2))
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("TRUNCATE listings")
            cur.executemany(f"INSERT INTO listings ({', '.join(cols)}, document, embedding) VALUES ({placeholders})", rows)
            loc = load_localities()
            cur.execute("TRUNCATE localities")
            cur.executemany(
                "INSERT INTO localities VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(r.locality_norm, r.display_name, int(r.n_listings), r.median_rent, r.median_rent_per_sqft,
                  int(r.n_deals), r.nearest_metro_station, r.dist_nearest_metro_km, r.dist_orr_km,
                  r.dist_manyata_km, r.dist_ecity_km, r.dist_whitefield_km) for r in loc.itertuples()],
            )
            cur.execute(
                "INSERT INTO index_meta (id, model, dimensions, rows) VALUES (1, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET model = excluded.model, dimensions = excluded.dimensions, "
                "rows = excluded.rows, built_at = now()",
                (embeddings.MODEL_NAME, embeddings.DIMENSIONS, len(rows)),
            )
            cur.execute("ANALYZE listings")
    _create_agent_role(conn)
    return IngestReport(len(rows), report.dropped, len(loc), round(embed_seconds, 1), embeddings.MODEL_NAME)


def _create_agent_role(conn: psycopg.Connection) -> None:
    """The login the agent's SQL tool uses: it can read listings_public and localities, nothing
    else, and every statement it runs is read-only and cut off after 2 seconds."""
    from psycopg import sql
    password = os.environ.get("AGENT_DB_PASSWORD", "agent-ro-local-only")
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (AGENT_ROLE,)).fetchone()
    role = sql.Identifier(AGENT_ROLE)
    stmt = "ALTER ROLE {} LOGIN PASSWORD {}" if exists else "CREATE ROLE {} LOGIN PASSWORD {}"
    conn.execute(sql.SQL(stmt).format(role, sql.Literal(password)))
    for q in [
        "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}",
        "GRANT USAGE ON SCHEMA public TO {}",
        "GRANT SELECT ON listings_public, localities TO {}",
        "ALTER ROLE {} SET default_transaction_read_only = on",
        "ALTER ROLE {} SET statement_timeout = '2s'",
    ]:
        conn.execute(sql.SQL(q).format(role))


def agent_dsn() -> str:
    """Same database as dsn(), logged in as the read-only agent role."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    info = conninfo_to_dict(dsn())
    info.update(user=AGENT_ROLE, password=os.environ.get("AGENT_DB_PASSWORD", "agent-ro-local-only"))
    return make_conninfo(**info)


def check_index(conn: psycopg.Connection) -> dict:
    meta = conn.execute("SELECT model, dimensions, rows, built_at FROM index_meta").fetchone()
    if meta is None:
        raise RuntimeError("no index yet: run `python -m rental.cli ingest`")
    if meta["model"] != embeddings.MODEL_NAME:
        raise RuntimeError(f"index was built with {meta['model']}, search uses {embeddings.MODEL_NAME}: re-run ingest")
    return meta


@dataclass
class Hit:
    listing_id: int
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    row: dict


def _keyword_query(text: str) -> str:
    """OR of the query's words, so 'flat near metro under 30k' still matches documents that
    contain only some of them; ts_rank_cd ranks those with more matches higher."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]
    return " | ".join(dict.fromkeys(words))


def search(conn: psycopg.Connection, query: str, filters: Filters | None = None,
           mode: Mode = "hybrid", k: int = 10) -> list[Hit]:
    filters = filters or Filters()
    where, params = filters.sql()
    params = {**params, "qv": embeddings.embed_query(query), "kw": _keyword_query(query) or "x",
              "n": CANDIDATES, "k": k, "rrf": RRF_K}
    vector_cte = f"""
        v AS (SELECT listing_id, row_number() OVER (ORDER BY embedding <=> %(qv)s) AS r
              FROM listings WHERE {where} ORDER BY embedding <=> %(qv)s LIMIT %(n)s)"""
    keyword_cte = f"""
        q AS (SELECT to_tsquery('english', %(kw)s) AS q),
        kw AS (SELECT listing_id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q.q) DESC, listing_id) AS r
               FROM listings, q WHERE {where} AND tsv @@ q.q
               ORDER BY ts_rank_cd(tsv, q.q) DESC, listing_id LIMIT %(n)s)"""
    if mode == "vector":
        sql = f"WITH {vector_cte} SELECT l.*, 1.0 / v.r AS score, v.r AS vector_rank, NULL::bigint AS keyword_rank FROM v JOIN listings l USING (listing_id) ORDER BY v.r LIMIT %(k)s"
    elif mode == "keyword":
        sql = f"WITH {keyword_cte} SELECT l.*, 1.0 / kw.r AS score, NULL::bigint AS vector_rank, kw.r AS keyword_rank FROM kw JOIN listings l USING (listing_id) ORDER BY kw.r LIMIT %(k)s"
    else:
        sql = f"""WITH {vector_cte}, {keyword_cte}
            SELECT l.*, COALESCE(1.0 / (%(rrf)s + v.r), 0) + COALESCE(1.0 / (%(rrf)s + kw.r), 0) AS score,
                   v.r AS vector_rank, kw.r AS keyword_rank
            FROM v FULL OUTER JOIN kw USING (listing_id) JOIN listings l USING (listing_id)
            ORDER BY score DESC, listing_id LIMIT %(k)s"""
    hits = []
    for row in conn.execute(sql, params).fetchall():
        row.pop("embedding", None)
        row.pop("tsv", None)
        hits.append(Hit(row["listing_id"], float(row.pop("score")), row.pop("vector_rank"), row.pop("keyword_rank"), row))
    return hits


def get_listing(conn: psycopg.Connection, listing_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM listings_public WHERE listing_id = %s", (listing_id,)).fetchone()
    return row


def locality_stats(conn: psycopg.Connection, locality_norm: str) -> dict | None:
    return conn.execute(
        """SELECT loc.*, (SELECT count(*) FROM listings l WHERE l.locality_norm = loc.locality_norm AND l.is_deal) AS deals_now,
                  (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY rent_monthly) FROM listings l
                    WHERE l.locality_norm = loc.locality_norm AND l.bhk = 2) AS median_2bhk_rent
           FROM localities loc WHERE loc.locality_norm = %s""", (locality_norm,)).fetchone()

"""Loads and cleans the listings exported by bengaluru-renter-copilot."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# The same plausibility gates the copilot's pricing model was trained with.
MIN_RENT, MAX_RENT = 3_000, 500_000
MIN_AREA, MAX_AREA = 100, 10_000
MIN_RENT_PER_SQFT, MAX_RENT_PER_SQFT = 12, 150


@dataclass(frozen=True)
class CleanReport:
    raw: int
    kept: int
    dropped: dict[str, int]


def load_localities() -> pd.DataFrame:
    # The export has one blank row; a locality without a key is useless.
    return pd.read_csv(DATA_DIR / "localities.csv").dropna(subset=["locality_norm"])


def load_listings() -> tuple[pd.DataFrame, CleanReport]:
    """Listings with scraping errors removed, and the reason each dropped row was dropped."""
    df = pd.read_csv(DATA_DIR / "listings.csv")
    raw = len(df)
    dropped: dict[str, int] = {}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        n = int(mask.sum())
        if n:
            dropped[reason] = n
            df = df[~mask]

    drop(df["bhk"].isna() | df["area_sqft"].isna() | df["rent_monthly"].isna(), "missing bhk, area or rent")
    drop(df["locality_norm"].isna(), "no locality")
    drop(~df["rent_monthly"].between(MIN_RENT, MAX_RENT), f"rent outside ₹{MIN_RENT:,}-₹{MAX_RENT:,}")
    drop(~df["area_sqft"].between(MIN_AREA, MAX_AREA), f"area outside {MIN_AREA}-{MAX_AREA} sq ft")
    rps = df["rent_monthly"] / df["area_sqft"]
    drop(~rps.between(MIN_RENT_PER_SQFT, MAX_RENT_PER_SQFT), "rent per sq ft implausible (under ₹12 or over ₹150)")
    drop(df.duplicated(subset=["listing_id"]), "duplicate listing_id")

    df = df.copy()
    df["listing_id"] = df["listing_id"].astype(int)
    df["bhk"] = df["bhk"].round().astype(int)
    df["locality"] = df["locality"].fillna(df["locality_norm"].str.replace("_", " ").str.title())
    df["furnishing"] = df["furnishing"].fillna("unknown")
    df["property_type"] = df["property_type"].fillna("unknown")
    df["is_deal"] = df["is_deal"].fillna(0).astype(int).astype(bool)
    return df.reset_index(drop=True), CleanReport(raw=raw, kept=len(df), dropped=dropped)

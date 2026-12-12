"""Turns a listing row into the text that gets embedded and keyword-indexed.

The copilot export has structured fields but no free-text descriptions, so the document spells
the fields out in words people search with ("walking distance to the metro", "fully furnished",
"below market"), including facts derived from the localities table and the pricing model.
"""
from __future__ import annotations

import math

import pandas as pd

HUBS = {
    "dist_manyata_km": "Manyata Tech Park",
    "dist_whitefield_km": "Whitefield",
    "dist_ecity_km": "Electronic City",
    "dist_orr_km": "the Outer Ring Road",
}
FURNISHING_WORDS = {"full": "fully furnished", "semi": "semi-furnished", "unfurnished": "unfurnished"}
TYPE_WORDS = {"apartment": "apartment", "independent_house": "independent house", "villa": "villa",
              "pg": "PG room", "studio": "studio"}


def _km(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def metro_phrase(station: str | None, km: float | None) -> str:
    if km is None or not station:
        return ""
    if km <= 1.0:
        return f"Walking distance to {station} metro station ({km:.1f} km)."
    if km <= 2.5:
        return f"Close to {station} metro station ({km:.1f} km)."
    return f"Nearest metro is {station}, {km:.1f} km away."


def price_phrase(rent: float, predicted: float | None) -> str:
    if predicted is None or (isinstance(predicted, float) and math.isnan(predicted)) or predicted <= 0:
        return ""
    gap = (predicted - rent) / predicted
    fair = f"₹{round(predicted, -2):,.0f}"
    if gap >= 0.15:
        return f"Good deal: {gap:.0%} below the model's fair rent of {fair}."
    if gap >= 0.05:
        return f"Slightly below market: {gap:.0%} under the fair rent of {fair}."
    if gap > -0.05:
        return f"Priced at market (fair rent {fair})."
    return f"Above market: {-gap:.0%} over the fair rent of {fair}."


def listing_document(row: pd.Series) -> str:
    furnishing = FURNISHING_WORDS.get(row["furnishing"], "")
    kind = TYPE_WORDS.get(row["property_type"], "home")
    parts = [
        f"{int(row['bhk'])} BHK {furnishing} {kind} for rent in {row['locality']}, Bengaluru.".replace("  ", " "),
        f"{row['area_sqft']:.0f} sq ft. Rent ₹{row['rent_monthly']:,.0f} a month",
    ]
    if not pd.isna(row.get("deposit")):
        parts[-1] += f", deposit ₹{row['deposit']:,.0f}."
    else:
        parts[-1] += "."
    if not pd.isna(row.get("floor_num")) and not pd.isna(row.get("total_floors")):
        parts.append(f"Floor {int(row['floor_num'])} of {int(row['total_floors'])}.")
    parts.append(metro_phrase(row.get("nearest_metro_station"), _km(row.get("dist_nearest_metro_km"))))
    near = [name for col, name in HUBS.items() if (_km(row.get(col)) or 99) <= 5]
    if near:
        parts.append("Within 5 km of " + ", ".join(near) + ".")
    parts.append(price_phrase(row["rent_monthly"], row.get("predicted_rent")))
    return " ".join(p for p in parts if p)

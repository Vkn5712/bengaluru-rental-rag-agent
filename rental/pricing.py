"""The copilot's XGBoost rent model, usable for any (hypothetical) flat.

Features are built the same way as bengaluru-renter-copilot/pricing/train_xgb.py. For a new flat
the locality priors are plain medians of the cleaned listings (training used leave-one-out
medians so a row could not see its own rent).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from rental.data import load_listings, load_localities

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_VERSION = "xgb-v1"
FURNISHING = ("unfurnished", "semi", "full")
PROPERTY_TYPES = ("apartment", "independent_house", "villa", "pg", "studio")
# The model's error on held-out weeks (copilot's model_metrics.csv): MAPE 23%.
MODEL_MAPE = 0.23


@dataclass(frozen=True)
class RentEstimate:
    locality: str
    bhk: int
    area_sqft: float
    furnishing: str
    predicted_rent: int
    low: int
    high: int
    locality_median_rent_per_sqft: float
    model_version: str = MODEL_VERSION


@lru_cache(maxsize=1)
def _model() -> tuple[xgb.XGBRegressor, list[str]]:
    model = xgb.XGBRegressor()
    model.load_model(MODEL_DIR / f"{MODEL_VERSION}.json")
    cols = json.loads((MODEL_DIR / f"{MODEL_VERSION}.features.json").read_text())["feature_cols"]
    return model, cols


@lru_cache(maxsize=1)
def _priors() -> tuple[dict, dict, float, float, pd.DataFrame]:
    listings, _ = load_listings()
    rps = listings["rent_monthly"] / listings["area_sqft"]
    by_loc = rps.groupby(listings["locality_norm"]).median().to_dict()
    by_loc_bhk = rps.groupby([listings["locality_norm"], listings["bhk"]]).median().to_dict()
    deposit_ratio = float((listings["deposit"] / listings["rent_monthly"]).median())
    localities = load_localities().set_index("locality_norm")
    return by_loc, by_loc_bhk, float(rps.median()), deposit_ratio, localities


def known_localities() -> list[str]:
    return sorted(_priors()[4].index)


def normalize_locality(name: str) -> str | None:
    """'HSR Layout', 'hsr layout' and 'hsr_layout' all map to 'hsr_layout'; unknown names to None."""
    key = "_".join(name.strip().lower().replace("-", " ").split())
    localities = _priors()[4]
    if key in localities.index:
        return key
    for norm, row in localities.iterrows():
        if str(row["display_name"]).lower() == name.strip().lower():
            return norm
    return None


def features_for(rows: pd.DataFrame, loo_priors: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model inputs for rows with locality_norm, bhk, area_sqft, furnishing, property_type,
    deposit, rent_monthly (may be NaN), floor_num, total_floors, source."""
    by_loc, by_loc_bhk, global_med, deposit_ratio, localities = _priors()
    _, cols = _model()
    X = pd.DataFrame(index=rows.index)
    loc = localities.reindex(rows["locality_norm"])
    loc.index = rows.index
    X["bhk"] = rows["bhk"].astype(float)
    X["area_sqft"] = rows["area_sqft"].astype(float)
    X["log_area_sqft"] = np.log1p(X["area_sqft"])
    for c in ["lat", "lon", "dist_nearest_metro_km", "dist_orr_km", "dist_manyata_km",
              "dist_ecity_km", "dist_whitefield_km", "dist_orr_bellandur_km"]:
        X[c] = loc[c].astype(float)
    ratio = rows["deposit"] / rows["rent_monthly"]
    X["deposit_to_rent_ratio"] = ratio.fillna(deposit_ratio).astype(float)
    X["floor_num"] = rows["floor_num"].fillna(-1).astype(float)
    X["total_floors"] = rows["total_floors"].fillna(-1).astype(float)
    X["floor_ratio"] = np.where(X["total_floors"] > 0, X["floor_num"] / X["total_floors"], -1.0)
    if loo_priors is not None:
        X["locality_median_rent_per_sqft"] = loo_priors["loc"]
        X["locality_bhk_median_rent_per_sqft"] = loo_priors["loc_bhk"]
    else:
        X["locality_median_rent_per_sqft"] = [by_loc.get(l, global_med) for l in rows["locality_norm"]]
        X["locality_bhk_median_rent_per_sqft"] = [
            by_loc_bhk.get((l, int(b)), by_loc.get(l, global_med)) for l, b in zip(rows["locality_norm"], rows["bhk"])
        ]
    for f in FURNISHING:
        X[f"furn_{f}"] = (rows["furnishing"] == f).astype(int)
    src = rows["source"].astype(str).str.split(":").str[0]
    X["src_nobroker"] = (src == "nobroker").astype(int)
    X["src_telegram"] = (src == "telegram").astype(int)
    for p in PROPERTY_TYPES:
        X[f"ptype_{p}"] = (rows["property_type"] == p).astype(int)
    return X.reindex(columns=cols, fill_value=0)


def predict_rows(rows: pd.DataFrame, loo_priors: pd.DataFrame | None = None) -> np.ndarray:
    model, _ = _model()
    return np.exp(model.predict(features_for(rows, loo_priors)))


def estimate_rent(locality: str, bhk: int, area_sqft: float, furnishing: str = "semi",
                  property_type: str = "apartment") -> RentEstimate:
    norm = normalize_locality(locality)
    if norm is None:
        raise ValueError(f"unknown locality '{locality}'; known: {', '.join(known_localities())}")
    if furnishing not in FURNISHING:
        raise ValueError(f"furnishing must be one of {FURNISHING}")
    if property_type not in PROPERTY_TYPES:
        raise ValueError(f"property_type must be one of {PROPERTY_TYPES}")
    if not (1 <= bhk <= 6) or not (100 <= area_sqft <= 10_000):
        raise ValueError("bhk must be 1-6 and area_sqft 100-10,000")
    row = pd.DataFrame([{
        "locality_norm": norm, "bhk": bhk, "area_sqft": area_sqft, "furnishing": furnishing,
        "property_type": property_type, "deposit": math.nan, "rent_monthly": math.nan,
        "floor_num": math.nan, "total_floors": math.nan, "source": "nobroker",
    }])
    rent = float(predict_rows(row)[0])
    by_loc, _, global_med, _, _ = _priors()
    return RentEstimate(
        locality=norm, bhk=bhk, area_sqft=area_sqft, furnishing=furnishing,
        predicted_rent=round(rent / 100) * 100,
        low=round(rent * (1 - MODEL_MAPE) / 100) * 100,
        high=round(rent * (1 + MODEL_MAPE) / 100) * 100,
        locality_median_rent_per_sqft=round(by_loc.get(norm, global_med), 1),
    )

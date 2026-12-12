"""Structured search constraints, shared by the rule-based parser, the agent's tool and SQL."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Hub = Literal["manyata", "whitefield", "electronic_city", "outer_ring_road"]
HUB_COLUMNS: dict[str, str] = {
    "manyata": "dist_manyata_km",
    "whitefield": "dist_whitefield_km",
    "electronic_city": "dist_ecity_km",
    "outer_ring_road": "dist_orr_km",
}


@dataclass
class Filters:
    bhk: int | None = None
    min_rent: int | None = None
    max_rent: int | None = None
    localities: list[str] = field(default_factory=list)   # locality_norm values
    furnishing: str | None = None                          # unfurnished | semi | full
    property_type: str | None = None
    max_metro_km: float | None = None
    near_hub: Hub | None = None
    max_hub_km: float = 5.0
    deals_only: bool = False

    def is_empty(self) -> bool:
        return self == Filters()

    def describe(self) -> dict:
        """Only the constraints that are set."""
        d = {k: v for k, v in asdict(self).items() if v not in (None, [], False)}
        if not self.near_hub:
            d.pop("max_hub_km", None)
        return d

    def sql(self) -> tuple[str, dict]:
        """A WHERE clause (always starting with TRUE) and its parameters. Column names come from
        fixed code, never from input; every value is a bound parameter."""
        clauses, params = ["TRUE"], {}
        if self.bhk is not None:
            clauses.append("bhk = %(bhk)s"); params["bhk"] = self.bhk
        if self.min_rent is not None:
            clauses.append("rent_monthly >= %(min_rent)s"); params["min_rent"] = self.min_rent
        if self.max_rent is not None:
            clauses.append("rent_monthly <= %(max_rent)s"); params["max_rent"] = self.max_rent
        if self.localities:
            clauses.append("locality_norm = ANY(%(localities)s)"); params["localities"] = list(self.localities)
        if self.furnishing:
            clauses.append("furnishing = %(furnishing)s"); params["furnishing"] = self.furnishing
        if self.property_type:
            clauses.append("property_type = %(property_type)s"); params["property_type"] = self.property_type
        if self.max_metro_km is not None:
            clauses.append("dist_nearest_metro_km <= %(max_metro_km)s"); params["max_metro_km"] = self.max_metro_km
        if self.near_hub:
            clauses.append(f"{HUB_COLUMNS[self.near_hub]} <= %(max_hub_km)s"); params["max_hub_km"] = self.max_hub_km
        if self.deals_only:
            clauses.append("is_deal")
        return " AND ".join(clauses), params

    def matches(self, row) -> bool:
        """The same test in Python, for evaluation: does a listing satisfy these constraints?"""
        if self.bhk is not None and int(row["bhk"]) != self.bhk: return False
        if self.min_rent is not None and row["rent_monthly"] < self.min_rent: return False
        if self.max_rent is not None and row["rent_monthly"] > self.max_rent: return False
        if self.localities and row["locality_norm"] not in self.localities: return False
        if self.furnishing and row["furnishing"] != self.furnishing: return False
        if self.property_type and row["property_type"] != self.property_type: return False
        # A missing distance never counts as near, as in SQL where NULL <= x is not true.
        if self.max_metro_km is not None and not _le(row["dist_nearest_metro_km"], self.max_metro_km): return False
        if self.near_hub and not _le(row[HUB_COLUMNS[self.near_hub]], self.max_hub_km): return False
        if self.deals_only and not bool(row["is_deal"]): return False
        return True


def _le(value, limit: float) -> bool:
    return value is not None and value == value and float(value) <= limit

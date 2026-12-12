"""Rule-based query understanding: pull hard constraints (BHK, budget, locality, furnishing,
metro distance, tech corridor, deals) out of a question, so SQL can enforce them exactly.

Embeddings are poor at numbers: "under ₹30k" and "over ₹30k" embed almost identically. The
evaluation (rental.evaluate) measures what this parser adds over pure vector search. The agent
does the same job with an LLM, by filling in the search tool's arguments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from rental.data import load_localities
from rental.filters import Filters

WORD_NUMBERS = {"one": 1, "single": 1, "two": 2, "double": 2, "three": 3, "four": 4, "five": 5}
ALIASES = {
    "hsr": "hsr_layout", "btm": "btm_layout", "ecity": "electronic_city", "e-city": "electronic_city",
    "e city": "electronic_city", "rr nagar": "rajarajeshwari_nagar", "indira nagar": "indiranagar",
    "marathalli": "marathahalli", "koramangla": "koramangala", "jp nagar": "jp_nagar",
    "kr puram": "kr_puram", "k r puram": "kr_puram", "cv raman nagar": "cv_raman_nagar", "rt nagar": "rt_nagar",
    "halasuru": "ulsoor",
}
# Places that are also job hubs: "near X" means distance to the hub, "in X" means the locality.
HUB_WORDS = {
    "manyata": "manyata", "manyata tech park": "manyata", "whitefield": "whitefield",
    "electronic city": "electronic_city", "ecity": "electronic_city", "e-city": "electronic_city",
    "outer ring road": "outer_ring_road", "orr": "outer_ring_road",
}
AMOUNT = r"(?:rs\.?|inr|₹)?\s*(\d+(?:[.,]\d+)*)\s*(k|thousand|l|lakh|lakhs|lac)?\b"


@dataclass
class ParsedQuery:
    text: str
    filters: Filters
    matched: list[str] = field(default_factory=list)   # which rules fired, for debugging and the UI

    @property
    def semantic_query(self) -> str:
        return self.text


@lru_cache(maxsize=1)
def _locality_names() -> list[tuple[str, str]]:
    """(name as people write it, locality_norm), longest first so 'jp nagar' wins over 'nagar'."""
    names: dict[str, str] = {}
    for r in load_localities().dropna(subset=["locality_norm"]).itertuples():
        names[r.locality_norm.replace("_", " ")] = r.locality_norm
        if isinstance(r.display_name, str) and r.display_name:
            names[r.display_name.lower()] = r.locality_norm
    names.update(ALIASES)
    return sorted(names.items(), key=lambda kv: -len(kv[0]))


def _amount(number: str, unit: str | None) -> int:
    value = float(number.replace(",", ""))
    unit = (unit or "").lower()
    if unit in ("k", "thousand"):
        value *= 1_000
    elif unit in ("l", "lakh", "lakhs", "lac"):
        value *= 100_000
    elif value < 1_000:      # "under 30" in a rent question means 30k
        value *= 1_000
    return int(value)


def parse(text: str) -> ParsedQuery:
    q = " " + text.lower().replace("₹", " ₹") + " "
    f = Filters()
    hit: list[str] = []

    m = re.search(r"\b(\d)\s*-?\s*(?:bhk|bed(?:room)?s?\b|br\b)", q) or \
        re.search(r"\b(" + "|".join(WORD_NUMBERS) + r")[\s-]+(?:bhk|bed(?:room)?s?\b)", q)
    if m:
        f.bhk = int(m.group(1)) if m.group(1).isdigit() else WORD_NUMBERS[m.group(1)]
        hit.append("bhk")

    m = re.search(r"\bbetween\s+" + AMOUNT + r"\s*(?:and|to|-)\s*" + AMOUNT, q)
    if m:
        hi_unit = m.group(4)
        f.min_rent = _amount(m.group(1), m.group(2) or hi_unit)
        f.max_rent = _amount(m.group(3), hi_unit)
        hit.append("rent range")
    else:
        m = re.search(r"(?:under|below|less than|upto|up to|max(?:imum)?|within|budget(?: of| is)?|<=?|no more than)\s*" + AMOUNT, q)
        if m:
            f.max_rent = _amount(m.group(1), m.group(2)); hit.append("max rent")
        m = re.search(r"(?:above|over|more than|at least|min(?:imum)?|>=?)\s*" + AMOUNT, q)
        if m and not re.search(r"(?:above|over|more than|at least)\s*\d+(?:\.\d+)?\s*(?:sq|km)", q):
            f.min_rent = _amount(m.group(1), m.group(2)); hit.append("min rent")

    near_hub = None
    for word, hub in sorted(HUB_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b(?:near|close to|next to|around|walk(?:ing distance)? to|commute to|work(?:ing)? (?:at|in))\s+(?:the\s+)?" + re.escape(word) + r"\b", q) \
                or (hub in ("manyata", "outer_ring_road") and re.search(r"\b" + re.escape(word) + r"\b", q)):
            near_hub = hub
            break
    if near_hub:
        f.near_hub = near_hub; hit.append("near hub")

    for name, norm in _locality_names():
        if re.search(r"\b" + re.escape(name) + r"\b", q):
            if near_hub and HUB_WORDS.get(name) == near_hub:
                continue
            if norm not in f.localities:
                f.localities.append(norm)
    if f.localities:
        hit.append("locality")

    if re.search(r"\bsemi[\s-]*furnished\b|\bsemi\b", q):
        f.furnishing = "semi"
    elif re.search(r"\bun[\s-]?furnished\b|\bempty\b|\bbare\b", q):
        f.furnishing = "unfurnished"
    elif re.search(r"\b(?:fully[\s-]+)?furnished\b", q):
        f.furnishing = "full"
    if f.furnishing:
        hit.append("furnishing")

    if re.search(r"\bindependent house\b|\bhouse\b", q):
        f.property_type = "independent_house"
    elif re.search(r"\bvilla\b", q):
        f.property_type = "villa"
    elif re.search(r"\bapartment\b|\bgated\b|\bsociety\b", q):
        f.property_type = "apartment"
    if f.property_type:
        hit.append("property type")

    if re.search(r"walk(?:ing|able)?(?: distance)? (?:to|from) (?:the |a )?metro", q):
        f.max_metro_km = 1.0; hit.append("metro")
    elif re.search(r"\b(?:near|close to|next to|by|beside|around)\s+(?:the |a )?metro\b|\bmetro\s+(?:nearby|close)\b", q):
        f.max_metro_km = 2.0; hit.append("metro")

    if re.search(r"\bdeals?\b|\bbargains?\b|below (?:the )?market|under ?priced|good value|cheap(?:er)? than", q):
        f.deals_only = True; hit.append("deals")
    return ParsedQuery(text=text, filters=f, matched=hit)

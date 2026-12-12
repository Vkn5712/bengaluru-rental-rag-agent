import pytest

from rental.evaluate import load_cases
from rental.query_parser import parse


@pytest.mark.parametrize("text, expected", [
    ("2BHK near a metro under ₹30k with deals", {"bhk": 2, "max_rent": 30000, "max_metro_km": 2.0, "deals_only": True}),
    ("3 bedroom house near Manyata between 20k and 35k",
     {"bhk": 3, "min_rent": 20000, "max_rent": 35000, "property_type": "independent_house", "near_hub": "manyata", "max_hub_km": 5.0}),
    ("flat close to Whitefield, budget 40k", {"max_rent": 40000, "near_hub": "whitefield", "max_hub_km": 5.0}),
    ("semi furnished 2bhk in Whitefield", {"bhk": 2, "localities": ["whitefield"], "furnishing": "semi"}),
    ("something above 1 lakh in Indiranagar", {"min_rent": 100000, "localities": ["indiranagar"]}),
    ("cheap place walking distance to metro", {"max_metro_km": 1.0}),
])
def test_examples(text, expected):
    assert parse(text).filters.describe() == expected


def _key(f):
    d = f.describe()
    d["localities"] = sorted(d.get("localities", []))
    return d


def test_development_set_parses_exactly():
    for case in load_cases():
        assert _key(parse(case.query).filters) == _key(case.criteria), case.query


def test_cheap_is_not_a_deal():
    """'Cheap' means low rent; 'deal' means below the model's fair price. Not the same thing."""
    assert not parse("cheap 1bhk").filters.deals_only

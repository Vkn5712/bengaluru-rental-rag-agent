import numpy as np
import pandas as pd
import pytest

from rental import pricing
from rental.data import load_listings


def test_cleaning_matches_the_copilots_training_set():
    df, report = load_listings()
    assert report.raw == 1369
    assert len(df) == 1166                      # the copilot trained on 1,166 rows
    assert df["rent_monthly"].between(3_000, 500_000).all()


def test_reproduces_the_copilots_own_predictions():
    """With the same leave-one-out locality priors as training, predictions match the ones the
    copilot pipeline saved, so the features are built the same way."""
    df, _ = load_listings()
    rps = df["rent_monthly"] / df["area_sqft"]

    def loo(s):
        v = s.to_numpy()
        return pd.Series([np.median(np.delete(v, i)) if len(v) > 1 else np.nan for i in range(len(v))], index=s.index)

    loc = rps.groupby(df["locality_norm"], group_keys=False).apply(loo).fillna(rps.median())
    loc_bhk = rps.groupby([df["locality_norm"], df["bhk"]], group_keys=False).apply(loo).fillna(loc)
    mine = pricing.predict_rows(df, pd.DataFrame({"loc": loc, "loc_bhk": loc_bhk}))
    diff = np.abs(mine - df["predicted_rent"]) / df["predicted_rent"]
    assert np.median(diff) < 0.02


def test_estimate_for_a_hypothetical_flat():
    e = pricing.estimate_rent("hsr layout", 2, 1100, "semi")
    assert e.locality == "hsr_layout"
    assert 15_000 < e.predicted_rent < 60_000
    assert e.low < e.predicted_rent < e.high
    bigger = pricing.estimate_rent("HSR Layout", 3, 1800, "full")
    assert bigger.predicted_rent > e.predicted_rent


@pytest.mark.parametrize("args, message", [
    (("Atlantis", 2, 1000), "unknown locality"),
    (("HSR Layout", 9, 1000), "bhk must be"),
    (("HSR Layout", 2, 50), "bhk must be"),
])
def test_rejects_bad_input(args, message):
    with pytest.raises(ValueError, match=message):
        pricing.estimate_rent(*args)

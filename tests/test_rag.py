import os

from rental import llm, rag
from mock_anthropic import MockAnthropic, text


def test_without_an_llm_it_returns_the_retrieved_listings(conn):
    a = rag.answer("semi furnished 2bhk in Indiranagar under 40k near the metro", conn)
    assert a.mode == "extractive" and a.listings
    assert a.filters == {"bhk": 2, "max_rent": 40000, "localities": ["indiranagar"], "furnishing": "semi", "max_metro_km": 2.0}
    assert set(a.citations) == {l["listing_id"] for l in a.listings}


def test_nothing_found_never_reaches_the_llm(conn):
    a = rag.answer("4 bhk in HSR", conn)
    assert a.mode == "none-found" and not a.listings


def test_grounding_check_flags_invented_ids_and_amounts():
    listings = [{"listing_id": 7, "document": "2 BHK in Domlur. Rent ₹28,000 a month, deposit ₹1,00,000."}]
    _, ok = rag.check_grounding("Try [#7] at ₹28,000.", listings)
    assert ok == []
    _, bad = rag.check_grounding("Try [#7] at ₹26,000, or [#99].", listings)
    assert "cites #99, which was not retrieved" in bad
    assert "₹26,000 does not appear in the retrieved listings" in bad


def test_llm_answer_is_checked_against_the_retrieved_listings(conn, monkeypatch):
    first = rag.store.search(conn, "x", rag.parse("2bhk in Domlur").filters, "hybrid", 1)[0].row
    mock = MockAnthropic([[text(f"[#{first['listing_id']}] fits, at ₹{first['rent_monthly']:,}. Also [#424242] at ₹1,234.")]])
    monkeypatch.setenv("LLM", "on")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", mock.url)
    llm.reset()
    try:
        a = rag.answer("2bhk in Domlur", conn)
    finally:
        llm.reset()
        mock.close()
    assert a.mode == "llm" and not a.grounded
    assert "cites #424242, which was not retrieved" in a.issues
    assert "₹1,234 does not appear in the retrieved listings" in a.issues
    sent = mock.requests[0]
    assert f"[#{first['listing_id']}]" in sent["messages"][0]["content"]

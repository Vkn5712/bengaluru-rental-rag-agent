from rental import store
from rental.filters import Filters
from rental.query_parser import parse


def test_index_records_its_embedding_model(conn):
    meta = store.check_index(conn)
    assert meta["model"] == "BAAI/bge-small-en-v1.5" and meta["rows"] == 1166


def test_filters_are_hard_constraints(conn):
    f = Filters(bhk=2, max_rent=30000, max_metro_km=2.0, deals_only=True)
    hits = store.search(conn, "2BHK near a metro under 30k with deals", f, "hybrid", 10)
    assert hits
    for h in hits:
        assert f.matches(h.row)
        assert h.row["bhk"] == 2 and h.row["rent_monthly"] <= 30000 and h.row["is_deal"]


def test_vector_search_alone_ignores_the_budget(conn):
    """Why the filters exist: embeddings do not enforce '<= 30k'."""
    hits = store.search(conn, "2BHK near a metro under 30k with deals", None, "vector", 5)
    assert any(h.row["rent_monthly"] > 30000 for h in hits)


def test_nothing_matching_returns_nothing(conn):
    assert store.search(conn, "4 bhk in HSR", parse("4 bhk in HSR").filters, "hybrid", 5) == []


def test_hybrid_combines_both_rankers(conn):
    hits = store.search(conn, "walking distance to Indiranagar metro", Filters(), "hybrid", 10)
    assert any(h.vector_rank and h.keyword_rank for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_sql_injection_in_query_text_is_just_text(conn):
    hits = store.search(conn, "x'); DROP TABLE listings; --", None, "hybrid", 3)
    assert len(hits) == 3
    assert conn.execute("SELECT count(*) AS n FROM listings").fetchone()["n"] == 1166

import json

import pytest

from rental.agent import run_readonly_sql


def run(sql):
    return json.loads(run_readonly_sql(sql))


def test_aggregates_work(conn):
    out = run("SELECT bhk, count(*) AS n FROM listings_public GROUP BY bhk ORDER BY bhk")
    assert sum(r["n"] for r in out["rows"]) == 1166


@pytest.mark.parametrize("sql", [
    "DELETE FROM listings_public",
    "SELECT 1; DROP TABLE listings",
    "UPDATE listings SET rent_monthly = 1",
    "INSERT INTO localities (locality_norm, display_name) VALUES ('x', 'x')",
])
def test_writes_and_stacked_statements_are_refused(conn, sql):
    assert "only a single SELECT" in run(sql)["error"]


def test_data_modifying_cte_is_blocked(conn):
    assert "error" in run("WITH x AS (DELETE FROM listings RETURNING 1) SELECT * FROM x")
    assert conn.execute("SELECT count(*) AS n FROM listings").fetchone()["n"] == 1166


def test_role_cannot_read_the_base_table(conn):
    assert "permission denied" in run("SELECT source_url FROM listings")["error"]


def test_slow_queries_are_cut_off(conn):
    assert "statement timeout" in run("SELECT pg_sleep(5)")["error"]


def test_results_are_capped(conn):
    out = run("SELECT listing_id FROM listings_public")
    assert len(out["rows"]) == 50 and out["truncated"]

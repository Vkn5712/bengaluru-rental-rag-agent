"""A tool-using agent over the listings (LangChain v1 create_agent, a LangGraph ReAct loop).

The model decides which tools to call and in what order: search with structured filters it
reads out of the question (the job the rule-based parser does badly on held-out phrasing),
look up a listing, price a flat with the copilot's XGBoost model, compare localities, or run a
read-only SQL query for aggregates. Conversation memory is a LangGraph checkpointer keyed by
thread id, so follow-ups like "what about Koramangala?" keep the earlier constraints.
"""
from __future__ import annotations

import json
import re
from typing import Literal

import psycopg
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from psycopg.rows import dict_row

from rental import llm, pricing, store
from rental.filters import Filters

MAX_SQL_ROWS = 50

SYSTEM_PROMPT = """You are a rental assistant for Bengaluru, working on a database of real
listings scraped from NoBroker and Telegram, priced by an XGBoost model.

How to work:
- For finding flats, call search_listings. Put every hard constraint the user gives (BHK, budget,
  locality, furnishing, metro distance, tech corridor, deals) into its arguments; correct
  misspelled locality names to the closest known one.
- For "what should this cost" questions, call estimate_rent.
- For comparisons and counts across the market, call locality_stats or run_sql.
- Keep constraints from earlier turns unless the user changes them.
- Base every number on tool results. Cite listings as [#id].
- If nothing matches, say so and suggest which constraint to relax.
Be brief: a few sentences or a short list."""


def _to_jsonable(rows) -> str:
    return json.dumps(rows, default=str, ensure_ascii=False)


def build_tools(conn: psycopg.Connection | None = None):
    conn = conn or store.connect()

    @tool
    def search_listings(
        query: str,
        bhk: int | None = None,
        min_rent: int | None = None,
        max_rent: int | None = None,
        localities: list[str] | None = None,
        furnishing: Literal["unfurnished", "semi", "full"] | None = None,
        property_type: Literal["apartment", "independent_house", "villa"] | None = None,
        max_metro_km: float | None = None,
        near_hub: Literal["manyata", "whitefield", "electronic_city", "outer_ring_road"] | None = None,
        deals_only: bool = False,
        limit: int = 5,
    ) -> str:
        """Search rental listings. `query` is the request in words (used for semantic and keyword
        ranking); the other arguments are hard filters applied in SQL. Rents are monthly, in rupees.
        `localities` takes names like "HSR Layout" or "koramangala". `max_metro_km`: about 1 for
        walking distance, 2 for "near the metro". `near_hub` means within 5 km of that job hub.
        `deals_only` keeps listings at least 15% below the pricing model's fair rent."""
        unknown = []
        norms = []
        for name in localities or []:
            norm = pricing.normalize_locality(name)
            (norms.append(norm) if norm else unknown.append(name))
        if unknown:
            return _to_jsonable({"error": f"unknown localities {unknown}",
                                 "known_localities": pricing.known_localities()})
        f = Filters(bhk=bhk, min_rent=min_rent, max_rent=max_rent, localities=norms, furnishing=furnishing,
                    property_type=property_type, max_metro_km=max_metro_km, near_hub=near_hub, deals_only=deals_only)
        hits = store.search(conn, query, f, "hybrid", max(1, min(limit, 10)))
        return _to_jsonable({"filters": f.describe(), "count": len(hits),
                             "listings": [{"id": h.listing_id, "text": h.row["document"]} for h in hits]})

    @tool
    def get_listing(listing_id: int) -> str:
        """All stored fields of one listing, including the model's predicted rent and value score."""
        row = store.get_listing(conn, listing_id)
        return _to_jsonable(row or {"error": f"no listing {listing_id}"})

    @tool
    def estimate_rent(locality: str, bhk: int, area_sqft: float,
                      furnishing: Literal["unfurnished", "semi", "full"] = "semi",
                      property_type: Literal["apartment", "independent_house", "villa"] = "apartment") -> str:
        """Fair monthly rent for a flat from the XGBoost pricing model (typical error about 23%,
        returned as a low-high range). Use to judge whether a quoted rent is reasonable."""
        try:
            return _to_jsonable(pricing.estimate_rent(locality, bhk, area_sqft, furnishing, property_type).__dict__)
        except ValueError as e:
            return _to_jsonable({"error": str(e)})

    @tool
    def locality_stats(locality: str) -> str:
        """Market summary for one locality: listing count, median rent, median rent per sq ft,
        median 2BHK rent, current deals, nearest metro station and distances to job hubs."""
        norm = pricing.normalize_locality(locality)
        if not norm:
            return _to_jsonable({"error": f"unknown locality {locality!r}", "known_localities": pricing.known_localities()})
        return _to_jsonable(store.locality_stats(conn, norm))

    @tool
    def run_sql(sql: str) -> str:
        """Read-only SQL (PostgreSQL) for counts, averages and comparisons. Tables: listings_public
        (listing_id, locality, locality_norm, bhk, area_sqft, rent_monthly, deposit, property_type,
        furnishing, floor_num, total_floors, predicted_rent, value_score, is_deal,
        nearest_metro_station, dist_nearest_metro_km, dist_orr_km, dist_manyata_km, dist_ecity_km,
        dist_whitefield_km) and localities. One SELECT only; at most 50 rows come back."""
        return run_readonly_sql(sql)

    return [search_listings, get_listing, estimate_rent, locality_stats, run_sql]


def run_readonly_sql(sql: str) -> str:
    """Three layers: the statement must be a single SELECT/WITH (checked here and enforced by
    wrapping it as a subquery), it runs in a READ ONLY transaction with a 2 s timeout, and it runs
    as a role that can only see listings_public and localities."""
    text = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", text) or ";" in text:
        return _to_jsonable({"error": "only a single SELECT (or WITH ... SELECT) statement is allowed"})
    try:
        with psycopg.connect(store.agent_dsn(), row_factory=dict_row, connect_timeout=5) as ro:
            with ro.transaction():
                ro.execute("SET TRANSACTION READ ONLY")
                ro.execute("SET LOCAL statement_timeout = '2s'")
                rows = ro.execute(f"SELECT * FROM ({text}) AS q LIMIT {MAX_SQL_ROWS + 1}").fetchall()
    except psycopg.Error as e:
        return _to_jsonable({"error": str(e).splitlines()[0]})
    truncated = len(rows) > MAX_SQL_ROWS
    return _to_jsonable({"rows": rows[:MAX_SQL_ROWS], "truncated": truncated})


def build_agent(model=None, conn=None, checkpointer=None):
    model = model or llm.chat_model()
    if model is None:
        raise RuntimeError("the agent needs an LLM: set ANTHROPIC_API_KEY (or run `ant auth login`), "
                           "or LLM_PROVIDER=google with GEMINI_API_KEY")
    return create_agent(model, build_tools(conn), system_prompt=SYSTEM_PROMPT,
                        checkpointer=checkpointer or InMemorySaver(), name="rental_agent")


def ask(agent, message: str, thread_id: str, callbacks: list | None = None) -> dict:
    """One turn. Returns the reply and the tool calls made in this turn."""
    before = _message_count(agent, thread_id)
    state = agent.invoke({"messages": [{"role": "user", "content": message}]},
                         config={"configurable": {"thread_id": thread_id}, "callbacks": callbacks or []})
    new = state["messages"][before:]
    calls = [{"tool": c["name"], "args": c["args"]} for m in new for c in (getattr(m, "tool_calls", None) or [])]
    final = state["messages"][-1]
    text = final.text if isinstance(getattr(final, "text", None), str) else str(final.content)
    return {"reply": text, "tool_calls": calls, "turns_in_thread": sum(1 for m in state["messages"] if m.type == "human")}


def _message_count(agent, thread_id: str) -> int:
    snapshot = agent.get_state({"configurable": {"thread_id": thread_id}})
    return len(snapshot.values.get("messages", [])) if snapshot and snapshot.values else 0

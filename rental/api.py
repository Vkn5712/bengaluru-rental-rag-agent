"""HTTP API: uvicorn rental.api:app --port 8000"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from rental import agent as agent_mod
from rental import llm, pricing, rag, store, tracing
from rental.query_parser import parse

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["conn"] = store.connect()
    state["index"] = store.check_index(state["conn"])
    state["agent"] = agent_mod.build_agent(conn=state["conn"]) if llm.configured() else None
    yield
    tracing.flush()
    state["conn"].close()


app = FastAPI(title="Bengaluru rental search, RAG and agent", lifespan=lifespan)


@app.get("/health")
def health():
    meta = store.check_index(state["conn"])
    return {"status": "ok", "listings": meta["rows"], "embedding_model": meta["model"],
            "llm": llm.provider() if llm.configured() else None, "tracing": tracing.enabled()}


@app.get("/search")
def search(q: str = Query(min_length=2, max_length=300),
           mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
           use_filters: bool = True, k: int = Query(5, ge=1, le=20)):
    parsed = parse(q)
    hits = store.search(state["conn"], q, parsed.filters if use_filters else None, mode, k)
    return {"filters": parsed.filters.describe() if use_filters else {}, "rules_matched": parsed.matched,
            "results": [{"id": h.listing_id, "score": round(h.score, 5), "vector_rank": h.vector_rank,
                         "keyword_rank": h.keyword_rank, "text": h.row["document"], "rent": h.row["rent_monthly"],
                         "locality": h.row["locality"], "bhk": h.row["bhk"], "is_deal": h.row["is_deal"],
                         "url": h.row["source_url"]} for h in hits]}


class AskBody(BaseModel):
    question: str = Field(min_length=2, max_length=500)


@app.post("/ask")
def ask(body: AskBody):
    a = rag.answer(body.question, state["conn"], callbacks=tracing.callbacks())
    tracing.flush()
    return {"answer": a.text, "mode": a.mode, "grounded": a.grounded, "issues": a.issues,
            "citations": a.citations, "filters": a.filters,
            "listings": [{"id": l["listing_id"], "text": l["document"], "url": l["source_url"]} for l in a.listings]}


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    thread_id: str | None = Field(default=None, max_length=64)


@app.post("/chat")
def chat(body: ChatBody):
    if state["agent"] is None:
        raise HTTPException(503, "the agent needs an LLM: set ANTHROPIC_API_KEY, or LLM_PROVIDER=google with GEMINI_API_KEY")
    thread = body.thread_id or uuid.uuid4().hex
    result = agent_mod.ask(state["agent"], body.message, thread, callbacks=tracing.callbacks())
    tracing.flush()
    return {"thread_id": thread, **result}


@app.get("/estimate")
def estimate(locality: str, bhk: int = Query(ge=1, le=6), area_sqft: float = Query(ge=100, le=10_000),
             furnishing: Literal["unfurnished", "semi", "full"] = "semi",
             property_type: Literal["apartment", "independent_house", "villa"] = "apartment"):
    try:
        return pricing.estimate_rent(locality, bhk, area_sqft, furnishing, property_type).__dict__
    except ValueError as e:
        raise HTTPException(422, str(e))

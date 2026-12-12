"""Retrieval-augmented answers: parse the question, retrieve matching listings with filtered
hybrid search, and have the LLM answer only from them, citing listing ids. The answer is then
checked: every cited id must be one of the retrieved listings and every rupee amount must appear
in them. Without an LLM it returns the retrieved listings as a plain summary."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from rental import llm, store
from rental.query_parser import parse

SYSTEM = """You help people find rental flats in Bengaluru. Answer using ONLY the listings given,
which were retrieved for the question. Rules:
- Cite every listing you mention as [#id], using the ids given.
- Quote rents and deposits exactly as written in the listings; do not compute new amounts.
- If none of the listings fits the question, say so plainly instead of stretching.
- "Good deal" means the listing's rent is at least 15% below the pricing model's estimate.
- At most 4 short sentences or a short bulleted list. No preamble."""


@dataclass
class Answer:
    question: str
    text: str
    listings: list[dict]
    filters: dict
    citations: list[int] = field(default_factory=list)
    grounded: bool = True
    issues: list[str] = field(default_factory=list)
    mode: str = "llm"           # llm | extractive | none-found


def _context(listings: list[dict]) -> str:
    return "\n".join(f"[#{l['listing_id']}] {l['document']}" for l in listings)


def _amounts(text: str) -> set[int]:
    return {int(m.replace(",", "")) for m in re.findall(r"₹\s?([\d,]{3,})", text)}


def check_grounding(text: str, listings: list[dict]) -> tuple[list[int], list[str]]:
    ids = {l["listing_id"] for l in listings}
    cited = [int(i) for i in re.findall(r"\[#(\d+)\]", text)]
    issues = [f"cites #{i}, which was not retrieved" for i in dict.fromkeys(cited) if i not in ids]
    known = _amounts(_context(listings))
    issues += [f"₹{a:,} does not appear in the retrieved listings" for a in sorted(_amounts(text) - known)]
    if listings and not cited:
        issues.append("answer cites no listing")
    return list(dict.fromkeys(cited)), issues


def answer(question: str, conn=None, k: int = 5, callbacks: list | None = None) -> Answer:
    conn = conn or store.connect()
    parsed = parse(question)
    hits = store.search(conn, question, parsed.filters, "hybrid", k)
    listings = [h.row for h in hits]
    filters = parsed.filters.describe()
    if not listings:
        return Answer(question, "No listings match all of that. Try a higher budget, another locality, or fewer conditions.",
                      [], filters, mode="none-found")

    model = llm.chat_model()
    if model is None:
        lines = [f"Top {len(listings)} matches:"] + [f"- [#{l['listing_id']}] {l['document']}" for l in listings]
        text = "\n".join(lines)
        cited, _ = check_grounding(text, listings)
        return Answer(question, text, listings, filters, cited, mode="extractive")

    response = model.invoke(
        [SystemMessage(SYSTEM), HumanMessage(f"Question: {question}\n\nListings:\n{_context(listings)}")],
        config={"callbacks": callbacks or [], "run_name": "rag.answer"},
    )
    text = response.text if hasattr(response, "text") and isinstance(response.text, str) else str(response.content)
    cited, issues = check_grounding(text, listings)
    return Answer(question, text, listings, filters, cited, grounded=not issues, issues=issues)

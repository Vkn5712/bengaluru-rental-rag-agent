"""Opt-in: how well does the LLM read constraints out of a question, compared with the rule-based
parser? For every evaluation question the model gets the agent's search_listings tool; its
arguments become the filters, which are scored field by field against the hand-written
constraints, and the search they produce is scored like rental.evaluate does.

Costs one model call per question (50 in total). Needs credentials:
    python -m rental.evaluate_llm
"""
from __future__ import annotations

import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from rental import llm, pricing, store
from rental.agent import SYSTEM_PROMPT, build_tools
from rental.data import DATA_DIR
from rental.evaluate import PARSER_FIELDS, K, _norm, load_cases
from rental.filters import Filters
from rental.query_parser import parse


def filters_from_args(args: dict) -> Filters:
    norms = [pricing.normalize_locality(n) for n in args.get("localities") or []]
    return Filters(bhk=args.get("bhk"), min_rent=args.get("min_rent"), max_rent=args.get("max_rent"),
                   localities=[n for n in norms if n], furnishing=args.get("furnishing"),
                   property_type=args.get("property_type"), max_metro_km=args.get("max_metro_km"),
                   near_hub=args.get("near_hub"), deals_only=bool(args.get("deals_only")))


def run(model, conn) -> dict:
    search_tool = build_tools(conn)[0]
    bound = model.bind_tools([search_tool])
    out = {}
    for name in ("eval_queries", "eval_heldout"):
        cases = load_cases(DATA_DIR / f"{name}.jsonl")
        scores = {"llm": [0, 0.0], "rules": [0, 0.0]}     # exact parses, summed precision
        misses = []
        for c in cases:
            msg = bound.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(c.query)])
            call = next((tc for tc in msg.tool_calls if tc["name"] == "search_listings"), None)
            candidates = {"llm": filters_from_args(call["args"]) if call else Filters(), "rules": parse(c.query).filters}
            for who, f in candidates.items():
                wrong = [x for x in PARSER_FIELDS if _norm(getattr(f, x)) != _norm(getattr(c.criteria, x))]
                scores[who][0] += not wrong
                hits = store.search(conn, c.query, f, "hybrid", K)
                if hits:
                    scores[who][1] += sum(c.criteria.matches(h.row) for h in hits) / len(hits)
                else:
                    scores[who][1] += 1.0 if not any(True for _ in store.search(conn, c.query, c.criteria, "hybrid", 1)) else 0.0
                if who == "llm" and wrong:
                    misses.append({"query": c.query, "fields": wrong, "args": call["args"] if call else None})
        out[name] = {who: {"exact": round(s[0] / len(cases), 3), "precision_at_5": round(s[1] / len(cases), 3)}
                     for who, s in scores.items()} | {"llm_misses": misses}
    return out


def main() -> int:
    model = llm.chat_model()
    if model is None:
        print("No LLM credentials; this evaluation calls the model 50 times. See README.")
        return 2
    conn = store.connect()
    store.check_index(conn)
    result = run(model, conn)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Retrieval evaluation: how many of the results actually satisfy what the question asked?

Each question comes with the hard constraints it means, written by hand. A listing is relevant
when it meets them all, so relevance comes from the data, not from anyone's judgement of a result
list. Two sets:

  data/eval_queries.jsonl  30 questions written while building the parser (development set)
  data/eval_heldout.jsonl  20 questions in different phrasing, written after the parser was
                           frozen and never used to tune it (held-out set)

Metrics, top 5:
  precision@5   share of returned listings that satisfy the question. When nothing in the data
                satisfies it, the right answer is no results: 100% if empty, 0% otherwise.
  first right   share of questions whose first result satisfies it (or, again, correctly empty)

Run: python -m rental.evaluate [--json results.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from rental import store
from rental.data import DATA_DIR
from rental.filters import Filters
from rental.query_parser import parse

K = 5
METHODS = {
    "vector only": ("vector", False),
    "keyword only": ("keyword", False),
    "hybrid (vector + keyword)": ("hybrid", False),
    "hybrid + parsed filters": ("hybrid", True),
}
PARSER_FIELDS = ["bhk", "min_rent", "max_rent", "localities", "furnishing", "property_type",
                 "max_metro_km", "near_hub", "deals_only"]


@dataclass
class Case:
    query: str
    criteria: Filters


def load_cases(path: Path = DATA_DIR / "eval_queries.jsonl") -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            cases.append(Case(d["query"], Filters(**d["criteria"])))
    return cases


def run(conn, path: Path = DATA_DIR / "eval_queries.jsonl") -> dict:
    cases = load_cases(path)
    out: dict = {"set": path.stem, "k": K, "queries": len(cases), "methods": {}, "parser": {}}
    # How many listings satisfy each question at all (a question nothing satisfies is a bad test).
    all_rows = conn.execute("SELECT * FROM listings_public").fetchall()
    out["relevant_per_query"] = {c.query: sum(c.criteria.matches(r) for r in all_rows) for c in cases}

    for name, (mode, use_filters) in METHODS.items():
        precisions, first_ok, empty = [], [], 0
        for c in cases:
            parsed = parse(c.query)
            hits = store.search(conn, c.query, parsed.filters if use_filters else None, mode, K)
            nothing_matches = out["relevant_per_query"][c.query] == 0
            if not hits:
                empty += 1
                precisions.append(1.0 if nothing_matches else 0.0)
                first_ok.append(nothing_matches)
                continue
            ok = [c.criteria.matches(h.row) for h in hits]
            precisions.append(sum(ok) / len(ok))
            first_ok.append(ok[0])
        out["methods"][name] = {
            "precision_at_5": round(statistics.mean(precisions), 3),
            "success_at_1": round(sum(first_ok) / len(cases), 3),
            "empty": empty,
        }

    # Parser accuracy, field by field, against the hand-written constraints.
    per_field = {f: 0 for f in PARSER_FIELDS}
    exact = 0
    misses = []
    for c in cases:
        got = parse(c.query).filters
        wrong = [f for f in PARSER_FIELDS if _norm(getattr(got, f)) != _norm(getattr(c.criteria, f))]
        for f in PARSER_FIELDS:
            per_field[f] += f not in wrong
        exact += not wrong
        if wrong:
            misses.append({"query": c.query, "fields": wrong,
                           "parsed": {f: getattr(got, f) for f in wrong},
                           "expected": {f: getattr(c.criteria, f) for f in wrong}})
    out["parser"] = {"exact_match": round(exact / len(cases), 3),
                     "field_accuracy": {f: round(n / len(cases), 3) for f, n in per_field.items()},
                     "misses": misses}
    return out


def _norm(v):
    return sorted(v) if isinstance(v, list) else v


def render(r: dict) -> str:
    title = "development set" if r["set"] == "eval_queries" else "held-out set"
    lines = [f"### Retrieval: {title} ({r['queries']} questions, top {r['k']})", "",
             "| Method | Precision@5 | First result right | Empty |", "|---|---|---|---|"]
    for name, m in r["methods"].items():
        lines.append(f"| {name} | {m['precision_at_5']:.0%} | {m['success_at_1']:.0%} | {m['empty']} |")
    p = r["parser"]
    lines += ["", f"Rule-based parser: {p['exact_match']:.0%} of questions parsed exactly right.", ""]
    if p["misses"]:
        lines.append("Parser misses:")
        for m in p["misses"]:
            lines.append(f"- \"{m['query']}\": got {m['parsed']}, expected {m['expected']}")
    none = [q for q, n in r["relevant_per_query"].items() if n == 0]
    if none:
        lines += ["", "No listing in the data matches (the right answer is \"nothing found\"): " + "; ".join(f'"{q}"' for q in none)]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    conn = store.connect()
    store.check_index(conn)
    results = [run(conn, DATA_DIR / "eval_queries.jsonl"), run(conn, DATA_DIR / "eval_heldout.jsonl")]
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(render(r) for r in results))


if __name__ == "__main__":
    main()

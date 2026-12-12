"""python -m rental.cli ingest | search "query" [--mode hybrid] | ask "question" | eval"""
from __future__ import annotations

import argparse
import json
import sys

from rental import store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rental")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="embed the listings and load PostgreSQL")
    s = sub.add_parser("search", help="search without an LLM")
    s.add_argument("query")
    s.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="hybrid")
    s.add_argument("--no-filters", action="store_true", help="skip the rule-based filter parser")
    s.add_argument("-k", type=int, default=5)
    args = ap.parse_args(argv)

    conn = store.connect()
    if args.cmd == "ingest":
        print(json.dumps(store.ingest(conn).__dict__, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "search":
        from rental.query_parser import parse
        store.check_index(conn)
        parsed = parse(args.query)
        filters = None if args.no_filters else parsed.filters
        print(f"filters: {filters.describe() if filters else {}}   semantic query: {parsed.semantic_query!r}")
        for h in store.search(conn, parsed.semantic_query if filters else args.query, filters, args.mode, args.k):
            print(f"#{h.listing_id:<5} score {h.score:.4f}  vec {h.vector_rank}  kw {h.keyword_rank}  {h.row['document'][:150]}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

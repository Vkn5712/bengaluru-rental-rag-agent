# Bengaluru rentals: semantic search, RAG and an agent

[![ci](https://github.com/Vkn5712/bengaluru-rental-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Vkn5712/bengaluru-rental-rag-agent/actions/workflows/ci.yml)

Ask for a flat the way people do ("2BHK near a metro under ₹30k with deals") and get real
listings back. Built on the data and pricing model of
[bengaluru-renter-copilot](https://github.com/Vkn5712/bengaluru-renter-copilot): 1,166 cleaned
NoBroker and Telegram listings across 41 localities, each priced by its XGBoost model.

| Piece | What it does | Where |
|---|---|---|
| Embeddings + vector DB | Each listing as text, embedded locally with `BAAI/bge-small-en-v1.5` (ONNX, no API key), stored in **PostgreSQL + pgvector** with an HNSW index | [`store.py`](rental/store.py), [`documents.py`](rental/documents.py) |
| Hybrid retrieval | Vector and full-text ranking in one SQL query, fused with reciprocal rank fusion, under hard SQL filters | [`store.search`](rental/store.py) |
| Query understanding | Reads BHK, budget, locality, furnishing, metro distance, tech corridor and "deals" out of the question | [`query_parser.py`](rental/query_parser.py) |
| RAG | Answers only from retrieved listings, cites them as `[#id]`, then **checks** every cited id and rupee amount against the retrieved data | [`rag.py`](rental/rag.py) |
| Agent | LangChain v1 `create_agent` (LangGraph ReAct loop) with five tools, conversation memory per thread | [`agent.py`](rental/agent.py) |
| Tools | `search_listings`, `get_listing`, `estimate_rent` (the copilot's XGBoost model), `locality_stats`, `run_sql` (read-only) | same |
| Observability | Langfuse traces of every model call (tokens, latency) and tool call | [`tracing.py`](rental/tracing.py) |
| Serving | FastAPI (`/search`, `/ask`, `/chat`, `/estimate`) and a Streamlit UI; Docker Compose for the lot | [`api.py`](rental/api.py), [`ui/app.py`](ui/app.py) |
| Evaluation | 50 labelled questions, four retrieval methods compared, plus an opt-in LLM filter evaluation | [`evaluate.py`](rental/evaluate.py) |

## Results

From [`rental/evaluate.py`](rental/evaluate.py). Each question comes with the constraints it really
means, written by hand; a result is relevant when it satisfies all of them, so relevance comes from
the data rather than from someone eyeballing results. Precision@5 is the share of returned listings
that fit; when nothing in the data fits, returning nothing scores 100%.

| Method | Development set (30) | Held-out set (20) |
|---|---|---|
| Vector search only | 37% | 31% |
| Keyword search only | 26% | 17% |
| Hybrid (vector + keyword, RRF) | 43% | 27% |
| **Hybrid + filters from the question** | **100%** | **83%** |

What this shows:

- **Embeddings do not do numbers.** For "2BHK near a metro under ₹30k with deals", pure vector
  search returns flats at ₹38,000, ₹33,000 and ₹45,000: they read alike. Constraints have to be
  applied as filters, so the question has to be parsed first (the "self-query" pattern).
- **The rule-based parser does not generalise.** It parses all 30 development questions correctly,
  but they were written alongside it. On 20 held-out questions in new phrasing it gets **50%**
  exactly right: it misses misspellings ("Kormangala", "Malleswaram"), "≤ 18000", "20-30k",
  plurals ("villas") and "near JP Nagar metro station". That gap is the job given to the LLM:
  the agent's `search_listings` tool takes the same filters as arguments, and
  `python -m rental.evaluate_llm` measures how well the model fills them in.

## The agent

The model plans which tools to call. A question like *"2BHK near Manyata under 25k? And what's a
fair rent in Hebbal?"* becomes `search_listings(bhk=2, max_rent=25000, near_hub="manyata")`, then
`estimate_rent(locality="Hebbal", bhk=2, area_sqft=1000)`, then an answer built from both results.
Conversation memory (a LangGraph checkpointer keyed by thread) keeps "what about Koramangala?"
attached to the earlier constraints.

`run_sql` lets the model answer aggregate questions ("average 2BHK rent by locality") with three
layers of protection: only a single `SELECT` is accepted and it is wrapped as a subquery (which
also blocks data-modifying `WITH`), it runs in a read-only transaction with a 2-second timeout, and
it logs in as a role that can read only a view without URLs or embeddings. The tests try `DELETE`,
stacked statements, `pg_sleep(5)` and reading the base table, and check the database afterwards.

Tool errors (an unknown locality, a refused query) go back to the model as tool results with the
list of valid localities, instead of crashing the turn.

## Models and keys

Nothing needs a key except LLM answers and the agent:

| Works without a key | Needs an LLM |
|---|---|
| ingest, semantic/hybrid search, filters, the evaluation, rent estimates, extractive answers | `/ask` written answers, `/chat` agent, `evaluate_llm` |

- **Claude** (default, `claude-opus-5-5`): run `ant auth login`, or set `ANTHROPIC_API_KEY`.
  Server-side fallbacks are on: if the model declines a request, the API retries it on a fallback
  model instead of returning nothing.
- **Gemini**: `LLM_PROVIDER=google` with the copilot project's `GEMINI_API_KEY` (Google AI Studio's
  free tier), model `gemini-3.5-flash` unless `LLM_MODEL` says otherwise.

**What has and has not run with a real model:** CI runs the real LangChain agent and the real
`ChatAnthropic` client against a scripted stand-in for the Messages API
([`tests/mock_anthropic.py`](tests/mock_anthropic.py)), which checks tool execution, memory, error
handling and the request settings, and sends the traces to a real self-hosted Langfuse. No call to
a real model has been made yet, so the quality of the agent's answers and the LLM filter
evaluation are unmeasured until a key is added.

## Data and pricing

The listings come from the copilot's export (`data/listings.csv`, `data/localities.csv`). Cleaning
applies the same plausibility gates the copilot's model was trained with and drops 203 of 1,369
rows (rents of ₹2 or ₹15 lakh from scraping errors, implausible rent per sq ft, no locality),
leaving exactly the 1,166 rows the model was trained on.

The copilot pickled its model with XGBoost 2.1; it is converted to XGBoost's portable JSON format,
and a test checks it still reproduces the copilot's saved predictions (median difference under 2%;
the rest is the data snapshot). For a new flat, the locality price priors are plain medians where
training used leave-one-out medians, and the estimate comes with a range from the model's 23% MAPE.

The copilot export has no free-text descriptions, so each listing's document is written from its
fields: type, furnishing, rent, deposit, floor, metro station and distance, distance to the job
hubs, and how its rent compares with the model's fair price.

## Run it

```bash
docker compose up -d --build --wait
# UI  http://localhost:8501      API docs  http://localhost:8000/docs
```

Or without Docker for the app (Python 3.12+, PostgreSQL with pgvector on port 5434):

```bash
pip install -r requirements.txt
python -m rental.cli ingest
python -m rental.cli search "furnished 1 bhk in Ulsoor walking distance to metro"
python -m rental.evaluate
python -m pytest
uvicorn rental.api:app --port 8000 & streamlit run ui/app.py
```

## Tests and CI

39 tests: pricing parity with the copilot, the parser, filtered and hybrid search on real
PostgreSQL, SQL guardrails, the RAG grounding check, the API, and the agent (planning across tools,
memory per thread, tool errors, request settings) against the scripted Messages API.

[CI](.github/workflows/ci.yml): tests and the retrieval evaluation (results in the job summary);
a Langfuse end-to-end job that starts a self-hosted Langfuse, traces an agent turn and reads it back
through the public API; a Docker job that builds the image, starts the whole compose stack and
queries it; and an opt-in job for the LLM evaluation when an `ANTHROPIC_API_KEY` secret exists.

## License

MIT

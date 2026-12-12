"""The real LangChain agent and ChatAnthropic client, against a scripted Messages API."""
import json

import pytest

from rental import agent, llm
from mock_anthropic import MockAnthropic, text, tool_use


@pytest.fixture
def scripted(monkeypatch):
    mocks = []

    def make(replies):
        m = MockAnthropic(replies)
        mocks.append(m)
        monkeypatch.setenv("LLM", "on")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "mock")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", m.url)
        llm.reset()
        return m

    yield make
    llm.reset()
    for m in mocks:
        m.close()


def results_sent_back(request) -> list[dict]:
    """The tool results the agent returned to the model, parsed."""
    blocks = [b for m in request["messages"] if m["role"] == "user" and isinstance(m["content"], list)
              for b in m["content"] if b.get("type") == "tool_result"]
    return [json.loads(b["content"] if isinstance(b["content"], str) else b["content"][0]["text"]) for b in blocks]


def test_plans_with_several_tools_and_answers_from_their_results(conn, scripted):
    mock = scripted([
        [tool_use("search_listings", {"query": "2bhk near manyata", "bhk": 2, "max_rent": 25000, "near_hub": "manyata"}, "t1")],
        [tool_use("estimate_rent", {"locality": "Hebbal", "bhk": 2, "area_sqft": 1000}, "t2"),
         tool_use("run_sql", {"sql": "SELECT count(*) AS n FROM listings_public WHERE dist_manyata_km <= 5 AND bhk = 2"}, "t3")],
        [text("Two options near Manyata [#1].")],
    ])
    a = agent.build_agent(conn=conn)
    out = agent.ask(a, "2bhk near manyata under 25k? and what's fair in Hebbal?", "thread-1")

    assert [c["tool"] for c in out["tool_calls"]] == ["search_listings", "estimate_rent", "run_sql"]
    search, estimate, sql = results_sent_back(mock.requests[2])
    assert search["filters"] == {"bhk": 2, "max_rent": 25000, "near_hub": "manyata", "max_hub_km": 5.0}
    assert search["count"] > 0
    assert estimate["locality"] == "hebbal" and estimate["low"] < estimate["predicted_rent"] < estimate["high"]
    assert sql["rows"][0]["n"] > 0
    assert out["reply"] == "Two options near Manyata [#1]."


def test_remembers_the_conversation_per_thread(conn, scripted):
    mock = scripted([[text("Here are 2BHKs in HSR.")], [text("And in Koramangala.")], [text("Fresh thread.")]])
    a = agent.build_agent(conn=conn)
    agent.ask(a, "2bhk in HSR under 35k", "thread-A")
    second = agent.ask(a, "what about Koramangala?", "thread-A")
    agent.ask(a, "hello", "thread-B")

    assert second["turns_in_thread"] == 2
    texts = [json.dumps(m["content"]) for m in mock.requests[1]["messages"]]
    assert any("2bhk in HSR under 35k" in t for t in texts), "earlier turn sent with the follow-up"
    assert not any("HSR" in json.dumps(m["content"]) for m in mock.requests[2]["messages"]), "threads stay separate"


def test_tool_errors_go_back_to_the_model_instead_of_crashing(conn, scripted):
    mock = scripted([
        [tool_use("search_listings", {"query": "flat", "localities": ["Atlantis"]}, "t1")],
        [tool_use("run_sql", {"sql": "DELETE FROM listings_public"}, "t2")],
        [text("Atlantis is not in the data.")],
    ])
    out = agent.ask(agent.build_agent(conn=conn), "flats in Atlantis", "thread-err")
    first, second = results_sent_back(mock.requests[2])
    assert "unknown localities" in first["error"] and "hsr_layout" in first["known_localities"]
    assert "only a single SELECT" in second["error"]
    assert out["reply"] == "Atlantis is not in the data."


def test_request_uses_the_model_settings(conn, scripted):
    mock = scripted([[text("ok")]])
    agent.ask(agent.build_agent(conn=conn), "hi", "thread-cfg")
    body, headers = mock.requests[0], mock.headers[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert {t["name"] for t in body["tools"]} == {"search_listings", "get_listing", "estimate_rent", "locality_stats", "run_sql"}
    assert "temperature" not in body           # rejected by this model


def test_llm_filter_evaluation_runs_end_to_end(conn, scripted, monkeypatch):
    """The opt-in LLM evaluation, with the mock answering every question with the same tool call."""
    from rental import evaluate_llm
    monkeypatch.setattr(evaluate_llm, "load_cases", _first_two)
    scripted([[tool_use("search_listings", {"query": "q", "bhk": 2, "max_rent": 30000, "max_metro_km": 2.0, "deals_only": True}, f"t{i}")]
              for i in range(4)])
    result = evaluate_llm.run(llm.chat_model(), conn)
    dev = result["eval_queries"]
    assert dev["llm"]["exact"] == 0.5                  # right for the first question only
    assert dev["rules"]["exact"] == 1.0


def _first_two(path):
    from rental.evaluate import load_cases
    return load_cases(path)[:2]

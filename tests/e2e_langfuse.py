"""CI check that agent traces really arrive in a self-hosted Langfuse (v4), using the scripted
Messages API, so no model key is needed. Reads them back through Langfuse's public API.
Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL and an ingested database."""
import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for `rental`
from mock_anthropic import MockAnthropic, text, tool_use  # noqa: E402

mock = MockAnthropic([
    [tool_use("search_listings", {"query": "2bhk near manyata", "bhk": 2, "max_rent": 25000, "near_hub": "manyata"}, "t1")],
    [tool_use("estimate_rent", {"locality": "Hebbal", "bhk": 2, "area_sqft": 1000}, "t2")],
    [text("Options near Manyata, and a fair 2BHK in Hebbal is about the estimate.")],
])
os.environ.update(LLM="on", ANTHROPIC_API_KEY="mock", ANTHROPIC_BASE_URL=mock.url)

from rental import agent, store, tracing  # noqa: E402

assert tracing.enabled(), "set the LANGFUSE_* variables"
since = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
out = agent.ask(agent.build_agent(conn=store.connect()), "2bhk near manyata under 25k, and what's fair in Hebbal?",
                "e2e-thread", callbacks=tracing.callbacks())
tracing.flush()
mock.close()
print("agent:", out)

base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
auth = base64.b64encode(f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()).decode()


def observations() -> list[dict]:
    q = urllib.parse.urlencode({"fromStartTime": since, "limit": 100, "fields": "core,basic,io,model,usage,metrics"})
    req = urllib.request.Request(f"{base}/api/public/v2/observations?{q}", headers={"Authorization": f"Basic {auth}"})
    return json.load(urllib.request.urlopen(req))["data"]


obs, deadline = [], time.time() + 180
while time.time() < deadline:
    obs = observations()
    gens = [o for o in obs if o["type"] == "GENERATION" and o.get("endTime")]
    names = {o.get("name") for o in obs}
    if len(gens) >= 3 and {"search_listings", "estimate_rent"} <= names:
        break
    time.sleep(5)

gens = [o for o in obs if o["type"] == "GENERATION"]
tools = [o for o in obs if o.get("name") in ("search_listings", "estimate_rent")]
print(f"{len(obs)} observations: {sorted({(o['type'], o.get('name')) for o in obs})}")
assert len(gens) == 3, f"expected one generation per model call (3), got {len(gens)}: {[g.get('name') for g in gens]}"
assert all((g.get("usageDetails") or {}).get("input") == 900 for g in gens), [g.get("usageDetails") for g in gens]
assert {t["name"] for t in tools} == {"search_listings", "estimate_rent"}
assert len({o["traceId"] for o in obs}) == 1, "one trace for the whole turn"
assert "max_rent" in str(next(t for t in tools if t["name"] == "search_listings").get("input"))

rows = "\n".join(f"| {o['type']} | {o.get('name')} | {(o.get('usageDetails') or {}).get('input', '')} | {o.get('latency') or ''} |"
                 for o in sorted(obs, key=lambda o: o["startTime"]))
summary = ("## Langfuse end-to-end check\n\nOne agent turn, read back from a self-hosted Langfuse:\n\n"
           "| Type | Name | Input tokens | Latency (s) |\n|---|---|---|---|\n" + rows + "\n")
print(summary)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(summary)
print("Langfuse end-to-end check passed")

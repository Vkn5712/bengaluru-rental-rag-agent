from fastapi.testclient import TestClient

from rental.api import app


def test_endpoints(conn):
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["listings"] == 1166 and h["llm"] is None

        s = client.get("/search", params={"q": "1 bhk in Ulsoor walking distance to metro"}).json()
        assert s["filters"] == {"bhk": 1, "localities": ["ulsoor"], "max_metro_km": 1.0}
        assert s["results"] and all(r["bhk"] == 1 and r["locality"] == "Ulsoor" for r in s["results"])

        a = client.post("/ask", json={"question": "2bhk deals in Bellandur"}).json()
        assert a["mode"] in ("extractive", "none-found")

        assert client.post("/chat", json={"message": "hi"}).status_code == 503
        assert client.get("/estimate", params={"locality": "Atlantis", "bhk": 2, "area_sqft": 900}).status_code == 422
        assert client.get("/estimate", params={"locality": "Koramangala", "bhk": 2, "area_sqft": 1000}).json()["predicted_rent"] > 0
        assert client.get("/search", params={"q": "x"}).status_code == 422

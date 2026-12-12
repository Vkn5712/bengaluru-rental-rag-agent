"""Streamlit front end. streamlit run ui/app.py (expects the API at $API_URL, default http://localhost:8000)."""
import os
import uuid

import httpx
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Bengaluru rentals: search, RAG, agent", layout="wide")


def call(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=180, **kw)
    except httpx.HTTPError as e:
        st.error(f"API not reachable at {API}: {e}")
        st.stop()
    if r.status_code >= 400:
        st.error(r.json().get("detail", r.text))
        st.stop()
    return r.json()


health = call("GET", "/health")
st.title("Bengaluru rentals")
st.caption(f"{health['listings']} listings · embeddings {health['embedding_model']} · "
           f"LLM {health['llm'] or 'off (search and extractive answers only)'} · tracing {'on' if health['tracing'] else 'off'}")

search_tab, ask_tab, chat_tab, price_tab = st.tabs(["Search", "Ask (RAG)", "Agent", "Fair rent"])

with search_tab:
    q = st.text_input("What are you looking for?", "2BHK near a metro under ₹30k with deals")
    c1, c2 = st.columns(2)
    mode = c1.radio("Ranking", ["hybrid", "vector", "keyword"], horizontal=True)
    use_filters = c2.toggle("Apply filters read from the question", value=True)
    if q:
        res = call("GET", "/search", params={"q": q, "mode": mode, "use_filters": use_filters, "k": 10})
        st.write("Filters:", res["filters"] or "none")
        for r in res["results"]:
            badge = " · **deal**" if r["is_deal"] else ""
            st.markdown(f"**#{r['id']}** ₹{r['rent']:,} · {r['bhk']} BHK · {r['locality']}{badge}  \n{r['text']}")

with ask_tab:
    question = st.text_input("Ask a question", "Any semi-furnished 2BHK in Indiranagar under 40k near the metro?")
    if st.button("Ask") and question:
        res = call("POST", "/ask", json={"question": question})
        st.markdown(res["answer"])
        if res["mode"] == "llm":
            (st.success if res["grounded"] else st.warning)(
                "Grounded: every cited listing and amount is in the retrieved data" if res["grounded"]
                else "Grounding check failed: " + "; ".join(res["issues"]))
        with st.expander(f"Retrieved listings ({len(res['listings'])}), filters {res['filters']}"):
            for l in res["listings"]:
                st.markdown(f"**#{l['id']}** {l['text']}")

with chat_tab:
    if "thread" not in st.session_state:
        st.session_state.thread, st.session_state.history = uuid.uuid4().hex, []
    for role, content in st.session_state.history:
        st.chat_message(role).markdown(content)
    if prompt := st.chat_input("e.g. 2BHK near Manyata under 25k. Then: is #855 a fair price?"):
        st.chat_message("user").markdown(prompt)
        res = call("POST", "/chat", json={"message": prompt, "thread_id": st.session_state.thread})
        tools = ", ".join(f"`{c['tool']}`" for c in res["tool_calls"]) or "none"
        reply = f"{res['reply']}\n\n<sub>tools used: {tools}</sub>"
        st.chat_message("assistant").markdown(reply, unsafe_allow_html=True)
        st.session_state.history += [("user", prompt), ("assistant", reply)]

with price_tab:
    c1, c2, c3, c4 = st.columns(4)
    loc = c1.text_input("Locality", "HSR Layout")
    bhk = c2.number_input("BHK", 1, 6, 2)
    area = c3.number_input("Area (sq ft)", 100, 10_000, 1100)
    furn = c4.selectbox("Furnishing", ["semi", "full", "unfurnished"])
    est = call("GET", "/estimate", params={"locality": loc, "bhk": bhk, "area_sqft": area, "furnishing": furn})
    st.metric("Fair rent (XGBoost)", f"₹{est['predicted_rent']:,}", help="Range covers the model's typical 23% error")
    st.write(f"Likely range ₹{est['low']:,} to ₹{est['high']:,}; locality median ₹{est['locality_median_rent_per_sqft']}/sq ft")

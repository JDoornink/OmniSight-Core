import os
import requests
import streamlit as st

API_URL = os.getenv("OMNISIGHT_API_URL", "http://localhost:8000")

st.set_page_config(page_title="OmniSight", page_icon="🔍", layout="centered")

st.title("🔍 OmniSight")
st.caption("Semantic video search powered by CLIP")

query = st.text_input("Search query", placeholder='e.g. "blue truck at night"')
top_k = st.slider("Number of results", min_value=1, max_value=20, value=5)

if st.button("Search", disabled=not query):
    with st.spinner("Searching..."):
        try:
            response = requests.post(
                f"{API_URL}/search",
                json={"query": query, "top_k": top_k},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.ConnectionError:
            st.error(f"Could not connect to API at {API_URL}")
            st.stop()
        except requests.exceptions.HTTPError as e:
            st.error(f"API error: {e}")
            st.stop()

    results = data.get("results", [])

    if not results:
        st.info("No results found.")
    else:
        st.success(f"{len(results)} result(s) for: **{query}**")
        for i, r in enumerate(results, 1):
            with st.container(border=True):
                col1, col2 = st.columns([3, 1])
                with col1:
                    mins = int(r["timestamp_sec"] // 60)
                    secs = int(r["timestamp_sec"] % 60)
                    st.markdown(f"**#{i} — {r['filename']}**")
                    st.markdown(f"🎬 `{r['source_video']}`")
                    st.markdown(f"⏱ Timestamp: `{mins:02d}:{secs:02d}`")
                with col2:
                    score_pct = round(r["score"] * 100, 1)
                    st.metric("Score", f"{score_pct}%")

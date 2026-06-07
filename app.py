"""Kazi Connect — Streamlit dashboard.

A customer types a request; the trained model predicts the trade and the engine
ranks nearby workers by skill match, distance, rating and job history.

Run locally:   streamlit run app.py
"""
import pandas as pd
import streamlit as st

import engine

st.set_page_config(page_title="Kazi Connect", page_icon="🛠️", layout="wide")


@st.cache_resource
def _model():
    return engine.load_model()


@st.cache_data
def _workers():
    return engine.load_workers()


# warm the model once
_model()
workers = _workers()

# ----------------------------------------------------------------- header
st.title("🛠️ Kazi Connect")
st.caption("AI job matching for informal workers in Kenya — describe the job, "
           "get the best-matched fundis nearby.")

# ----------------------------------------------------------------- inputs
left, right = st.columns([3, 1])
with left:
    query = st.text_input(
        "What do you need done?",
        value="Need a plumber in Kasarani to fix a leaking pipe tomorrow morning",
        placeholder="e.g. Need an electrician to rewire my house in Umoja",
    )
with right:
    location = st.selectbox("Your location", sorted(engine.NEIGHBORHOODS.keys()),
                            index=sorted(engine.NEIGHBORHOODS.keys()).index("Kasarani"))

top_n = st.slider("Number of suggestions", 3, 10, 5)
go = st.button("🔍 Find workers", type="primary")

# ----------------------------------------------------------------- results
if go and query.strip():
    pred, results = engine.match(query, location, workers, top_n=top_n)

    if pred["ambiguous"]:
        st.warning(
            f"**Detected trade: `{pred['trade']}`** — but only "
            f"{pred['confidence']*100:.0f}% confident. This could also be a "
            f"**{'** or **'.join(pred['alternatives'])}** job. "
            "Try naming the task more specifically for a better match "
            "(e.g. \"fix my mabati roof\" → welder, \"roof timber/trusses\" → carpenter, "
            "\"waterproof the roof\" → mason)."
        )
    else:
        st.success(f"**Detected trade: `{pred['trade']}`**  ·  confidence "
                   f"{pred['confidence']*100:.0f}%")
    st.divider()

    res_col, map_col = st.columns([3, 2])

    with res_col:
        st.subheader(f"Top {len(results)} recommended workers")
        for i, r in enumerate(results, 1):
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    stars = "⭐" * int(round(r["avg_rating"])) if r["rating_count"] else "—"
                    st.markdown(f"**#{i}  {r['name']}**  ·  `{r['trade']}`")
                    st.caption(r["skills"])
                    st.write(
                        f"📍 {r['neighborhood']} · **{r['distance_km']} km away**  |  "
                        f"{stars} {r['avg_rating'] or ''} ({r['rating_count']} reviews)  |  "
                        f"💰 KES {r['hourly_rate']}/hr  |  🗓️ {r['available_days']}"
                    )
                with c2:
                    st.metric("Match", f"{r['match_percent']:.0f}%")
                    wa = str(r["phone"]).replace("+", "").replace(" ", "")
                    st.link_button("WhatsApp", f"https://wa.me/{wa}")

                with st.expander("Why this match?"):
                    b = r["breakdown"]
                    bdf = pd.DataFrame({
                        "factor": ["skill (trade)", "distance", "rating", "job history"],
                        "contribution": [b["skill"], b["distance"], b["rating"], b["completion"]],
                    }).set_index("factor")
                    st.bar_chart(bdf, horizontal=True)

    with map_col:
        st.subheader("Where they are")
        map_df = pd.DataFrame(
            [{"lat": r["lat"], "lon": r["lng"]} for r in results]
            + [{"lat": engine.geocode(location)[0], "lon": engine.geocode(location)[1]}]
        )
        st.map(map_df, zoom=10)

        st.subheader("Match scores")
        score_df = pd.DataFrame(
            {"worker": [r["name"].split(" (")[0] for r in results],
             "match %": [r["match_percent"] for r in results]}
        ).set_index("worker")
        st.bar_chart(score_df)

elif go:
    st.warning("Please describe the job first.")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "This dashboard is wired to a **trained scikit-learn model** "
        "(`trade_classifier.joblib`). It predicts the trade from your free text, "
        "then ranks workers using a transparent score that blends:"
    )
    st.markdown(
        "- **Skill match** (model-predicted trade) — 40%\n"
        "- **Distance** (Haversine) — 25%\n"
        "- **Rating** & reviews — 20%\n"
        "- **Job-completion history** — 15%"
    )
    st.caption(f"{len(workers)} demo workers across "
               f"{workers['trade'].nunique()} trades and "
               f"{workers['neighborhood'].nunique()} Nairobi neighbourhoods.")
    st.caption("Replace workers.csv with your registration database for production.")
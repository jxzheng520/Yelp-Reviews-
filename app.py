"""Lightweight Streamlit web demo for the Philadelphia Multi-Aspect Restaurant Recommender."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.geo import LANDMARKS, NEIGHBORHOOD_ALIASES
from src.recommender import RestaurantRecommender

st.set_page_config(
    page_title="Philly Vibe & Food Semantic Finder",
    page_icon="🍽️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading 4,287 Philadelphia restaurants & semantic index...")
def load_recommender() -> RestaurantRecommender:
    return RestaurantRecommender.from_index(
        "data/restaurant_semantic_index.pkl", local_files_only=False
    )


def main() -> None:
    st.title("🍽️ Philadelphia Vibe & Food Semantic Recommender")
    st.caption(
        "Multi-aspect NLP discovery across 4,287 Philadelphia venues and 688K+ Yelp reviews — "
        "powered by zero-shot aspect routing, harmonic fusion, Bayesian rating smoothing, and GPS filtering."
    )

    recommender = load_recommender()

    with st.sidebar:
        st.header("Search Controls")
        neighborhood_options = ["Any Neighborhood"] + sorted(set(NEIGHBORHOOD_ALIASES.values()))
        selected_neigh = st.selectbox("Neighborhood", neighborhood_options)

        landmark_options = ["None"] + [k.title() for k in LANDMARKS]
        selected_landmark = st.selectbox("Near Landmark", landmark_options)
        max_dist = None
        if selected_landmark != "None":
            max_dist = st.slider("Max Radius (miles)", 0.25, 5.0, 1.5, step=0.25)

        food_weight = st.slider(
            "Food Weight (vs. Vibe)",
            min_value=0.25,
            max_value=0.90,
            value=0.75,
            step=0.05,
            help="Default 0.75 weights cuisine match 75% and atmosphere/vibe 25%.",
        )
        vibe_weight = round(1.0 - food_weight, 2)
        quality_weight = st.slider(
            "Bayesian Quality Weight (γ)",
            min_value=0.0,
            max_value=0.6,
            value=0.25,
            step=0.05,
            help="0.0 = pure semantic match; higher values boost high-volume, top-rated venues.",
        )
        min_stars = st.slider("Minimum Star Rating", 0.0, 4.5, 3.5, step=0.5)
        open_only = st.checkbox("Currently Open Venues Only", value=True)
        top_k = st.slider("Number of Results", 3, 15, 6)

    presets = [
        "dimly lit vibe that serves tacos",
        "sunny outdoor patio for brunch and mimosas in Fairmount",
        "quiet cozy coffee shop to study with pastries in University City",
        "dimmly litt vibe that servs takos in Fishtown",
        "sultry shadowy date night with carnitas and mezcal",
    ]
    selected_preset = st.selectbox("Try an example query (or type your own below):", ["Custom"] + presets)
    default_query = presets[0] if selected_preset == "Custom" else selected_preset
    query = st.text_input("What vibe and food are you looking for?", value=default_query)

    if not query.strip():
        st.info("Enter a dining description above to search.")
        return

    results = recommender.recommend(
        query=query,
        top_k=top_k,
        quality_weight=quality_weight,
        vibe_weight=vibe_weight,
        food_weight=food_weight,
        neighborhood=None if selected_neigh == "Any Neighborhood" else selected_neigh,
        near_landmark=None if selected_landmark == "None" else selected_landmark,
        max_distance_miles=max_dist,
        min_stars=min_stars,
        open_only=open_only,
    )

    if not results:
        st.warning("No matching restaurants found. Try relaxing the radius or star filter.")
        return

    r0 = results[0]
    info_parts = [
        f"**Vibe Aspect:** `{r0['vibe_aspect']}`",
        f"**Food Aspect:** `{r0['food_aspect']}`",
    ]
    if r0["corrections"]:
        fixes = ", ".join(f"`{k}` → `{v}`" for k, v in r0["corrections"].items())
        info_parts.append(f"**Auto-Corrected:** {fixes}")
    if r0["target_neighborhood"]:
        info_parts.append(f"**Location:** {r0['target_neighborhood']}")
    st.markdown(" &nbsp;|&nbsp; ".join(info_parts))

    col_cards, col_map = st.columns([1.25, 1.0])

    with col_cards:
        for rank, r in enumerate(results, 1):
            price_str = "$" * int(r["price"]) if str(r["price"]).isdigit() else str(r["price"])
            dist_txt = f" • {r['distance_miles']:.2f} mi" if r["distance_miles"] is not None else ""
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(
                    f"### #{rank} {r['name']}\n"
                    f"⭐ **{r['stars']:.1f}** (Bayesian: **{r['bayesian_stars']:.2f}★**, "
                    f"{r['review_count']:,} reviews) • {price_str}"
                )
                c2.metric("Match", f"{r['final_score']:.1%}")
                st.caption(
                    f"📍 {r['address']}, {r['neighborhood']} ({r['postal_code']}){dist_txt}  \n"
                    f"🏷️ {r['categories']}"
                )
                if r["best_vibe_snippet"]:
                    st.markdown(f"> **🕯️ Vibe quote:** *\"{r['best_vibe_snippet']}\"*")
                if r["best_food_snippet"]:
                    st.markdown(f"> **🍽️ Food quote:** *\"{r['best_food_snippet']}\"*")

    with col_map:
        map_df = pd.DataFrame(
            [
                {
                    "Name": r["name"],
                    "lat": r["latitude"],
                    "lon": r["longitude"],
                    "Match (%)": round(r["final_score"] * 100, 1),
                    "Bayesian Stars": round(r["bayesian_stars"], 2),
                    "Reviews": r["review_count"],
                    "Neighborhood": r["neighborhood"],
                }
                for r in results
                if r.get("latitude") and r.get("longitude")
            ]
        )
        if not map_df.empty:
            fig = px.scatter_map(
                map_df,
                lat="lat",
                lon="lon",
                color="Match (%)",
                size="Reviews",
                size_max=18,
                hover_name="Name",
                hover_data={"Neighborhood": True, "Bayesian Stars": True, "lat": False, "lon": False},
                color_continuous_scale="Inferno",
                zoom=12,
                map_style="open-street-map",
                height=620,
            )
            fig.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0})
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()

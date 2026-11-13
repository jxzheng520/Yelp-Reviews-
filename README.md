# 🍽️ Philadelphia Vibe & Food Semantic Restaurant Recommender

**Multi-Aspect NLP Retrieval, Zero-Shot Concept Routing, Bayesian Quality Smoothing & Geospatial Intelligence**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FF6F00)](https://www.sbert.net/)
[![Dataset](https://img.shields.io/badge/Yelp_Philly-4%2C287_Venues_%7C_688K%2B_Reviews-D32323)](https://www.yelp.com/dataset)
[![Latency](https://img.shields.io/badge/Warm_Latency-25.2_ms%2Fquery-16A34A)](benchmarks/evaluate.py)

A natural-language restaurant discovery engine across **4,287 Philadelphia dining establishments** and **688,157 Yelp reviews**. Instead of forcing diners to filter by rigid cuisine categories alone, the system parses free-form experiential requests—such as *"dimly lit vibe that serves tacos"* or *"romantic candlelit italian dinner with pasta and wine"*—into independent **atmosphere** and **culinary** intents, balances ratings via Bayesian shrinkage, and backs every match with real customer review citations and neighborhood/GPS filtering.

---

## 🗺️ Geospatial Vibe Cartography & Live Outputs

### Mapping Latent Review Embeddings Across Philadelphia
Projecting dense review embeddings onto urban GPS coordinates reveals distinct functional dining zones across Center City, South Philly/Passyunk, Fairmount, and University City without manual neighborhood labeling:

![Philadelphia Vibe Cartography](philly_vibe_cartography.png)

> 🌐 **Interactive Map:** Open [`philly_vibe_map.html`](philly_vibe_map.html) (or publish via GitHub Pages) to pan, zoom, and inspect top-scoring spots with review quotes on hover.

### Grounded Multi-Aspect Recommendations
Every ranked venue displays its Bayesian-calibrated rating, neighborhood, aspect match breakdown, and exact customer quotes mined from $\ge 4.0\star$ reviews:

![Sample Recommendations](assets/sample_recommendations.png)

---

## 📊 Quantitative Evaluation & Benchmarks

Evaluated via [`benchmarks/evaluate.py`](benchmarks/evaluate.py) across 15 multi-aspect queries, 4 noisy typo stress tests, and spatial constraint checks on `restaurant_semantic_index.pkl`:

### 1. Multi-Aspect Retrieval Ablation (Top-5)
| Scoring Architecture | Avg Min-Aspect ($\min(S_v, S_f)$) | Avg Vibe Score | Avg Food Score | Dual-Hit@5* | Cold Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Holistic Single-Vector | `0.300` | `0.312` | `0.575` | `26.7%` | `548 ms` |
| Arithmetic Aspect Mean | `0.382` | `0.403` | `0.646` | `50.7%` | `479 ms` |
| **Harmonic Aspect Fusion (Ours)** | **`0.409`** | **`0.419`** | `0.624` | **`64.0%`** | **`475 ms`** |

*Dual-Hit@5 measures the percentage of top-5 recommendations simultaneously clearing both vibe ($S_v \ge 0.35$) and food ($S_f \ge 0.45$) thresholds—more than **2.4×** the holistic baseline. Warm cached queries execute in **`25.2 ms/query`**.*

### 2. Robustness & Spatial Precision
* **Typo Recovery:** **`90.0%`** mean Top-5 preservation under multi-word misspellings (e.g., `"dimmly litt vibe that servs takos"` and `"romantc candelit dinner with craft cocktals and steke"` both preserve **100%** of Top-5 results).
* **Geographic Constraint Adherence:** **`100%`** (`15/15`) strict boundary compliance across natural-language neighborhood extraction, explicit district filters, and 1-mile Haversine GPS radius searches.

---

## 🏗️ System Architecture

```text
  User Query: "dimmly litt vibe that servs takos in Fishtown"
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 1. Location Parsing & Two-Tier Typo Recovery (src/analyzer)  │
  │    • Extracts geographic intent ("Fishtown")                 │
  │    • Edit-distance recovery against 7,807-word dining vocab  │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 2. Zero-Shot Concept Routing (Continuous Embeddings)         │
  │    • Cosine affinity to Vibe & Food prototype vectors        │
  │    • Routes unseen adjectives ("sultry", "boisterous")       │
  └──────────────┬───────────────────────────────┬───────────────┘
                 │                               │
                 ▼                               ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 3. Two-Stage Retrieval & Batched Snippet Max-Sim             │
  │    • Stage 1: Cosine scan over 4,287 profile vectors (384-d) │
  │    • Filter: Neighborhood, ZIP, Haversine miles, open status │
  │    • Stage 2: Batched max-sim over 53,876 positive snippets  │
  └──────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 4. Harmonic Aspect Fusion & Bayesian Quality Gating          │
  │    • Harmonic mean penalizes single-aspect mismatches        │
  │    • Relevance-gated Bayesian score (m=50, C=3.63★)          │
  └──────────────────────────────────────────────────────────────┘
```

### Core Mathematical Design
* **Zero-Shot Aspect Routing:** Rather than brittle keyword dictionaries, query tokens are projected into `all-MiniLM-L6-v2` ($d=384$) space and routed by cosine similarity against continuous Vibe and Food prototype vectors.
* **Harmonic Aspect Fusion:**
  $$S_{\text{aspect}}(R) = \frac{2 \cdot S_{\text{vibe}}(R) \cdot S_{\text{food}}(R)}{S_{\text{vibe}}(R) + S_{\text{food}}(R)}$$
  Ensures both atmosphere and cuisine must score strongly to rank near the top.
* **Relevance-Gated Bayesian Shrinkage:** Calibrates raw star averages ($R_b$) against review count ($v$) using $R_{\text{Bayesian}}(b) = \frac{v}{v+m}R_b + \frac{m}{v+m}C$ ($m=50, C=3.63\star$), applied multiplicatively via $\text{SemanticScore} \times ((1-\gamma) + \gamma Q(b))$ so ratings break ties without overriding semantic intent.

---

## 📁 Repository Structure

```text
├── src/
│   ├── analyzer.py                 # Zero-shot aspect routing, typo correction, location parsing
│   ├── recommender.py              # Two-stage batched semantic retrieval & Bayesian ranking
│   └── geo.py                      # Haversine distance, Philadelphia neighborhoods & landmarks
├── benchmarks/
│   └── evaluate.py                 # Reproducible ablation, latency, typo & geo benchmarks
├── assets/
│   └── sample_recommendations.png  # Rendered recommendation card preview
├── app.py                          # Lightweight Streamlit interactive web demo
├── Restaurant_Recommendation_NLP.ipynb  # Full interactive analysis & walkthrough notebook
├── generate_philly_map.py          # Generates 300-DPI KDE cartography & Plotly HTML map
├── philly_vibe_cartography.png     # Publication-grade Philadelphia spatial analysis figure
├── philly_vibe_map.html            # Standalone interactive OpenStreetMap visualization
├── restaurant_semantic_index.pkl   # Precomputed index (4,287 venues, 14.5 MB)
└── requirements.txt                # Production & demo dependencies
```

---

## 🚀 Quickstart & Live Demo

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Web Demo (Streamlit)
Designed for rapid deployment on **Hugging Face Spaces** or **Streamlit Community Cloud** (`app.py` caches the 14.5 MB semantic index and snippet embeddings in memory for sub-50ms warm searches):
```bash
streamlit run app.py
```

### 3. Run Quantitative Benchmarks
```bash
PYTHONPATH=. python benchmarks/evaluate.py
```

### 4. Use in Python
```python
from src.recommender import RestaurantRecommender

recommender = RestaurantRecommender.from_index("restaurant_semantic_index.pkl")
results = recommender.recommend(
    "dimly lit vibe that serves tacos",
    near_landmark="Rittenhouse Square",
    max_distance_miles=1.5,
    quality_weight=0.25,
    open_only=True,
    top_k=5,
)
```

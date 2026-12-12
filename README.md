<div align="center">

<img src="web/static/img/logo-badge.png" alt="Jolin's Vibe & Byte Guide logo" width="116" />

# Jolin's Vibe & Byte Guide

**What's the vibe? Let's find a byte.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-505DB5?logo=python&logoColor=white)](https://www.python.org/)
[![Yelp Dataset](https://img.shields.io/badge/Philadelphia-4%2C287_Venues_%7C_688K%2B_Reviews-24669E)](https://www.yelp.com/dataset)
[![Production Index](https://img.shields.io/badge/int8_Index-14.48_MB-404C9C)](scripts/build_prod_index.py)
[![1GB Ready](https://img.shields.io/badge/WCAG_2.1_AA-1_GB_RAM_Microservice-2E7D32)](deploy/ORACLE_1GB_DEPLOY.md)

</div>

---

## Overview

**Jolin's Vibe & Byte Guide** is a full-stack semantic restaurant search engine for Philadelphia built on **4,287 Yelp establishments** and **688,157 customer reviews**.

Standard search tools rely on broad cuisine categories (*"Mexican"*, *"Italian"*) that cannot tell a candlelit mezcal lounge apart from a bright counter-service taco shop. This app lets users search naturally—such as *"dimly lit vibe that serves tacos in Fishtown"* or *"upscale intimate omakase"*—by separating **atmosphere** from **food**, balancing star ratings by review volume, and backing every recommendation with real customer quotes and an interactive street map.

### Engineering Highlights
* **2.6× Better Dual-Aspect Accuracy:** Weighted harmonic fusion (`75%` food / `25%` vibe) lifts Top-5 dual-criteria accuracy (**Dual-Hit@5**) from `25.3%` (single-vector search) to **`66.7%`**.
* **Robust to Real-World Queries:** Handles multi-word typos (`95.0%` Top-5 preservation), neighborhood extraction (*"in Fishtown"*), and culinary loanwords (*"omakase"*, *"izakaya"*, *"birria"*) with zero hardcoded vibe keyword lists.
* **Built for a 1 GB RAM Microservice:** Deduplicated `32,357` snippet embeddings into a **`14.48 MB` `int8`-quantized index**, eliminating live neural inference across candidate reviews (`~43 ms` full query explanation). Supports **ONNX Runtime**, **Hugging Face Inference API**, or **Sentence-Transformers**.
* **Two-Page Interactive Web App:** Zero-framework Python HTTP backend serving a **Finder** page (`/`) with an OpenStreetMap view and a live **How It Works** explorer (`/how-it-works`) with dynamic candidate scatter plots, iso-score contours, and WCAG 2.1 AA / color-blind-safe visuals.

---

## Visual Showcase

### 1. Grounded Restaurant Recommendations
Each result combines its semantic vibe match, food match, Bayesian-smoothed star rating, neighborhood, and real review quotes mined from $\ge 4.0\star$ reviews:

![Sample Recommendations](assets/sample_recommendations.png)

### 2. Urban Vibe Cartography Across Philadelphia
Projecting review embeddings onto GPS coordinates recovers real neighborhood dining patterns (e.g., candlelit tacos in Midtown/Passyunk, patio brunch in Fairmount/NoLibs, quiet study cafes in University City) without manual neighborhood labels:

![Philadelphia Vibe Cartography](assets/philly_vibe_cartography.png)

> Explore the standalone interactive map in [`assets/philly_vibe_map.html`](assets/philly_vibe_map.html).

---

## How It Works

1. **Clean the Query & Extract Location:** Detects Philadelphia neighborhoods in plain English (*"in Fishtown"*), fixes spelling errors against a `7,807`-word dining vocabulary (*"takos"* $\to$ *"tacos"*), and expands niche culinary loanwords (*"omakase"* $\to$ *"sushi japanese"*).
2. **Route Words Into Vibe vs. Food:** Embeds each word (`all-MiniLM-L6-v2`, `384`-d) and compares cosine similarity to multi-sentence **Vibe** and **Food** prototype descriptions—routing unseen adjectives like *"sultry"* or *"boisterous"* automatically.
3. **Scan Precomputed `int8` Review Snippets:** Filters venues by neighborhood, 5-digit ZIP, Haversine GPS radius, minimum stars, and open status, then scores the top candidates against `32,357` precomputed `int8` snippet and category vectors.
4. **Weighted Harmonic Fusion + Bayesian Rating Gate:** Combines food (`75%`) and vibe (`25%`) with a weighted harmonic mean so one strong aspect cannot hide a missing one, then applies Bayesian star-rating smoothing ($m=50$, city mean $3.63\star$) multiplicatively.

---

## Benchmarks

Measured with [`benchmarks/evaluate.py`](benchmarks/evaluate.py) across 15 multi-aspect queries, 4 noisy typo pairs, and spatial constraint checks:

| Scoring Method | Avg Min-Aspect | Avg Vibe | Avg Food | Dual-Hit@5 | Cold Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-Vector Holistic Baseline | `0.295` | `0.303` | `0.612` | `25.3%` | `475 ms` |
| Arithmetic Mean (`75%` Food / `25%` Vibe) | `0.350` | `0.351` | **`0.700`** | `49.3%` | `431 ms` |
| **Weighted Harmonic Fusion (Ours)** | **`0.391`** | **`0.392`** | `0.689` | **`66.7%`** | **`399 ms`** |

* **Warm Query Latency:** `30.2 ms` (notebook engine) and `~43 ms` end-to-end on `/api/explain` (production `int8` server).
* **Typo Preservation:** `95.0%` Top-5 result overlap under multi-word misspellings.
* **Location Filter Accuracy:** `100%` (`15/15`) strict adherence to neighborhood and 1-mile GPS radius bounds.

---

## Tech Stack & Project Layout

* **Backend & NLP:** Python 3.12, NumPy, Sentence-Transformers (`all-MiniLM-L6-v2`), ONNX Runtime / Hugging Face Inference API, Python stdlib `ThreadingHTTPServer`
* **Frontend:** Vanilla HTML/CSS/JS, custom monoline SVG line art, HTML5 HiDPI `<canvas>`, Leaflet + OpenStreetMap
* **Analysis & Cartography:** Jupyter Notebook, Matplotlib, SciPy (2D KDE), Plotly

```text
├── web/
│   ├── server.py                      # Zero-dependency HTTP server & JSON API
│   └── static/                        # Two-page UI (Finder + How It Works live plots)
├── src/
│   ├── analyzer.py                    # Typo recovery, location parser, zero-shot routing
│   ├── encoder.py                     # Pluggable encoder (ONNX / HF API / SBERT)
│   ├── prod_recommender.py            # Fast int8 production recommender + /api/explain
│   ├── recommender.py                 # Full two-stage recommender used in notebooks
│   └── geo.py                         # Haversine distance & Philly neighborhood aliases
├── data/
│   ├── prod_vectors.npz               # Precomputed int8 embeddings (13.05 MB)
│   └── prod_meta.json.gz              # Venue metadata & deduplicated quotes (1.43 MB)
├── scripts/
│   ├── build_prod_index.py            # Builds deduplicated int8 production bundle
│   └── refresh_snippet_classification.py
├── benchmarks/evaluate.py             # Reproducible ablation, latency, typo & geo suite
├── deploy/ORACLE_1GB_DEPLOY.md        # Step-by-step 1 GB Oracle Cloud Free Tier guide
├── Dockerfile.prod                    # Minimal container using requirements-prod.txt
├── notebooks/
│   └── Restaurant_Recommendation_NLP.ipynb  # Full research & modeling walkthrough notebook
├── assets/                            # README visuals, logo, and interactive map
└── data/                              # Local semantic indexes and generated bundles
```

---

## Quickstart

### 1. Run the Two-Page Web App Locally
```bash
pip install -r requirements.txt
python -m web.server
```
Open **`http://localhost:8000`** for the Finder and **`http://localhost:8000/how-it-works`** to inspect any query live with interactive plots.

### 2. Run Benchmarks
```bash
PYTHONPATH=. python benchmarks/evaluate.py
```

### 3. Deploy to a 1 GB RAM Server
See [`deploy/ORACLE_1GB_DEPLOY.md`](deploy/ORACLE_1GB_DEPLOY.md) for Oracle Cloud Free Tier (`VM.Standard.E2.1.Micro`) setup using either quantized **ONNX Runtime** (`~150–200 MB` RAM) or **Hugging Face Inference API** (`~70–90 MB` RAM), plus [`Dockerfile.prod`](Dockerfile.prod).

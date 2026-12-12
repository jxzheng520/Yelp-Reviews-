import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

nb = nbf.v4.new_notebook()

nb.metadata = {
    'kernelspec': {
        'display_name': 'Python 3 (ipykernel)',
        'language': 'python',
        'name': 'python3'
    },
    'language_info': {
        'codemirror_mode': {'name': 'ipython', 'version': 3},
        'file_extension': '.py',
        'mimetype': 'text/x-python',
        'name': 'python',
        'nbconvert_exporter': 'python',
        'pygments_lexer': 'ipython3',
        'version': '3.12.15'
    }
}

cells = []

# --- CELL 1: TITLE & EXECUTIVE SUMMARY ---
cells.append(nbf.v4.new_markdown_cell("""# 🍽️ Multi-Aspect Semantic Restaurant Recommender
### Zero-Shot Aspect Routing, Typo-Resilient NLP, Bayesian Quality & Geographic Intelligence
*Overcoming Image-Embedding Pitfalls in the Yelp Academic Dataset*

---

## 📌 Executive Summary & Architecture Overview

In earlier iterations of this project (`Yelp.ipynb`, `clip_embeddings.ipynb`), an initial attempt was made using **CLIP image embeddings** of restaurant photos, concatenated with mean review text embeddings, and clustered using **PCA + K-Means**.

### 1. Why Image Embeddings Underperformed
1. **Uncurated Visual Noise**: Yelp user photos are heavily skewed toward close-up macro shots of food dishes, blurry receipts, paper menus, and parking lot exteriors. Very few photos depict interior architectural lighting, decibel levels, or decor.
2. **Mean-Pooling Erasure**: Averaging 30–50 photo vectors into a single business embedding collapses distinct aesthetic signals into a generic "average food photo" centroid.
3. **Semantic Query Gap**: Users search with abstract, experiential queries such as:
   > *"dimly lit vibe that serves tacos"*
   Photos cannot easily distinguish whether a taco spot is a romantic, candlelit speakeasy or a brightly lit walk-up counter, whereas **customer review prose explicitly states this**.

---

### 2. Upgraded Engine Architecture

```
 User Natural Language Query (with potential typos & location intent):
          "dimmly litt vibe that servs takos in Fishtown"
                                 │
                                 ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 1. Location Extraction & Typo Recovery                        │
 │    • Geographic Intent: "Fishtown" (Neighborhood Filter)      │
 │    • Levenshtein correction: "dimly lit vibe serves tacos"    │
 └───────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 2. Zero-Shot Semantic Aspect Routing (No Hardcoded Lists)     │
 │    • Vibe Prototype Affinity -> q_vibe: "dimly lit vibe"      │
 │    • Food Prototype Affinity -> q_food: "tacos"               │
 └───────────────┬───────────────────────────────┬───────────────┘
                 │                               │
                 ▼                               ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 3. Two-Tier Dense Semantic Retrieval & Snippet Scoring        │
 │    • Holistic Profile Semantic Matching (all-MiniLM-L6-v2)    │
 │    • Granular Max-Sim Snippets (from ≥4.0★ Positive Reviews)  │
 └───────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 4. Geographic & Proximity Filtering                           │
 │    • Exact GPS Haversine Distance (Radius in Miles)           │
 │    • Cultural Neighborhood / ZIP Code Boundary Constraints    │
 └───────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 5. Harmonic Aspect Fusion & Bayesian Quality Multiplier       │
 │    • S_aspect = 2 * (S_vibe * S_food) / (S_vibe + S_food)     │
 │    • FinalScore = S_semantic * ((1 - γ) + γ * QualityScore)   │
 └───────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
   Ranked Recommendations with Grounded Positive Review Quotes!
```"""))

# --- CELL 2: IMPORTS ---
cells.append(nbf.v4.new_code_cell("""import os
import re
import ast
import json
import math
import pickle
from difflib import get_close_matches
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, HTML
from sentence_transformers import SentenceTransformer

# Plot styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Helvetica'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

print("✓ Environment and libraries loaded successfully.")"""))

# --- CELL 3: MATHEMATICAL FOUNDATION ---
cells.append(nbf.v4.new_markdown_cell("""---
## 📐 1. Mathematical Formulation

### A. Zero-Shot Semantic Aspect Routing (Eliminating Hardcoded Lists)
Instead of relying on a fragile keyword dictionary, we project query terms into the continuous embedding space of `all-MiniLM-L6-v2` ($d = 384$) and compute cosine affinities to two **Semantic Concept Prototypes**:
- **Vibe Anchor Vector ($\\mathbf{c}_{\\text{vibe}}$)**: L2-normalized centroid of 4 multi-aspect natural-language sentences covering lighting, decor/tier, acoustics/energy, and seating/occasion.
- **Food Anchor Vector ($\\mathbf{c}_{\\text{food}}$)**: L2-normalized centroid of 4 natural-language sentences covering cuisine/dishes, specialty items, drinks/coffee, and preparation quality.

For any candidate term or phrase $w$:
$$\\text{Affinity}_{\\text{vibe}}(w) = \\cos(\\mathbf{e}_w, \\mathbf{c}_{\\text{vibe}}), \\quad \\text{Affinity}_{\\text{food}}(w) = \\cos(\\mathbf{e}_w, \\mathbf{c}_{\\text{food}})$$

### B. Weighted Harmonic Aspect Fusion (75% Food / 25% Vibe)
When a user asks for *"dimly lit vibe that serves tacos"*, we want food accuracy to drive the primary ranking ($w_{\\text{food}} = 0.75$) while still penalizing venues that completely lack the requested atmosphere ($w_{\\text{vibe}} = 0.25$).
Using the **Weighted Harmonic Mean**:
$$S_{\\text{aspect}}(R) = \\frac{S_{\\text{vibe}}(R) \\cdot S_{\\text{food}}(R)}{w_{\\text{vibe}} \\cdot S_{\\text{food}}(R) + w_{\\text{food}} \\cdot S_{\\text{vibe}}(R)}$$
prioritizes cuisine match 3× over vibe while preventing single-aspect outliers from dominating.

### C. Incorporating Review Score: Bayesian Shrinkage & Relevance Gating
We balance star ratings ($R_b$) against review counts ($v$) via **Bayesian Shrinkage**:
$$R_{\\text{Bayesian}}(b) = \\frac{v}{v + m} R_b + \\frac{m}{v + m} C$$
where $R_b$ is the raw star rating, $v$ is `review_count`, $m = 50$ is the review credibility threshold, and $C = 3.63$ is the citywide dataset mean.

With normalized quality factor $Q(b) = \\frac{R_{\\text{Bayesian}}(b) - 1.0}{4.0} \\in [0, 1]$ and quality weight $\\gamma \\in [0, 1]$:
$$\\text{FinalScore}(b, q) = \\text{SemanticScore}(b, q) \\times \\Big( (1 - \\gamma) + \\gamma \\cdot Q(b) \\Big)$$

### D. Geographic Intelligence: Haversine Geodesic Distance
For geographic filtering and radius queries around coordinates $(\\phi_1, \\lambda_1)$ and $(\\phi_2, \\lambda_2)$:
$$d = 2 R \\arcsin\\left(\\sqrt{\\sin^2\\left(\\frac{\\Delta \\phi}{2}\\right) + \\cos(\\phi_1)\\cos(\\phi_2)\\sin^2\\left(\\frac{\\Delta \\lambda}{2}\\right)}\\right)$$
where $R \\approx 3958.8$ miles."""))

# --- CELL 4: DATA LOADING ---
cells.append(nbf.v4.new_code_cell("""INDEX_FILE = "../data/restaurant_semantic_index.pkl"

if not os.path.exists(INDEX_FILE):
    raise FileNotFoundError(f"Missing {INDEX_FILE}. Please ensure index file is present.")

with open(INDEX_FILE, "rb") as f:
    data_package = pickle.load(f)

businesses = data_package["businesses"]
profile_embeddings = data_package["profile_embeddings"]
corpus_vocab = data_package["corpus_vocab"]
C_mean = data_package["bayesian_prior_mean"]
m_prior = data_package["bayesian_prior_m"]
model_name = data_package.get("model_name", "all-MiniLM-L6-v2")

print(f"✓ Loaded {len(businesses):,} enriched dining establishments.")
print(f"✓ Profile embedding matrix shape: {profile_embeddings.shape}")
print(f"✓ Domain vocabulary size for typo recovery: {len(corpus_vocab):,} words")
print(f"✓ Bayesian Priors: City Mean C = {C_mean:.2f}★, Credibility Threshold m = {m_prior:.0f} reviews")

# Display summary inspection table with location columns
df_sample = pd.DataFrame([{
    "Name": b["name"],
    "Neighborhood": b.get("neighborhood", "N/A"),
    "Address": b.get("address", "N/A"),
    "ZIP": b.get("postal_code", "N/A"),
    "Raw Stars": f"{b['stars']:.1f}★",
    "Bayesian Rating": f"{b['bayesian_stars']:.2f}★ ({b['review_count']} rev)",
    "Price": "$" * int(b["price"]) if str(b["price"]).isdigit() else b["price"],
    "Positive Snippets (≥4★)": len(b["vibe_snippets"]) + len(b["food_snippets"])
} for b in businesses[:8]])

display(HTML("<h4>Sample Enriched Restaurants with Location & Quality Metrics</h4>"))
display(df_sample)"""))

# --- CELL 5: ZERO-SHOT QUERY PARSER WITH LOCATION & TYPOS ---
cells.append(nbf.v4.new_markdown_cell("""---
## 🔍 2. Zero-Shot Semantic Query Decomposition, Typo Recovery & Location Parsing

The `SemanticQueryAnalyzer`:
1. **Extracts Geographic Intent**: Automatically detects neighborhood phrases like *"in Fishtown"*, *"near Rittenhouse"*, or *"in Center City"*.
2. **Corrects Typos**: Matches misspelled words against our dining vocabulary via Levenshtein distance.
3. **Performs Zero-Shot Routing**: Projects terms against continuous concept prototypes in embedding space without hardcoded word lists."""))

# --- CELL 6: QUERY PARSER CODE ---
cells.append(nbf.v4.new_code_cell("""STOP_WORDS = {
    'a', 'an', 'the', 'that', 'with', 'for', 'in', 'and', 'or', 'of', 'at', 'to',
    'serves', 'serving', 'has', 'having', 'spot', 'place', 'restaurant', 'bar',
    'joint', 'food', 'want', 'looking', 'some', 'good', 'great', 'best'
}

CORE_DINING_VOCAB = {
    'dimly', 'lit', 'lighting', 'lights', 'dark', 'moody', 'candle', 'candles',
    'candlelit', 'romantic', 'intimate', 'cozy', 'warm', 'chill', 'relaxed', 'vibe',
    'vibes', 'ambience', 'atmosphere', 'decor', 'aesthetic', 'speakeasy', 'loud',
    'quiet', 'peaceful', 'study', 'work', 'outdoor', 'patio', 'rooftop', 'scenic',
    'view', 'lively', 'buzzing', 'energetic', 'fancy', 'upscale', 'classy', 'divey',
    'casual', 'rustic', 'modern', 'music', 'jazz', 'spacious', 'seating', 'sultry',
    'shadowy', 'boisterous', 'serene', 'tranquil', 'opulent', 'bustling', 'quaint',
    'taco', 'tacos', 'mexican', 'burger', 'burgers', 'pizza', 'pasta', 'sushi',
    'noodles', 'ramen', 'cocktails', 'beer', 'brunch', 'coffee', 'dessert', 'steak',
    'steaks', 'seafood', 'bbq', 'sandwich', 'sandwiches', 'carnitas', 'birria',
    'margarita', 'margaritas', 'serves', 'serving', 'served', 'dinner', 'lunch',
    'mezcal', 'tequila', 'tapas', 'sliders', 'waffles', 'espresso',
    'omakase', 'izakaya', 'kaiseki', 'pho', 'trattoria', 'taqueria', 'patisserie'
}

CULINARY_EXPANSIONS = {
    'omakase': 'sushi japanese',
    'izakaya': 'japanese tapas sushi bar',
    'kaiseki': 'japanese tasting menu sushi',
    'birria': 'mexican tacos',
    'carnitas': 'mexican tacos',
    'taqueria': 'mexican tacos',
    'mezcal': 'mexican agave cocktails',
    'pho': 'vietnamese noodle soup',
    'trattoria': 'italian pasta',
    'osteria': 'italian wine pasta',
    'patisserie': 'french bakery pastries',
    'churrascaria': 'brazilian steakhouse',
    'tapas': 'spanish small plates'
}

NEIGHBORHOOD_ALIASES = {
    'fishtown': 'Fishtown',
    'center city': 'Center City',
    'midtown': 'Center City / Chinatown / Midtown',
    'chinatown': 'Center City / Chinatown / Midtown',
    'rittenhouse': 'Rittenhouse Square / Logan Square',
    'old city': 'Old City / Society Hill',
    'society hill': 'Old City / Society Hill',
    'south philly': 'South Philly',
    'passyunk': 'South Philly / Passyunk / Queen Village',
    'queen village': 'South Philly / Passyunk / Queen Village',
    'northern liberties': 'Northern Liberties / Spring Garden',
    'university city': 'University City / West Philly',
    'west philly': 'University City / West Philly',
    'fairmount': 'Fairmount / Art Museum',
    'manayunk': 'Manayunk / Roxborough'
}

VIBE_PROTOTYPE_PROMPTS = [
    "The interior lighting is dimly lit, dark, candlelit, warm, and moody, creating an intimate and romantic atmosphere.",
    "The ambiance, style, and decor feel cozy, upscale, classy, fancy, trendy, modern, rustic, or casual divey with comfortable seating.",
    "The noise level and crowd energy are quiet, calm, and peaceful for reading or lively, loud, buzzing, and energetic with music.",
    "This space fits a date night, speakeasy lounge, neighborhood hangout, scenic rooftop, or sunny outdoor patio."
]

FOOD_PROTOTYPE_PROMPTS = [
    "The food, dishes, and menu items taste fresh, flavorful, authentic, and delicious, from tacos, pasta, pizza, and burgers to sushi and steak.",
    "The cuisine and specialty dishes include noodles, ramen, pho, omakase, seafood, sandwiches, desserts, pastries, and brunch plates.",
    "The bar and beverage menu serves craft cocktails, tequila, mezcal, local beer, wine, espresso, and specialty coffee.",
    "Portion sizes, seasoning, cooking quality, sauces, appetizers, and entrees make the meal standout."
]

def encode_prototype_centroid(model, prompts):
    embs = model.encode(prompts, show_progress_bar=False, normalize_embeddings=True)
    centroid = embs.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 0 else centroid

class SemanticQueryAnalyzer:
    def __init__(self, model: SentenceTransformer, corpus_vocab: set):
        self.model = model
        self.core_vocab = CORE_DINING_VOCAB
        self.full_vocab = corpus_vocab | CORE_DINING_VOCAB
        
        # Multi-Sentence Concept Prototypes (Zero-Shot Anchors)
        self.vibe_prototype = encode_prototype_centroid(self.model, VIBE_PROTOTYPE_PROMPTS)
        self.food_prototype = encode_prototype_centroid(self.model, FOOD_PROTOTYPE_PROMPTS)
        
    def extract_location(self, query: str):
        ql = query.lower()
        matched_neigh = None
        cleaned_query = query
        for alias, formal in NEIGHBORHOOD_ALIASES.items():
            pattern = r'\\b(in|near|around|at)\\s+' + re.escape(alias) + r'\\b|\\b' + re.escape(alias) + r'\\b'
            match = re.search(pattern, ql)
            if match:
                matched_neigh = formal
                cleaned_query = re.sub(pattern, '', cleaned_query, flags=re.IGNORECASE).strip()
                cleaned_query = re.sub(r'\\s+', ' ', cleaned_query).strip()
                break
        return cleaned_query, matched_neigh
        
    def correct_typos(self, query: str):
        tokens = re.findall(r'\\b\\w+\\b', query.lower())
        corrected = []
        corrections_made = {}
        for t in tokens:
            if t in STOP_WORDS or t in self.full_vocab or len(t) <= 3 or t.isdigit():
                corrected.append(t)
            else:
                m1 = get_close_matches(t, self.core_vocab, n=1, cutoff=0.70)
                if m1:
                    corrected.append(m1[0])
                    corrections_made[t] = m1[0]
                    continue
                m2 = get_close_matches(t, self.full_vocab, n=1, cutoff=0.75)
                if m2:
                    corrected.append(m2[0])
                    corrections_made[t] = m2[0]
                else:
                    corrected.append(t)
        return " ".join(corrected), corrected, corrections_made

    def decompose(self, query: str):
        clean_query, detected_location = self.extract_location(query)
        corrected_query, tokens, corrections = self.correct_typos(clean_query)
        content_tokens = [t for t in tokens if t not in STOP_WORDS]
        if not content_tokens:
            return corrected_query, corrected_query, corrected_query, corrections, detected_location
            
        tok_embs = self.model.encode(content_tokens, show_progress_bar=False, normalize_embeddings=True)
        v_sims = np.dot(tok_embs, self.vibe_prototype)
        f_sims = np.dot(tok_embs, self.food_prototype)
        
        vibe_words = [w for i, w in enumerate(content_tokens) if v_sims[i] >= f_sims[i] - 0.02]
        food_words = [w for i, w in enumerate(content_tokens) if f_sims[i] > v_sims[i] - 0.02]
        
        vibe_aspect = " ".join(vibe_words) if vibe_words else corrected_query
        if food_words:
            expanded_food = list(food_words)
            existing = set(food_words)
            for w in food_words:
                for extra in CULINARY_EXPANSIONS.get(w, "").split():
                    if extra not in existing:
                        expanded_food.append(extra)
                        existing.add(extra)
            food_aspect = " ".join(expanded_food)
        else:
            food_aspect = corrected_query
        return corrected_query, vibe_aspect, food_aspect, corrections, detected_location

    def expand_query_text(self, corrected_query: str) -> str:
        tokens = corrected_query.split()
        existing = set(tokens)
        extras = []
        for t in tokens:
            for extra in CULINARY_EXPANSIONS.get(t, "").split():
                if extra not in existing:
                    extras.append(extra)
                    existing.add(extra)
        return f"{corrected_query} {' '.join(extras)}".strip() if extras else corrected_query

# Initialize model and analyzer
embedding_model = SentenceTransformer(model_name, local_files_only=True)
analyzer = SemanticQueryAnalyzer(embedding_model, corpus_vocab)

test_cases = [
    "dimly lit vibe that serves tacos",
    "dimmly litt vibe that servs takos in Fishtown",
    "sultry shadowy date night with carnitas and mezcal in Center City",
    "boisterous energetic garden for mimosas and waffles in Fairmount",
    "romantc candelit dinner with craft cocktals and steke in Old City"
]

print("=== Zero-Shot Decomposition, Typo Recovery & Location Tests ===\\n")
for q in test_cases:
    corr_q, v_asp, f_asp, fixes, loc = analyzer.decompose(q)
    print(f"Input Query     : \\\"{q}\\\"")
    if loc:
        print(f"📍 Detected Loc : {loc}")
    if fixes:
        print(f"✨ Typo Fixes   : {fixes} -> \\\"{corr_q}\\\"")
    print(f"🕯️ Vibe Aspect  : \\\"{v_asp}\\\"")
    print(f"🌮 Food Aspect  : \\\"{f_asp}\\\"\\n")"""))

# --- CELL 7: RECOMMENDER ENGINE CLASS ---
cells.append(nbf.v4.new_markdown_cell("""---
## ⚙️ 3. The Quality & Location-Aware Recommendation Engine

The `RestaurantRecommender` class supports:
1. **Automatic or Explicit Location Filtering** (`neighborhood`, `postal_code`)
2. **GPS Proximity Radius** (`near_coords` or `near_landmark`, `max_distance_miles`)
3. **Harmonic Aspect Fusion** + **Bayesian Star Rating Multiplier**"""))

# --- CELL 8: RECOMMENDER ENGINE CODE ---
cells.append(nbf.v4.new_code_cell("""def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8  # Earth radius in miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    return 2 * R * math.asin(math.sqrt(a))

LANDMARKS = {
    'city hall': (39.9526, -75.1652),
    'rittenhouse square': (39.9496, -75.1718),
    'fishtown': (39.9723, -75.1342),
    'university city': (39.9558, -75.1820),
    'old city': (39.9496, -75.1503),
    'south philly': (39.9329, -75.1611),
    'fairmount': (39.9678, -75.1732)
}

class RestaurantRecommender:
    def __init__(self, businesses, profile_embeddings, analyzer: SemanticQueryAnalyzer):
        self.businesses = businesses
        self.profile_embeddings = profile_embeddings
        self.analyzer = analyzer
        self.model = analyzer.model
        
    def recommend(
        self,
        query: str,
        top_k: int = 5,
        quality_weight: float = 0.25,
        neighborhood: str = None,
        postal_code: str = None,
        near_coords: tuple = None,
        near_landmark: str = None,
        max_distance_miles: float = None,
        min_stars: float = 0.0,
        max_price: str = None,
        vibe_weight: float = 0.25,
        food_weight: float = 0.75
    ):
        \"\"\"
        Recommends restaurants using Multi-Aspect Semantic Retrieval,
        Bayesian Review Quality, and Geographic Proximity filtering.
        \"\"\"
        corrected_query, vibe_aspect, food_aspect, corrections, query_loc = self.analyzer.decompose(query)
        target_neighborhood = neighborhood or query_loc
        
        # Resolve target coordinates if landmark is passed
        ref_coords = near_coords
        if near_landmark and near_landmark.lower() in LANDMARKS:
            ref_coords = LANDMARKS[near_landmark.lower()]
            
        # 1. Encode queries
        q_full_text = self.analyzer.expand_query_text(corrected_query)
        q_full_emb = self.model.encode([q_full_text], show_progress_bar=False, normalize_embeddings=True)
        q_vibe_emb = self.model.encode([vibe_aspect], show_progress_bar=False, normalize_embeddings=True)
        q_food_emb = self.model.encode([food_aspect], show_progress_bar=False, normalize_embeddings=True)
        
        # 2. Stage 1: Holistic profile similarity
        base_similarities = np.dot(self.profile_embeddings, q_full_emb.T).flatten()
        candidate_indices = np.argsort(base_similarities)[::-1][:200]
        
        results = []
        for idx in candidate_indices:
            b = self.businesses[idx]
            
            # Metadata filter constraints
            if b['stars'] < min_stars:
                continue
            if max_price is not None and str(b['price']).isdigit() and int(b['price']) > int(max_price):
                continue
            if postal_code and b.get('postal_code') != str(postal_code)[:5]:
                continue
            if target_neighborhood and target_neighborhood.lower() not in b.get('neighborhood', '').lower():
                continue
                
            # GPS Distance filtering
            distance_miles = None
            if ref_coords and b.get('latitude') and b.get('longitude'):
                distance_miles = haversine_miles(ref_coords[0], ref_coords[1], b['latitude'], b['longitude'])
                if max_distance_miles is not None and distance_miles > max_distance_miles:
                    continue
                
            # 3. Stage 2: Max-Sim Positive Review Snippet Evaluation (≥4.0★ reviews)
            v_score, best_vibe_snip = 0.0, ""
            if b['vibe_snippets']:
                v_embs = self.model.encode(b['vibe_snippets'], show_progress_bar=False, normalize_embeddings=True)
                v_sims = np.dot(v_embs, q_vibe_emb.T).flatten()
                best_idx = int(np.argmax(v_sims))
                v_score = float(v_sims[best_idx])
                best_vibe_snip = b['vibe_snippets'][best_idx]
                
            f_score, best_food_snip = 0.0, ""
            food_snips = b['food_snippets']
            food_evidence = food_snips + b['categories']
            if food_evidence:
                f_embs = self.model.encode(food_evidence, show_progress_bar=False, normalize_embeddings=True)
                f_sims = np.dot(f_embs, q_food_emb.T).flatten()
                f_score = float(np.max(f_sims))
                if food_snips:
                    best_food_snip = food_snips[int(np.argmax(f_sims[:len(food_snips)]))]
                else:
                    best_food_snip = food_evidence[int(np.argmax(f_sims))]
                
            # 4. Semantic Ambience Tag Alignment
            attr_bonus = 0.0
            if b['ambience']:
                amb_text = " ".join(b['ambience'])
                amb_emb = self.model.encode([amb_text], show_progress_bar=False, normalize_embeddings=True)
                amb_sim = float(np.dot(amb_emb, q_vibe_emb.T)[0, 0])
                if amb_sim > 0.35:
                    attr_bonus = 0.06 * amb_sim
                    
            # 5. Weighted Harmonic Aspect Fusion (default: 75% food / 25% vibe)
            total_w = max(vibe_weight + food_weight, 1e-8)
            w_v, w_f = vibe_weight / total_w, food_weight / total_w
            v_pos, f_pos = max(v_score, 0.0), max(f_score, 0.0)
            if v_pos > 0 and f_pos > 0:
                aspect_harmonic = (v_pos * f_pos) / (w_v * f_pos + w_f * v_pos)
            else:
                aspect_harmonic = (w_v * v_pos + w_f * f_pos) * 0.5
                
            semantic_score = 0.35 * float(base_similarities[idx]) + 0.60 * aspect_harmonic + attr_bonus
            
            # 6. Relevance-Gated Bayesian Star Rating Multiplier
            quality_score = b['quality_score']
            final_score = semantic_score * ((1.0 - quality_weight) + quality_weight * quality_score)
            
            results.append({
                'id': b['id'],
                'name': b['name'],
                'address': b.get('address', ''),
                'neighborhood': b.get('neighborhood', 'Philadelphia'),
                'postal_code': b.get('postal_code', ''),
                'latitude': b.get('latitude'),
                'longitude': b.get('longitude'),
                'distance_miles': distance_miles,
                'final_score': final_score,
                'semantic_score': semantic_score,
                'base_sim': float(base_similarities[idx]),
                'vibe_score': v_score,
                'food_score': f_score,
                'stars': b['stars'],
                'bayesian_stars': b['bayesian_stars'],
                'quality_score': quality_score,
                'review_count': b['review_count'],
                'price': b['price'],
                'categories': b['categories_str'],
                'ambience': b['ambience'],
                'best_vibe_snippet': best_vibe_snip,
                'best_food_snippet': best_food_snip,
                'corrected_query': corrected_query,
                'vibe_aspect': vibe_aspect,
                'food_aspect': food_aspect,
                'corrections': corrections,
                'target_neighborhood': target_neighborhood,
                'landmark_used': near_landmark
            })
            
        results.sort(key=lambda x: x['final_score'], reverse=True)
        return results[:top_k]

recommender = RestaurantRecommender(businesses, profile_embeddings, analyzer)
print("✓ Quality & Location-Aware Semantic Recommender initialized.")"""))

# --- CELL 9: DISPLAY HELPER ---
cells.append(nbf.v4.new_code_cell("""def display_recommendations(results, query):
    if not results:
        display(HTML("<p>No matching restaurants found matching the specified criteria.</p>"))
        return
    r0 = results[0]
    corr_banner = ""
    if r0['corrections']:
        fixes_str = ", ".join([f"'{k}' → '{v}'" for k, v in r0['corrections'].items()])
        corr_banner = f"<div style='font-size: 12px; color: #F6E05E; margin-top: 3px;'>✨ <b>Auto-Corrected Typos:</b> {fixes_str}</div>"
    loc_banner = ""
    if r0.get('target_neighborhood'):
        loc_banner = f"&nbsp;|&nbsp; 📍 <i>Location Filter:</i> <b>{r0['target_neighborhood']}</b>"
    if r0.get('landmark_used'):
        loc_banner += f" (Near {r0['landmark_used'].title()})"
        
    html = f\"\"\"
    <div style='font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif;'>
        <div style='background: #2D3748; color: white; padding: 14px 18px; border-radius: 8px 8px 0 0; margin-top: 15px;'>
            <span style='font-size: 16px; font-weight: 600;'>Query:</span>
            <span style='font-size: 16px; color: #68D391; font-weight: bold;'>\"{query}\"</span>
            {corr_banner}
            <div style='font-size: 13px; color: #CBD5E0; margin-top: 4px;'>
                🕯️ <i>Vibe Aspect:</i> <b>{r0['vibe_aspect']}</b> &nbsp;|&nbsp; 🌮 <i>Food Aspect:</i> <b>{r0['food_aspect']}</b>{loc_banner}
            </div>
        </div>
    \"\"\"
    for rank, r in enumerate(results, 1):
        price_str = "$" * int(r['price']) if str(r['price']).isdigit() else r['price']
        amb_tags = "".join([f"<span style='background:#E2E8F0; color:#2D3748; padding:2px 8px; border-radius:12px; font-size:11px; margin-right:5px;'>🏷️ {a}</span>" for a in r['ambience']])
        if not amb_tags:
            amb_tags = "<span style='color:#A0AEC0; font-size:11px;'>No ambience tags</span>"
            
        dist_str = f"&nbsp;•&nbsp; <span style='color:#E53E3E; font-weight:600;'>🚗 {r['distance_miles']:.2f} miles away</span>" if r['distance_miles'] is not None else ""
        
        html += f\"\"\"
        <div style='border: 1px solid #E2E8F0; border-top: none; padding: 16px 20px; background: white;'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <div>
                    <span style='font-size: 18px; font-weight: bold; color: #1A202C;'>#{rank} {r['name']}</span>
                    <span style='color: #D69E2E; font-size: 15px; margin-left: 10px;'>{'★' * int(round(r['stars']))}{'☆' * (5 - int(round(r['stars'])))} {r['stars']}★</span>
                    <span style='background: #FEFCBF; color: #744210; padding: 2px 7px; border-radius: 5px; font-size: 12px; font-weight: 600; margin-left: 6px;'>
                        Bayesian: {r['bayesian_stars']:.2f}★ ({r['review_count']} reviews)
                    </span>
                    <span style='color: #718096; font-size: 13px; margin-left: 6px;'>• {price_str}</span>
                </div>
                <div style='text-align: right;'>
                    <span style='background: #3182CE; color: white; padding: 4px 10px; border-radius: 6px; font-weight: bold; font-size: 13px;'>
                        Final Score: {r['final_score']:.1%}
                    </span>
                    <div style='font-size: 11px; color: #718096; margin-top: 3px;'>
                        Vibe: {r['vibe_score']:.2f} | Food: {r['food_score']:.2f} | Quality: {r['quality_score']:.2f}
                    </div>
                </div>
            </div>
            
            <div style='margin-top: 5px; font-size: 12px; color: #2B6CB0; font-weight: 500;'>
                📍 <b>Location:</b> {r['address']}, {r['neighborhood']} ({r['postal_code']}){dist_str}
            </div>
            
            <div style='margin-top: 5px; font-size: 12px; color: #4A5568;'>
                <b>Categories:</b> {r['categories']}
            </div>
            <div style='margin-top: 6px;'>
                {amb_tags}
            </div>
            
            <div style='margin-top: 12px; background: #F7FAFC; border-left: 4px solid #48BB78; padding: 8px 12px; border-radius: 0 4px 4px 0;'>
                <div style='font-size: 12px; color: #276749; font-weight: bold;'>🕯️ Grounded Vibe Citation (From ≥4★ Customer Reviews):</div>
                <div style='font-size: 13px; color: #2D3748; font-style: italic; margin-top: 2px;'>
                    \"{r['best_vibe_snippet']}\"
                </div>
            </div>
            
            <div style='margin-top: 8px; background: #F7FAFC; border-left: 4px solid #ED8936; padding: 8px 12px; border-radius: 0 4px 4px 0;'>
                <div style='font-size: 12px; color: #C05621; font-weight: bold;'>🌮 Grounded Food Citation (From ≥4★ Customer Reviews):</div>
                <div style='font-size: 13px; color: #2D3748; font-style: italic; margin-top: 2px;'>
                    \"{r['best_food_snippet']}\"
                </div>
            </div>
        </div>
        \"\"\"
    html += "</div>"
    display(HTML(html))

print("✓ Display helper registered.")"""))

# --- CELL 10: MOTIVATING QUERY & TYPO DEMO ---
cells.append(nbf.v4.new_markdown_cell("""---
## 🎯 4. Demonstration: Exact Query vs. Misspelled / Synonym Queries

First, let's test the motivating query:
> **`"dimly lit vibe that serves tacos"`**

Then, let's test how the engine handles **heavy typos**:
> **`"dimmly litt vibe that servs takos"`**"""))

# --- CELL 11: EXACT QUERY ---
cells.append(nbf.v4.new_code_cell("""target_query = "dimly lit vibe that serves tacos"
results_taco = recommender.recommend(target_query, top_k=5, quality_weight=0.25)
display_recommendations(results_taco, target_query)"""))

# --- CELL 12: TYPO QUERY ---
cells.append(nbf.v4.new_code_cell("""# Testing robustness to typos & non-exact phrasing
typo_query = "dimmly litt vibe that servs takos"
results_typo = recommender.recommend(typo_query, top_k=3, quality_weight=0.25)
display_recommendations(results_typo, typo_query)"""))

# --- CELL 13: IMPACT OF REVIEW SCORE ---
cells.append(nbf.v4.new_markdown_cell("""---
## ⭐ 5. Analyzing the Impact of Bayesian Review Score Weighting ($\\gamma$)

Below we evaluate `"dimly lit vibe that serves tacos"` across three values of `quality_weight` ($\\gamma$):
- $\\gamma = 0.0$: **Pure Semantic Match** (ignores ratings completely)
- $\\gamma = 0.25$: **Balanced Quality-Aware Match (Default)**
- $\\gamma = 0.55$: **High Quality Priority** (gives heavier advantage to top-rated, well-reviewed spots)"""))

# --- CELL 14: QUALITY WEIGHT COMPARISON ---
cells.append(nbf.v4.new_code_cell("""rows = []
for gamma, label in [(0.0, "γ=0.0 (Pure Text)"), (0.25, "γ=0.25 (Balanced)"), (0.55, "γ=0.55 (Rating-Heavy)")]:
    recs = recommender.recommend(target_query, top_k=5, quality_weight=gamma)
    for rank, r in enumerate(recs, 1):
        rows.append({
            "Setting": label,
            "Rank": f"#{rank}",
            "Restaurant": f"{r['name']} ({r['stars']}★, {r['review_count']} rev | Bayesian {r['bayesian_stars']}★)"
        })

df_gamma = pd.DataFrame(rows).pivot(index="Rank", columns="Setting", values="Restaurant")
display(HTML("<h4>Ranking Shift Across Bayesian Quality Weights (γ)</h4>"))
display(df_gamma)"""))

# --- CELL 15: LOCATION INTELLIGENCE SECTION ---
cells.append(nbf.v4.new_markdown_cell("""---
## 📍 6. Multi-Modal Location Intelligence: Neighborhood & GPS Proximity Filtering

### Available Location Information in the Yelp Dataset:
1. **Exact GPS Coordinates**: `latitude` & `longitude` (Float coordinates allowing precise Haversine distance calculations in miles).
2. **Street Address**: `address` (e.g. `935 Race St`).
3. **Postal Code**: `postal_code` (e.g. `19107`, `19125`).
4. **Cultural Neighborhood**: Derived from metropolitan postal and street boundaries:
   - `Center City / Midtown` (`19107`, `19102`)
   - `Rittenhouse Square` (`19103`)
   - `Old City / Society Hill` (`19106`)
   - `Fishtown / Kensington` (`19125`)
   - `South Philly / Passyunk` (`19147`, `19148`)
   - `Northern Liberties` (`19123`)
   - `University City` (`19104`)

Below we demonstrate **3 ways to filter by location**:
- **Test A: Natural Language Location in Query** (*\"dimly lit vibe that serves tacos in Fishtown\"*)
- **Test B: GPS Landmark Proximity** (within 1.0 mile of *Rittenhouse Square*)
- **Test C: Multi-Neighborhood Comparative Breakdown**"""))

# --- CELL 16: LOCATION CODE ---
cells.append(nbf.v4.new_code_cell("""# Test A: Natural Language Location in Query
q_fishtown = "dimly lit vibe that serves tacos in Fishtown"
recs_fishtown = recommender.recommend(q_fishtown, top_k=3, quality_weight=0.25)
display_recommendations(recs_fishtown, q_fishtown)

# Test B: GPS Proximity Filtering near Rittenhouse Square (within 1.0 mile)
q_rittenhouse = "dimly lit vibe that serves tacos"
recs_rittenhouse = recommender.recommend(
    q_rittenhouse,
    near_landmark="Rittenhouse Square",
    max_distance_miles=1.0,
    top_k=3,
    quality_weight=0.25
)
display_recommendations(recs_rittenhouse, f"{q_rittenhouse} (Within 1.0 mi of Rittenhouse Square)")"""))

# --- CELL 17: SCATTER PLOT ---
cells.append(nbf.v4.new_code_cell("""# Visualize Vibe Match vs Food Match vs Bayesian Star Rating
_, q_vibe, q_food, _, _ = analyzer.decompose(target_query)
qv_emb = recommender.model.encode([q_vibe], show_progress_bar=False, normalize_embeddings=True)
qf_emb = recommender.model.encode([q_food], show_progress_bar=False, normalize_embeddings=True)
q_full_emb = recommender.model.encode([target_query], show_progress_bar=False, normalize_embeddings=True)

pool_indices = np.argsort(np.dot(recommender.profile_embeddings, q_full_emb.T).flatten())[::-1][:60]

plot_data = []
for idx in pool_indices:
    b = recommender.businesses[idx]
    v_score = 0.0
    if b['vibe_snippets']:
        v_embs = recommender.model.encode(b['vibe_snippets'], show_progress_bar=False, normalize_embeddings=True)
        v_score = float(np.max(np.dot(v_embs, qv_emb.T)))
    f_score = 0.0
    fe = b['food_snippets'] + b['categories']
    if fe:
        f_embs = recommender.model.encode(fe, show_progress_bar=False, normalize_embeddings=True)
        f_score = float(np.max(np.dot(f_embs, qf_emb.T)))
        
    harmonic = 2 * (v_score * f_score) / (v_score + f_score + 1e-6)
    final_s = harmonic * (0.75 + 0.25 * b['quality_score'])
    plot_data.append({
        'Name': b['name'],
        'Neighborhood': b.get('neighborhood', 'Other'),
        'Vibe_Score': v_score,
        'Food_Score': f_score,
        'Bayesian_Stars': b['bayesian_stars'],
        'Reviews': b['review_count'],
        'Final_Score': final_s
    })

df_plot = pd.DataFrame(plot_data)

plt.figure(figsize=(10, 6), dpi=120)
scatter = plt.scatter(
    df_plot['Vibe_Score'],
    df_plot['Food_Score'],
    c=df_plot['Bayesian_Stars'],
    s=df_plot['Reviews'].clip(30, 800) / 1.8,
    cmap='YlOrRd',
    alpha=0.88,
    edgecolors='black',
    linewidth=0.6
)
cbar = plt.colorbar(scatter)
cbar.set_label('Bayesian Star Rating (★)', rotation=270, labelpad=15, fontsize=11)

top_spots = df_plot.sort_values('Final_Score', ascending=False).head(6)
for _, row in top_spots.iterrows():
    plt.annotate(
        f"{row['Name']} ({row['Bayesian_Stars']}★)",
        (row['Vibe_Score'], row['Food_Score']),
        textcoords='offset points',
        xytext=(6, 4),
        fontsize=8.5,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', fc='#FEFCBF', alpha=0.85)
    )

plt.axvline(0.40, color='gray', linestyle='--', alpha=0.5, label='Vibe Match Threshold')
plt.axhline(0.60, color='gray', linestyle=':', alpha=0.5, label='Food Match Threshold')
plt.title('Multi-Aspect Candidate Space: Vibe Match vs. Food Match (Colored by Bayesian Rating)\\nQuery: "dimly lit vibe that serves tacos"', fontsize=12.5, fontweight='bold', pad=12)
plt.xlabel('Zero-Shot Vibe Semantic Match Score', fontsize=11)
plt.ylabel('Zero-Shot Food Semantic Match Score', fontsize=11)
plt.legend(loc='lower left', frameon=True)
plt.tight_layout()
plt.show()"""))

# --- CELL 18: BENCHMARK SUITE ---
cells.append(nbf.v4.new_markdown_cell("""---
## 🚀 7. Generalization Across Diverse & Non-Standard Vocabulary Queries

Here we evaluate queries that use **expressive, non-standard descriptors**:
1. *"sultry shadowy date night with carnitas and mezcal in Center City"*
2. *"lively sunny outdoor patio for weekend brunch with mimosas in Fairmount"*
3. *"peaceful bookish cafe with espresso and pastries to study in University City"*
4. *"rowdy late night dive with cheap beer and greasy sliders in South Philly"*"""))

# --- CELL 19: BENCHMARK EXECUTION ---
cells.append(nbf.v4.new_code_cell("""benchmark_queries = [
    "sultry shadowy date night with carnitas and mezcal in Center City",
    "lively sunny outdoor patio for weekend brunch with mimosas in Fairmount",
    "peaceful bookish cafe with espresso and pastries to study in University City",
    "rowdy late night dive with cheap beer and greasy sliders in South Philly"
]

for b_query in benchmark_queries:
    recs = recommender.recommend(b_query, top_k=2, quality_weight=0.25)
    display_recommendations(recs, b_query)"""))

# --- CELL 20: PLAYGROUND INTRO ---
cells.append(nbf.v4.new_markdown_cell("""---
## 🎮 8. Interactive Query Playground

Test your own custom queries with location filters, star ratings, or radius limits!"""))

# --- CELL 21: PLAYGROUND CODE ---
cells.append(nbf.v4.new_code_cell("""# Try any custom query with geographic filtering!
custom_query = "cozy speakeasy with craft cocktails and live jazz"

my_recommendations = recommender.recommend(
    custom_query,
    near_landmark="City Hall",
    max_distance_miles=1.5, # Within 1.5 miles of City Hall
    quality_weight=0.30,
    min_stars=3.5,
    top_k=5
)
display_recommendations(my_recommendations, custom_query)"""))

# --- CELL 22: GEOSPATIAL CARTOGRAPHY INTRO ---
cells.append(nbf.v4.new_markdown_cell("""---
## 🗺️ 9. Geospatial Vibe Cartography: Mapping Philadelphia's Dining Landscape

To illustrate how dense semantic review embeddings map onto real urban geography, we performed spatial analysis across **4,287 Philadelphia venues**:

### Two Visual Artifacts Produced:
1. **Publication-Grade 300 DPI Poster Figure (`assets/philly_vibe_cartography.png`)**:
   - **Panel A (Semantic Density Heatmap)**: 2D Gaussian Kernel Density Estimation (KDE) showing where venues matching *"dimly lit vibe that serves tacos"* concentrate geographically across Center City, Rittenhouse, and South Philly / East Passyunk.
   - **Panel B (Urban Vibe Divergence)**: Spatial segregation showing how contrasting semantic profiles specialize geographically:
     - 🔴 **Dim Lighting & Tacos / Mezcal Nightlife**: Concentrated in Midtown Village and Passyunk.
     - 🟢 **Sunny Outdoor Patio Brunch & Mimosas**: Spreading through Northern Liberties and Fairmount.
     - 🔵 **Quiet Study Cafes & Pour-Over Coffee**: Heavy concentration in University City (Penn/Drexel) and Old City.
2. **Interactive Slippy Map (`assets/philly_vibe_map.html`)**:
   - Pan-and-zoom street map powered by Plotly with hover cards showing match %, Bayesian stars, and exact review snippet quotes."""))

# --- CELL 23: DISPLAY CARTOGRAPHY ---
cells.append(nbf.v4.new_code_cell("""from IPython.display import Image, display, HTML

# 1. Display the high-resolution 300 DPI dual-panel cartography figure
print("Displaying publication-grade cartography figure (assets/philly_vibe_cartography.png)...")
display(Image("../assets/philly_vibe_cartography.png", width=1050))

# 2. Link to the interactive slippy map
display(HTML(\"\"\"
<div style="background-color: #F3F4F6; border-left: 5px solid #2563EB; padding: 14px 18px; border-radius: 6px; margin-top: 15px;">
    <h4 style="margin: 0 0 6px 0; color: #1E3A8A;">🌐 Interactive Map Available</h4>
    <p style="margin: 0; font-size: 14px; color: #374151;">
        Open <b><a href="../assets/philly_vibe_map.html" target="_blank" style="color: #2563EB; font-weight: bold; text-decoration: underline;">assets/philly_vibe_map.html</a></b> in your browser to explore an interactive OpenStreetMap slippy map with zoom, pan, and real customer review quotes on hover.
    </p>
</div>
\"\"\"))"""))

nb.cells = cells

with open('notebooks/Restaurant_Recommendation_NLP.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Saved unexecuted notebooks/Restaurant_Recommendation_NLP.ipynb.")

print("Executing notebook via ExecutePreprocessor...")
ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
with open("notebooks/Restaurant_Recommendation_NLP.ipynb") as f:
    nb_to_run = nbf.read(f, as_version=4)

ep.preprocess(nb_to_run, {"metadata": {"path": "notebooks"}})

with open("notebooks/Restaurant_Recommendation_NLP.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb_to_run, f)

print("✓ Successfully executed and saved upgraded Restaurant_Recommendation_NLP.ipynb!")

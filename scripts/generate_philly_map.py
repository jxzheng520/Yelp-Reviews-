import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import plotly.express as px
from sentence_transformers import SentenceTransformer

print("Loading semantic index...")
with open("data/restaurant_semantic_index.pkl", "rb") as f:
    d = pickle.load(f)

businesses = d["businesses"]
profile_embs = d["profile_embeddings"]
model = SentenceTransformer(d.get("model_name", "all-MiniLM-L6-v2"), local_files_only=True)

# 1. Define queries for semantic mapping
q_taco = "dimly lit romantic intimate candlelit vibe that serves tacos and tequila"
q_brunch = "lively sunny outdoor patio for weekend brunch with mimosas and pancakes"
q_cafe = "quiet cozy coffee shop to read a book or study with espresso and pastries"

queries = [q_taco, q_brunch, q_cafe]
q_embs = model.encode(queries, normalize_embeddings=True)
sims = np.dot(profile_embs, q_embs.T) # (4287, 3)

# 2. Filter for core Philadelphia urban dining corridor
philly_data = []
for i, b in enumerate(businesses):
    lat = b.get("latitude")
    lon = b.get("longitude")
    if lat and lon and (39.91 <= lat <= 40.01) and (-75.24 <= lon <= -75.12):
        # Multi-aspect taco score
        v_score = 0.0
        if b.get("vibe_snippets"):
            v_embs = model.encode(b["vibe_snippets"], show_progress_bar=False, normalize_embeddings=True)
            v_score = float(np.max(np.dot(v_embs, q_embs[0].T)))
        f_score = 0.0
        fe = b.get("food_snippets", []) + b.get("categories", [])
        if fe:
            f_embs = model.encode(fe, show_progress_bar=False, normalize_embeddings=True)
            f_score = float(np.max(np.dot(f_embs, q_embs[0].T)))
            
        harmonic = 2 * (v_score * f_score) / (v_score + f_score + 1e-6) if (v_score > 0 and f_score > 0) else max(v_score, f_score) * 0.5
        taco_final = harmonic * (0.75 + 0.25 * b.get("quality_score", 0.5))
        
        philly_data.append({
            "name": b["name"],
            "lat": lat,
            "lon": lon,
            "stars": b["stars"],
            "bayesian_stars": b.get("bayesian_stars", b["stars"]),
            "reviews": b["review_count"],
            "neighborhood": b.get("neighborhood", "Philadelphia"),
            "address": b.get("address", ""),
            "price": "$" * int(b["price"]) if str(b["price"]).isdigit() else b.get("price", "$$"),
            "categories": b.get("categories_str", ""),
            "taco_score": taco_final,
            "brunch_score": float(sims[i, 1]),
            "cafe_score": float(sims[i, 2]),
            "vibe_quote": b["vibe_snippets"][0] if b.get("vibe_snippets") else "",
            "food_quote": b["food_snippets"][0] if b.get("food_snippets") else ""
        })

df = pd.DataFrame(philly_data)
print(f"Loaded {len(df):,} restaurants in core Philadelphia area.")

# ==============================================================================
# 3. GENERATE INTERACTIVE PLOTLY MAP (philly_vibe_map.html)
# ==============================================================================
top_taco_spots = df.sort_values("taco_score", ascending=False).head(150).copy()
top_taco_spots["Match Score (%)"] = (top_taco_spots["taco_score"] * 100).round(1).astype(str) + "%"
top_taco_spots["Stars"] = top_taco_spots["stars"].astype(str) + "★ (" + top_taco_spots["reviews"].astype(str) + " reviews)"

fig = px.scatter_map(
    top_taco_spots,
    lat="lat",
    lon="lon",
    color="taco_score",
    size="reviews",
    size_max=18,
    color_continuous_scale="Inferno",
    hover_name="name",
    hover_data={
        "Match Score (%)": True,
        "Stars": True,
        "neighborhood": True,
        "price": True,
        "address": True,
        "vibe_quote": True,
        "taco_score": False,
        "reviews": False,
        "lat": False,
        "lon": False
    },
    labels={"taco_score": "Match Score"},
    zoom=12.2,
    center={"lat": 39.9526, "lon": -75.1652},
    map_style="carto-positron",
    title="Interactive Semantic Map: 'Dimly Lit Vibe That Serves Tacos' in Philadelphia"
)
fig.update_layout(
    margin={"r": 0, "t": 40, "l": 0, "b": 0},
    coloraxis_colorbar=dict(title="Semantic Match", tickformat=".0%"),
    font=dict(family="Helvetica, Arial, sans-serif")
)
fig.write_html("assets/philly_vibe_map.html")
print("✓ Saved assets/philly_vibe_map.html (Interactive Slippy Map).")

# ==============================================================================
# 4. GENERATE HIGH-RES POSTER FIGURE (philly_vibe_cartography.png)
# ==============================================================================
print("Generating high-resolution poster cartography figure...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), dpi=300)

NEIGHBORHOOD_LABELS = [
    ("Rittenhouse Square", 39.9496, -75.1718),
    ("Center City / Midtown", 39.9526, -75.1600),
    ("Old City", 39.9496, -75.1450),
    ("Fishtown", 39.9723, -75.1342),
    ("Northern Liberties", 39.9630, -75.1420),
    ("South Philly / Passyunk", 39.9329, -75.1611),
    ("University City", 39.9540, -75.1950),
    ("Fairmount", 39.9678, -75.1732)
]

# --- PANEL 1: TACO & DIM LIGHTING DENSITY ---
ax1.set_facecolor("#FAFAFA")
taco_candidates = df[df["taco_score"] > 0.35]

# 2D Kernel Density Estimation for smooth heat contours
x = taco_candidates["lon"].values
y = taco_candidates["lat"].values
xy = np.vstack([x, y])
density = gaussian_kde(xy, bw_method=0.25)

xi, yi = np.mgrid[-75.23:-75.12:200j, 39.91:40.01:200j]
zi = density(np.vstack([xi.flatten(), yi.flatten()])).reshape(xi.shape)

# Contour fill
cf1 = ax1.contourf(xi, yi, zi, levels=14, cmap="YlOrRd", alpha=0.55, zorder=1)
ax1.contour(xi, yi, zi, levels=7, colors="#D97706", linewidths=0.6, alpha=0.6, zorder=2)

# Scatter top spots
sc1 = ax1.scatter(
    df["lon"], df["lat"],
    c=df["taco_score"],
    s=np.clip(df["reviews"] / 2.5, 15, 250),
    cmap="inferno",
    alpha=0.75,
    edgecolors="black",
    linewidths=0.4,
    zorder=3
)
cb1 = plt.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.03)
cb1.set_label("Semantic Match Score (Dim Vibe + Tacos)", fontsize=10, fontweight="bold")

# Annotate neighborhoods
for name, lat, lon in NEIGHBORHOOD_LABELS:
    ax1.text(
        lon, lat, name,
        fontsize=8.5, fontweight="bold", color="#1F2937",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9CA3AF", alpha=0.88, lw=0.6),
        zorder=4
    )

# Annotate Top Motivating Spots
top_tacos = df.sort_values("taco_score", ascending=False).head(4)
for _, r in top_tacos.iterrows():
    ax1.annotate(
        f"{r['name']}\n({r['bayesian_stars']:.1f}★ | {r['taco_score']:.0%})",
        (r["lon"], r["lat"]),
        xytext=(15, 12), textcoords="offset points",
        fontsize=8, fontweight="bold", color="#B45309",
        bbox=dict(boxstyle="round,pad=0.2", fc="#FEF3C7", ec="#F59E0B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.8),
        zorder=5
    )

ax1.set_title("A. Semantic Vibe Density: 'Dimly Lit Vibe that Serves Tacos'\n(KDE Density Heatmap + Top Rated Venues)", fontsize=12, fontweight="bold", pad=10)
ax1.set_xlabel("Longitude (°W)", fontsize=10)
ax1.set_ylabel("Latitude (°N)", fontsize=10)
ax1.set_xlim(-75.225, -75.125)
ax1.set_ylim(39.915, 40.005)

# --- PANEL 2: THREE-VIBE GEOGRAPHIC DIVERGENCE ---
ax2.set_facecolor("#FAFAFA")

# Extract top clusters for 3 contrasting vibes
vibe1 = df.nlargest(120, "taco_score")    # Dim lighting / Tacos
vibe2 = df.nlargest(120, "brunch_score")  # Outdoor Brunch / Mimosas
vibe3 = df.nlargest(120, "cafe_score")    # Quiet Study Cafes

# Scatter the 3 contrasting vibe categories
ax2.scatter(vibe1["lon"], vibe1["lat"], c="#DC2626", s=50, alpha=0.75, edgecolors="none", label="Dim Lighting & Tacos / Mezcal (Nightlife)", zorder=3)
ax2.scatter(vibe2["lon"], vibe2["lat"], c="#16A34A", s=50, alpha=0.75, edgecolors="none", label="Sunny Outdoor Patio Brunch & Mimosas", zorder=3)
ax2.scatter(vibe3["lon"], vibe3["lat"], c="#2563EB", s=50, alpha=0.75, edgecolors="none", label="Quiet Study Cafes & Pour-Over Coffee", zorder=3)

# Neighborhood labels
for name, lat, lon in NEIGHBORHOOD_LABELS:
    ax2.text(
        lon, lat, name,
        fontsize=8.5, fontweight="bold", color="#1F2937",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9CA3AF", alpha=0.88, lw=0.6),
        zorder=4
    )

ax2.set_title("B. Urban Vibe Divergence: Spatial Specialization\n(Mapping Contrasting Semantic Profiles Across Districts)", fontsize=12, fontweight="bold", pad=10)
ax2.set_xlabel("Longitude (°W)", fontsize=10)
ax2.set_ylabel("Latitude (°N)", fontsize=10)
ax2.set_xlim(-75.225, -75.125)
ax2.set_ylim(39.915, 40.005)
ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=9)

plt.tight_layout()
plt.savefig("assets/philly_vibe_cartography.png", dpi=300, bbox_inches="tight")
plt.close()
print("✓ Saved assets/philly_vibe_cartography.png (Publication-Grade 300 DPI Poster Figure).")

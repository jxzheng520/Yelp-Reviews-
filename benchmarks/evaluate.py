"""Reproducible evaluation suite measuring aspect balance, typo recovery, location precision, and latency."""

import time
import numpy as np

from src.recommender import RestaurantRecommender

TEST_QUERIES = [
    "dimly lit vibe that serves tacos",
    "sunny outdoor patio for brunch and mimosas",
    "quiet cozy cafe to study with espresso and pastries",
    "romantic candlelit italian dinner with pasta and wine",
    "lively rooftop bar with craft cocktails and small plates",
    "intimate speakeasy with jazz music and whiskey",
    "casual neighborhood spot for burgers and local beer",
    "warm rustic bistro serving steak frites",
    "energetic ramen shop with rich broth and noodles",
    "chill waterfront spot for oysters and seafood",
    "boisterous late night dive with sliders and beer",
    "sultry date night lounge with mezcal and carnitas",
    "peaceful sunlit bakery with croissants and latte",
    "upscale sushi omakase in an intimate setting",
    "family friendly pizza joint with outdoor seating",
]

TYPO_PAIRS = [
    ("dimly lit vibe that serves tacos", "dimmly litt vibe that servs takos"),
    ("romantic candlelit dinner with craft cocktails and steak", "romantc candelit dinner with craft cocktals and steke"),
    ("cozy quiet coffee shop with pastries", "cozy qiet cofee shop with pastrys"),
    ("lively outdoor patio brunch with waffles", "lively outdor pato brnch with waffels"),
]


def run_evaluation():
    t0 = time.perf_counter()
    rec = RestaurantRecommender.from_index("data/restaurant_semantic_index.pkl")
    init_time = time.perf_counter() - t0
    print(f"Index & model initialized in {init_time:.2f}s ({len(rec.businesses):,} venues)\n")

    # 1. Ablation: Holistic vs Arithmetic vs Harmonic Aspect Fusion
    modes = ["holistic", "arithmetic", "harmonic"]
    print("=== 1. Multi-Aspect Retrieval Ablation (15 Queries, Top-5) ===")
    for mode in modes:
        min_aspects = []
        vibe_scores = []
        food_scores = []
        bayesian_ratings = []
        dual_hits = 0
        total_slots = 0

        rec._snippet_cache.clear()
        t_start = time.perf_counter()
        for q in TEST_QUERIES:
            results = rec.recommend(q, top_k=5, quality_weight=0.25, scoring_mode=mode)
            for r in results:
                v, f = r["vibe_score"], r["food_score"]
                min_aspects.append(min(v, f))
                vibe_scores.append(v)
                food_scores.append(f)
                bayesian_ratings.append(r["bayesian_stars"])
                if v >= 0.35 and f >= 0.45:
                    dual_hits += 1
                total_slots += 1
        elapsed = (time.perf_counter() - t_start) / len(TEST_QUERIES)

        print(
            f"Mode={mode:10s} | Avg Min-Aspect={np.mean(min_aspects):.3f} | "
            f"Vibe={np.mean(vibe_scores):.3f} | Food={np.mean(food_scores):.3f} | "
            f"Dual-Hit@5={dual_hits / total_slots:.1%} | "
            f"Avg Bayesian={np.mean(bayesian_ratings):.2f}★ | "
            f"Cold Latency={elapsed * 1000:.0f} ms/query"
        )

    # 2. Warm Latency Benchmark
    t_warm = time.perf_counter()
    for q in TEST_QUERIES:
        rec.recommend(q, top_k=5, quality_weight=0.25, scoring_mode="harmonic")
    warm_ms = ((time.perf_counter() - t_warm) / len(TEST_QUERIES)) * 1000
    print(f"\nWarm Cached Query Latency (Harmonic): {warm_ms:.1f} ms/query")

    # 3. Typo Resilience Benchmark
    print("\n=== 2. Typo Recovery & Top-5 Overlap ===")
    overlaps = []
    for clean_q, noisy_q in TYPO_PAIRS:
        clean_ids = {r["id"] for r in rec.recommend(clean_q, top_k=5)}
        noisy_res = rec.recommend(noisy_q, top_k=5)
        noisy_ids = {r["id"] for r in noisy_res}
        jaccard = len(clean_ids & noisy_ids) / len(clean_ids | noisy_ids)
        recall_at_5 = len(clean_ids & noisy_ids) / 5.0
        overlaps.append(recall_at_5)
        fixes = noisy_res[0]["corrections"] if noisy_res else {}
        print(f"Noisy: '{noisy_q}' -> Fixes={fixes} | Top-5 Overlap={recall_at_5:.0%} (Jaccard={jaccard:.2f})")
    print(f"Mean Typo Top-5 Preservation: {np.mean(overlaps):.1%}")

    # 4. Geographic Constraint Precision
    print("\n=== 3. Geographic Filtering Precision ===")
    geo_tests = [
        ("dimly lit tacos in Fishtown", None, None, "Fishtown"),
        ("cozy cafe", "University City", None, "University City"),
        ("romantic pasta", None, ("Rittenhouse Square", 1.0), None),
    ]
    for q, neigh, landmark_cfg, expected_neigh in geo_tests:
        lm_name, max_dist = landmark_cfg if landmark_cfg else (None, None)
        res = rec.recommend(
            q,
            top_k=5,
            neighborhood=neigh,
            near_landmark=lm_name,
            max_distance_miles=max_dist,
        )
        if expected_neigh:
            valid = sum(1 for r in res if expected_neigh.lower() in r["neighborhood"].lower())
        else:
            valid = sum(1 for r in res if r["distance_miles"] is not None and r["distance_miles"] <= max_dist)
        print(f"Query='{q}' (lm={lm_name}) -> {valid}/{len(res)} results strictly within spatial constraint")


if __name__ == "__main__":
    run_evaluation()

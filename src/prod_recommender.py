"""Low-memory production recommender backed by precomputed int8 snippet vectors."""

import gzip
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.analyzer import SemanticQueryAnalyzer
from src.encoder import TextEncoder
from src.geo import haversine_miles, resolve_landmark


class ProdRestaurantRecommender:
    """Zero-Stage-2-inference recommender tailored for 1 GB RAM microservices."""

    def __init__(
        self,
        businesses: List[Dict[str, Any]],
        texts: List[str],
        profile_f32: np.ndarray,
        text_q: np.ndarray,
        text_s: np.ndarray,
        analyzer: SemanticQueryAnalyzer,
        prior_mean: float = 3.63,
        prior_m: float = 50.0,
    ):
        self.businesses = businesses
        self.texts = texts
        self.profile_f32 = profile_f32
        self.text_q = text_q
        self.text_s = text_s
        self.analyzer = analyzer
        self.model = analyzer.model
        self.prior_mean = prior_mean
        self.prior_m = prior_m

    @classmethod
    def from_prod_index(
        cls,
        vectors_path: str = "data/prod_vectors.npz",
        meta_path: str = "data/prod_meta.json.gz",
        backend: Optional[str] = None,
    ) -> "ProdRestaurantRecommender":
        """Load compact int8 vectors and gzipped metadata without importing PyTorch unless needed."""
        with gzip.open(meta_path, "rb") as f:
            meta = json.loads(f.read().decode("utf-8"))

        vecs = np.load(vectors_path)
        profile_q = vecs["profile_q"]
        profile_s = vecs["profile_s"].astype(np.float32)
        profile_f32 = (profile_q.astype(np.float32) * profile_s[:, None]).astype(np.float32)
        text_q = vecs["text_q"]
        text_s = vecs["text_s"].astype(np.float32)

        model_name = meta.get("model_name", "all-MiniLM-L6-v2")
        encoder = TextEncoder(model_name=model_name, backend=backend)
        analyzer = SemanticQueryAnalyzer(encoder, set(meta["corpus_vocab"]))

        return cls(
            businesses=meta["businesses"],
            texts=meta["texts"],
            profile_f32=profile_f32,
            text_q=text_q,
            text_s=text_s,
            analyzer=analyzer,
            prior_mean=float(meta.get("bayesian_prior_mean", 3.63)),
            prior_m=float(meta.get("bayesian_prior_m", 50.0)),
        )

    def _dequantize_rows(self, ids: List[int]) -> np.ndarray:
        idx = np.asarray(ids, dtype=np.int32)
        return self.text_q[idx].astype(np.float32) * self.text_s[idx, None]

    def _passes_filters(
        self,
        business: Dict[str, Any],
        min_stars: float,
        max_price: Optional[str],
        postal_code: Optional[str],
        target_neighborhood: Optional[str],
        ref_coords: Optional[Tuple[float, float]],
        max_distance_miles: Optional[float],
        open_only: bool,
    ) -> Tuple[bool, Optional[float]]:
        if open_only and business.get("is_open", 1) != 1:
            return False, None
        if business["stars"] < min_stars:
            return False, None
        if max_price is not None and str(business["price"]).isdigit():
            if int(business["price"]) > int(max_price):
                return False, None
        if postal_code and business.get("postal_code") != str(postal_code)[:5]:
            return False, None
        if target_neighborhood:
            if target_neighborhood.lower() not in business.get("neighborhood", "").lower():
                return False, None

        distance_miles = None
        if ref_coords and business.get("latitude") and business.get("longitude"):
            distance_miles = haversine_miles(
                ref_coords[0], ref_coords[1], business["latitude"], business["longitude"]
            )
            if max_distance_miles is not None and distance_miles > max_distance_miles:
                return False, None

        return True, distance_miles

    def _score_candidates(
        self,
        query: str,
        top_k: int = 5,
        quality_weight: float = 0.25,
        vibe_weight: float = 0.25,
        food_weight: float = 0.75,
        neighborhood: Optional[str] = None,
        postal_code: Optional[str] = None,
        near_coords: Optional[Tuple[float, float]] = None,
        near_landmark: Optional[str] = None,
        max_distance_miles: Optional[float] = None,
        min_stars: float = 0.0,
        max_price: Optional[str] = None,
        open_only: bool = False,
        candidate_pool: int = 120,
        scoring_mode: str = "harmonic",
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        analysis = self.analyzer.decompose_detailed(query)
        target_neighborhood = neighborhood or analysis["detected_location"]
        ref_coords = near_coords or resolve_landmark(near_landmark)

        q_embs = self.model.encode(
            [analysis["expanded_query"], analysis["vibe_aspect"], analysis["food_aspect"]],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        q_full_emb, q_vibe_emb, q_food_emb = q_embs[0], q_embs[1], q_embs[2]

        base_similarities = np.dot(self.profile_f32, q_full_emb)
        ranked_indices = np.argsort(base_similarities)[::-1]

        filtered: List[Tuple[int, Optional[float]]] = []
        for idx in ranked_indices:
            passes, dist = self._passes_filters(
                self.businesses[idx],
                min_stars=min_stars,
                max_price=max_price,
                postal_code=postal_code,
                target_neighborhood=target_neighborhood,
                ref_coords=ref_coords,
                max_distance_miles=max_distance_miles,
                open_only=open_only,
            )
            if passes:
                filtered.append((int(idx), dist))
                if len(filtered) >= candidate_pool:
                    break

        if not filtered:
            return analysis, []

        total_w = max(vibe_weight + food_weight, 1e-8)
        w_v = vibe_weight / total_w
        w_f = food_weight / total_w

        scored: List[Dict[str, Any]] = []
        for idx, distance_miles in filtered:
            b = self.businesses[idx]

            v_score, best_vibe_snip = 0.0, ""
            vibe_ids = b.get("vibe_ids") or []
            if vibe_ids:
                v_vecs = self._dequantize_rows(vibe_ids)
                v_sims = np.dot(v_vecs, q_vibe_emb)
                best_v = int(np.argmax(v_sims))
                v_score = float(v_sims[best_v])
                best_vibe_snip = self.texts[vibe_ids[best_v]]

            f_score, best_food_snip = 0.0, ""
            food_ids = b.get("food_ids") or []
            cat_ids = b.get("cat_ids") or []
            all_food_ids = food_ids + cat_ids
            if all_food_ids:
                f_vecs = self._dequantize_rows(all_food_ids)
                f_sims = np.dot(f_vecs, q_food_emb)
                f_score = float(np.max(f_sims))
                if food_ids:
                    best_f_prose = int(np.argmax(f_sims[: len(food_ids)]))
                    best_food_snip = self.texts[food_ids[best_f_prose]]
                else:
                    best_food_snip = self.texts[all_food_ids[int(np.argmax(f_sims))]]

            attr_bonus = 0.0
            amb_id = b.get("amb_id")
            if amb_id is not None:
                amb_vec = self._dequantize_rows([amb_id])
                amb_sim = float(np.dot(amb_vec, q_vibe_emb)[0])
                if amb_sim > 0.35:
                    attr_bonus = 0.06 * amb_sim

            base_sim = float(base_similarities[idx])
            v_pos = max(v_score, 0.0)
            f_pos = max(f_score, 0.0)
            if scoring_mode == "holistic":
                aspect_score = base_sim
                semantic_score = base_sim
            elif scoring_mode == "arithmetic":
                aspect_score = w_v * v_score + w_f * f_score
                semantic_score = 0.35 * base_sim + 0.60 * aspect_score + attr_bonus
            else:
                if v_pos > 0 and f_pos > 0:
                    aspect_score = (v_pos * f_pos) / (w_v * f_pos + w_f * v_pos)
                else:
                    aspect_score = (w_v * v_pos + w_f * f_pos) * 0.5
                semantic_score = 0.35 * base_sim + 0.60 * aspect_score + attr_bonus

            quality_score = float(b["quality_score"])
            quality_factor = (1.0 - quality_weight) + quality_weight * quality_score
            final_score = semantic_score * quality_factor

            scored.append(
                {
                    "id": b["id"],
                    "name": b["name"],
                    "address": b.get("address", ""),
                    "neighborhood": b.get("neighborhood", "Philadelphia"),
                    "postal_code": b.get("postal_code", ""),
                    "latitude": b.get("latitude"),
                    "longitude": b.get("longitude"),
                    "is_open": b.get("is_open", 1),
                    "distance_miles": round(distance_miles, 2) if distance_miles is not None else None,
                    "final_score": round(final_score, 4),
                    "semantic_score": round(semantic_score, 4),
                    "base_sim": round(base_sim, 4),
                    "vibe_score": round(v_score, 4),
                    "food_score": round(f_score, 4),
                    "aspect_score": round(aspect_score, 4),
                    "attr_bonus": round(attr_bonus, 4),
                    "stars": b["stars"],
                    "bayesian_stars": b["bayesian_stars"],
                    "quality_score": round(quality_score, 4),
                    "quality_factor": round(quality_factor, 4),
                    "review_count": b["review_count"],
                    "price": b["price"],
                    "categories": b["categories_str"],
                    "ambience": b["ambience"],
                    "best_vibe_snippet": best_vibe_snip,
                    "best_food_snippet": best_food_snip,
                    "corrected_query": analysis["corrected_query"],
                    "vibe_aspect": analysis["vibe_aspect"],
                    "food_aspect": analysis["food_aspect"],
                    "corrections": analysis["corrections"],
                    "expansions_applied": analysis["expansions_applied"],
                    "target_neighborhood": target_neighborhood,
                    "landmark_used": near_landmark,
                }
            )

        scored.sort(key=lambda x: x["final_score"], reverse=True)
        for idx, item in enumerate(scored):
            item["rank"] = idx + 1 if idx < top_k else None
        return analysis, scored

    def recommend(self, query: str, top_k: int = 5, **kwargs: Any) -> List[Dict[str, Any]]:
        """Return top-k recommended restaurants for the given query and filters."""
        _, scored = self._score_candidates(query=query, top_k=top_k, **kwargs)
        return scored[:top_k]

    def explain(self, query: str, top_k: int = 5, **kwargs: Any) -> Dict[str, Any]:
        """Return full query analysis, top-k winners, and scored candidate pool for visualization."""
        t0 = time.perf_counter()
        analysis, scored = self._score_candidates(query=query, top_k=top_k, **kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        w_v = float(kwargs.get("vibe_weight", 0.25))
        w_f = float(kwargs.get("food_weight", 0.75))
        total_w = max(w_v + w_f, 1e-8)

        return {
            "analysis": analysis,
            "params": {
                "top_k": top_k,
                "quality_weight": float(kwargs.get("quality_weight", 0.25)),
                "vibe_weight": round(w_v / total_w, 4),
                "food_weight": round(w_f / total_w, 4),
                "scoring_mode": kwargs.get("scoring_mode", "harmonic"),
                "neighborhood": kwargs.get("neighborhood") or analysis["detected_location"],
                "near_landmark": kwargs.get("near_landmark"),
                "max_distance_miles": kwargs.get("max_distance_miles"),
                "min_stars": float(kwargs.get("min_stars", 0.0)),
                "open_only": bool(kwargs.get("open_only", False)),
                "prior_mean": self.prior_mean,
                "prior_m": self.prior_m,
            },
            "latency_ms": latency_ms,
            "backend": getattr(self.model, "backend_name", "sbert"),
            "results": scored[:top_k],
            "candidates": scored[:100],
        }

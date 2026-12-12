"""Multi-aspect semantic restaurant recommender with Bayesian quality gating and geo-filtering."""

import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.analyzer import SemanticQueryAnalyzer
from src.geo import haversine_miles, resolve_landmark


class RestaurantRecommender:
    """Two-stage semantic retriever fusing atmosphere, cuisine, Bayesian quality, and location."""

    def __init__(
        self,
        businesses: List[Dict[str, Any]],
        profile_embeddings: np.ndarray,
        analyzer: SemanticQueryAnalyzer,
    ):
        self.businesses = businesses
        self.profile_embeddings = profile_embeddings
        self.analyzer = analyzer
        self.model = analyzer.model
        self._snippet_cache: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}

    @classmethod
    def from_index(
        cls, index_path: str = "data/restaurant_semantic_index.pkl", local_files_only: bool = True
    ) -> "RestaurantRecommender":
        """Load a precomputed semantic index and initialize the query analyzer."""
        with open(index_path, "rb") as f:
            data = pickle.load(f)

        model_name = data.get("model_name", "all-MiniLM-L6-v2")
        model = SentenceTransformer(model_name, local_files_only=local_files_only)
        analyzer = SemanticQueryAnalyzer(model, data["corpus_vocab"])
        return cls(data["businesses"], data["profile_embeddings"], analyzer)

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
        """Check metadata and geographic constraints; return (passes, distance_miles)."""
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

    def _ensure_snippet_embeddings(self, candidate_businesses: List[Dict[str, Any]]) -> None:
        """Batch-encode uncached candidate snippets in a single model forward pass."""
        texts_to_encode: List[str] = []
        slices: List[Tuple[str, int, int, int, int, int, int]] = []

        for b in candidate_businesses:
            bid = b["id"]
            if bid in self._snippet_cache:
                continue

            v_snips = b.get("vibe_snippets") or []
            f_snips = (b.get("food_snippets") or []) + (b.get("categories") or [])
            amb = [" ".join(b["ambience"])] if b.get("ambience") else []

            v_start = len(texts_to_encode)
            texts_to_encode.extend(v_snips)
            v_end = len(texts_to_encode)

            f_start = v_end
            texts_to_encode.extend(f_snips)
            f_end = len(texts_to_encode)

            a_start = f_end
            texts_to_encode.extend(amb)
            a_end = len(texts_to_encode)

            slices.append((bid, v_start, v_end, f_start, f_end, a_start, a_end))

        if not texts_to_encode:
            return

        encoded = self.model.encode(
            texts_to_encode, batch_size=256, show_progress_bar=False, normalize_embeddings=True
        )
        for bid, vs, ve, fs, fe, a_s, a_e in slices:
            self._snippet_cache[bid] = (
                encoded[vs:ve] if ve > vs else None,
                encoded[fs:fe] if fe > fs else None,
                encoded[a_s:a_e] if a_e > a_s else None,
            )

    def recommend(
        self,
        query: str,
        top_k: int = 5,
        quality_weight: float = 0.25,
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
        vibe_weight: float = 0.25,
        food_weight: float = 0.75,
    ) -> List[Dict[str, Any]]:
        """Retrieve and rank top-k restaurants matching multi-aspect, quality, and location criteria."""
        corrected_query, vibe_aspect, food_aspect, corrections, query_loc = self.analyzer.decompose(
            query
        )
        target_neighborhood = neighborhood or query_loc
        ref_coords = near_coords or resolve_landmark(near_landmark)

        q_full_text = self.analyzer.expand_query_text(corrected_query)
        q_embs = self.model.encode(
            [q_full_text, vibe_aspect, food_aspect],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        q_full_emb, q_vibe_emb, q_food_emb = q_embs[0], q_embs[1], q_embs[2]

        base_similarities = np.dot(self.profile_embeddings, q_full_emb)
        ranked_indices = np.argsort(base_similarities)[::-1]

        filtered_candidates: List[Tuple[int, Optional[float]]] = []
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
                filtered_candidates.append((int(idx), dist))
                if len(filtered_candidates) >= candidate_pool:
                    break

        if not filtered_candidates:
            return []

        self._ensure_snippet_embeddings([self.businesses[idx] for idx, _ in filtered_candidates])

        results: List[Dict[str, Any]] = []
        for idx, distance_miles in filtered_candidates:
            b = self.businesses[idx]
            v_embs, f_embs, amb_emb = self._snippet_cache[b["id"]]

            v_score, best_vibe_snip = 0.0, ""
            if v_embs is not None:
                v_sims = np.dot(v_embs, q_vibe_emb)
                best_v = int(np.argmax(v_sims))
                v_score = float(v_sims[best_v])
                best_vibe_snip = b["vibe_snippets"][best_v]

            f_score, best_food_snip = 0.0, ""
            food_snips = b.get("food_snippets") or []
            food_evidence = food_snips + (b.get("categories") or [])
            if f_embs is not None and food_evidence:
                f_sims = np.dot(f_embs, q_food_emb)
                f_score = float(np.max(f_sims))
                if food_snips:
                    best_f_prose = int(np.argmax(f_sims[: len(food_snips)]))
                    best_food_snip = food_snips[best_f_prose]
                else:
                    best_food_snip = food_evidence[int(np.argmax(f_sims))]

            attr_bonus = 0.0
            if amb_emb is not None:
                amb_sim = float(np.dot(amb_emb, q_vibe_emb)[0])
                if amb_sim > 0.35:
                    attr_bonus = 0.06 * amb_sim

            total_w = max(vibe_weight + food_weight, 1e-8)
            w_v = vibe_weight / total_w
            w_f = food_weight / total_w

            base_sim = float(base_similarities[idx])
            if scoring_mode == "holistic":
                semantic_score = base_sim
            elif scoring_mode == "arithmetic":
                aspect_arith = w_v * v_score + w_f * f_score
                semantic_score = 0.35 * base_sim + 0.60 * aspect_arith + attr_bonus
            else:
                v_pos = max(v_score, 0.0)
                f_pos = max(f_score, 0.0)
                if v_pos > 0 and f_pos > 0:
                    aspect_harmonic = (v_pos * f_pos) / (w_v * f_pos + w_f * v_pos)
                else:
                    aspect_harmonic = (w_v * v_pos + w_f * f_pos) * 0.5
                semantic_score = 0.35 * base_sim + 0.60 * aspect_harmonic + attr_bonus

            quality_score = b["quality_score"]
            final_score = semantic_score * ((1.0 - quality_weight) + quality_weight * quality_score)

            results.append(
                {
                    "id": b["id"],
                    "name": b["name"],
                    "address": b.get("address", ""),
                    "neighborhood": b.get("neighborhood", "Philadelphia"),
                    "postal_code": b.get("postal_code", ""),
                    "latitude": b.get("latitude"),
                    "longitude": b.get("longitude"),
                    "is_open": b.get("is_open", 1),
                    "distance_miles": distance_miles,
                    "final_score": final_score,
                    "semantic_score": semantic_score,
                    "base_sim": base_sim,
                    "vibe_score": v_score,
                    "food_score": f_score,
                    "stars": b["stars"],
                    "bayesian_stars": b["bayesian_stars"],
                    "quality_score": quality_score,
                    "review_count": b["review_count"],
                    "price": b["price"],
                    "categories": b["categories_str"],
                    "ambience": b["ambience"],
                    "best_vibe_snippet": best_vibe_snip,
                    "best_food_snippet": best_food_snip,
                    "corrected_query": corrected_query,
                    "vibe_aspect": vibe_aspect,
                    "food_aspect": food_aspect,
                    "corrections": corrections,
                    "target_neighborhood": target_neighborhood,
                    "landmark_used": near_landmark,
                }
            )

        results.sort(key=lambda x: x["final_score"], reverse=True)
        return results[:top_k]

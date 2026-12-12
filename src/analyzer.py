"""Zero-shot semantic query analyzer with typo recovery and location extraction."""

import re
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.geo import NEIGHBORHOOD_ALIASES

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

STOP_WORDS: Set[str] = {
    "a", "an", "the", "that", "with", "for", "in", "and", "or", "of", "at", "to",
    "serves", "serving", "has", "having", "spot", "place", "restaurant", "bar",
    "joint", "food", "want", "looking", "some", "good", "great", "best",
}

CORE_DINING_VOCAB: Set[str] = {
    "dimly", "lit", "lighting", "lights", "dark", "moody", "candle", "candles",
    "candlelit", "romantic", "intimate", "cozy", "warm", "chill", "relaxed", "vibe",
    "vibes", "ambience", "atmosphere", "decor", "aesthetic", "speakeasy", "loud",
    "quiet", "peaceful", "study", "work", "outdoor", "patio", "rooftop", "scenic",
    "view", "lively", "buzzing", "energetic", "fancy", "upscale", "classy", "divey",
    "casual", "rustic", "modern", "music", "jazz", "spacious", "seating", "sultry",
    "shadowy", "boisterous", "serene", "tranquil", "opulent", "bustling", "quaint",
    "taco", "tacos", "mexican", "burger", "burgers", "pizza", "pasta", "sushi",
    "omakase", "izakaya", "kaiseki", "noodles", "ramen", "pho", "cocktails", "beer",
    "brunch", "coffee", "dessert", "steak", "steaks", "seafood", "bbq", "sandwich",
    "sandwiches", "carnitas", "birria", "margarita", "margaritas", "serves", "serving",
    "served", "dinner", "lunch", "mezcal", "tequila", "tapas", "sliders", "waffles",
    "espresso", "trattoria", "taqueria", "patisserie",
}

VIBE_PROTOTYPE_PROMPTS: List[str] = [
    "The interior lighting is dimly lit, dark, candlelit, warm, and moody, creating an intimate and romantic atmosphere.",
    "The ambiance, style, and decor feel cozy, upscale, classy, fancy, trendy, modern, rustic, or casual divey with comfortable seating.",
    "The noise level and crowd energy are quiet, calm, and peaceful for reading or lively, loud, buzzing, and energetic with music.",
    "This space fits a date night, speakeasy lounge, neighborhood hangout, scenic rooftop, or sunny outdoor patio.",
]

FOOD_PROTOTYPE_PROMPTS: List[str] = [
    "The food, dishes, and menu items taste fresh, flavorful, authentic, and delicious, from tacos, pasta, pizza, and burgers to sushi and steak.",
    "The cuisine and specialty dishes include noodles, ramen, pho, omakase, seafood, sandwiches, desserts, pastries, and brunch plates.",
    "The bar and beverage menu serves craft cocktails, tequila, mezcal, local beer, wine, espresso, and specialty coffee.",
    "Portion sizes, seasoning, cooking quality, sauces, appetizers, and entrees make the meal standout.",
]


def encode_prototype_centroid(model: Any, prompts: List[str]) -> np.ndarray:
    """Average and L2-normalize multiple natural-language prototype prompts into one concept vector."""
    embs = model.encode(prompts, show_progress_bar=False, normalize_embeddings=True)
    centroid = embs.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 0 else centroid


# Domain gloss expansion for culinary loanwords under-associated in compact bi-encoders.
CULINARY_EXPANSIONS: Dict[str, str] = {
    "omakase": "sushi japanese",
    "izakaya": "japanese tapas sushi bar",
    "kaiseki": "japanese tasting menu sushi",
    "birria": "mexican tacos",
    "carnitas": "mexican tacos",
    "taqueria": "mexican tacos",
    "mezcal": "mexican agave cocktails",
    "pho": "vietnamese noodle soup",
    "trattoria": "italian pasta",
    "osteria": "italian wine pasta",
    "patisserie": "french bakery pastries",
    "churrascaria": "brazilian steakhouse",
    "tapas": "spanish small plates",
}


class SemanticQueryAnalyzer:
    """Decomposes free-text queries into location intent, typo-corrected text, and aspects."""

    def __init__(self, model: Any, corpus_vocab: Set[str]):
        self.model = model
        self.core_vocab = CORE_DINING_VOCAB
        self.full_vocab = set(corpus_vocab) | CORE_DINING_VOCAB

        self.vibe_prototype = encode_prototype_centroid(self.model, VIBE_PROTOTYPE_PROMPTS)
        self.food_prototype = encode_prototype_centroid(self.model, FOOD_PROTOTYPE_PROMPTS)

    def extract_location(self, query: str) -> Tuple[str, Optional[str]]:
        """Extract neighborhood alias if mentioned in the query."""
        ql = query.lower()
        matched_neigh = None
        cleaned_query = query
        for alias, formal in NEIGHBORHOOD_ALIASES.items():
            pattern = (
                r"\b(in|near|around|at)\s+" + re.escape(alias) + r"\b|\b" + re.escape(alias) + r"\b"
            )
            if re.search(pattern, ql):
                matched_neigh = formal
                cleaned_query = re.sub(pattern, "", cleaned_query, flags=re.IGNORECASE).strip()
                cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()
                break
        return cleaned_query, matched_neigh

    def correct_typos(self, query: str) -> Tuple[str, List[str], Dict[str, str]]:
        """Recover misspelled culinary and ambiance terms via two-tier edit distance."""
        tokens = re.findall(r"\b\w+\b", query.lower())
        corrected: List[str] = []
        corrections_made: Dict[str, str] = {}

        for token in tokens:
            if token in STOP_WORDS or token in self.full_vocab or len(token) <= 3 or token.isdigit():
                corrected.append(token)
                continue

            match_core = get_close_matches(token, self.core_vocab, n=1, cutoff=0.70)
            if match_core:
                corrected.append(match_core[0])
                corrections_made[token] = match_core[0]
                continue

            match_full = get_close_matches(token, self.full_vocab, n=1, cutoff=0.75)
            if match_full:
                corrected.append(match_full[0])
                corrections_made[token] = match_full[0]
            else:
                corrected.append(token)

        return " ".join(corrected), corrected, corrections_made

    def decompose_detailed(self, query: str) -> Dict[str, Any]:
        """Decompose query and expose per-token affinities, corrections, and culinary expansions."""
        clean_query, detected_location = self.extract_location(query)
        corrected_query, tokens, corrections = self.correct_typos(clean_query)
        content_tokens = [t for t in tokens if t not in STOP_WORDS]

        expansions_applied: Dict[str, str] = {}
        for t in tokens:
            if t in CULINARY_EXPANSIONS:
                expansions_applied[t] = CULINARY_EXPANSIONS[t]

        if not content_tokens:
            return {
                "raw_query": query,
                "cleaned_query": clean_query,
                "detected_location": detected_location,
                "corrected_query": corrected_query,
                "corrections": corrections,
                "expanded_query": self.expand_query_text(corrected_query),
                "expansions_applied": expansions_applied,
                "vibe_aspect": corrected_query,
                "food_aspect": corrected_query,
                "token_scores": [],
            }

        tok_embs = self.model.encode(
            content_tokens, show_progress_bar=False, normalize_embeddings=True
        )
        v_sims = np.dot(tok_embs, self.vibe_prototype)
        f_sims = np.dot(tok_embs, self.food_prototype)

        vibe_words: List[str] = []
        food_words: List[str] = []
        token_scores: List[Dict[str, Any]] = []
        for i, word in enumerate(content_tokens):
            vs = float(v_sims[i])
            fs = float(f_sims[i])
            is_vibe = vs >= fs - 0.02
            is_food = fs > vs - 0.02
            if is_vibe:
                vibe_words.append(word)
            if is_food:
                food_words.append(word)
            if is_vibe and is_food:
                routed = "both"
            elif is_vibe:
                routed = "vibe"
            else:
                routed = "food"
            token_scores.append(
                {
                    "token": word,
                    "vibe_sim": round(vs, 4),
                    "food_sim": round(fs, 4),
                    "routed_to": routed,
                }
            )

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

        return {
            "raw_query": query,
            "cleaned_query": clean_query,
            "detected_location": detected_location,
            "corrected_query": corrected_query,
            "corrections": corrections,
            "expanded_query": self.expand_query_text(corrected_query),
            "expansions_applied": expansions_applied,
            "vibe_aspect": vibe_aspect,
            "food_aspect": food_aspect,
            "token_scores": token_scores,
        }

    def decompose(
        self, query: str
    ) -> Tuple[str, str, str, Dict[str, str], Optional[str]]:
        """Return (corrected_query, vibe_aspect, food_aspect, corrections, detected_location)."""
        details = self.decompose_detailed(query)
        return (
            details["corrected_query"],
            details["vibe_aspect"],
            details["food_aspect"],
            details["corrections"],
            details["detected_location"],
        )

    def expand_query_text(self, corrected_query: str) -> str:
        """Append culinary gloss terms to full query text for Stage 1 retrieval."""
        tokens = corrected_query.split()
        existing = set(tokens)
        extras = []
        for t in tokens:
            for extra in CULINARY_EXPANSIONS.get(t, "").split():
                if extra not in existing:
                    extras.append(extra)
                    existing.add(extra)
        return f"{corrected_query} {' '.join(extras)}".strip() if extras else corrected_query

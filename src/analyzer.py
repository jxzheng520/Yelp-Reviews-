"""Zero-shot semantic query analyzer with typo recovery and location extraction."""

import re
from difflib import get_close_matches
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.geo import NEIGHBORHOOD_ALIASES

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
    "noodles", "ramen", "cocktails", "beer", "brunch", "coffee", "dessert", "steak",
    "steaks", "seafood", "bbq", "sandwich", "sandwiches", "carnitas", "birria",
    "margarita", "margaritas", "serves", "serving", "served", "dinner", "lunch",
    "mezcal", "tequila", "tapas", "sliders", "waffles", "espresso",
}

VIBE_PROTOTYPE_TEXT = (
    "interior ambiance lighting dark dim bright candlelit romantic cozy intimate "
    "loud quiet music patio seating decor atmosphere mood vibe feel space"
)

FOOD_PROTOTYPE_TEXT = (
    "delicious food menu dish cuisine tacos pizza pasta sushi burger steak "
    "drinks cocktails beer wine coffee brunch taste meal flavorful fresh"
)


class SemanticQueryAnalyzer:
    """Decomposes free-text queries into location intent, typo-corrected text, and aspects."""

    def __init__(self, model: SentenceTransformer, corpus_vocab: Set[str]):
        self.model = model
        self.core_vocab = CORE_DINING_VOCAB
        self.full_vocab = set(corpus_vocab) | CORE_DINING_VOCAB

        prototypes = self.model.encode(
            [VIBE_PROTOTYPE_TEXT, FOOD_PROTOTYPE_TEXT],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        self.vibe_prototype = prototypes[0]
        self.food_prototype = prototypes[1]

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

    def decompose(
        self, query: str
    ) -> Tuple[str, str, str, Dict[str, str], Optional[str]]:
        """Return (corrected_query, vibe_aspect, food_aspect, corrections, detected_location)."""
        clean_query, detected_location = self.extract_location(query)
        corrected_query, tokens, corrections = self.correct_typos(clean_query)
        content_tokens = [t for t in tokens if t not in STOP_WORDS]
        if not content_tokens:
            return corrected_query, corrected_query, corrected_query, corrections, detected_location

        tok_embs = self.model.encode(
            content_tokens, show_progress_bar=False, normalize_embeddings=True
        )
        v_sims = np.dot(tok_embs, self.vibe_prototype)
        f_sims = np.dot(tok_embs, self.food_prototype)

        vibe_words = [w for i, w in enumerate(content_tokens) if v_sims[i] >= f_sims[i] - 0.02]
        food_words = [w for i, w in enumerate(content_tokens) if f_sims[i] > v_sims[i] - 0.02]

        vibe_aspect = " ".join(vibe_words) if vibe_words else corrected_query
        food_aspect = " ".join(food_words) if food_words else corrected_query
        return corrected_query, vibe_aspect, food_aspect, corrections, detected_location

"""Re-classify general_snippets into vibe_snippets and food_snippets using multi-sentence prototypes."""

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

from src.analyzer import (
    FOOD_PROTOTYPE_PROMPTS,
    VIBE_PROTOTYPE_PROMPTS,
    encode_prototype_centroid,
)


def refresh_index(index_path: str = "data/restaurant_semantic_index.pkl") -> None:
    with open(index_path, "rb") as f:
        data = pickle.load(f)

    businesses = data["businesses"]
    model_name = data.get("model_name", "all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name, local_files_only=True)

    vibe_proto = encode_prototype_centroid(model, VIBE_PROTOTYPE_PROMPTS)
    food_proto = encode_prototype_centroid(model, FOOD_PROTOTYPE_PROMPTS)

    all_snippets = []
    slices = []
    for b in businesses:
        unique_snips = list(dict.fromkeys(b.get("general_snippets") or []))
        start = len(all_snippets)
        all_snippets.extend(unique_snips)
        slices.append((b, start, len(all_snippets), unique_snips))

    print(f"Encoding {len(all_snippets):,} unique snippets across {len(businesses):,} venues...")
    snip_embs = model.encode(
        all_snippets, batch_size=256, show_progress_bar=False, normalize_embeddings=True
    )
    v_sims_all = np.dot(snip_embs, vibe_proto)
    f_sims_all = np.dot(snip_embs, food_proto)

    for b, start, end, unique_snips in slices:
        if not unique_snips:
            continue
        vs = v_sims_all[start:end]
        fs = f_sims_all[start:end]

        # Contrastive margin prefers pure vibe/food sentences while admitting strong dual-aspect sentences.
        v_rank_scores = vs - 0.35 * fs
        f_rank_scores = fs - 0.35 * vs

        v_candidates = [
            i for i in np.argsort(v_rank_scores)[::-1] if vs[i] >= 0.18 and vs[i] >= fs[i] - 0.08
        ]
        if len(v_candidates) < 3:
            v_candidates = list(np.argsort(v_rank_scores)[::-1][:3])

        f_candidates = [
            i for i in np.argsort(f_rank_scores)[::-1] if fs[i] >= 0.18 and fs[i] >= vs[i] - 0.08
        ]
        if len(f_candidates) < 3:
            f_candidates = list(np.argsort(f_rank_scores)[::-1][:3])

        b["vibe_snippets"] = [unique_snips[i] for i in v_candidates[:8]]
        b["food_snippets"] = [unique_snips[i] for i in f_candidates[:8]]

        amb_desc = ", ".join(b["ambience"]) if b.get("ambience") else "not specified"
        cats_desc = ", ".join(b["categories"][:4])
        top_vibes = " ".join(b["vibe_snippets"][:4])
        top_foods = " ".join(b["food_snippets"][:4])
        b["profile_text"] = (
            f"{b['name']}. Rating: {b['bayesian_stars']} stars. Categories: {cats_desc}. "
            f"Atmosphere: {amb_desc}, Noise: {b.get('noise', 'average')}. "
            f"Reviews: {top_vibes} {top_foods}"
        )

    profiles = [b["profile_text"] for b in businesses]
    print("Re-encoding holistic profile embeddings...")
    data["profile_embeddings"] = model.encode(
        profiles, batch_size=256, show_progress_bar=False, normalize_embeddings=True
    )

    overlap = sum(len(set(b["vibe_snippets"]) & set(b["food_snippets"])) for b in businesses)
    total_v = sum(len(b["vibe_snippets"]) for b in businesses)
    print(
        f"Updated snippets: {total_v:,} vibe, "
        f"{sum(len(b['food_snippets']) for b in businesses):,} food | "
        f"Overlap: {overlap:,} ({overlap / max(total_v, 1):.1%})"
    )

    with open(index_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved updated {index_path}.")


if __name__ == "__main__":
    refresh_index()

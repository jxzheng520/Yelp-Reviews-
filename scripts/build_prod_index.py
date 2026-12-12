"""Build a compact, int8-quantized, deduplicated production index for 1 GB RAM deployment."""

import gzip
import json
import os
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


def quantize_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetrically quantize each row of a normalized float32 matrix to int8 + float16 scale."""
    scales = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True) / 127.0, 1e-8)
    q = np.clip(np.round(mat / scales), -127, 127).astype(np.int8)
    s = scales.squeeze(-1).astype(np.float16)
    return q, s


def build_prod_index(
    src_index_path: str = "data/restaurant_semantic_index.pkl",
    out_vectors_path: str = "data/prod_vectors.npz",
    out_meta_path: str = "data/prod_meta.json.gz",
) -> None:
    os.makedirs(os.path.dirname(out_vectors_path), exist_ok=True)
    with open(src_index_path, "rb") as f:
        data = pickle.load(f)

    businesses = data["businesses"]
    profile_embeddings = np.asarray(data["profile_embeddings"], dtype=np.float32)
    model_name = data.get("model_name", "all-MiniLM-L6-v2")

    texts: List[str] = []
    text_to_id: Dict[str, int] = {}

    def intern(s: str) -> int:
        idx = text_to_id.get(s)
        if idx is None:
            idx = len(texts)
            text_to_id[s] = idx
            texts.append(s)
        return idx

    slim_businesses: List[Dict[str, Any]] = []
    for b in businesses:
        vibe_ids = [intern(s) for s in (b.get("vibe_snippets") or [])]
        food_ids = [intern(s) for s in (b.get("food_snippets") or [])]
        cat_ids = [intern(c) for c in (b.get("categories") or [])]
        amb_list = b.get("ambience") or []
        amb_id = intern(" ".join(amb_list)) if amb_list else None

        slim_businesses.append(
            {
                "id": b["id"],
                "name": b["name"],
                "address": b.get("address", ""),
                "neighborhood": b.get("neighborhood", "Philadelphia"),
                "postal_code": b.get("postal_code", ""),
                "latitude": b.get("latitude"),
                "longitude": b.get("longitude"),
                "is_open": int(b.get("is_open", 1)),
                "stars": float(b["stars"]),
                "bayesian_stars": float(b["bayesian_stars"]),
                "quality_score": float(b["quality_score"]),
                "review_count": int(b["review_count"]),
                "price": b.get("price", ""),
                "categories_str": b.get("categories_str", ""),
                "ambience": amb_list,
                "vibe_ids": vibe_ids,
                "food_ids": food_ids,
                "cat_ids": cat_ids,
                "amb_id": amb_id,
            }
        )

    print(
        f"Encoding {len(texts):,} deduplicated texts across {len(slim_businesses):,} venues "
        f"with {model_name}..."
    )
    model = SentenceTransformer(model_name, local_files_only=True)
    text_embeddings = model.encode(
        texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True
    ).astype(np.float32)

    profile_q, profile_s = quantize_int8(profile_embeddings)
    text_q, text_s = quantize_int8(text_embeddings)

    # Verify quantization fidelity
    deq_prof = profile_q.astype(np.float32) * profile_s[:, None].astype(np.float32)
    qvec = profile_embeddings[0]
    err = np.abs((profile_embeddings @ qvec) - (deq_prof @ qvec))
    print(
        f"Quantization cosine check -> max_err={np.max(err):.6f}, mean_err={np.mean(err):.6f}"
    )

    np.savez_compressed(
        out_vectors_path,
        profile_q=profile_q,
        profile_s=profile_s,
        text_q=text_q,
        text_s=text_s,
    )

    meta_payload = {
        "businesses": slim_businesses,
        "texts": texts,
        "corpus_vocab": sorted(list(data["corpus_vocab"])),
        "bayesian_prior_mean": float(data["bayesian_prior_mean"]),
        "bayesian_prior_m": float(data["bayesian_prior_m"]),
        "model_name": model_name,
    }
    raw_json = json.dumps(meta_payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_meta_path, "wb", compresslevel=6) as f:
        f.write(raw_json)

    vec_mb = os.path.getsize(out_vectors_path) / 1e6
    meta_mb = os.path.getsize(out_meta_path) / 1e6
    print(
        f"Saved {out_vectors_path} ({vec_mb:.2f} MB) + {out_meta_path} ({meta_mb:.2f} MB) "
        f"= {vec_mb + meta_mb:.2f} MB total on disk."
    )


if __name__ == "__main__":
    build_prod_index()

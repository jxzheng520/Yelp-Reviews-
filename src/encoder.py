"""Pluggable lightweight text encoder supporting ONNX Runtime, Hugging Face API, and SBERT."""

import json
import os
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


class TextEncoder:
    """Unified sentence encoder that avoids importing PyTorch when ONNX or API mode is active."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        backend: Optional[str] = None,
        onnx_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ):
        self.model_name = model_name
        requested = (backend or os.environ.get("EMBEDDING_BACKEND") or "auto").strip().lower()
        self.onnx_dir = Path(onnx_dir or os.environ.get("ONNX_MODEL_DIR", "models/all-MiniLM-L6-v2"))
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or ""

        self._session = None
        self._tokenizer = None
        self._sbert_model = None

        self.backend_name = self._resolve_backend(requested)
        self._init_backend()

    def _find_onnx_model_path(self) -> Optional[Path]:
        explicit = os.environ.get("ONNX_MODEL_PATH")
        if explicit and Path(explicit).is_file():
            return Path(explicit)
        for name in ("model_quantized.onnx", "model.onnx"):
            candidate = self.onnx_dir / name
            if candidate.is_file():
                return candidate
        return None

    def _has_onnx_ready(self) -> bool:
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        model_path = self._find_onnx_model_path()
        tok_path = self.onnx_dir / "tokenizer.json"
        return model_path is not None and tok_path.is_file()

    def _resolve_backend(self, requested: str) -> str:
        if requested in {"onnx", "hf_api", "sbert"}:
            return requested
        if requested != "auto":
            raise ValueError(f"Unsupported embedding backend: {requested}")
        if self._has_onnx_ready():
            return "onnx"
        if self.hf_token:
            return "hf_api"
        return "sbert"

    def _init_backend(self) -> None:
        if self.backend_name == "onnx":
            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_path = self._find_onnx_model_path()
            tok_path = self.onnx_dir / "tokenizer.json"
            if model_path is None or not tok_path.is_file():
                raise FileNotFoundError(
                    f"ONNX model or tokenizer.json missing under {self.onnx_dir}"
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._tokenizer.enable_truncation(max_length=128)
            self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        elif self.backend_name == "hf_api":
            if not self.hf_token:
                raise ValueError("HF_TOKEN environment variable is required for hf_api backend.")
        elif self.backend_name == "sbert":
            from sentence_transformers import SentenceTransformer

            try:
                self._sbert_model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._sbert_model = SentenceTransformer(self.model_name, local_files_only=False)

    def _encode_onnx(self, texts: List[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

        input_names = {inp.name for inp in self._session.get_inputs()}
        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = token_type_ids

        outputs = self._session.run(None, feed)
        token_embeddings = outputs[0].astype(np.float32)
        mask_expanded = attention_mask[:, :, None].astype(np.float32)
        summed = np.sum(token_embeddings * mask_expanded, axis=1)
        counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        return summed / counts

    def _encode_hf_api(self, texts: List[str]) -> np.ndarray:
        url = os.environ.get("HF_API_URL", DEFAULT_HF_API_URL)
        payload = json.dumps({"inputs": texts}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.hf_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 3:
            arr = arr.mean(axis=1)
        return arr

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        """Encode texts into a float32 matrix of shape (len(texts), 384)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        if self.backend_name == "onnx":
            chunks = [
                self._encode_onnx(texts[i : i + batch_size])
                for i in range(0, len(texts), batch_size)
            ]
            vecs = np.vstack(chunks).astype(np.float32)
        elif self.backend_name == "hf_api":
            chunks = [
                self._encode_hf_api(texts[i : i + batch_size])
                for i in range(0, len(texts), batch_size)
            ]
            vecs = np.vstack(chunks).astype(np.float32)
        else:
            vecs = self._sbert_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=False,
            )
            vecs = np.asarray(vecs, dtype=np.float32)

        if normalize_embeddings:
            vecs = _l2_normalize(vecs)
        return vecs

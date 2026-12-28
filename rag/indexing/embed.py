from __future__ import annotations

import os

from . import config as C

os.environ.setdefault("HF_HOME", str(C.HF_CACHE))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(C.HF_CACHE / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(C.HF_CACHE / "transformers"))


class Embedder:
    def __init__(self, model_name: str = C.EMBED_MODEL, expected_dim: int | None = C.EMBED_DIM):
        from sentence_transformers import SentenceTransformer
        C.HF_CACHE.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, cache_folder=str(C.HF_CACHE))
        self.dim = self.model.get_sentence_embedding_dimension()
        if expected_dim is not None and self.dim != expected_dim:
            raise ValueError(
                f"EMBED_DIM mismatch: {model_name} is dim {self.dim}, config expects {expected_dim}. "
                "Re-run Layer 2 with a matching EMBED_DIM (store schema is coupled).")

    def encode(self, texts: list[str], batch_size: int = C.EMBED_BATCH, show: bool = False):
        import numpy as np
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=show)
        return vecs.astype(np.float32)

"""
TopicLens Embedder
Converts documents to dense vector representations.

Strategy (auto-detected at init):
  1. sentence-transformers  — best quality, needs torch
  2. TF-IDF + TruncatedSVD  — lightweight fallback, CPU-only, no torch needed
"""

import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


def _try_sbert(model_name: str, device: str):
    """Try to load a SentenceTransformer model. Returns model or None."""
    try:
        from sentence_transformers import SentenceTransformer
        import torch  # noqa — ensure torch is actually usable
        model = SentenceTransformer(model_name, device=device)
        logger.info(f"sentence-transformers loaded: {model_name}")
        return model
    except Exception as e:
        logger.warning(f"sentence-transformers unavailable ({e}). Falling back to TF-IDF+SVD.")
        return None


class Embedder:
    """
    Document embedder with automatic backend selection.

    Backend 1 — SentenceBERT (when torch is available):
        Dense semantic vectors, ~384 dims. Best topic quality.

    Backend 2 — TF-IDF + TruncatedSVD (always available):
        Latent Semantic Analysis style, 128 dims. Fully CPU, no torch.
        Quality is lower but completely functional for topic modeling.
    """

    def __init__(self, config):
        self.config = config
        self._sbert_model = None
        self._tfidf = None
        self._svd = None
        self._backend = None
        self._dim = None
        self._fitted_on = None   # store training docs for SVD backend transform

        self._init_backend()

    # ── INIT ────────────────────────────────────────────────────────────────

    def _init_backend(self):
        model = _try_sbert(self.config.model_name, self.config.device)
        if model is not None:
            self._sbert_model = model
            self._backend = "sbert"
            self._dim = model.get_sentence_embedding_dimension()
        else:
            self._backend = "tfidf_svd"
            self._dim = 128
            logger.info("Using TF-IDF + TruncatedSVD backend (128 dims).")

    # ── PUBLIC API ──────────────────────────────────────────────────────────

    def embed(self, documents: List[str]) -> np.ndarray:
        """
        Embed a list of documents.
        Returns: numpy array of shape (n_docs, embedding_dim)
        """
        if not documents:
            raise ValueError("Cannot embed an empty document list.")
        logger.info(f"Embedding {len(documents)} docs via [{self._backend}]...")

        if self._backend == "sbert":
            return self._embed_sbert(documents)
        return self._embed_tfidf(documents)

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def embedding_dim(self) -> int:
        return self._dim

    # ── BACKENDS ────────────────────────────────────────────────────────────

    def _embed_sbert(self, documents: List[str]) -> np.ndarray:
        embs = self._sbert_model.encode(
            documents,
            batch_size=self.config.batch_size,
            show_progress_bar=True,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        logger.info(f"SBERT embeddings: {embs.shape}")
        return embs

    def _embed_tfidf(self, documents: List[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize

        is_fit_call = self._tfidf is None

        if is_fit_call:
            # Fit phase — build vocab from these docs
            n_features = min(20000, max(1000, len(documents) * 10))
            n_components = min(self._dim, len(documents) - 1, n_features - 1)
            n_components = max(n_components, 10)

            self._tfidf = TfidfVectorizer(
                max_features=n_features,
                sublinear_tf=True,
                min_df=2,
                ngram_range=(1, 2),
                stop_words="english",
            )
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            self._dim = n_components

            tfidf_matrix = self._tfidf.fit_transform(documents)
            embs = self._svd.fit_transform(tfidf_matrix)
        else:
            # Transform phase — use fitted vocab
            tfidf_matrix = self._tfidf.transform(documents)
            embs = self._svd.transform(tfidf_matrix)

        # L2-normalize
        embs = normalize(embs, norm="l2")
        logger.info(f"TF-IDF+SVD embeddings: {embs.shape}")
        return embs.astype(np.float32)

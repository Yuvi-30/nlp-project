"""
TopicLens - Main Topic Model
Orchestrates the full pipeline: embed → reduce → cluster → represent.
"""

import numpy as np
import json
import os
import pickle
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import asdict
import logging

from backend.config import TopicModelConfig, DEFAULT_CONFIG
from backend.core.embedder import Embedder
from backend.core.reducer import Reducer
from backend.core.clusterer import Clusterer
from backend.core.vectorizer import CTFIDFVectorizer
from backend.core.representer import MMRRepresenter
from backend.utils.preprocessing import TextPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


class TopicModel:
    """
    TopicLens main model.

    Pipeline:
        1. Preprocess documents
        2. Embed with sentence-transformers
        3. Reduce dimensions with UMAP
        4. Cluster with HDBSCAN
        5. Represent topics with c-TF-IDF + MMR

    Usage:
        model = TopicModel()
        topics, probs = model.fit(documents)
        topic_info = model.get_topic_info()
        topic, prob = model.transform("new document text")
    """

    def __init__(self, config: TopicModelConfig = None):
        self.config = config or DEFAULT_CONFIG
        self._is_fitted = False

        # State
        self._documents: List[str] = []
        self._cleaned_documents: List[str] = []
        self._embeddings: Optional[np.ndarray] = None
        self._reduced_cluster: Optional[np.ndarray] = None
        self._reduced_2d: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._probs: Optional[np.ndarray] = None
        self._topic_words: Dict[int, List[Tuple[str, float]]] = {}
        self._topic_sizes: Dict[int, int] = {}
        self._topic_labels: Dict[int, str] = {}

        # Components
        self._preprocessor = TextPreprocessor()
        self._embedder = Embedder(self.config.embedder)
        self._reducer = Reducer(self.config.reducer)
        self._clusterer = Clusterer(self.config.clusterer)
        self._vectorizer = CTFIDFVectorizer(self.config.vectorizer)
        self._representer = MMRRepresenter(self.config.representer)

    # ──────────────────────────────────────────────
    # TRAINING
    # ──────────────────────────────────────────────

    def fit(self, documents: List[str]) -> Tuple[np.ndarray, np.ndarray]:

        logger.info(f"Starting TopicLens fit on {len(documents)} documents...")

        # 1. Preprocess
        self._documents = documents
        self._cleaned_documents = self._preprocessor.process(documents)

        # 2. Embed
        self._embeddings = self._embedder.embed(self._cleaned_documents)

        # 3. Reduce
        self._reduced_cluster, self._reduced_2d = self._reducer.fit_transform(self._embeddings)

        # 4. Cluster
        self._labels, self._probs = self._clusterer.fit_predict(self._reduced_cluster)

        # 5. Compute topic sizes
        self._compute_topic_sizes()

        # 6. Optional: reduce to N topics
        if self.config.nr_topics is not None:
            self._reduce_topics(self.config.nr_topics)

        # 7. c-TF-IDF representation
        raw_topic_words, _ = self._vectorizer.fit_transform(
            self._cleaned_documents, self._labels
        )

        # 8. MMR diversification
        self._topic_words = self._representer.process_all_topics(raw_topic_words)

        # 9. Generate topic labels
        self._topic_labels = {
            tid: self._vectorizer.get_topic_label(words)
            for tid, words in self._topic_words.items()
        }

        self._is_fitted = True
        n_topics = len([l for l in np.unique(self._labels) if l != -1])
        logger.info(f"TopicLens fit complete. Found {n_topics} topics.")

        return self._labels, self._probs

    def _compute_topic_sizes(self):
        """Count documents per topic."""
        self._topic_sizes = {}
        for label in self._labels:
            if label != -1:
                self._topic_sizes[int(label)] = self._topic_sizes.get(int(label), 0) + 1

    def _reduce_topics(self, nr_topics: int):
        """
        Merge smallest topics until we have nr_topics total.
        Uses cosine similarity of topic centroids to decide merges.
        """
        current_n = len(self._topic_sizes)
        if current_n <= nr_topics:
            logger.info(f"Already have {current_n} topics, no merging needed.")
            return

        logger.info(f"Reducing from {current_n} to {nr_topics} topics...")

        while len(self._topic_sizes) > nr_topics:
            # Find smallest topic
            smallest = min(self._topic_sizes, key=self._topic_sizes.get)
            # Find its nearest neighbor by centroid similarity
            centroids = self._get_topic_centroids()
            target = self._find_nearest_topic(smallest, centroids)
            # Merge
            self._merge_topics(smallest, target)

        logger.info(f"Topic reduction complete: {len(self._topic_sizes)} topics.")

    def _get_topic_centroids(self) -> Dict[int, np.ndarray]:
        """Compute mean embedding for each topic."""
        centroids = {}
        for tid in self._topic_sizes:
            mask = self._labels == tid
            centroids[tid] = self._embeddings[mask].mean(axis=0)
        return centroids

    def _find_nearest_topic(self, topic_id: int, centroids: Dict[int, np.ndarray]) -> int:
        """Find the topic most similar to topic_id (by centroid cosine sim)."""
        src = centroids[topic_id]
        best_sim = -np.inf
        best_tid = None
        for tid, centroid in centroids.items():
            if tid == topic_id:
                continue
            sim = np.dot(src, centroid) / (np.linalg.norm(src) * np.linalg.norm(centroid) + 1e-9)
            if sim > best_sim:
                best_sim = sim
                best_tid = tid
        return best_tid

    def _merge_topics(self, from_id: int, to_id: int):
        """Merge from_id into to_id."""
        self._labels[self._labels == from_id] = to_id
        self._topic_sizes[to_id] += self._topic_sizes.pop(from_id)
        logger.debug(f"Merged topic {from_id} → {to_id}")

    # ──────────────────────────────────────────────
    # INFERENCE
    # ──────────────────────────────────────────────

    def transform(self, documents: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign topics to new documents.

        Returns:
            labels: topic per document
            probs: confidence per document
        """
        self._check_fitted()

        cleaned = self._preprocessor.process(documents)
        embeddings = self._embedder.embed(cleaned)
        reduced_cluster, _ = self._reducer.transform(embeddings)
        labels, probs = self._clusterer.approximate_predict(reduced_cluster)

        return labels, probs

    def transform_single(self, text: str) -> Dict[str, Any]:
        """
        Transform a single document and return a rich result dict.
        """
        self._check_fitted()

        labels, probs = self.transform([text])
        topic_id = int(labels[0])
        prob = float(probs[0])

        result = {
            "topic_id": topic_id,
            "probability": prob,
            "topic_label": self._topic_labels.get(topic_id, "Outlier"),
            "top_words": self._topic_words.get(topic_id, []),
            "topic_size": self._topic_sizes.get(topic_id, 0),
        }
        return result

    # ──────────────────────────────────────────────
    # INSPECTION
    # ──────────────────────────────────────────────

    def get_topic_info(self) -> List[Dict[str, Any]]:
        """Return a summary of all topics, sorted by size."""
        self._check_fitted()

        topics = []
        for topic_id, size in sorted(self._topic_sizes.items(), key=lambda x: -x[1]):
            topics.append({
                "topic_id": topic_id,
                "label": self._topic_labels.get(topic_id, f"Topic {topic_id}"),
                "size": size,
                "words": self._topic_words.get(topic_id, []),
                "top_words_str": ", ".join(w for w, _ in self._topic_words.get(topic_id, [])[:5]),
            })

        # Add outlier info
        n_outliers = int((self._labels == -1).sum())
        if n_outliers > 0:
            topics.append({
                "topic_id": -1,
                "label": "Outliers",
                "size": n_outliers,
                "words": [],
                "top_words_str": "—",
            })

        return topics

    def get_topic(self, topic_id: int) -> List[Tuple[str, float]]:
        """Get words and scores for a specific topic."""
        self._check_fitted()
        return self._topic_words.get(topic_id, [])

    def get_document_info(self) -> List[Dict[str, Any]]:
        """Return per-document topic assignments."""
        self._check_fitted()
        results = []
        for i, (doc, label, prob) in enumerate(
            zip(self._documents, self._labels, self._probs)
        ):
            results.append({
                "doc_id": i,
                "document": doc[:200],
                "topic_id": int(label),
                "topic_label": self._topic_labels.get(int(label), "Outlier"),
                "probability": float(prob),
                "x": float(self._reduced_2d[i, 0]),
                "y": float(self._reduced_2d[i, 1]),
            })
        return results

    def get_visualization_data(self) -> Dict[str, Any]:
        """Return all data needed for frontend 2D scatter plot."""
        self._check_fitted()

        doc_info = self.get_document_info()
        topic_info = self.get_topic_info()

        # Color map
        unique_topics = sorted(set(d["topic_id"] for d in doc_info if d["topic_id"] != -1))

        return {
            "documents": doc_info,
            "topics": topic_info,
            "n_topics": len(unique_topics),
            "n_outliers": int((self._labels == -1).sum()),
            "n_documents": len(self._documents),
        }

    # ──────────────────────────────────────────────
    # SERIALIZATION
    # ──────────────────────────────────────────────

    def save(self, path: str):
        """Save the fitted model to disk."""
        self._check_fitted()
        os.makedirs(path, exist_ok=True)

        # Save numpy arrays
        np.save(os.path.join(path, "embeddings.npy"), self._embeddings)
        np.save(os.path.join(path, "reduced_cluster.npy"), self._reduced_cluster)
        np.save(os.path.join(path, "reduced_2d.npy"), self._reduced_2d)
        np.save(os.path.join(path, "labels.npy"), self._labels)
        np.save(os.path.join(path, "probs.npy"), self._probs)

        # Save model components
        with open(os.path.join(path, "reducer.pkl"), "wb") as f:
            pickle.dump(self._reducer, f)
        with open(os.path.join(path, "clusterer.pkl"), "wb") as f:
            pickle.dump(self._clusterer, f)

        # Save metadata
        meta = {
            "topic_words": {str(k): v for k, v in self._topic_words.items()},
            "topic_sizes": {str(k): v for k, v in self._topic_sizes.items()},
            "topic_labels": {str(k): v for k, v in self._topic_labels.items()},
            "documents": self._documents,
            "cleaned_documents": self._cleaned_documents,
        }
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)

        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        """Load a saved model from disk."""
        self._embeddings = np.load(os.path.join(path, "embeddings.npy"))
        self._reduced_cluster = np.load(os.path.join(path, "reduced_cluster.npy"))
        self._reduced_2d = np.load(os.path.join(path, "reduced_2d.npy"))
        self._labels = np.load(os.path.join(path, "labels.npy"))
        self._probs = np.load(os.path.join(path, "probs.npy"))

        with open(os.path.join(path, "reducer.pkl"), "rb") as f:
            self._reducer = pickle.load(f)
        with open(os.path.join(path, "clusterer.pkl"), "rb") as f:
            self._clusterer = pickle.load(f)

        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)

        self._topic_words = {int(k): v for k, v in meta["topic_words"].items()}
        self._topic_sizes = {int(k): v for k, v in meta["topic_sizes"].items()}
        self._topic_labels = {int(k): v for k, v in meta["topic_labels"].items()}
        self._documents = meta["documents"]
        self._cleaned_documents = meta["cleaned_documents"]
        self._is_fitted = True

        logger.info(f"Model loaded from {path}")

    # ──────────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────────

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

    def __repr__(self):
        if not self._is_fitted:
            return "TopicModel(not fitted)"
        n = len([l for l in np.unique(self._labels) if l != -1])
        return f"TopicModel(topics={n}, docs={len(self._documents)})"

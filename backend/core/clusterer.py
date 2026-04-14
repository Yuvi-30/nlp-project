"""
TopicLens Clusterer
HDBSCAN clustering to find dense topic clusters.
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class Clusterer:
    """
    HDBSCAN-based clustering.
    Documents that don't belong to any cluster are assigned label -1 (outliers).
    """

    def __init__(self, config):
        self.config = config
        self._model = None
        self._training_embeddings = None  # Store for fallback prediction
        self._training_labels = None      # Store for fallback prediction

    def _build_hdbscan(self):
        try:
            import hdbscan
        except ImportError:
            raise ImportError("hdbscan is required. Run: pip install hdbscan")

        return hdbscan.HDBSCAN(
            min_cluster_size=self.config.min_cluster_size,
            min_samples=self.config.min_samples,
            metric=self.config.metric,
            cluster_selection_method=self.config.cluster_selection_method,
            prediction_data=self.config.prediction_data,
        )

    def fit_predict(self, reduced_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit HDBSCAN and return:
          - labels: cluster assignment per document (-1 = outlier)
          - probabilities: soft cluster membership probability
        """
        logger.info(f"Clustering {reduced_embeddings.shape[0]} documents...")

        self._model = self._build_hdbscan()
        self._model.fit(reduced_embeddings)
        
        # Store training data for fallback prediction
        self._training_embeddings = reduced_embeddings
        self._training_labels = self._model.labels_

        labels = self._model.labels_
        probabilities = self._model.probabilities_

        n_topics = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = (labels == -1).sum()

        logger.info(f"Found {n_topics} topics, {n_outliers} outliers.")
        return labels, probabilities

    def approximate_predict(self, reduced_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict cluster for new (unseen) documents."""
        if self._model is None:
            raise RuntimeError("Clusterer not fitted. Call fit_predict first.")

        try:
            import hdbscan
            labels, strengths = hdbscan.approximate_predict(self._model, reduced_embeddings)
        except Exception as e:
            logger.warning(f"Approximate predict failed: {e}. Falling back to nearest centroid.")
            labels, strengths = self._nearest_centroid_predict(reduced_embeddings)

        return labels, strengths

    def _nearest_centroid_predict(self, reduced_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback: assign to nearest cluster centroid from training data."""
        if self._training_embeddings is None or self._training_labels is None:
            raise RuntimeError("No fitted training data available.")

        unique_labels = [l for l in np.unique(self._training_labels) if l != -1]
        
        if len(unique_labels) == 0:
            # No valid clusters found in training
            logger.warning("No valid topics found. Assigning all to topic 0.")
            return np.zeros(len(reduced_embeddings), dtype=int), np.ones(len(reduced_embeddings))

        # Compute centroids from training data
        centroids = np.array([
            self._training_embeddings[self._training_labels == l].mean(axis=0)
            for l in unique_labels
        ])

        predictions = []
        strengths = []
        for emb in reduced_embeddings:
            distances = np.linalg.norm(centroids - emb, axis=1)
            best_idx = np.argmin(distances)
            predictions.append(unique_labels[best_idx])
            # Strength inversely proportional to distance
            strength = 1.0 / (1.0 + distances[best_idx])
            strengths.append(strength)

        return np.array(predictions), np.array(strengths)

    @property
    def fitted_labels(self):
        if self._model is None:
            return None
        return self._model.labels_

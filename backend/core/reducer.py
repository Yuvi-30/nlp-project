"""
TopicLens Reducer
Dimensionality reduction using UMAP for both clustering and visualization.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class Reducer:
    """
    UMAP-based dimensionality reduction.
    Maintains two separate UMAP models:
      - High-dim (5D) for clustering (preserves local structure)
      - Low-dim (2D) for visualization
    """

    def __init__(self, config):
        self.config = config
        self._umap_cluster = None
        self._umap_2d = None

    def _build_umap(self, n_components: int):
        try:
            import umap
        except ImportError:
            raise ImportError("umap-learn is required. Run: pip install umap-learn")

        return umap.UMAP(
            n_components=n_components,
            n_neighbors=self.config.n_neighbors,
            min_dist=self.config.min_dist,
            metric=self.config.metric,
            random_state=self.config.random_state,
            low_memory=False,
        )

    def fit_transform(self, embeddings: np.ndarray):
        """
        Fit UMAP models and return:
          - reduced_cluster: shape (n, n_components) for clustering
          - reduced_2d: shape (n, 2) for visualization
        """
        logger.info(f"Reducing {embeddings.shape} embeddings...")

        self._umap_cluster = self._build_umap(self.config.n_components)
        reduced_cluster = self._umap_cluster.fit_transform(embeddings)
        logger.info(f"Cluster reduction done: {reduced_cluster.shape}")

        self._umap_2d = self._build_umap(self.config.n_components_2d)
        reduced_2d = self._umap_2d.fit_transform(embeddings)
        logger.info(f"2D reduction done: {reduced_2d.shape}")

        return reduced_cluster, reduced_2d

    def transform(self, embeddings: np.ndarray):
        """Transform new embeddings using fitted UMAP models."""
        if self._umap_cluster is None:
            raise RuntimeError("Reducer has not been fitted. Call fit_transform first.")

        reduced_cluster = self._umap_cluster.transform(embeddings)
        reduced_2d = self._umap_2d.transform(embeddings)
        return reduced_cluster, reduced_2d

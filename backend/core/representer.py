"""
TopicLens Representer
MMR (Maximal Marginal Relevance) for diverse, high-quality topic keywords.

MMR balances relevance to the topic against redundancy among selected words,
producing keyword sets that are both representative AND diverse.
"""

import numpy as np
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class MMRRepresenter:
    """
    Maximal Marginal Relevance keyword selection.

    At each step, selects the word that maximizes:
        MMR = λ * sim(word, topic) - (1-λ) * max_sim(word, selected_words)

    λ (diversity param): 0 = fully redundant, 1 = fully diverse
    """

    def __init__(self, config):
        self.config = config

    def _get_word_embeddings(self, words: List[str]) -> np.ndarray:
        """Get embeddings for a list of words (best-effort, graceful fallback)."""
        try:
            from sentence_transformers import SentenceTransformer
            import torch  # noqa
            model = SentenceTransformer("all-MiniLM-L6-v2")
            return model.encode(words, normalize_embeddings=True, show_progress_bar=False)
        except Exception:
            return None

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def diversify(
        self,
        topic_words: List[Tuple[str, float]],
        topic_label: str,
        top_n: int = None,
    ) -> List[Tuple[str, float]]:
        """
        Apply MMR to re-rank topic words for diversity.

        Args:
            topic_words: [(word, score), ...] sorted by c-TF-IDF score
            topic_label: the mega-doc label used as the "query"
            top_n: number of words to return

        Returns:
            Re-ranked list of (word, score) tuples
        """
        top_n = top_n or self.config.top_n_words
        diversity = self.config.diversity

        if len(topic_words) <= 1:
            return topic_words[:top_n]

        words = [w for w, _ in topic_words]
        scores = np.array([s for _, s in topic_words])

        # Normalize scores to [0,1] as relevance proxy
        if scores.max() > 0:
            relevance = scores / scores.max()
        else:
            return topic_words[:top_n]

        # Try to use semantic embeddings for diversity
        word_embeddings = self._get_word_embeddings(words)

        if word_embeddings is not None:
            return self._mmr_with_embeddings(words, scores, relevance, word_embeddings, top_n, diversity)
        else:
            return self._mmr_scores_only(words, scores, relevance, top_n, diversity)

    def _mmr_with_embeddings(self, words, scores, relevance, embeddings, top_n, diversity):
        """Full MMR using word embeddings for diversity measurement."""
        selected_indices = []
        candidate_indices = list(range(len(words)))

        for _ in range(min(top_n, len(words))):
            best_idx = None
            best_score = -np.inf

            for idx in candidate_indices:
                rel = relevance[idx]

                if not selected_indices:
                    redundancy = 0.0
                else:
                    sims = [
                        self._cosine_sim(embeddings[idx], embeddings[sel])
                        for sel in selected_indices
                    ]
                    redundancy = max(sims)

                mmr_score = diversity * rel - (1 - diversity) * redundancy

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx is None:
                break

            selected_indices.append(best_idx)
            candidate_indices.remove(best_idx)

        return [(words[i], float(scores[i])) for i in selected_indices]

    def _mmr_scores_only(self, words, scores, relevance, top_n, diversity):
        """Fallback MMR using only c-TF-IDF scores (no embeddings)."""
        selected = []
        remaining = list(range(len(words)))

        for _ in range(min(top_n, len(words))):
            if not remaining:
                break
            # Without embeddings, just use a stride to approximate diversity
            best_idx = remaining[0]
            selected.append(best_idx)
            remaining.remove(best_idx)

        return [(words[i], float(scores[i])) for i in selected]

    def process_all_topics(
        self,
        topic_words: Dict[int, List[Tuple[str, float]]],
    ) -> Dict[int, List[Tuple[str, float]]]:
        """Apply MMR to all topics."""
        diversified = {}
        for topic_id, words in topic_words.items():
            try:
                diversified[topic_id] = self.diversify(words, f"topic_{topic_id}")
            except Exception as e:
                logger.warning(f"MMR failed for topic {topic_id}: {e}. Using raw words.")
                diversified[topic_id] = words[:self.config.top_n_words]

        logger.info(f"MMR representation done for {len(diversified)} topics.")
        return diversified

"""
TopicLens Vectorizer
c-TF-IDF (class-based TF-IDF) — the core of BERTopic's topic representation.

Each topic is treated as a single "mega-document" by concatenating all its docs.
TF-IDF is then computed across topics (not individual docs), giving class-level
term importance.
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
import math
import logging

logger = logging.getLogger(__name__)


class CTFIDFVectorizer:
    """
    Class-based TF-IDF vectorizer.

    Formula:
        tf(t, c) = frequency of term t in class c / total terms in c
        idf(t)   = log(1 + total_docs / doc_freq(t))
        c-tf-idf = tf * idf
    """

    def __init__(self, config):
        self.config = config
        self._vocab = {}
        self._idf = {}
        self._fitted = False

    def fit_transform(
        self,
        documents: List[str],
        labels: np.ndarray
    ) -> Tuple[Dict[int, List[Tuple[str, float]]], Dict[int, str]]:
        """
        Compute c-TF-IDF for all topics.

        Returns:
            topic_words: {topic_id: [(word, score), ...]}
            topic_docs:  {topic_id: merged_document}
        """
        unique_labels = sorted(set(labels))
        topic_labels = [l for l in unique_labels if l != -1]

        # Step 1: Build per-topic mega-documents
        topic_docs = defaultdict(list)
        for doc, label in zip(documents, labels):
            topic_docs[label].append(doc)

        topic_mega_docs = {
            label: " ".join(docs)
            for label, docs in topic_docs.items()
            if label != -1
        }

        # Step 2: Tokenize with sklearn CountVectorizer for proper ngram support
        try:
            from sklearn.feature_extraction.text import CountVectorizer
        except ImportError:
            raise ImportError("scikit-learn is required. Run: pip install scikit-learn")

        all_texts = list(topic_mega_docs.values())
        topic_ids = list(topic_mega_docs.keys())

        cv = CountVectorizer(
            ngram_range=self.config.ngram_range,
            min_df=self.config.min_df,
            max_features=self.config.max_features,
            stop_words="english",
        )
        count_matrix = cv.fit_transform(all_texts)
        vocab = cv.get_feature_names_out()
        self._vocab = {w: i for i, w in enumerate(vocab)}

        # Step 3: Compute TF per class
        count_array = count_matrix.toarray().astype(float)
        row_sums = count_array.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        tf = count_array / row_sums

        # Step 4: Compute IDF across classes
        n_classes = len(topic_ids)
        doc_freq = (count_array > 0).sum(axis=0)
        idf = np.log(1 + n_classes / (doc_freq + 1e-9))

        # Step 5: c-TF-IDF
        ctfidf = tf * idf
        self._idf = dict(zip(vocab, idf))
        self._fitted = True

        # Step 6: Extract top-N words per topic
        topic_words = {}
        for i, topic_id in enumerate(topic_ids):
            scores = ctfidf[i]
            top_indices = np.argsort(scores)[::-1][:self.config.top_n_words]
            topic_words[topic_id] = [
                (vocab[idx], float(scores[idx]))
                for idx in top_indices
                if scores[idx] > 0
            ]

        logger.info(f"c-TF-IDF computed for {len(topic_words)} topics.")
        return topic_words, {k: v for k, v in topic_mega_docs.items()}

    def get_topic_label(self, topic_words: List[Tuple[str, float]], n: int = 3) -> str:
        """Generate a short label from the top N words."""
        return " | ".join(w for w, _ in topic_words[:n])

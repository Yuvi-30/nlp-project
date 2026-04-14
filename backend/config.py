"""
TopicLens Configuration
Central config for all pipeline parameters.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EmbedderConfig:
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    device: str = "cpu"  # or "cuda"
    normalize_embeddings: bool = True


@dataclass
class ReducerConfig:
    n_components: int = 5          # dims for clustering
    n_components_2d: int = 2       # dims for visualization
    n_neighbors: int = 15
    min_dist: float = 0.0
    metric: str = "cosine"
    random_state: int = 42


@dataclass
class ClustererConfig:
    min_cluster_size: int = 3  # Lowered from 5 to prevent over-classifying as outliers
    min_samples: int = 2       # Lowered from 3 for more flexible clustering
    metric: str = "euclidean"
    cluster_selection_method: str = "eom"
    prediction_data: bool = True


@dataclass
class VectorizerConfig:
    ngram_range: tuple = (1, 2)
    min_df: int = 2
    max_features: int = 10000
    top_n_words: int = 10


@dataclass
class RepresenterConfig:
    top_n_words: int = 10
    diversity: float = 0.3          # MMR diversity (0=redundant, 1=diverse)


@dataclass
class TopicModelConfig:
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    reducer: ReducerConfig = field(default_factory=ReducerConfig)
    clusterer: ClustererConfig = field(default_factory=ClustererConfig)
    vectorizer: VectorizerConfig = field(default_factory=VectorizerConfig)
    representer: RepresenterConfig = field(default_factory=RepresenterConfig)
    min_topic_size: int = 5
    nr_topics: Optional[int] = None   # auto-reduce to N topics if set
    calculate_probabilities: bool = True
    verbose: bool = True


# Default global config
DEFAULT_CONFIG = TopicModelConfig()

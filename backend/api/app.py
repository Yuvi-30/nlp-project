"""
TopicLens API
FastAPI server exposing the topic model pipeline.
"""

import os
import sys
import logging
from typing import List, Optional, Any, Dict
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.core.topic_model import TopicModel
from backend.config import TopicModelConfig, DEFAULT_CONFIG

logger = logging.getLogger(__name__)

model: Optional[TopicModel] = None
training_status = {"status": "idle", "message": "", "progress": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = TopicModel(DEFAULT_CONFIG)
    logger.info("TopicLens API started.")
    yield


app = FastAPI(title="TopicLens API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = os.path.join(os.path.dirname(__file__), "../../frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


# ── Request Models ──────────────────────────────────────────

class FitRequest(BaseModel):
    documents: List[str]
    nr_topics: Optional[int] = None
    min_topic_size: int = 5

class TransformRequest(BaseModel):
    text: str

class TransformBatchRequest(BaseModel):
    documents: List[str]

class DatasetRequest(BaseModel):
    dataset: str = "20newsgroups"
    subset: Optional[str] = "all"
    n_samples: int = 500
    nr_topics: Optional[int] = None
    min_topic_size: int = 5
    custom_documents: Optional[List[str]] = None


# ── Config builder ──────────────────────────────────────────

def _build_config(n_docs: int, nr_topics: Optional[int], min_topic_size: int) -> TopicModelConfig:
    """Auto-tune UMAP + HDBSCAN based on corpus size to prevent everything becoming outliers."""
    config = TopicModelConfig()
    config.reducer.n_neighbors = max(5, min(15, n_docs // 20))
    config.clusterer.min_cluster_size = max(3, min(min_topic_size, n_docs // 30))
    config.clusterer.min_samples = max(2, config.clusterer.min_cluster_size // 2)
    if nr_topics:
        config.nr_topics = nr_topics
    return config


# ── Routes ──────────────────────────────────────────────────

@app.get("/")
def root():
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "TopicLens API running. Visit /docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_fitted": model._is_fitted if model else False}


@app.get("/status")
def get_status():
    return training_status


@app.post("/fit")
async def fit(request: FitRequest, background_tasks: BackgroundTasks):
    global model, training_status

    if len(request.documents) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 documents.")

    training_status = {"status": "training", "message": "Starting...", "progress": 10}
    config = _build_config(len(request.documents), request.nr_topics, request.min_topic_size)
    model = TopicModel(config)

    def train():
        global training_status
        try:
            training_status = {"status": "training", "message": "Embedding documents...", "progress": 20}
            model.fit(request.documents)
            training_status = {"status": "done", "message": f"Found {len(model._topic_sizes)} topics.", "progress": 100}
        except Exception as e:
            training_status = {"status": "error", "message": str(e), "progress": 0}
            logger.error(f"Training failed: {e}", exc_info=True)

    background_tasks.add_task(train)
    return {"message": "Training started.", "n_documents": len(request.documents)}


@app.post("/fit/dataset")
async def fit_dataset(request: DatasetRequest, background_tasks: BackgroundTasks):
    global model, training_status

    documents = _load_dataset(request.dataset, request.n_samples, request.subset, request.custom_documents)
    if not documents:
        raise HTTPException(status_code=400, detail="Failed to load dataset.")

    training_status = {"status": "training", "message": f"Loaded {len(documents)} docs. Starting...", "progress": 5}
    config = _build_config(len(documents), request.nr_topics, request.min_topic_size)
    model = TopicModel(config)

    def train():
        global training_status
        try:
            training_status = {"status": "training", "message": "Embedding documents...", "progress": 20}
            model.fit(documents)
            training_status = {"status": "done", "message": f"Done! Found {len(model._topic_sizes)} topics from {len(documents)} docs.", "progress": 100}
        except Exception as e:
            training_status = {"status": "error", "message": str(e), "progress": 0}
            logger.error(f"Training failed: {e}", exc_info=True)

    background_tasks.add_task(train)
    return {"message": f"Training on '{request.dataset}'.", "n_documents": len(documents)}


@app.post("/transform")
def transform(request: TransformRequest):
    _check_fitted()
    try:
        return model.transform_single(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transform/batch")
def transform_batch(request: TransformBatchRequest):
    _check_fitted()
    try:
        labels, probs = model.transform(request.documents)
        return {"results": [
            {"document": doc[:200], "topic_id": int(label),
             "topic_label": model._topic_labels.get(int(label), "Outlier"), "probability": float(prob)}
            for doc, label, prob in zip(request.documents, labels, probs)
        ]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/topics")
def get_topics():
    _check_fitted()
    return {"topics": model.get_topic_info()}


@app.get("/topics/{topic_id}")
def get_topic(topic_id: int):
    _check_fitted()
    words = model.get_topic(topic_id)
    if not words and topic_id not in model._topic_words:
        raise HTTPException(status_code=404, detail=f"Topic {topic_id} not found.")
    return {"topic_id": topic_id, "label": model._topic_labels.get(topic_id, f"Topic {topic_id}"),
            "words": words, "size": model._topic_sizes.get(topic_id, 0)}


@app.get("/visualize")
def visualize():
    _check_fitted()
    return model.get_visualization_data()


@app.get("/documents")
def get_documents(limit: int = 100, offset: int = 0):
    _check_fitted()
    all_docs = model.get_document_info()
    return {"documents": all_docs[offset:offset + limit], "total": len(all_docs)}


@app.post("/save")
def save_model(path: str = "saved_model"):
    _check_fitted()
    try:
        model.save(path)
        return {"message": f"Model saved to {path}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load")
def load_model(path: str = "saved_model"):
    global model
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"No model at {path}")
    try:
        model = TopicModel()
        model.load(path)
        return {"message": "Model loaded.", "n_topics": len(model._topic_sizes)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Helpers ─────────────────────────────────────────────────

def _check_fitted():
    if model is None or not model._is_fitted:
        raise HTTPException(status_code=400, detail="Model not fitted. POST to /fit or /fit/dataset first.")


def _load_dataset(dataset, n_samples, subset, custom_documents):
    if dataset == "custom":
        return custom_documents or []

    if dataset == "20newsgroups":
        try:
            from sklearn.datasets import fetch_20newsgroups
            cats = None if subset == "all" else [subset]
            data = fetch_20newsgroups(subset="all", categories=cats,
                                      remove=("headers", "footers", "quotes"), random_state=42)
            docs = [d for d in data.data if len(d.strip()) > 50]
            import random; random.seed(42)
            return random.sample(docs, min(n_samples, len(docs)))
        except Exception as e:
            logger.error(f"Failed to load 20newsgroups: {e}")
            return []

    if dataset == "bbc":
        return _get_bbc_sample(n_samples)

    if dataset == "arxiv":
        return _get_arxiv_sample(n_samples)

    return []


def _get_bbc_sample(n: int) -> List[str]:
    docs = [
        "The stock market experienced significant volatility as investors reacted to new inflation data released by the Federal Reserve.",
        "Tech giants reported record quarterly earnings despite ongoing supply chain challenges affecting hardware production.",
        "Central banks worldwide are considering raising interest rates to combat rising inflation pressures.",
        "Cryptocurrency markets saw a major correction with Bitcoin dropping over 15% in a single trading session.",
        "Oil prices surged to multi-year highs as OPEC+ maintained production limits amid growing global demand.",
        "The unemployment rate fell to its lowest level in decades, signaling strong labor market recovery.",
        "Retail sales data exceeded analyst expectations, boosting consumer confidence indices.",
        "A new climate agreement was signed by over 100 nations pledging to achieve net-zero emissions by 2050.",
        "Scientists discovered a new species of deep-sea creature in the Pacific Ocean near hydrothermal vents.",
        "Researchers developed a breakthrough cancer treatment using CRISPR gene editing technology.",
        "The Mars rover discovered evidence of ancient microbial life in rock samples collected near the equator.",
        "A new AI model surpassed human performance on complex medical diagnosis benchmarks.",
        "Astronomers detected a fast radio burst from a galaxy 3 billion light-years away.",
        "The International Space Station successfully completed a record number of scientific experiments this year.",
        "Quantum computing researchers achieved a new milestone in error correction algorithms.",
        "The national football team won the championship after a dramatic penalty shootout in the final.",
        "A tennis star announced retirement after winning their 23rd Grand Slam title.",
        "The Olympic host city unveiled the main stadium design for the upcoming summer games.",
        "Record-breaking snowfall disrupted transportation across the northeastern region this winter.",
        "A 7.8 magnitude earthquake struck the coastal region, prompting tsunami warnings across multiple countries.",
        "Wildfires consumed thousands of acres of forest in the western states due to extreme drought conditions.",
        "Flooding in the river delta displaced over a million people, triggering a major humanitarian response.",
        "The premier announced a sweeping education reform bill that will change standardized testing nationwide.",
        "Opposition parties rejected the proposed healthcare legislation, calling for more comprehensive coverage.",
        "Municipal elections saw record voter turnout with several incumbent mayors losing their seats.",
        "A new peace agreement was brokered between the two nations after three years of diplomatic negotiations.",
        "Trade tensions escalated as both countries imposed new tariffs on agricultural and technology products.",
        "The summit produced a joint declaration on cybersecurity cooperation and information sharing.",
        "A blockbuster film broke box office records in its opening weekend across 70 countries.",
        "The acclaimed novelist won the prestigious literary award for their third consecutive novel.",
        "A new streaming platform launched with exclusive rights to major sporting events worldwide.",
        "The art auction house sold a previously unknown painting for a record 200 million dollars.",
    ]
    import random; random.seed(42)
    return (docs * (n // len(docs) + 1))[:n]


def _get_arxiv_sample(n: int) -> List[str]:
    docs = [
        "We propose a novel transformer architecture for natural language processing that achieves state-of-the-art results on multiple benchmarks including GLUE and SuperGLUE.",
        "This paper presents a reinforcement learning approach to robotic manipulation that enables dexterous in-hand manipulation of novel objects without task-specific training.",
        "We introduce a graph neural network framework for molecular property prediction achieving superior performance on quantum chemistry datasets.",
        "Our study examines the effects of pre-training data composition on downstream few-shot learning performance across diverse NLP tasks.",
        "We present a diffusion model for high-fidelity image synthesis that outperforms GANs on both quality and diversity metrics.",
        "This work proposes a new benchmark for evaluating commonsense reasoning in large language models across diverse cultural contexts.",
        "We investigate the scaling laws of language models and find predictable improvements in downstream task performance with increased model and data size.",
        "A federated learning framework is proposed to enable privacy-preserving training across distributed medical datasets.",
        "Our neural architecture search method discovers efficient network architectures for edge deployment without manual design.",
        "We study the alignment problem in large language models and propose techniques for reducing harmful outputs.",
        "This paper demonstrates that contrastive self-supervised learning can match supervised pre-training on various transfer learning benchmarks.",
        "We propose sparse attention mechanisms that reduce the computational complexity of transformers from quadratic to linear.",
        "A new dataset of 1 million annotated code snippets across 50 programming languages is introduced for code understanding.",
        "We show that prompt engineering significantly affects language model outputs and propose systematic methods for prompt optimization.",
        "Our method for continual learning prevents catastrophic forgetting while enabling efficient adaptation to new tasks.",
    ]
    import random; random.seed(42)
    return (docs * (n // len(docs) + 1))[:n]

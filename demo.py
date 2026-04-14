
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

def main():
    print("=" * 60)
    print("  TopicLens — Pipeline Demo")
    print("=" * 60)

    # ── 1. Load dataset ──────────────────────────────────────
    print("\n[1/5] Loading 20 Newsgroups dataset...")
    from sklearn.datasets import fetch_20newsgroups

    data = fetch_20newsgroups(
        subset="all",
        categories=["sci.space", "rec.sport.hockey", "comp.graphics",
                    "talk.politics.guns", "sci.med"],
        remove=("headers", "footers", "quotes"),
        random_state=42,
    )
    import pandas as pd

    df = pd.DataFrame({
    "text": data.data,
    })

    print(df.head())
    print(df.tail())
#     import random; random.seed(42)
#     docs = [d for d in data.data if len(d.strip()) > 80]
#     docs = random.sample(docs, min(300, len(docs)))
#     print(f"  Loaded {len(docs)} documents across 5 categories.")

#     # ── 2. Init model ────────────────────────────────────────
#     print("\n[2/5] Initializing TopicModel...")
#     from backend.config import TopicModelConfig, ClustererConfig, ReducerConfig
#     from backend.core.topic_model import TopicModel

#     config = TopicModelConfig()
#     config.clusterer.min_cluster_size = 8
#     config.clusterer.min_samples = 3
#     model = TopicModel(config)

#     # ── 3. Fit ───────────────────────────────────────────────
#     print("\n[3/5] Fitting model (this takes ~1–2 min on CPU)...")
#     labels, probs = model.fit(docs)
#     print(f"\n  ✓ Done! {model}")

#     # ── 4. Show topics ───────────────────────────────────────
#     print("\n[4/5] Discovered Topics:")
#     print("-" * 60)
#     for t in model.get_topic_info():
#         if t["topic_id"] == -1:
#             continue
#         words_str = " · ".join(w for w, _ in t["words"][:6])
#         print(f"  Topic {t['topic_id']:2d} ({t['size']:3d} docs)  {words_str}")

#     # ── 5. Classify new document ─────────────────────────────
#     print("\n[5/5] Classifying a new document...")
#     test_doc = "NASA launched a new telescope to observe distant galaxies and black holes."
#     result = model.transform_single(test_doc)
#     print(f"\n  Input: \"{test_doc}\"")
#     print(f"  → Topic #{result['topic_id']}: {result['topic_label']}")
#     print(f"  → Confidence: {result['probability']:.2%}")
#     print(f"  → Keywords: {', '.join(w for w, _ in result['top_words'][:5])}")

#     print("\n" + "=" * 60)
#     print("  Demo complete! Run `python run.py` to start the web UI.")
#     print("=" * 60)


if __name__ == "__main__":
    main()

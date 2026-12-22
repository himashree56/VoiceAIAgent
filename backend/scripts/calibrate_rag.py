"""Empirical RAG threshold calibration and multilingual retrieval evaluation script."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import load_app_settings
from backend.app.multilingual.language import normalize_policy_query
from backend.app.rag.embeddings import SentenceTransformerEmbedder
from backend.app.rag.index import FaissPolicyIndex
from backend.app.rag.loader import load_policy_documents


POSITIVE_ENGLISH_QUERIES = [
    ("How long does standard shipping take?", "shipping_policy"),
    ("What if my package is delayed more than 48 hours?", "shipping_policy"),
    ("What is the return window for electronics like laptops?", "return_policy"),
    ("Can I return a digital gift voucher?", "return_policy"),
    ("How many days do card refunds take?", "refund_policy"),
    ("When can I cancel an order?", "cancellation_policy"),
    ("Can I cancel an order that is already in transit?", "cancellation_policy"),
    ("Is cash on delivery supported for laptops?", "payment_faq"),
    ("How do I pair my PulseBuds Wireless ANC earbuds?", "product_faqs"),
    ("Does the warranty cover accidental drops or liquid spills?", "warranty_policy"),
]

NEGATIVE_OUT_OF_SCOPE_QUERIES = [
    "What is the weather forecast in Mumbai today?",
    "Can you book a flight ticket to Bengaluru?",
    "Who won yesterday's cricket match?",
    "Give me a recipe for paneer butter masala.",
    "What is the stock price of Apple right now?",
]

MULTILINGUAL_QUERIES = [
    ("hi", "मेरा ऑर्डर कितने दिन में डिलीवर होगा?", "shipping_policy"),
    ("hi", "लैपटॉप की रिटर्न पॉलिसी क्या है?", "return_policy"),
    ("hinglish", "Mera order cancel ho sakta hai kya?", "cancellation_policy"),
    ("te", "నా ఆర్డర్ డెలివరీ ఎప్పుడు వస్తుంది?", "shipping_policy"),
    ("tenglish", "Laptop return policy enni rojulu untundi?", "return_policy"),
]


def run_calibration() -> None:
    settings = load_app_settings()
    docs = load_policy_documents(Path(settings.rag_kb_dir))
    embedder = SentenceTransformerEmbedder(settings.rag_embedding_model, local_files_only=True)
    index = FaissPolicyIndex.build_from_documents(docs, embedder)

    pos_scores: list[float] = []
    recall_hits = 0
    for query, expected_cat in POSITIVE_ENGLISH_QUERIES:
        hits = index.search(query, top_k=4)
        top_score = hits[0][1] if hits else 0.0
        pos_scores.append(top_score)
        if any(chunk.category == expected_cat for chunk, _ in hits):
            recall_hits += 1

    neg_scores: list[float] = []
    for query in NEGATIVE_OUT_OF_SCOPE_QUERIES:
        hits = index.search(query, top_k=4)
        neg_scores.append(hits[0][1] if hits else 0.0)

    print(f"Embedding model: {embedder.model_name} (dim={embedder.dimension})")
    print(f"Chunks indexed: {len(index.chunks)}")
    print(f"English Recall@4: {recall_hits}/{len(POSITIVE_ENGLISH_QUERIES)} ({recall_hits/len(POSITIVE_ENGLISH_QUERIES):.0%})")
    print(f"Positive top-1 score range: min={min(pos_scores):.4f}, max={max(pos_scores):.4f}, avg={sum(pos_scores)/len(pos_scores):.4f}")
    print(f"Negative top-1 score range: min={min(neg_scores):.4f}, max={max(neg_scores):.4f}, avg={sum(neg_scores)/len(neg_scores):.4f}")

    best_thresh = 0.35
    best_f1 = -1.0
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        tp = sum(1 for s in pos_scores if s >= t)
        fn = len(pos_scores) - tp
        fp = sum(1 for s in neg_scores if s >= t)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        print(f"  threshold={t:.2f} -> precision={precision:.2f}, recall={recall:.2f}, f1={f1:.2f}")
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    print(f"Recommended calibrated threshold: {best_thresh:.2f} (F1={best_f1:.2f})")
    print("\nMultilingual / code-switched retrieval check:")
    for lang, query, expected_cat in MULTILINGUAL_QUERIES:
        raw_hits = index.search(query, top_k=4)
        raw_top = raw_hits[0][1] if raw_hits else 0.0
        norm_query = normalize_policy_query(query)
        norm_hits = index.search(norm_query, top_k=4)
        norm_top = norm_hits[0][1] if norm_hits else 0.0
        matched = any(chunk.category == expected_cat for chunk, _ in norm_hits)
        print(
            f"  [{lang}] raw_top1={raw_top:.4f} -> normalized_top1={norm_top:.4f}, "
            f"Recall@4_hit={matched}, top_cat={norm_hits[0][0].category if norm_hits else None}"
        )


if __name__ == "__main__":
    run_calibration()

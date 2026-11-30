"""
retriever_comparison.py
------------------------
Ablation study: compares retrieval quality across four retriever strategies
for the schema-doc and example-query corpora. This is directly useful for
the paper's evaluation section — it gives concrete, empirical evidence that
the chosen retriever (Chroma default MiniLM) performs better (or how it
compares) against simpler keyword-based and stronger embedding alternatives.

Strategies implemented:
  1. BM25          — classic keyword-frequency baseline (rank-bm25 library)
  2. MiniLM        — Chroma's default local ONNX embedder (all-MiniLM-L6-v2)
  3. BGE-M3        — stronger multilingual dense model (sentence-transformers)
                     NOTE: requires `pip install sentence-transformers` and
                     downloads ~570MB on first use.
  4. OpenAI        — text-embedding-3-small via OpenAI API
                     NOTE: requires OPENAI_API_KEY in env and incurs cost.

All four are evaluated on the same set of test questions using two metrics:
  - Recall@k:     what fraction of the "gold" relevant docs appear in top-k
  - MRR (Mean Reciprocal Rank): where the first relevant doc lands in the ranking

The gold relevance labels (GOLD_LABELS below) are hand-annotated — for each
test question, we mark which schema doc IDs and example query IDs a human
analyst would consider relevant. This is a small but honest evaluation set.
"""

import os
import math
import time
from dataclasses import dataclass, field
from typing import Callable

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from rank_bm25 import BM25Okapi

from schema_docs import SCHEMA_DOCS
from example_queries import EXAMPLE_QUERIES

# ---------------------------------------------------------------------------
# Gold relevance labels
# For each test question: which schema doc IDs and example IDs are relevant.
# Hand-annotated — edit these if you add new docs/examples.
# ---------------------------------------------------------------------------
TEST_QUESTIONS = [
    "Which model is being sold the most?",
    "Which month had the highest number of deliveries?",
    "What percentage of deliveries were late?",
    "Who is the top performing sales officer?",
    "What is the average delivery lead time per model?",
    "Which dealer location has the most deliveries?",
    "What is the most popular exterior color?",
    "How did Innova Hycross sales trend over the months?",
]

GOLD_LABELS = {
    "Which model is being sold the most?": {
        "schema": ["schema_model", "schema_grain_and_definitions"],
        "examples": ["ex_top_model"],
    },
    "Which month had the highest number of deliveries?": {
        "schema": ["schema_delivery_date", "schema_grain_and_definitions"],
        "examples": ["ex_best_month"],
    },
    "What percentage of deliveries were late?": {
        "schema": ["schema_delivery_status", "schema_grain_and_definitions"],
        "examples": ["ex_late_rate"],
    },
    "Who is the top performing sales officer?": {
        "schema": ["schema_sales_officer", "schema_grain_and_definitions"],
        "examples": ["ex_top_sales_officer"],
    },
    "What is the average delivery lead time per model?": {
        "schema": ["schema_lead_time", "schema_model"],
        "examples": ["ex_avg_lead_time_by_model"],
    },
    "Which dealer location has the most deliveries?": {
        "schema": ["schema_dealer", "schema_grain_and_definitions"],
        "examples": ["ex_dealer_ranking"],
    },
    "What is the most popular exterior color?": {
        "schema": ["schema_colors", "schema_grain_and_definitions"],
        "examples": ["ex_color_popularity"],
    },
    "How did Innova Hycross sales trend over the months?": {
        "schema": ["schema_model", "schema_delivery_date"],
        "examples": ["ex_model_trend_by_month"],
    },
}

K = 3  # top-k to evaluate recall at


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    if not gold_ids:
        return 1.0
    hits = sum(1 for g in gold_ids if g in retrieved_ids[:k])
    return hits / len(gold_ids)


def reciprocal_rank(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_ids:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# BM25 retriever
# ---------------------------------------------------------------------------

class BM25Retriever:
    """Tokenises document text on whitespace; uses Okapi BM25 scoring."""

    def __init__(self, docs: list[dict], id_key: str, text_key: str):
        self.ids = [d[id_key] for d in docs]
        self.texts = [d[text_key] for d in docs]
        tokenised = [t.lower().split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenised)

    def retrieve(self, query: str, k: int = K) -> list[str]:
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in ranked[:k]]


# ---------------------------------------------------------------------------
# Dense retriever (Chroma-backed, any embedding function)
# ---------------------------------------------------------------------------

def _make_chroma_retriever(
    collection_name: str,
    docs: list[dict],
    id_key: str,
    text_key: str,
    embed_fn,
    chroma_dir: str,
) -> Callable[[str, int], list[str]]:
    """
    Builds (or reloads) a Chroma collection with the given embedding function
    and returns a simple retrieve(query, k) callable.
    """
    client = chromadb.PersistentClient(path=chroma_dir)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    coll = client.create_collection(collection_name, embedding_function=embed_fn)
    coll.add(
        ids=[d[id_key] for d in docs],
        documents=[d[text_key] for d in docs],
    )

    def retrieve(query: str, k: int = K) -> list[str]:
        result = coll.query(query_texts=[query], n_results=k)
        return result["ids"][0] if result["ids"] else []

    return retrieve


# ---------------------------------------------------------------------------
# Main comparison runner
# ---------------------------------------------------------------------------

@dataclass
class RetrieverResult:
    name: str
    recall_schema: float = 0.0
    recall_examples: float = 0.0
    mrr_schema: float = 0.0
    mrr_examples: float = 0.0
    latency_ms: float = 0.0
    per_question: list[dict] = field(default_factory=list)


def run_comparison(
    include_bge: bool = False,
    include_openai: bool = False,
    chroma_dir: str | None = None,
) -> list[RetrieverResult]:
    """
    Run the full retriever comparison.

    Args:
        include_bge:    Include BGE-M3 (requires sentence-transformers, ~570MB download)
        include_openai: Include OpenAI text-embedding-3-small (requires OPENAI_API_KEY)
        chroma_dir:     Where to store temporary Chroma collections for this run
    """
    if chroma_dir is None:
        chroma_dir = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_compare")

    results = []

    # ---- 1. BM25 ----
    bm25_schema = BM25Retriever(SCHEMA_DOCS, "id", "text")
    bm25_examples = BM25Retriever(EXAMPLE_QUERIES, "id", "question")
    results.append(_eval_retriever(
        name="BM25",
        schema_fn=lambda q, k: bm25_schema.retrieve(q, k),
        example_fn=lambda q, k: bm25_examples.retrieve(q, k),
    ))

    # ---- 2. MiniLM (Chroma default) ----
    try:
        minilm_ef = DefaultEmbeddingFunction()
        results.append(_eval_chroma_retriever(
            name="MiniLM (Chroma default)",
            embed_fn=minilm_ef,
            chroma_dir=chroma_dir + "_minilm",
        ))
    except Exception as e:
        print(f"MiniLM skipped: {e}")

    # ---- 3. BGE-M3 (optional, requires sentence-transformers) ----
    if include_bge:
        try:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            bge_ef = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3")
            results.append(_eval_chroma_retriever(
                name="BGE-M3",
                embed_fn=bge_ef,
                chroma_dir=chroma_dir + "_bge",
            ))
        except ImportError:
            print("BGE-M3 skipped: run `pip install sentence-transformers` to enable.")
        except Exception as e:
            print(f"BGE-M3 skipped: {e}")

    # ---- 4. OpenAI text-embedding-3-small (optional) ----
    if include_openai:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("OpenAI skipped: OPENAI_API_KEY not set.")
        else:
            try:
                from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
                oai_ef = OpenAIEmbeddingFunction(
                    api_key=api_key, model_name="text-embedding-3-small"
                )
                results.append(_eval_chroma_retriever(
                    name="OpenAI text-embedding-3-small",
                    embed_fn=oai_ef,
                    chroma_dir=chroma_dir + "_openai",
                ))
            except Exception as e:
                print(f"OpenAI embeddings skipped: {e}")

    return results


def _eval_chroma_retriever(name: str, embed_fn, chroma_dir: str) -> RetrieverResult:
    schema_fn = _make_chroma_retriever(
        "schema_cmp", SCHEMA_DOCS, "id", "text", embed_fn, chroma_dir + "_schema"
    )
    example_fn = _make_chroma_retriever(
        "example_cmp", EXAMPLE_QUERIES, "id", "question", embed_fn, chroma_dir + "_ex"
    )
    return _eval_retriever(name=name, schema_fn=schema_fn, example_fn=example_fn)


def _eval_retriever(
    name: str,
    schema_fn: Callable,
    example_fn: Callable,
) -> RetrieverResult:
    res = RetrieverResult(name=name)
    t0 = time.perf_counter()

    for q in TEST_QUESTIONS:
        gold = GOLD_LABELS[q]
        sr = schema_fn(q, K)
        er = example_fn(q, K)

        r_s = recall_at_k(sr, gold["schema"], K)
        r_e = recall_at_k(er, gold["examples"], K)
        m_s = reciprocal_rank(sr, gold["schema"])
        m_e = reciprocal_rank(er, gold["examples"])

        res.recall_schema += r_s
        res.recall_examples += r_e
        res.mrr_schema += m_s
        res.mrr_examples += m_e
        res.per_question.append({
            "question": q,
            "recall_schema": round(r_s, 3),
            "recall_examples": round(r_e, 3),
            "mrr_schema": round(m_s, 3),
            "mrr_examples": round(m_e, 3),
            "retrieved_schema": sr,
            "retrieved_examples": er,
            "gold_schema": gold["schema"],
            "gold_examples": gold["examples"],
        })

    n = len(TEST_QUESTIONS)
    res.recall_schema = round(res.recall_schema / n, 3)
    res.recall_examples = round(res.recall_examples / n, 3)
    res.mrr_schema = round(res.mrr_schema / n, 3)
    res.mrr_examples = round(res.mrr_examples / n, 3)
    res.latency_ms = round((time.perf_counter() - t0) * 1000 / n, 1)
    return res


def print_summary(results: list[RetrieverResult]) -> None:
    print(f"\n{'Retriever':<35} {'Recall@3 Schema':>16} {'Recall@3 Exmpl':>15} "
          f"{'MRR Schema':>11} {'MRR Exmpl':>10} {'ms/q':>6}")
    print("-" * 100)
    for r in results:
        print(f"{r.name:<35} {r.recall_schema:>16.3f} {r.recall_examples:>15.3f} "
              f"{r.mrr_schema:>11.3f} {r.mrr_examples:>10.3f} {r.latency_ms:>6.1f}")

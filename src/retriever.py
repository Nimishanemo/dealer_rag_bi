"""
retriever.py
-------------
Builds two Chroma collections (schema docs, example queries) and exposes a
single `retrieve()` function that returns the top-k most relevant items
from each, given a natural-language question.

Embeddings use Chroma's built-in default embedding function (a small local
ONNX build of all-MiniLM-L6-v2 — same Sentence-BERT lineage as Reimers &
Gurevych 2019). This runs entirely locally: no API key, no per-call cost,
no network dependency once the ~80MB model is downloaded the first time.

Why not Groq for embeddings: Groq's API currently only serves chat
completions (and audio transcription) — it has no embeddings endpoint, so
it can't power this retrieval step. Groq is used instead in sql_agent.py
and insight_agent.py for the two chat-completion calls.

This is the actual "R" in RAG here: it retrieves *context that helps the LLM
write correct SQL* (schema knowledge + worked examples), not raw data rows.
Counting/aggregating still happens in SQL, not in the LLM — that's what
makes the numbers trustworthy.
"""

import os
from typing import TypedDict

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from schema_docs import SCHEMA_DOCS
from example_queries import EXAMPLE_QUERIES

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")


class RetrievedContext(TypedDict):
    schema_docs: list[str]
    example_queries: list[dict]


def _get_client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def _get_embedding_fn():
    # Local, free, no API key required. Downloads a small ONNX model to a
    # local cache on first use only.
    return DefaultEmbeddingFunction()


def build_index(reset: bool = False) -> None:
    """
    One-time (or re-run-when-you-edit-the-docs) step: embeds and stores the
    schema docs and example queries in two persistent Chroma collections.
    """
    client = _get_client()
    embed_fn = _get_embedding_fn()

    if reset:
        for name in ["schema_docs", "example_queries"]:
            try:
                client.delete_collection(name)
            except Exception:
                pass

    schema_coll = client.get_or_create_collection("schema_docs", embedding_function=embed_fn)
    if schema_coll.count() == 0:
        schema_coll.add(
            ids=[d["id"] for d in SCHEMA_DOCS],
            documents=[d["text"] for d in SCHEMA_DOCS],
        )

    example_coll = client.get_or_create_collection("example_queries", embedding_function=embed_fn)
    if example_coll.count() == 0:
        example_coll.add(
            ids=[e["id"] for e in EXAMPLE_QUERIES],
            documents=[e["question"] for e in EXAMPLE_QUERIES],
            metadatas=[{"sql": e["sql"], "question": e["question"]} for e in EXAMPLE_QUERIES],
        )


def retrieve(question: str, k_schema: int = 4, k_examples: int = 3) -> RetrievedContext:
    """
    Given a natural-language question, return the top-k most relevant schema
    docs and the top-k most similar worked example (question, SQL) pairs.
    """
    client = _get_client()
    embed_fn = _get_embedding_fn()

    schema_coll = client.get_or_create_collection("schema_docs", embedding_function=embed_fn)
    example_coll = client.get_or_create_collection("example_queries", embedding_function=embed_fn)

    schema_result = schema_coll.query(query_texts=[question], n_results=k_schema)
    example_result = example_coll.query(query_texts=[question], n_results=k_examples)

    schema_texts = schema_result["documents"][0] if schema_result["documents"] else []
    example_metas = example_result["metadatas"][0] if example_result["metadatas"] else []

    return {
        "schema_docs": schema_texts,
        "example_queries": [{"question": m["question"], "sql": m["sql"]} for m in example_metas],
    }


if __name__ == "__main__":
    build_index(reset=True)
    print("Index built.")
    sample = retrieve("which model sold the most last quarter")
    print("\nRetrieved schema docs:")
    for d in sample["schema_docs"]:
        print(" -", d[:80], "...")
    print("\nRetrieved example queries:")
    for e in sample["example_queries"]:
        print(" -", e["question"])

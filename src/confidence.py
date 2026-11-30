"""
confidence.py
--------------
RAGAS-inspired confidence scoring for the RAG-BI pipeline.

Instead of the full RAGAS framework (which requires ground-truth answers),
this implements three lightweight, reference-free signals that can run on
every live query — making the chatbot accountable rather than confidently
hallucinating.

Signals computed:
  1. Retrieval confidence   — how similar are the retrieved docs to the question?
                              (cosine similarity of Chroma's default embedder)
                              Low score → the question is outside the known schema.

  2. SQL validity score     — did the SQL pass validation cleanly, and did it
                              return any rows at all?
                              Low score → the LLM may have hallucinated column names.

  3. Answer groundedness    — does the LLM's insight text actually contain numbers
                              that appear in the result table?
                              Low score → the LLM may be confabulating figures.

These combine into an overall confidence score (0–1), and the system flags
with a warning when the overall score falls below a configurable threshold.

The signals map directly onto RAGAS dimensions:
  - Retrieval confidence ≈ Context Relevance
  - Answer groundedness  ≈ Faithfulness
  - SQL validity score   ≈ Answer Relevance proxy (did we even get an answer?)

Reference: Es et al. (2023) "RAGAS: Automated Evaluation of Retrieval
Augmented Generation". arXiv:2309.15217.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

_embed_fn = None  # lazy singleton so we don't reload the model on every call


def _get_embed():
    global _embed_fn
    if _embed_fn is None:
        _embed_fn = DefaultEmbeddingFunction()
    return _embed_fn


def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Signal 1: Retrieval confidence
# ---------------------------------------------------------------------------

def retrieval_confidence(question: str, retrieved_docs: list[str]) -> float:
    """
    Average cosine similarity between the question embedding and each retrieved
    schema doc / example embedding. Score in [0, 1].

    A score below ~0.25 typically means the question is outside the schema
    knowledge base (e.g. asking about revenue when no revenue column exists).
    """
    if not retrieved_docs:
        return 0.0
    ef = _get_embed()
    q_vec = ef([question])[0]
    doc_vecs = ef(retrieved_docs)
    sims = [_cosine(q_vec, d) for d in doc_vecs]
    return round(float(np.mean(sims)), 4)


# ---------------------------------------------------------------------------
# Signal 2: SQL validity score
# ---------------------------------------------------------------------------

def sql_validity_score(sql: str, row_count: int, error: str | None) -> float:
    """
    Composite score:
      - 0.0 if there was a validation/execution error
      - 0.5 if SQL ran but returned 0 rows (possible hallucinated filter)
      - 1.0 if SQL ran cleanly and returned at least 1 row
    """
    if error:
        return 0.0
    if row_count == 0:
        return 0.5
    return 1.0


# ---------------------------------------------------------------------------
# Signal 3: Answer groundedness
# ---------------------------------------------------------------------------

def answer_groundedness(insight: str, rows: list[dict]) -> float:
    """
    Checks whether numbers in the LLM's insight text can be found in the
    actual result table — a simple but effective faithfulness proxy.

    Algorithm:
      1. Extract all numeric tokens from the insight text.
      2. Flatten all cell values from the result rows into a set of strings.
      3. Score = fraction of insight numbers that appear in the result data.

    A score of 0 means none of the numbers the LLM cited actually exist in
    the query results — strong signal of hallucination.
    A score of 1 means every number the LLM mentioned is grounded in real data.
    If the insight has no numeric tokens, return 0.8 (mild uncertainty —
    a number-free answer is plausible but harder to verify).
    """
    if not rows:
        return 0.5  # no rows to check against; uncertain

    # Extract numbers from insight (integers and decimals, including % prefixed)
    insight_nums = set(re.findall(r'\b\d[\d,]*\.?\d*\b', insight.replace(',', '')))
    if not insight_nums:
        return 0.8

    # Flatten result cells to a set of string representations
    result_values: set[str] = set()
    for row in rows:
        for v in row.values():
            if v is not None:
                result_values.add(str(v).replace(',', '').strip())
                # also add rounded version for floats
                try:
                    result_values.add(str(round(float(v))))
                except (ValueError, TypeError):
                    pass

    matched = sum(1 for n in insight_nums if n in result_values)
    return round(matched / len(insight_nums), 4)


# ---------------------------------------------------------------------------
# Combined confidence signal
# ---------------------------------------------------------------------------

WEIGHTS = {
    "retrieval": 0.35,
    "sql":       0.30,
    "grounding": 0.35,
}

LOW_CONFIDENCE_THRESHOLD = 0.50

FLAG_MESSAGES = {
    "retrieval": (
        "⚠️  The question may be outside the known schema — retrieved context "
        "had low similarity to your question. The SQL generated may reference "
        "incorrect columns or make unsupported assumptions."
    ),
    "sql": (
        "⚠️  The query returned no data. This could mean the filter values "
        "don't match the actual data (e.g. wrong model name, date range with "
        "no records) or the SQL was malformed."
    ),
    "grounding": (
        "⚠️  Some numbers in the answer could not be verified against the "
        "query results. The LLM may have introduced figures not present in "
        "the actual data — treat this answer with caution."
    ),
}


@dataclass
class ConfidenceReport:
    retrieval_score: float
    sql_score: float
    grounding_score: float
    overall_score: float
    is_low_confidence: bool
    flags: list[str]

    def __str__(self) -> str:
        lines = [
            f"Confidence: {self.overall_score:.2f}  "
            f"[retrieval={self.retrieval_score:.2f} | "
            f"sql={self.sql_score:.2f} | "
            f"grounding={self.grounding_score:.2f}]"
        ]
        for f in self.flags:
            lines.append(f)
        return "\n".join(lines)


def score_response(
    question: str,
    retrieved_docs: list[str],
    sql: str,
    rows: list[dict],
    insight: str,
    error: str | None,
) -> ConfidenceReport:
    """
    Main entry point. Returns a ConfidenceReport for one pipeline response.

    Parameters match what pipeline.BIResponse already holds, so calling this
    is just:
        report = score_response(
            question=response.question,
            retrieved_docs=response.retrieved_schema_docs,
            sql=response.sql,
            rows=response.dataframe.to_dict(orient='records'),
            insight=response.insight,
            error=response.error,
        )
    """
    r_score = retrieval_confidence(question, retrieved_docs)
    s_score = sql_validity_score(sql, len(rows), error)
    g_score = answer_groundedness(insight, rows)

    overall = round(
        WEIGHTS["retrieval"] * r_score +
        WEIGHTS["sql"] * s_score +
        WEIGHTS["grounding"] * g_score,
        4,
    )

    flags = []
    if r_score < 0.25:
        flags.append(FLAG_MESSAGES["retrieval"])
    if s_score < 0.6:
        flags.append(FLAG_MESSAGES["sql"])
    if g_score < 0.5 and rows:
        flags.append(FLAG_MESSAGES["grounding"])

    return ConfidenceReport(
        retrieval_score=r_score,
        sql_score=s_score,
        grounding_score=g_score,
        overall_score=overall,
        is_low_confidence=overall < LOW_CONFIDENCE_THRESHOLD,
        flags=flags,
    )

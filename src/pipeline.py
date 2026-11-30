"""
pipeline.py
------------
The end-to-end conversational BI pipeline. Wires together:

    question
      -> retriever.retrieve()               (schema docs + few-shot examples)
      -> sql_agent.generate_sql()            (LLM call #1: NL -> SQL)
      -> sql_guard.validate()                (safety check, inside executor)
      -> executor.run_query()                (real execution, real numbers)
      -> insight_agent.generate_insight()    (LLM call #2: results -> NL answer)
      -> confidence.score_response()         (RAGAS-style confidence scoring)

Use `ask()` for a single question, or run this file directly for a small
interactive REPL.
"""

import os
from dataclasses import dataclass, field

import pandas as pd

from retriever import retrieve, build_index
from sql_agent import generate_sql
from executor import run_query
from insight_agent import generate_insight
from confidence import score_response, ConfidenceReport

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "delivery.db")


@dataclass
class BIResponse:
    question: str
    sql: str
    dataframe: pd.DataFrame
    insight: str
    error: str | None = None
    retrieved_schema_docs: list[str] = field(default_factory=list)
    retrieved_examples: list[dict] = field(default_factory=list)
    confidence: ConfidenceReport | None = None


def ask(question: str, db_path: str = DB_PATH, verbose: bool = False) -> BIResponse:
    context = retrieve(question)

    if verbose:
        print("--- Retrieved schema docs ---")
        for d in context["schema_docs"]:
            print(" -", d[:90])
        print("--- Retrieved examples ---")
        for e in context["example_queries"]:
            print(" -", e["question"])

    sql = generate_sql(question, context["schema_docs"], context["example_queries"])
    if verbose:
        print("--- Generated SQL ---")
        print(sql)

    result = run_query(db_path, sql)

    if result.error:
        insight = f"I couldn't run that query safely: {result.error}"
        conf = score_response(
            question=question,
            retrieved_docs=context["schema_docs"],
            sql=result.sql,
            rows=[],
            insight=insight,
            error=result.error,
        )
        return BIResponse(
            question=question,
            sql=result.sql,
            dataframe=pd.DataFrame(),
            insight=insight,
            error=result.error,
            retrieved_schema_docs=context["schema_docs"],
            retrieved_examples=context["example_queries"],
            confidence=conf,
        )

    insight = generate_insight(question, result.dataframe, result.sql)

    rows = result.dataframe.to_dict(orient="records") if not result.dataframe.empty else []
    conf = score_response(
        question=question,
        retrieved_docs=context["schema_docs"],
        sql=result.sql,
        rows=rows,
        insight=insight,
        error=None,
    )

    if verbose:
        print("\n" + str(conf))

    return BIResponse(
        question=question,
        sql=result.sql,
        dataframe=result.dataframe,
        insight=insight,
        error=None,
        retrieved_schema_docs=context["schema_docs"],
        retrieved_examples=context["example_queries"],
        confidence=conf,
    )


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

    build_index()  # safe to call every run; no-ops if already built

    print("Conversational BI — dealership delivery data")
    print("Type a question, or 'quit' to exit.\n")

    while True:
        q = input("> ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue

        response = ask(q, verbose=True)
        print("\n" + response.insight)
        if response.confidence:
            print(str(response.confidence))
        print()

"""
sql_agent.py
-------------
Turns a natural-language question into SQL, grounded in the retrieved
schema docs and few-shot examples. This is the first of the two LLM calls
in the pipeline (the second is insight_agent.py).

Uses Groq's chat completions API (OpenAI SDK-compatible via a custom
base_url). Requires GROQ_API_KEY to be set in the environment.

Note: Groq does not offer an embeddings endpoint, so it cannot power
retriever.py — that module uses a local embedding model instead. Groq is
used here only for the two chat-completion calls in the pipeline.
"""

import os
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = "openai/gpt-oss-120b"  # check console.groq.com/docs/models if this is deprecated later

SYSTEM_PROMPT = """You are a SQL generation assistant for a car dealership \
delivery-data analytics system. You write SQLite \
queries against a single table called `deliveries`.

Rules:
- Output ONLY the SQL query. No prose, no markdown code fences, no explanation.
- Only SELECT statements. Never write DDL/DML.
- Only reference the `deliveries` table.
- Use the column names and business definitions given in the schema context \
exactly as provided — do not invent column names.
- Use the worked examples as a guide for query *patterns* (which columns to \
group/order by), not as literal templates to copy regardless of fit.
- If the question is ambiguous, make the most reasonable interpretation and \
still produce a single runnable SQL query.
"""


def _build_user_prompt(question: str, schema_docs: list[str], example_queries: list[dict]) -> str:
    schema_block = "\n".join(f"- {d}" for d in schema_docs)
    examples_block = "\n\n".join(
        f"Q: {e['question']}\nSQL: {e['sql']}" for e in example_queries
    )
    return f"""Relevant schema context:
{schema_block}

Relevant worked examples:
{examples_block}

Question: {question}

SQL:"""


def generate_sql(question: str, schema_docs: list[str], example_queries: list[dict]) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    user_prompt = _build_user_prompt(question, schema_docs, example_queries)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    sql = response.choices[0].message.content.strip()
    # Defensive cleanup in case the model wraps output in a code fence anyway
    sql = sql.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
    return sql

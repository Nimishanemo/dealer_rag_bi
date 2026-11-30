"""
insight_agent.py
------------------
The second LLM call in the pipeline: turns a SQL query's result set into a
plain-language answer / insight, the way a human analyst would phrase it
in a conversational BI tool.

Uses Groq's chat completions API (OpenAI SDK-compatible via a custom
base_url). Requires GROQ_API_KEY to be set in the environment.
"""

import os
import pandas as pd
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a business analyst summarizing query results from \
a car dealership delivery-data system for a \
non-technical stakeholder.

Rules:
- Answer the original question directly in the first sentence.
- Use only the numbers in the provided result table — never invent figures.
- Be concise: 2-4 sentences for simple results, a short bulleted list only \
if there are several comparable items worth calling out.
- If the result table is empty, say so plainly and suggest a likely reason \
(e.g. no data for that filter) rather than guessing an answer.
- No SQL, no column names verbatim — translate them into natural business \
language (e.g. 'units_delivered' -> 'units delivered').
"""


def generate_insight(question: str, df: pd.DataFrame, sql: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    if df.empty:
        table_repr = "(no rows returned)"
    else:
        table_repr = df.head(50).to_csv(index=False)

    user_prompt = f"""Original question: {question}

SQL that was run:
{sql}

Result table (CSV, up to 50 rows):
{table_repr}

Write the answer now."""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()

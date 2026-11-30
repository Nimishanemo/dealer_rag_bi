"""
Builds notebook/RAG_BI_Demo.ipynb — a step-by-step walkthrough of the
pipeline with markdown explanations between code cells, suitable for
adapting into the methodology section / appendix of the paper.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Conversational BI over dealership delivery data
### A retrieval-augmented Text-to-SQL pipeline

This notebook walks through each stage of the pipeline end to end, against
real dealership delivery data (a dealer group in India). It is meant to
double as the methodology walkthrough for the accompanying research paper.

**Pipeline stages**

1. Clean the raw `.xls` export into a SQLite table (the *structured store*)
2. Build two retrieval corpora: schema/business documentation, and worked
   NL-to-SQL examples
3. Given a question, retrieve the most relevant schema docs + examples
4. Generate SQL with an LLM, grounded in that retrieved context
5. Validate the SQL (read-only, known table, row cap) before running it
6. Execute against SQLite — this is where the actual counting/aggregation
   happens, not inside the LLM
7. Generate a natural-language insight from the result table
""")

code("""import sys, os
sys.path.insert(0, os.path.abspath("../src"))

from dotenv import load_dotenv
load_dotenv("../.env")  # expects GROQ_API_KEY=gsk_... in dealer_rag_bi/.env

import pandas as pd
pd.set_option("display.max_columns", 20)""")

md("""## 1. Data preparation

The source file is a legacy `.xls` export (read via the `xlrd` engine, not
`openpyxl`). `data_prep.py` drops fully-empty columns, parses the
`DD/MM/YYYY` date strings into real datetimes, derives `delivery_year_month`
for monthly grouping, and writes everything into a single SQLite table
called `deliveries`.""")

code("""from data_prep import build

cleaned_df = build(
    input_path="../data/Delivery_Data_raw.xls",
    db_path="../data/delivery.db",
)
print(f"{len(cleaned_df)} rows, {len(cleaned_df.columns)} columns")
cleaned_df.head(3)""")

md("""## 2. The retrieval corpora

Two small, hand-curated corpora power retrieval:

- **`schema_docs.py`** — plain-English descriptions of each column,
  including business definitions (e.g. what "sales" means in this dataset,
  since there is no revenue column).
- **`example_queries.py`** — worked (question, SQL) pairs that demonstrate
  query *patterns* the model should generalize from.

Both get embedded locally with Chroma's default embedding function (a small
ONNX build of all-MiniLM-L6-v2 — the Sentence-BERT lineage from Reimers &
Gurevych 2019) and stored in a local persistent Chroma vector store. No API
key is needed for this step; the ~80MB model downloads once on first use.""")

code("""from retriever import build_index, retrieve

build_index()  # idempotent: no-ops if already built

sample_question = "Which model is being sold the most?"
context = retrieve(sample_question)

print("Retrieved schema docs:")
for d in context["schema_docs"]:
    print(" -", d[:90], "...")

print("\\nRetrieved example queries:")
for e in context["example_queries"]:
    print(" -", e["question"])""")

md("""## 3. SQL generation (LLM call #1)

The question plus the retrieved context above is sent to Groq's hosted
chat model (via the OpenAI SDK pointed at Groq's compatible endpoint), with
a system prompt that restricts it to read-only SQL against the single
known table.""")

code("""from sql_agent import generate_sql

sql = generate_sql(sample_question, context["schema_docs"], context["example_queries"])
print(sql)""")

md("""## 4. Validation and execution

Before anything touches the database, `sql_guard.validate()` checks: single
statement, SELECT-only, no forbidden keywords, only the known table, and a
row cap is enforced. Only then does `executor.run_query()` actually run it.

This is the step that makes the system's numeric answers trustworthy: the
LLM never counts anything itself, it only writes the query that asks SQLite
to count.""")

code("""from executor import run_query

result = run_query("../data/delivery.db", sql)
print("Error:", result.error)
result.dataframe""")

md("""## 5. Insight generation (LLM call #2)

The result table is hard data — the second LLM call's only job is to phrase
it as a readable answer. It never receives raw row-level data beyond what
the SQL query already aggregated.""")

code("""from insight_agent import generate_insight

insight = generate_insight(sample_question, result.dataframe, result.sql)
print(insight)""")

md("""## 6. The full pipeline, end to end

`pipeline.ask()` chains all of the above into one call. A few more example
questions, covering the kinds of insights a dealership manager would
actually ask for:""")

code("""from pipeline import ask

questions = [
    "Which month had the most deliveries?",
    "What percentage of deliveries were late?",
    "What is the average delivery lead time per model?",
    "Who is the top performing sales officer?",
]

for q in questions:
    response = ask(q, db_path="../data/delivery.db")
    print(f"Q: {q}")
    print(f"A: {response.insight}")
    print(f"   (SQL: {response.sql.splitlines()[0]} ...)" if "\\n" in response.sql else f"   (SQL: {response.sql})")
    print()""")

md("""## Notes for the paper

- The retrieval step never returns *data rows* — only schema/example text.
  This is the key architectural difference from "stuff documents into the
  prompt" RAG, and the reason the numeric answers are exact rather than
  approximate.
- The SQL guard is a necessary safety layer for any text-to-SQL system
  exposed to natural-language input, independent of which LLM generates
  the query.
- Worth an ablation in the paper: accuracy of generated SQL **with** vs.
  **without** the retrieved few-shot examples, to quantify how much the
  retrieval step actually contributes (vs. the LLM's zero-shot SQL ability
  from the schema alone).
""")

nb["cells"] = cells
nbf.write(nb, "/home/claude/dealer_rag_bi/notebook/RAG_BI_Demo.ipynb")
print("Notebook written.")

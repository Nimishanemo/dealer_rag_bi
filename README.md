# Conversational BI for dealership delivery data (RAG + Text-to-SQL)

A retrieval-augmented natural-language interface over a car dealer group's vehicle
delivery data. Ask questions like *"which model sold the most"* or *"which
month had the most deliveries"* and get a grounded, numerically-correct
answer, not a hallucinated one.

## Why this isn't "vanilla RAG"

Classic RAG (embed text chunks, retrieve top-k, stuff into the prompt)
works for unstructured documents, but it cannot reliably **count** or
**aggregate**. If you embedded all 2,848 delivery rows and asked "which
model sold the most," similarity search has no concept of COUNT(*) — it
would just return rows that sound similar to the question, not the
correct ranking.

This system instead retrieves **schema knowledge and worked examples**, and
lets a real SQL engine do the counting. That's the retrieval-augmented
text-to-SQL pattern used in the NL2BI / NL2SQL literature:

```
question
  -> retrieve schema docs + few-shot NL->SQL examples   (RAG)
  -> LLM generates SQL grounded in that context          (text-to-SQL)
  -> validate SQL (read-only, known table, row cap)       (safety)
  -> execute against SQLite                               (ground truth)
  -> LLM turns the result table into a plain-language answer
```

The two LLM calls only ever touch natural language at the boundaries
(question -> SQL, and results -> sentence). The numbers themselves always
come from the database, never from the model's memory, which is what
makes the answers trustworthy enough to cite in a report.

## Project structure

```
dealer_rag_bi/
  data/
    delivery.db          # built by data_prep.py - SQLite store, table `deliveries`
    chroma/               # built by retriever.py - vector index (persisted)
  src/
    data_prep.py          # raw .xls -> cleaned SQLite table
    schema_docs.py         # plain-English column/business documentation (retrieval corpus #1)
    example_queries.py     # few-shot NL -> SQL pairs (retrieval corpus #2)
    retriever.py           # embeds + indexes both corpora, retrieves top-k at query time
    sql_guard.py            # validates LLM-generated SQL before execution
    executor.py             # runs validated SQL, returns a DataFrame
    sql_agent.py             # LLM call #1: question + context -> SQL
    insight_agent.py          # LLM call #2: result table -> natural-language answer
    pipeline.py                # orchestrates the full flow; has a CLI REPL
    api.py                      # FastAPI server exposing pipeline.ask() over HTTP (for the dashboard)
  dashboard/
    rag_bi_dashboard_v3.html    # browser UI; calls the api.py server on localhost:8000
  notebook/
    RAG_BI_Demo.ipynb          # step-by-step walkthrough with explanations
  requirements.txt
  .env.example
```

## Setup

> **Data not included.** The raw delivery export and the SQLite DB contain customer PII, so they are git-ignored. See `data/README.md` to supply your own data.

```bash
cd dealer_rag_bi
pip install -r requirements.txt

cp .env.example .env
# edit .env and put your real Groq key in GROQ_API_KEY (get one free at console.groq.com)
```

Note on providers: the two chat-completion calls (SQL generation, insight
generation) run on **Groq** — fast, has a generous free tier, and is fully
OpenAI SDK-compatible via a custom `base_url`. Retrieval embeddings run on
a **local** model instead (Chroma's built-in `all-MiniLM-L6-v2`, same
Sentence-BERT lineage as Reimers and Gurevych 2019), since Groq's API
currently has no embeddings endpoint. This means embeddings cost nothing
and need no API key — only the two chat calls touch Groq. The first time
you run `build_index()`, it downloads a small (~80MB) model file locally;
after that it's fully offline.

```bash
# 1. Clean the raw export into SQLite (only needs to be re-run if the source file changes)
python src/data_prep.py --input /path/to/Delivery_Data.xls --db data/delivery.db

# 2a. Run the interactive REPL (terminal)
cd src
python pipeline.py
```

### Running the web dashboard instead

The dashboard (`dashboard/rag_bi_dashboard_v3.html`) talks to a small FastAPI
server (`src/api.py`) over HTTP. Start the server first:

```bash
cd dealer_rag_bi/src
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Leave that running, then open `dashboard/rag_bi_dashboard_v3.html` directly
in a browser (double-click it, or open via its file path). The status pill
in the top right should switch from "Backend offline" to "Backend live"
within a few seconds — that's the dashboard's `/health` check succeeding.

If it stays offline:
- Confirm the `uvicorn` command above is still running in its terminal (it
  blocks that terminal window — leave it open)
- Confirm nothing else is already using port 8000
- Open `http://localhost:8000/health` directly in a browser tab — it
  should return `{"status":"ok"}`

Then just type questions:

```
> Which model is being sold the most?
> Which month had the most sales?
> What percentage of deliveries were late?
> Who is the top performing sales officer?
```

## Extending it

- **Add more example queries** in `example_queries.py` whenever you notice
  the model getting a question's SQL pattern wrong. This is the system's
  "training signal" and requires no fine-tuning, just a new (question, SQL)
  pair.
- **Add more schema docs** in `schema_docs.py` if you bring in new columns
  or new dealer-group data later (e.g. if you extend this to another
  dealer group's data).
- **Swap the LLM**: `sql_agent.py` and `insight_agent.py` both isolate the
  Groq call in one function each, so swapping in a different provider
  only touches those two files (change `GROQ_BASE_URL`/`CHAT_MODEL` and the
  env var name, or swap `OpenAI(base_url=...)` for another SDK entirely).
- **Re-run indexing**: `retriever.build_index(reset=True)` rebuilds the
  Chroma collections from scratch if you've edited the docs/examples.

## Known limitations (worth noting in the paper)

- There is no revenue/price column in this export, so "sales" here means
  delivery *count*, not revenue. This is documented explicitly in
  `schema_docs.py` so the LLM doesn't conflate the two.
- The row cap (`MAX_ROWS = 500` in `sql_guard.py`) protects against a
  malformed query flooding the insight-generation prompt; legitimate
  aggregate queries (GROUP BY) rarely hit this since they return one row
  per group, not per record.
- This prototype embeds locally with Chroma's default `all-MiniLM-L6-v2`
  (downloaded once, then fully offline) and generates text via Groq's
  hosted Llama/GPT-OSS models. A natural ablation for the paper: compare
  this local encoder against an API-based embedding model (e.g. OpenAI's
  `text-embedding-3-small`) to discuss the cost/latency/quality trade-off
  of local vs. API-based embeddings for schema retrieval.

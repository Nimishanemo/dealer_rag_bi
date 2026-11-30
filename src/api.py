"""
api.py
-------
A thin FastAPI wrapper around pipeline.ask(), built specifically to match
the contract expected by the rag_bi_dashboard frontend:

    GET  /health          -> {"status": "ok"}
    POST /ask              body: {"question": "..."}
                            -> {"insight": str, "sql": str, "rows": [...], "error": str|null}

Run with:
    cd dealer_rag_bi/src
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Then open the dashboard HTML file directly in a browser (e.g. double-click
it, or open it via a local file:// path) — CORS is configured below to
allow that.
"""

import os
import math

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pipeline import ask, build_index

app = FastAPI(title="Dealer RAG BI API")

# The dashboard HTML is typically opened as a local file (origin "null") or
# served from a different port than the API, so CORS needs to be permissive
# for local development. Tighten this if you ever deploy beyond localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str


def _clean_for_json(value):
    """Replace NaN/inf (which plain JSON can't encode) with None, recursively."""
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {k: _clean_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_for_json(v) for v in value]
    return value


@app.on_event("startup")
def _startup():
    # Build the retrieval index once when the server starts, not per-request.
    build_index()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    response = ask(req.question)

    rows = response.dataframe.to_dict(orient="records") if not response.dataframe.empty else []
    rows = _clean_for_json(rows)

    conf = None
    if response.confidence:
        conf = {
            "overall": response.confidence.overall_score,
            "retrieval": response.confidence.retrieval_score,
            "sql": response.confidence.sql_score,
            "grounding": response.confidence.grounding_score,
            "is_low_confidence": response.confidence.is_low_confidence,
            "flags": response.confidence.flags,
        }

    return {
        "insight": response.insight,
        "sql": response.sql,
        "rows": rows,
        "error": response.error,
        "confidence": conf,
    }

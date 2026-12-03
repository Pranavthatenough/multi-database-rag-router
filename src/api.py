"""
api.py
REST API for the router.

    uvicorn src.api:app --reload
    curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
         -d '{"query": "Can I still return order 1023?"}'

Endpoints
  GET  /health   liveness and dataset info
  POST /route    which source(s) a question needs, with probabilities
  POST /ask      the answer, its route and citations (add "trace": true for every step)

Set RAG_DATA_DIR to point at a dataset. If none exists, a synthetic one is
generated on startup.
"""

import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_config
from src.generate_sample_data import generate_all
from src.rag_pipeline import RAGPipeline

STATE: Dict = {}


def build_pipeline(data_dir: Optional[str] = None) -> RAGPipeline:
    data_dir = data_dir or os.environ.get("RAG_DATA_DIR", "data")
    cfg = get_config(data_dir=data_dir, output_dir=os.environ.get("RAG_OUTPUT_DIR", "outputs"))
    if not os.path.exists(cfg.paths.sqlite_path) or not os.path.exists(
            os.path.join(data_dir, "labeled_queries.json")):
        generate_all(data_dir=data_dir, verbose=False)
    return RAGPipeline.build(cfg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "pipeline" not in STATE:
        STATE["pipeline"] = build_pipeline()
    yield


app = FastAPI(
    title="Multi-Database RAG Router",
    description="Routes questions to a SQL database, policy documents, or both, and answers with citations.",
    version="2.0.0",
    lifespan=lifespan,
)


class Question(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, examples=["Can I still return order 1023?"])
    trace: bool = Field(False, description="Include every pipeline step in the response")


class RouteOut(BaseModel):
    query: str
    route: str
    confidence: float
    probabilities: Dict[str, float]
    fell_back: bool


class AnswerOut(BaseModel):
    query: str
    answer: str
    route: str
    confidence: float
    citations: List[str]
    abstained: bool
    latency_ms: float
    trace: Optional[dict] = None


def pipeline() -> RAGPipeline:
    if "pipeline" not in STATE:
        raise HTTPException(503, "Pipeline is still loading")
    return STATE["pipeline"]


@app.get("/health")
def health():
    p = pipeline()
    return {
        "status": "ok",
        "router": p.cfg.router.classifier,
        "retriever": p.vector_store.retriever,
        "answers": p.cfg.llm.provider,
        "documents": len(p.vector_store.doc_ids),
        "passages": len(p.vector_store.passages),
        "reference_date": p.sql_store.today.isoformat(),
    }


@app.post("/route", response_model=RouteOut)
def route(question: Question):
    decision = pipeline().router.classify(question.query)
    return RouteOut(query=question.query, route=decision.route, confidence=decision.confidence,
                    probabilities=decision.probabilities, fell_back=decision.fell_back)


@app.post("/ask", response_model=AnswerOut)
def ask(question: Question):
    response = pipeline().answer(question.query)
    return AnswerOut(
        query=question.query, answer=response.answer, route=response.route,
        confidence=response.confidence, citations=response.citations, abstained=response.abstained,
        latency_ms=response.timings_ms["total"], trace=response.to_dict() if question.trace else None,
    )

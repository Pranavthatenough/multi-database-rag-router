"""
config.py
Central configuration for the Multi-Database RAG Router project.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    docs_dir: str = field(init=False)
    sqlite_path: str = field(init=False)

    def __post_init__(self):
        self.docs_dir = os.path.join(self.data_dir, "docs")
        self.sqlite_path = os.path.join(self.data_dir, "company.db")


@dataclass
class RouterConfig:
    # "entity_aware" (default): word + character n-grams plus database-grounded
    #     entity features (does the query name a real order, customer or product?)
    # "tfidf_logreg": the original word TF-IDF + logistic regression
    # "rule_based": keyword heuristics, no training data needed
    classifier: str = "entity_aware"
    confidence_threshold: float = 0.5  # below this, fall back to hybrid (search both)
    seed: int = 42


@dataclass
class VectorConfig:
    retriever: str = "hybrid"        # "tfidf", "bm25", "hybrid" (BM25 + char n-grams) or "dense"
    top_k: int = 3
    min_similarity: float = 0.05     # TF-IDF / dense floor; hybrid and BM25 use relative cut-offs
    rrf_k: int = 60                  # reciprocal rank fusion constant
    query_expansion: bool = True     # append policy vocabulary for everyday phrases
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class SQLConfig:
    max_rows_returned: int = 10
    timeout_ms: int = 500            # queries running longer are aborted
    allow_llm_sql: bool = False      # let an LLM write SQL for unrecognised questions (sandboxed)


@dataclass
class LLMConfig:
    # "grounded" (default): offline, writes cited answers from the retrieved facts
    # "extractive": offline, returns the retrieved context as-is (original behaviour)
    # "openai": any OpenAI-compatible chat API (OpenAI, Ollama, vLLM, LM Studio...)
    provider: str = "grounded"
    openai_model: str = "gpt-4o-mini"
    base_url: Optional[str] = None   # e.g. http://localhost:11434/v1 for Ollama
    temperature: float = 0.0


@dataclass
class PipelineConfig:
    policy_engine: bool = True       # apply return / warranty / cancellation rules to hybrid questions


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    vector: VectorConfig = field(default_factory=VectorConfig)
    sql: SQLConfig = field(default_factory=SQLConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def get_config(data_dir: str = "data", output_dir: str = "outputs") -> Config:
    return Config(paths=PathConfig(data_dir=data_dir, output_dir=output_dir))

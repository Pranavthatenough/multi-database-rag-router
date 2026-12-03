"""
rag_pipeline.py
Orchestrates the full flow for a single query:

    query -> QueryRouter.classify
          -> SQL intent + sandboxed query      (sql, hybrid)
          -> passage retrieval                  (vector, hybrid)
          -> policy check on the target order   (hybrid)
          -> answer: GroundedComposer offline, or an LLM with a route-specific prompt
          -> RAGResponse: the answer plus a full trace of every step and its timing
"""

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from src.answer_composer import GroundedComposer
from src.config import Config
from src.llm_client import BaseLLM, build_llm
from src.policy_engine import PolicyEngine, PolicyVerdict
from src.prompt_builder import build_prompt
from src.query_router import QueryRouter, RouteDecision
from src.sql_store import SQLResult, SQLStore
from src.vector_store import RetrievedDoc, VectorResult, VectorStore


@dataclass
class RAGResponse:
    query: str
    route: str
    confidence: float
    routing_method: str
    sql_result: Optional[SQLResult]
    vector_result: Optional[VectorResult]
    prompt_text: str
    answer: str
    probabilities: Dict[str, float] = field(default_factory=dict)
    fell_back: bool = False
    policy_verdict: Optional[PolicyVerdict] = None
    target_order: Optional[dict] = None
    expanded_query: str = ""
    citations: List[str] = field(default_factory=list)
    abstained: bool = False
    provider: str = ""
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serialisable trace, used by the API and the dashboard."""
        return asdict(self)


class RAGPipeline:
    def __init__(self, cfg: Config, router: QueryRouter = None, sql_store: SQLStore = None,
                 vector_store: VectorStore = None, llm: BaseLLM = None):
        self.cfg = cfg
        self.sql_store = sql_store or SQLStore(cfg)
        self.router = router or QueryRouter(cfg, self.sql_store)
        self.vector_store = vector_store or VectorStore(cfg)
        self.llm = llm or build_llm(cfg)
        self.composer = GroundedComposer()
        self.policy = PolicyEngine(self.sql_store.today)

    @classmethod
    def build(cls, cfg: Config) -> "RAGPipeline":
        """Create a pipeline with a freshly trained router."""
        sql_store = SQLStore(cfg)
        router = QueryRouter(cfg, sql_store)
        router.train()
        return cls(cfg, router=router, sql_store=sql_store)

    def _policy_passage(self, verdict: PolicyVerdict, vector_result: Optional[VectorResult],
                        query: str) -> Optional[RetrievedDoc]:
        """The retrieved passage from the document the verdict relies on, if any."""
        if vector_result is not None:
            for doc in vector_result.docs:
                if doc.doc_id == verdict.citation:
                    return doc
        for doc in self.vector_store.search(query, top_k=len(self.vector_store.passages)).docs:
            if doc.doc_id == verdict.citation:
                return doc
        return None

    def _unknown_order(self, query: str) -> Optional[int]:
        """An order number the question names explicitly that isn't in the database."""
        match = re.search(r"\b(?:order|purchase)\s*(?:#|no\.?|number)?\s*(\d{3,6})\b|#\s*(\d{3,6})\b", query, re.I)
        if not match:
            return None
        oid = int(match.group(1) or match.group(2))
        lo, hi = self.sql_store.known["order_range"]
        return None if lo <= oid <= hi else oid

    def answer(self, query: str) -> RAGResponse:
        timings = {}
        start = time.perf_counter()
        decision: RouteDecision = self.router.classify(query)
        timings["route"] = (time.perf_counter() - start) * 1000

        sql_result, vector_result, verdict, order = None, None, None, None
        sql_context, vector_context, policy_context = "", "", ""

        if decision.route in ("sql", "hybrid"):
            t = time.perf_counter()
            llm = self.llm if self.cfg.llm.provider == "openai" else None
            sql_result = self.sql_store.resolve_and_query(query, llm=llm)
            sql_context = sql_result.as_context_text()
            if decision.route == "hybrid" and self.cfg.pipeline.policy_engine:
                order = self.sql_store.resolve_target_order(query)
                if order is not None:
                    verdict = self.policy.check(order, query)
                    policy_context = "\n".join([verdict.headline] + verdict.reasons)
                    if sql_result.intent != "order_details" and sql_result.intent != "customer_last_order":
                        sql_context = f"{sql_context}\nOrder in question: {order}"
            timings["sql"] = (time.perf_counter() - t) * 1000

        if decision.route in ("vector", "hybrid"):
            t = time.perf_counter()
            vector_result = self.vector_store.search(query)
            vector_context = vector_result.as_context_text()
            timings["retrieval"] = (time.perf_counter() - t) * 1000

        built = build_prompt(decision.route, query, sql_context, vector_context, policy_context,
                             cite=self.cfg.llm.provider == "openai")

        t = time.perf_counter()
        if self.cfg.llm.provider == "grounded":
            if decision.route == "sql":
                answer = self.composer.compose_sql(sql_result)
            elif decision.route == "vector":
                if vector_result.docs and self.composer.is_generic(query):
                    answer = self.composer.compose_overview(
                        self.vector_store.doc_overview(vector_result.docs[0].doc_id))
                else:
                    answer = self.composer.compose_vector(vector_result, query)
                missing = self._unknown_order(query)
                if missing is not None:
                    answer = (f"I couldn't find order {missing} in our records, so here is the general "
                              f"policy. {answer}")
            else:
                passage = self._policy_passage(verdict, vector_result, query) if verdict else None
                answer = self.composer.compose_hybrid(verdict, order, sql_result, vector_result, query, passage)
        else:
            answer = self.llm.generate(built.prompt_text)
        timings["generate"] = (time.perf_counter() - t) * 1000
        timings["total"] = (time.perf_counter() - start) * 1000

        return RAGResponse(
            query=query,
            route=decision.route,
            confidence=decision.confidence,
            routing_method=decision.method,
            sql_result=sql_result,
            vector_result=vector_result,
            prompt_text=built.prompt_text,
            answer=answer,
            probabilities=decision.probabilities,
            fell_back=decision.fell_back,
            policy_verdict=verdict,
            target_order=order,
            expanded_query=self.vector_store.prepare(query) if vector_result is not None else "",
            citations=sorted(set(re.findall(r"\[([^\]]+)\]", answer))),
            abstained=answer.startswith("I couldn't"),
            provider=self.cfg.llm.provider,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )

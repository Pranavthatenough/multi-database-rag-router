"""
query_router.py
Classifies an incoming query into one of three routes:
    "sql"     -> structured lookup only (order status, customer records, prices)
    "vector"  -> unstructured knowledge only (policies, FAQs, how-tos)
    "hybrid"  -> needs both a specific record AND policy knowledge

Classifier backends (cfg.router.classifier):
    "rule_based"    keyword heuristics, no training data needed
    "tfidf_logreg"  the original word TF-IDF + logistic regression
    "entity_aware"  the default. Before classifying, specific values are
                    replaced with placeholders ("order 1042" -> "order ORDER_ID",
                    "Grace Chen" -> "PERSON"), so the model learns the shape of
                    a question instead of memorising IDs. Word and character
                    n-grams are combined with database-grounded signals: does
                    the question name a real order, customer or product, does
                    it ask for a count, and does it use policy vocabulary?

The router is trained on templated queries and scored on hand-written test
queries it has never seen (data/router_test.json).
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import Config

CLASSIFIERS = ("rule_based", "tfidf_logreg", "entity_aware")
ROUTES = ("hybrid", "sql", "vector")

POLICY_KEYWORDS = [
    "policy", "return", "refund", "warranty", "shipping", "discount",
    "password", "account", "payment", "eligible", "coverage", "claim",
]
ENTITY_KEYWORDS = ["order", "customer"]

POLICY_TERMS = re.compile(
    r"\b(polic\w*|return\w*|refund\w*|warrant\w*|guarantee\w*|cover\w*|eligib\w*|cancel\w*|call off|"
    r"back out|send\w* back|window|too late|still|qualif\w*|claim|defect\w*|faulty|broken|damaged?|"
    r"late|delayed|options?|allowed|able to|possible)\b", re.I)
AGGREGATE_TERMS = re.compile(
    r"\b(how many|count|number of|total|spent|revenue|average|mean|most|top|best|list|show|"
    r"which|what did|history|all)\b", re.I)
PERMISSION_TERMS = re.compile(r"^(can|could|am i|is it|would|will|may|should|does|do i)\b", re.I)


@dataclass
class RouteDecision:
    route: str            # "sql" | "vector" | "hybrid"
    confidence: float
    method: str           # classifier that made the decision
    probabilities: Dict[str, float] = field(default_factory=dict)
    fell_back: bool = False   # True if confidence was below the threshold


class EntityFeaturizer:
    """Delexicalises queries and computes database-grounded entity features."""

    FEATURE_NAMES = ["order_id", "customer_ref", "person", "product", "category", "status",
                     "time", "policy_terms", "aggregate_terms", "permission", "generic_order"]

    def __init__(self, sql_store=None):
        self.sql_store = sql_store

    def _entities(self, query: str) -> Dict:
        if self.sql_store is not None:
            try:
                return self.sql_store.extract_entities(query).as_dict()
            except Exception:
                pass
        ent = {}
        if re.search(r"\b(?:order|purchase)\s*(?:#|no\.?|number)?\s*\d{3,6}\b|#\s*\d{3,6}\b|\b\d{4}\b", query, re.I):
            ent["order_id"] = 1
        if re.search(r"\bcustomer\s*(?:#|id)?\s*\d{1,4}\b", query, re.I):
            ent["customer_id"] = 1
        return ent

    def delexicalise(self, query: str, ent: Optional[Dict] = None) -> str:
        ent = self._entities(query) if ent is None else ent
        q = query
        q = re.sub(r"\bcustomer\s*(?:#|id|number|no\.?)?\s*\d{1,4}('s)?\b", r"customer CUSTOMER_REF\1", q, flags=re.I)
        q = re.sub(r"#\s*\d{3,6}\b|\b\d{4,6}\b", " ORDER_ID ", q)
        if ent.get("customer_name"):
            q = re.sub(re.escape(ent["customer_name"]), " PERSON ", q, flags=re.I)
        if ent.get("product"):
            q = re.sub(re.escape(ent["product"]), " PRODUCT ", q, flags=re.I)
        return " ".join(q.split())

    def features(self, query: str, ent: Optional[Dict] = None) -> List[float]:
        ent = self._entities(query) if ent is None else ent
        q = query.lower()
        return [
            float("order_id" in ent),
            float("customer_id" in ent),
            float("customer_name" in ent),
            float("product" in ent),
            float("category" in ent),
            float("status" in ent),
            float("month" in ent or "year" in ent),
            min(len(POLICY_TERMS.findall(q)), 3) / 3,
            min(len(AGGREGATE_TERMS.findall(q)), 3) / 3,
            float(bool(PERMISSION_TERMS.search(q.strip()))),
            float(bool(re.search(r"\b(an|my|a)\s+order\b", q)) and "order_id" not in ent),
        ]


class QueryRouter:
    def __init__(self, cfg: Config, sql_store=None):
        self.cfg = cfg
        self.featurizer = EntityFeaturizer(sql_store)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[LogisticRegression] = None
        self._trained = False
        self._trained_as: Optional[str] = None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _load(self, name: str) -> List[Tuple[str, str]]:
        with open(os.path.join(self.cfg.paths.data_dir, f"{name}.json")) as f:
            return [(d["query"], d["label"]) for d in json.load(f)]

    def load_labeled_queries(self) -> List[Tuple[str, str]]:
        return self._load("labeled_queries")

    def load_test_queries(self) -> Optional[List[Tuple[str, str]]]:
        path = os.path.join(self.cfg.paths.data_dir, "router_test.json")
        return self._load("router_test") if os.path.exists(path) else None

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    def _matrix(self, queries: List[str], fit: bool = False):
        if self.cfg.router.classifier == "tfidf_logreg":
            if fit:
                self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                return self.vectorizer.fit_transform(queries)
            return self.vectorizer.transform(queries)

        entities = [self.featurizer._entities(q) for q in queries]
        delex = [self.featurizer.delexicalise(q, e) for q, e in zip(queries, entities)]
        structural = csr_matrix(np.array([self.featurizer.features(q, e)
                                          for q, e in zip(queries, entities)]) * 2.0)
        if fit:
            # Stop words are kept: "can I", "is it" and "how many" carry the route
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                                   sublinear_tf=True, min_df=2)
            words = self.vectorizer.fit_transform(delex)
            chars = self.char_vectorizer.fit_transform(delex)
        else:
            words = self.vectorizer.transform(delex)
            chars = self.char_vectorizer.transform(delex)
        return hstack([words, chars * 0.5, structural]).tocsr()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, examples: List[Tuple[str, str]]) -> None:
        if self.cfg.router.classifier == "rule_based":
            return
        queries = [q for q, _ in examples]
        labels = [label for _, label in examples]
        X = self._matrix(queries, fit=True)
        balanced = self.cfg.router.classifier == "entity_aware"
        self.classifier = LogisticRegression(max_iter=2000, C=4.0 if balanced else 1.0,
                                             class_weight="balanced" if balanced else None)
        self.classifier.fit(X, labels)
        self._trained = True
        self._trained_as = self.cfg.router.classifier

    def train(self, examples: List[Tuple[str, str]] = None) -> float:
        """
        Train on the templated queries and return accuracy on queries the
        router has not seen: the hand-written test set when it exists,
        otherwise a held-out split of the training examples.
        """
        if examples is None:
            examples = self.load_labeled_queries()
            test = self.load_test_queries()
            if test:
                self.fit(examples)
                return self.evaluate(test)
        labels = [label for _, label in examples]
        try:
            train, held = train_test_split(examples, test_size=0.25, random_state=self.cfg.router.seed,
                                           stratify=labels)
        except ValueError:
            train, held = train_test_split(examples, test_size=0.25, random_state=self.cfg.router.seed)
        self.fit(train)
        return self.evaluate(held)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def classify_rule_based(self, query: str) -> RouteDecision:
        query_lower = query.lower()
        has_entity = any(k in query_lower for k in ENTITY_KEYWORDS)
        has_policy = any(k in query_lower for k in POLICY_KEYWORDS)
        if has_entity and has_policy:
            return RouteDecision("hybrid", 0.7, "rule_based")
        if has_entity:
            return RouteDecision("sql", 0.7, "rule_based")
        if has_policy:
            return RouteDecision("vector", 0.7, "rule_based")
        return RouteDecision("vector", 0.4, "rule_based")

    def classify(self, query: str) -> RouteDecision:
        if self.cfg.router.classifier == "rule_based" or not self._trained:
            return self.classify_rule_based(query)
        if self._trained_as != self.cfg.router.classifier:
            raise RuntimeError(f"Router was trained as '{self._trained_as}', "
                               f"but config now says '{self.cfg.router.classifier}'. Retrain it.")

        probs = self.classifier.predict_proba(self._matrix([query]))[0]
        classes = [str(c) for c in self.classifier.classes_]
        distribution = {c: float(p) for c, p in zip(classes, probs)}
        best = int(np.argmax(probs))
        route, confidence = classes[best], float(probs[best])
        if confidence < self.cfg.router.confidence_threshold:
            # Low confidence: searching both sources is safer than missing context
            return RouteDecision("hybrid", confidence, self.cfg.router.classifier, distribution, True)
        return RouteDecision(route, confidence, self.cfg.router.classifier, distribution)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, examples: List[Tuple[str, str]] = None) -> float:
        """Routing accuracy against labelled examples, using the current classify()."""
        if examples is None:
            examples = self.load_test_queries() or self.load_labeled_queries()
        correct = sum(self.classify(q).route == label for q, label in examples)
        return correct / len(examples)

    def predictions(self, examples: List[Tuple[str, str]]) -> List[str]:
        return [self.classify(q).route for q, _ in examples]

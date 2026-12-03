"""
vector_store.py
Retrieval over the policy / FAQ documents.

Documents are split into passages (one per paragraph, prefixed with the
document title), so the answer comes back as the paragraph that actually
contains it rather than a whole document.

Retrievers (cfg.vector.retriever):
  "tfidf"   word TF-IDF + cosine similarity (the original approach)
  "bm25"    Okapi BM25 with light stemming, the standard lexical baseline
  "hybrid"  reciprocal rank fusion of BM25 and character n-gram TF-IDF.
            Character n-grams match word forms BM25 misses ("returnable"
            vs "return", "cancelled" vs "cancellation"), and fusion keeps
            the strengths of both without having to tune score scales.
  "dense"   sentence-transformers embeddings, fused with BM25. Optional:
            needs `pip install sentence-transformers` and a model download.

Everything except "dense" runs offline with no downloads.
"""

import glob
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import Config
from src.query_expansion import expand

try:  # Snowball (Porter 2) stemmer when available, light suffix stripping otherwise
    import snowballstemmer
    _SNOWBALL = snowballstemmer.stemmer("english")
except ImportError:  # pragma: no cover
    _SNOWBALL = None

RETRIEVERS = ("tfidf", "bm25", "hybrid", "dense")


@dataclass
class RetrievedDoc:
    doc_id: str                      # source file, e.g. "return_policy.txt"
    text: str                        # the passage
    score: float
    chunk_id: str = ""               # e.g. "return_policy.txt#2"
    title: str = ""


@dataclass
class VectorResult:
    docs: List[RetrievedDoc] = field(default_factory=list)
    retriever: str = ""

    def as_context_text(self) -> str:
        if not self.docs:
            return "No relevant documents were found."
        return "\n\n".join(f"[{d.doc_id}] (score={d.score:.2f})\n{d.text}" for d in self.docs)


@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.title}. {self.text}"


# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------

_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "able", "ible", "ies", "ied",
             "ers", "er", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """Very light suffix stripping, enough to join "returns/returned/returnable"."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> List[str]:
    words = [w for w in re.findall(r"[a-z0-9$%]+(?:[-'][a-z0-9]+)*", text.lower())
             if w not in ENGLISH_STOP_WORDS]
    if _SNOWBALL is not None:
        return _SNOWBALL.stemWords(words)
    return [stem(w) for w in words]


def split_passages(doc_id: str, text: str) -> List[Passage]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    if not blocks:
        return []
    title, paragraphs = blocks[0], blocks[1:] or blocks[:1]
    return [Passage(f"{doc_id}#{i}", doc_id, title, " ".join(p.split()))
            for i, p in enumerate(paragraphs)]


# ---------------------------------------------------------------------------
# Retrievers: each returns one relevance score per passage
# ---------------------------------------------------------------------------

class TfidfRetriever:
    def __init__(self, texts: List[str], analyzer: str = "word", ngram_range=(1, 1)):
        kwargs = dict(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True)
        if analyzer == "word":
            kwargs["stop_words"] = "english"
        self.vectorizer = TfidfVectorizer(**kwargs)
        self.matrix = self.vectorizer.fit_transform(texts)

    def scores(self, query: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([query]), self.matrix).flatten()


class BM25Retriever:
    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = self.lengths.mean() if len(self.docs) else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc.get(term, 0)
                if tf:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                    out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out


class DenseRetriever:
    def __init__(self, texts: List[str], model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as err:
            raise ImportError("The dense retriever needs `pip install sentence-transformers`") from err
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode(texts, normalize_embeddings=True)

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True)
        return (self.matrix @ q.T).flatten()


def reciprocal_rank_fusion(score_lists: List[np.ndarray], k: int = 60) -> np.ndarray:
    """Combine rankings: each passage gets sum(1 / (k + rank)) over the retrievers."""
    fused = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        ranks = np.empty(len(scores))
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        fused += np.where(scores > 0, 1.0 / (k + ranks), 0.0)
    return fused


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class VectorStore:
    def __init__(self, cfg: Config, retriever: Optional[str] = None, expand_queries: Optional[bool] = None):
        self.cfg = cfg
        self.retriever = retriever or cfg.vector.retriever
        self.expand_queries = cfg.vector.query_expansion if expand_queries is None else expand_queries
        if self.retriever not in RETRIEVERS:
            raise ValueError(f"Unknown retriever '{self.retriever}'. Use one of {RETRIEVERS}.")

        self.doc_ids: List[str] = []
        self.doc_texts: List[str] = []
        self.passages: List[Passage] = []
        self._load_docs()

        texts = [p.indexed_text for p in self.passages]
        self._backends: Dict[str, object] = {}
        if texts:
            if self.retriever == "tfidf":
                self._backends["tfidf"] = TfidfRetriever(texts)
            else:
                self._backends["bm25"] = BM25Retriever(texts)
            if self.retriever == "hybrid":
                self._backends["char"] = TfidfRetriever(texts, analyzer="char_wb", ngram_range=(3, 5))
            if self.retriever == "dense":
                self._backends["dense"] = DenseRetriever(texts, cfg.vector.dense_model)

    def _load_docs(self) -> None:
        for path in sorted(glob.glob(os.path.join(self.cfg.paths.docs_dir, "*.txt"))):
            with open(path) as f:
                text = f.read()
            doc_id = os.path.basename(path)
            self.doc_ids.append(doc_id)
            self.doc_texts.append(text)
            self.passages.extend(split_passages(doc_id, text))

    DOMAIN_WORDS = ("order purchase item product return refund exchange cancel ship delivery deliver "
                    "track package parcel warranty guarantee defect damage broken missing account "
                    "password login email address pay payment card bank discount code promo coupon "
                    "price sale gift privacy data customs international express store support policy "
                    "fee charge money cost receipt label")

    @property
    def domain_vocab(self) -> set:
        if not hasattr(self, "_domain_vocab"):
            from src.query_expansion import THESAURUS
            text = " ".join([self.DOMAIN_WORDS] + [p.title for p in self.passages] + [t for _, t in THESAURUS])
            self._domain_vocab = set(tokenize(text))
        return self._domain_vocab

    def on_topic(self, query: str) -> bool:
        """Does the (expanded) question use any store / policy vocabulary?"""
        return bool(set(tokenize(self.prepare(query))) & self.domain_vocab)

    def prepare(self, query: str) -> str:
        """The query text actually scored (after optional thesaurus expansion)."""
        return expand(query) if self.expand_queries else query

    def score_all(self, query: str) -> Dict[str, np.ndarray]:
        """Raw scores from every backend, for inspection and the dashboard."""
        prepared = self.prepare(query)
        return {name: backend.scores(prepared) for name, backend in self._backends.items()}

    def _ranked(self, query: str) -> List[tuple]:
        """(passage index, score) pairs above the relevance floor, best first."""
        raw = self.score_all(query)
        if self.retriever == "tfidf":
            scores = raw["tfidf"]
            keep = scores >= self.cfg.vector.min_similarity
        elif self.retriever == "bm25":
            scores = raw["bm25"]
            keep = scores > 0
        else:
            other = raw.get("char") if self.retriever == "hybrid" else raw.get("dense")
            scores = reciprocal_rank_fusion([raw["bm25"], other], k=self.cfg.vector.rrf_k)
            # Relevance floor: some word overlap, or a strong character / semantic match
            keep = (raw["bm25"] > 0) | (other >= max(self.cfg.vector.min_similarity, 0.3))
            # Off-topic questions ("what is the meaning of life?") can share one accidental
            # word with a policy ("means"). If the question has no store vocabulary at all
            # and no strong character match, return nothing rather than a random passage.
            if not self.on_topic(query) and other.max() < 0.3:
                return []
        order = [i for i in np.argsort(-scores, kind="stable") if keep[i]]
        return [(i, float(scores[i])) for i in order]

    def search(self, query: str, top_k: int = None) -> VectorResult:
        if not self.passages:
            return VectorResult(docs=[], retriever=self.retriever)
        top_k = top_k or self.cfg.vector.top_k
        docs = []
        for i, score in self._ranked(query)[:top_k]:
            p = self.passages[i]
            docs.append(RetrievedDoc(doc_id=p.doc_id, text=p.text, score=score,
                                     chunk_id=p.chunk_id, title=p.title))
        return VectorResult(docs=docs, retriever=self.retriever)

    def doc_overview(self, doc_id: str, n: int = 2) -> List[RetrievedDoc]:
        """The first passages of a document, in order (for "what is your X policy?")."""
        passages = [p for p in self.passages if p.doc_id == doc_id][:n]
        return [RetrievedDoc(p.doc_id, p.text, 1.0, p.chunk_id, p.title) for p in passages]

    # ---- evaluation ----

    def evaluate(self, examples: List[dict], ks=(1, 3)) -> Dict[str, float]:
        """
        examples: [{"query", "relevant_doc", "answer_phrase"}].
        passage_recall@k: the answering passage (contains answer_phrase) is in the top k
        doc_hit@k:        any passage from the right document is in the top k
        mrr:              mean reciprocal rank of the answering passage
        """
        out = {f"passage_recall@{k}": 0.0 for k in ks}
        out.update({f"doc_hit@{k}": 0.0 for k in ks})
        out["mrr"] = 0.0
        for ex in examples:
            ranked = [self.passages[i] for i, _ in self._ranked(ex["query"])]
            phrase = ex.get("answer_phrase", "").lower()
            answer_rank = next((r for r, p in enumerate(ranked, 1)
                                if p.doc_id == ex["relevant_doc"] and phrase in p.text.lower()), None)
            doc_rank = next((r for r, p in enumerate(ranked, 1) if p.doc_id == ex["relevant_doc"]), None)
            for k in ks:
                out[f"passage_recall@{k}"] += answer_rank is not None and answer_rank <= k
                out[f"doc_hit@{k}"] += doc_rank is not None and doc_rank <= k
            out["mrr"] += 1 / answer_rank if answer_rank else 0
        return {k: v / max(len(examples), 1) for k, v in out.items()}

    def precision_at_k(self, eval_examples: List[dict], k: int = 1) -> float:
        """Original document-level metric: the relevant document is in the top k."""
        if not eval_examples:
            return 0.0
        return self.evaluate(eval_examples, ks=(k,))[f"doc_hit@{k}"]

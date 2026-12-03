# Multi-Database RAG Router

[![CI](https://github.com/Pranavthatenough/multi-database-rag-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranavthatenough/multi-database-rag-router/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)

A question-answering system for an online store that decides **where to look before it answers**. Questions about specific records go to a **SQL database**, general questions go to **policy documents**, and questions that need both ("Can I still return order 1023?") get the order record, the policy, and a **policy check that applies the rule to that order**. Every answer cites its sources, every SQL query runs in a **read-only sandbox**, and the whole system runs offline with no API key.

<p align="center">
  <img src="docs/images/dashboard-ask.png" width="820" alt="Dashboard: route map showing a warranty question routed to both the orders database and the policy documents, followed by the cited answer">
</p>

---

## Key findings

Every number below is measured on questions the system was **not trained or tuned on**, and is reproduced by one command (`python experiments/run_benchmark.py`).

1. **Routing accuracy from 66% to 94%.** The original TF-IDF router sent 21 of 30 plain policy questions to the wrong place. The new entity-aware router gets 85 of 90 hand-written test questions right, and reaches 89% with only 30 training queries (the original manages 43%).
2. **End-to-end answers from 38% to 96% correct.** On 47 questions whose correct answers are computed directly from the database, the upgraded system answers 45 correctly, against 18 for the original configuration. Hybrid questions go from 14% to 100%.
3. **Retrieval nearly doubles on fresh questions.** On questions written *after* the retrieval system was finished, MRR rises from 0.33 to 0.63 and the answering passage lands in the top 3 79% of the time instead of 38%.
4. **The SQL sandbox blocked all 16 attack queries**, including injected second statements, PRAGMA reads, native-extension loading and a never-ending recursive query. The database was unchanged afterwards.
5. **Answers got shorter and verifiable.** The median answer dropped from 1,127 characters of pasted context to a 135-character sentence, and every answer now cites the table or document it came from.

---

## The problem

Most RAG demos assume a single knowledge source. Real support systems have several: structured records (orders, customers, prices) and unstructured knowledge (return, warranty and shipping policies). A question might need one, the other, or both:

| Question | Route | What it needs |
|---|---|---|
| "How many orders has customer 5 placed?" | `sql` | A count from the database |
| "Do you deliver abroad?" | `vector` | The international shipping policy |
| "Can I still return order 1023?" | `hybrid` | The order's delivery date **and** the 30-day return rule, applied together |

Sending everything to one retriever wastes calls and misses context. Routing first, then retrieving from the right place, gives better answers faster.

---

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Entity-aware<br/>router}
    R -- sql --> S[SQL intent parser<br/>20 intents]
    R -- vector --> V[Hybrid retrieval<br/>BM25 + char n-grams<br/>+ query expansion]
    R -- hybrid --> S
    R -- hybrid --> V
    S --> X[(Read-only<br/>SQL sandbox)]
    X --> P[Policy engine<br/>returns, warranty,<br/>cancellation]
    V --> P
    X --> A[Answer composer<br/>cited, grounded]
    V --> A
    P --> A
```

1. **Route.** The router replaces specific values with placeholders ("order 1042" becomes "order ORDER_ID", "Grace Chen" becomes "PERSON") so it learns the *shape* of a question, then combines word and character n-grams with database-grounded signals: does the question name a real order, customer or product, ask for a count, or use policy vocabulary? Below 50% confidence it searches both sources to be safe.
2. **Query the database.** Instead of letting a model write free-form SQL, the store recognises an intent (order details, counts, totals, best sellers, orders in a month, and more) and fills a parameterised template. Entities are checked against the data, so "2026" is a year rather than an order ID.
3. **Retrieve passages.** Documents are split into paragraphs. A hybrid retriever fuses BM25 and character n-gram TF-IDF with reciprocal rank fusion, after a customer-support thesaurus expands everyday phrases ("deliver abroad", "send it back") into policy vocabulary.
4. **Check the policy.** For hybrid questions, the policy engine applies the actual rule to the actual order: "delivered 18 days ago, inside the 30-day window, so yes."
5. **Answer.** The offline composer writes a direct answer using only the retrieved facts and cites each one. It abstains on off-topic questions instead of guessing. Plug in an LLM and it receives a route-specific prompt that includes the policy verdict and an instruction to cite.

---

## What's new in this version

**Routing**
- Entity-aware router with delexicalisation and database-grounded features ([`src/query_router.py`](src/query_router.py))
- Router decisions include the full probability distribution and whether the low-confidence fallback fired

**Structured data**
- 20 SQL intents, including counts, totals, averages, top-N, largest and latest orders, month and year filters ([`src/sql_store.py`](src/sql_store.py))
- A five-layer SQL sandbox: single SELECT only, read-only connection, SQLite authorizer allow-list, time limit and row cap ([`src/sql_safety.py`](src/sql_safety.py))
- Optional LLM-written SQL for questions no template covers, always run inside the sandbox

**Unstructured data**
- Passage-level retrieval with TF-IDF, BM25, hybrid fusion or dense embeddings ([`src/vector_store.py`](src/vector_store.py))
- Customer-support thesaurus for query expansion ([`src/query_expansion.py`](src/query_expansion.py))
- Question-level abstention for off-topic queries

**Answers**
- Policy engine for returns, warranties, cancellations, damaged items and late deliveries ([`src/policy_engine.py`](src/policy_engine.py))
- Grounded, cited offline answers ([`src/answer_composer.py`](src/answer_composer.py))
- Works with any OpenAI-compatible LLM: OpenAI, Ollama, vLLM, LM Studio

**Interfaces and evaluation**
- REST API ([`src/api.py`](src/api.py)) and an interactive dashboard ([`app/`](app/))
- Leak-free evaluation sets and a reproducible benchmark ([`experiments/run_benchmark.py`](experiments/run_benchmark.py))
- 118 tests and GitHub Actions CI on Python 3.10 and 3.12

---

## Results

Full tables: [`results/RESULTS.md`](results/RESULTS.md). Raw numbers: [`results/benchmark.json`](results/benchmark.json).

### Routing

<p align="center"><img src="results/routing.png" width="820" alt="Routing accuracy and learning curve"></p>

| Router | Accuracy on 90 unseen questions | F1 sql | F1 vector | F1 hybrid |
|---|---|---|---|---|
| Rule-based | 63% | 0.60 | 0.72 | 0.52 |
| TF-IDF + logistic regression (original) | 66% | 0.81 | 0.46 | 0.64 |
| **Entity-aware (new)** | **94%** | **0.95** | **0.92** | **0.97** |

The remaining five errors are genuinely ambiguous, for example "How many years is the desk warranty?", which names a product but is really a policy question.

### Retrieval

<p align="center"><img src="results/retrieval.png" width="820" alt="Retrieval MRR with and without query expansion"></p>

| Retriever | Expansion | Fresh recall@1 | Fresh recall@3 | Fresh MRR |
|---|---|---|---|---|
| TF-IDF (original) | no | 0.25 | 0.38 | 0.33 |
| BM25 | yes | 0.50 | 0.67 | 0.62 |
| **Hybrid BM25 + char n-grams** | **yes** | **0.50** | **0.79** | **0.63** |

"Fresh" questions were written after the thesaurus was frozen. On the development questions the thesaurus was written against, the same system scores 0.94 MRR, which is why that number isn't the headline.

### End to end

<p align="center"><img src="results/end_to_end.png" width="680" alt="End-to-end answer accuracy, original vs upgraded"></p>

| | Original configuration | Upgraded system |
|---|---|---|
| Answer accuracy (47 questions) | 38% | **96%** |
| Routed correctly | 57% | 98% |
| Answers with a citation | 66% | 100% |
| Median answer length | 1,127 characters | 135 characters |
| Median latency | 1.3 ms | 2.2 ms |

The original configuration is the old router, TF-IDF retrieval and raw-context answers, with no policy engine, run on the same data. The expected facts for each question are computed straight from the database, not written by hand.

---

## Getting started

```bash
git clone https://github.com/Pranavthatenough/multi-database-rag-router.git
cd multi-database-rag-router

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_sample_data --data-dir data
```

### Command line

```bash
python main.py --mode demo                    # 12 example questions, transcript in outputs/
python main.py --mode interactive --trace     # ask your own, with every step shown
python main.py --mode eval                    # routing, retrieval and end-to-end evaluation

# Compare against the original components
python main.py --mode demo --classifier tfidf_logreg --retriever tfidf --no-expansion --llm extractive
```

### Dashboard

```bash
streamlit run app/dashboard.py
```

| Page | What you can do |
|---|---|
| **Ask** | Ask a question and watch the route light up, then inspect the router's confidence, the exact SQL and parameters, the expanded query, ranked passages, the policy verdict and time per step |
| **Benchmarks** | Explore the routing, retrieval and end-to-end results, including confusion matrices and the misrouted questions |
| **SQL sandbox** | Try to break the database and see which of the five safety layers stops you |

The sidebar switches between the new and original router, retriever and answer modes, so you can compare them on the same question.

<p align="center"><img src="docs/images/dashboard-sandbox.png" width="760" alt="SQL sandbox blocking an injected second statement"></p>

### REST API

```bash
uvicorn src.api:app --reload
```

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"query": "Can I still return order 1023?", "trace": true}'
```

| Endpoint | Returns |
|---|---|
| `GET /health` | Status, active router and retriever, document count, reference date |
| `POST /route` | The route and the router's probabilities |
| `POST /ask` | Answer, route, confidence, citations and latency; `"trace": true` adds every step |

Interactive docs are at `http://localhost:8000/docs`.

### Using a real LLM

```bash
pip install openai

export OPENAI_API_KEY=sk-...
python main.py --mode demo --llm openai --llm-model gpt-4o-mini

# Or a local model through Ollama
python main.py --mode demo --llm openai --llm-base-url http://localhost:11434/v1 --llm-model llama3.1

# Let the LLM write SQL for questions no template covers (still sandboxed)
python main.py --mode interactive --llm openai --allow-llm-sql
```

### Reproducing the benchmark

```bash
python experiments/run_benchmark.py     # about 10 seconds; rewrites results/
pytest -v                               # 118 tests
```

---

## Command-line options

| Flag | Default | Description |
|---|---|---|
| `--mode` | `demo` | `demo`, `interactive` or `eval` |
| `--classifier` | `entity_aware` | `entity_aware`, `tfidf_logreg` or `rule_based` |
| `--retriever` | `hybrid` | `hybrid`, `bm25`, `tfidf` or `dense` (needs `sentence-transformers`) |
| `--no-expansion` | off | Disable thesaurus query expansion |
| `--llm` | `grounded` | `grounded` (offline, cited), `extractive` (raw context) or `openai` |
| `--llm-model` | `gpt-4o-mini` | Model name for `--llm openai` |
| `--llm-base-url` | none | Any OpenAI-compatible server |
| `--allow-llm-sql` | off | Let the LLM write sandboxed SQL for unrecognised questions |
| `--confidence-threshold` | `0.5` | Below this, the router searches both sources |
| `--top-k` | `3` | Passages retrieved |
| `--trace` | off | Show every step in interactive mode |
| `--data-dir` / `--output-dir` | `data` / `outputs` | Input and output folders |

---

## Data

`python -m src.generate_sample_data` builds everything from a fixed reference date (30 November 2026), so results are reproducible:

| File | Contents |
|---|---|
| `company.db` | 60 customers, 20 products (with warranty lengths and final-sale flags), 300 orders with order and delivery dates |
| `docs/*.txt` | 12 policy documents, split into 39 passages |
| `labeled_queries.json` | 515 templated router-training queries |
| `router_test.json` | 90 hand-written test questions, phrased unlike any template |
| `retrieval_eval.json` / `retrieval_test.json` | 40 development and 24 fresh retrieval questions, each with the phrase the answering passage must contain |
| `e2e_eval.json` | 47 end-to-end questions whose expected facts are computed from the database |

The original version scored the router on the same 50 queries it trained on. Every evaluation here uses data the component never saw.

---

## Project structure

```
multi-database-rag-router/
├── main.py                      # CLI: demo, interactive, eval
├── src/
│   ├── query_router.py          # Rule-based, TF-IDF and entity-aware routers
│   ├── sql_store.py             # Intent and entity recognition, SQL templates
│   ├── sql_safety.py            # Read-only SQL sandbox
│   ├── vector_store.py          # Passage retrieval: TF-IDF, BM25, hybrid, dense
│   ├── query_expansion.py       # Customer-support thesaurus
│   ├── policy_engine.py         # Return, warranty, cancellation and delivery rules
│   ├── answer_composer.py       # Grounded, cited offline answers
│   ├── prompt_builder.py        # Route-specific LLM prompts
│   ├── llm_client.py            # Extractive and OpenAI-compatible backends
│   ├── rag_pipeline.py          # Orchestration and the full trace
│   ├── evaluation.py            # Routing, retrieval and end-to-end evaluation
│   ├── api.py                   # FastAPI service
│   ├── generate_sample_data.py  # Database, documents and evaluation sets
│   └── config.py, metrics.py, utils.py
├── app/                         # Streamlit dashboard (Ask, Benchmarks, SQL sandbox)
├── experiments/run_benchmark.py # Reproduces results/
├── results/                     # Committed benchmark results and charts
├── tests/                       # 118 tests
└── .github/workflows/ci.yml     # CI on Python 3.10 and 3.12
```

---

## Design decisions

- **Templates instead of free-form text-to-SQL.** Generated SQL is the main safety risk in a system like this. Fixed, parameterised templates cover the common questions safely, and the optional LLM path still runs inside the sandbox.
- **Defence in depth for SQL.** Five independent layers, so a gap in one is caught by the next. The read-only connection alone makes writes impossible.
- **Delexicalisation.** Order numbers and names carry no routing information, so replacing them with placeholders stops the classifier memorising them. This is the main reason the router generalises from 30 examples.
- **Policy rules as code.** Return windows and warranty periods are arithmetic on dates, which a retriever cannot do. A small rule engine is exact, testable and explains itself.
- **Abstain rather than guess.** If a question has no store vocabulary and no strong match, the answer says so instead of returning the least-bad passage.
- **Honest evaluation.** The thesaurus was frozen before the fresh retrieval questions were written, and both scores are reported.

---

## Limitations

- **Synthetic data.** The database, documents and questions are generated. Real customer phrasing is messier.
- **The thesaurus only knows what it lists.** On fresh questions half of the top answers are still wrong (recall@1 0.50). For example, "covered against faults" isn't recognised as a warranty question. A dense embedding model (`--retriever dense`) is the natural next step, but it couldn't be benchmarked in the offline build environment.
- **Templates cover common questions only.** Unusual structured questions fall back to "I couldn't tell which order you mean" unless an LLM is configured to write SQL.
- **Policy rules are hard-coded.** If a policy document changes, the matching rule in `policy_engine.py` must change too.
- **Small evaluation sets.** 90 routing, 24 fresh retrieval and 47 end-to-end questions. One question is about 1 to 4 percentage points.

---

## Future work

- Benchmark dense and cross-encoder retrieval against the hybrid retriever
- Generate policy rules from the documents, with tests that fail when they drift apart
- Learn the thesaurus from logged queries instead of writing it by hand
- Multi-turn conversations ("and what about my other order?")
- Collect real user questions and retrain the router on them

---

## References

- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, 2009
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020
- Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019
- Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey*, 2023

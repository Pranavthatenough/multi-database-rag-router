"""
main.py
CLI entry point for the Multi-Database RAG Router project.

Modes:
    demo         Run a fixed batch of example queries, print each routing
                 decision and answer, and save a markdown transcript to outputs/.
    interactive  A REPL for your own questions. Add --trace to see every step.
    eval         Evaluate routing (on unseen hand-written questions), retrieval
                 and end-to-end answers, saving JSON reports to outputs/.

Examples:
    python -m src.generate_sample_data --data-dir data
    python main.py --mode demo
    python main.py --mode eval
    python main.py --mode interactive --trace
    python main.py --mode demo --classifier rule_based --retriever tfidf
    python main.py --mode demo --llm openai                      # needs OPENAI_API_KEY
    python main.py --mode demo --llm openai --llm-base-url http://localhost:11434/v1 --llm-model llama3.1
"""

import argparse
import json
import os

from src.config import get_config
from src.evaluation import evaluate_end_to_end, evaluate_retrieval, evaluate_routing
from src.metrics import route_distribution
from src.query_router import CLASSIFIERS
from src.rag_pipeline import RAGPipeline
from src.utils import get_logger, set_seed
from src.vector_store import RETRIEVERS

logger = get_logger(__name__)

DEMO_QUERIES = [
    "What is the status of order 1023?",
    "What is your return policy?",
    "Can I return order 1023 given your return policy?",
    "How many orders has customer 5 placed?",
    "Do you ship internationally?",
    "Is customer 5's last order still eligible for a refund?",
    "What's the price of a Mechanical Keyboard?",
    "How do I reset my password?",
    "What are our top 3 best-selling products?",
    "Can Rahul Patel cancel his last order?",
    "Is order 1211 still under warranty?",
    "What is the meaning of life?",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Multi-Database RAG Router")
    parser.add_argument("--mode", choices=["demo", "interactive", "eval"], default="demo")
    parser.add_argument("--classifier", choices=CLASSIFIERS, default="entity_aware")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    parser.add_argument("--no-expansion", action="store_true", help="Disable thesaurus query expansion")
    parser.add_argument("--llm", choices=["grounded", "extractive", "openai"], default="grounded",
                        help="How answers are written. 'openai' works with any OpenAI-compatible API.")
    parser.add_argument("--use-openai", action="store_true", help="Shortcut for --llm openai")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--llm-base-url", default=None,
                        help="OpenAI-compatible server, e.g. http://localhost:11434/v1 for Ollama")
    parser.add_argument("--allow-llm-sql", action="store_true",
                        help="Let the LLM write (sandboxed) SQL for questions no template matches")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--trace", action="store_true", help="Print the full trace in interactive mode")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def build_config(args):
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    cfg.router.classifier = args.classifier
    cfg.router.confidence_threshold = args.confidence_threshold
    cfg.router.seed = args.seed
    cfg.vector.retriever = args.retriever
    cfg.vector.top_k = args.top_k
    cfg.vector.query_expansion = not args.no_expansion
    cfg.llm.provider = "openai" if args.use_openai else args.llm
    cfg.llm.openai_model = args.llm_model
    cfg.llm.base_url = args.llm_base_url
    cfg.sql.allow_llm_sql = args.allow_llm_sql
    return cfg


def run_demo(pipeline: RAGPipeline, cfg):
    lines = ["# Demo Query Results\n"]
    routes = []
    for query in DEMO_QUERIES:
        response = pipeline.answer(query)
        routes.append(response.route)
        logger.info(f"Query: {query!r} -> route={response.route} "
                    f"(confidence={response.confidence:.2f}, {response.timings_ms['total']:.1f}ms)")
        lines.append(f"## {query}")
        lines.append(f"- **Route:** `{response.route}` (confidence {response.confidence:.2f}, "
                     f"{response.routing_method}, {response.timings_ms['total']:.1f} ms)")
        if response.sql_result is not None and response.sql_result.sql_used:
            lines.append(f"- **SQL:** `{response.sql_result.sql_used}` params={list(response.sql_result.params)}")
        if response.vector_result is not None and response.vector_result.docs:
            lines.append("- **Passages:** " + ", ".join(d.chunk_id for d in response.vector_result.docs))
        lines.append(f"\n{response.answer}\n")

    out_path = os.path.join(cfg.paths.output_dir, "demo_results.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved demo transcript to {out_path}")
    logger.info(f"Route distribution: {route_distribution(routes)}")


def run_interactive(pipeline: RAGPipeline, trace: bool = False):
    print("Multi-Database RAG Router: interactive mode. Type 'exit' to quit.\n")
    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        response = pipeline.answer(query)
        print(f"\n[route={response.route}, confidence={response.confidence:.2f}, "
              f"{response.timings_ms['total']:.1f} ms]")
        if trace:
            if response.sql_result is not None:
                print(f"  intent: {response.sql_result.intent}  entities: {response.sql_result.entities}")
                if response.sql_result.sql_used:
                    print(f"  sql: {response.sql_result.sql_used}  params={list(response.sql_result.params)}")
            if response.vector_result is not None:
                print(f"  expanded query: {response.expanded_query}")
                for d in response.vector_result.docs:
                    print(f"  passage {d.chunk_id} score={d.score:.3f}")
            if response.policy_verdict is not None:
                print(f"  policy: {response.policy_verdict.topic} -> {response.policy_verdict.allowed}")
        print(response.answer)
        print()


def run_eval(pipeline: RAGPipeline, cfg):
    reports = {
        "routing_eval.json": evaluate_routing(pipeline.router),
        "retrieval_eval.json": evaluate_retrieval(pipeline.vector_store, cfg.paths.data_dir),
        "e2e_eval.json": evaluate_end_to_end(pipeline, cfg.paths.data_dir),
    }
    for name, report in reports.items():
        with open(os.path.join(cfg.paths.output_dir, name), "w") as f:
            json.dump(report, f, indent=2)
    routing, retrieval, e2e = reports.values()
    logger.info(f"Routing accuracy on {routing['n']} unseen questions: {routing['accuracy']:.3f}")
    for split, metrics in retrieval.items():
        logger.info(f"Retrieval ({split}): recall@1={metrics['passage_recall@1']:.3f} "
                    f"recall@3={metrics['passage_recall@3']:.3f} MRR={metrics['mrr']:.3f}")
    logger.info(f"End-to-end answer accuracy: {e2e['accuracy']:.3f} ({e2e['correct']}/{e2e['n']})")
    logger.info(f"Saved reports to {cfg.paths.output_dir}/")


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    cfg = build_config(args)
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    if not os.path.exists(cfg.paths.sqlite_path):
        raise SystemExit(f"No data in '{cfg.paths.data_dir}'. Run: python -m src.generate_sample_data "
                         f"--data-dir {cfg.paths.data_dir}")

    logger.info(f"Config: mode={args.mode} | router={cfg.router.classifier} | retriever={cfg.vector.retriever} "
                f"| expansion={cfg.vector.query_expansion} | answers={cfg.llm.provider}")
    pipeline = RAGPipeline.build(cfg)

    if args.mode == "demo":
        run_demo(pipeline, cfg)
    elif args.mode == "interactive":
        run_interactive(pipeline, trace=args.trace)
    else:
        run_eval(pipeline, cfg)
    logger.info("Done.")


if __name__ == "__main__":
    main()

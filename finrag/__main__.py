from __future__ import annotations

import argparse
import json
import os

import uvicorn

from finrag.agent import answer_question
from finrag.eval import run_demo_eval, run_eval
from finrag.ingest import ingest_ticker, load_default_index, rebuild_index


def main() -> None:
    parser = argparse.ArgumentParser(description="FinRAG")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Download and index SEC filings")
    ingest.add_argument("ticker")
    ingest.add_argument("--forms", default="10-K,10-Q")
    ingest.add_argument("--limit", type=int, default=3)

    ask = sub.add_parser("ask", help="Ask a question against the index")
    ask.add_argument("question")
    ask.add_argument("--ticker")

    sub.add_parser("reindex", help="Rebuild the index from downloaded filings")
    serve = sub.add_parser("serve", help="Start the web app")
    serve.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))

    evaluate = sub.add_parser("eval", help="Run a FinanceBench comparison")
    evaluate.add_argument("--limit", type=int, default=10)
    evaluate.add_argument("--company", default="")
    evaluate.add_argument("--seed", type=int, default=13)
    evaluate.add_argument("--demo", action="store_true", help="Score the loaded demo filings")

    args = parser.parse_args()
    if args.command == "ingest":
        forms = tuple(part.strip() for part in args.forms.split(",") if part.strip())
        print(json.dumps(ingest_ticker(args.ticker, forms=forms, limit_per_form=args.limit), indent=2))
    elif args.command == "reindex":
        print(json.dumps(rebuild_index(), indent=2))
    elif args.command == "ask":
        load_default_index()
        print(json.dumps(answer_question(args.question, ticker=args.ticker), indent=2))
    elif args.command == "serve":
        uvicorn.run("finrag.api:app", host=args.host, port=args.port, reload=False)
    elif args.command == "eval":
        if args.demo:
            print(json.dumps(run_demo_eval(), indent=2))
        else:
            print(json.dumps(run_eval(limit=args.limit, company=args.company or None, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()

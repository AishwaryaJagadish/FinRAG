from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from finrag.agent import answer_question
from finrag.config import WEB_DIR
from finrag.eval import latest_results
from finrag.ingest import ingest_ticker, load_default_index, rebuild_index
from finrag.llm import provider_status
from finrag.retrieve import INDEX

app = FastAPI(title="FinRAG", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


class IngestRequest(BaseModel):
    ticker: str = Field(..., examples=["AAPL"])
    forms: list[str] = Field(default_factory=lambda: ["10-K", "10-Q"])
    limit_per_form: int = 3


class AskRequest(BaseModel):
    question: str
    ticker: str | None = None
    strategy: str = "hybrid_rerank"


@app.on_event("startup")
def startup() -> None:
    load_default_index()


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "provider": provider_status(),
        "chunks": len(INDEX.chunks),
        "tickers": INDEX.indexed_tickers(),
        "hosted": bool(os.getenv("RENDER")),
        "can_ingest": True,
    }


@app.post("/api/ingest")
def ingest(request: IngestRequest) -> dict:
    ticker = request.ticker.upper().strip()
    forms = tuple(request.forms)
    limit_per_form = request.limit_per_form
    if os.getenv("RENDER"):
        indexed = INDEX.indexed_tickers()
        if ticker not in indexed and len(indexed) >= 5:
            raise HTTPException(
                status_code=400,
                detail="This public demo can keep five companies at a time. Ask about one of the loaded companies, or try again after the demo reloads.",
            )
        forms = ("10-K",)
        limit_per_form = 1
    try:
        return ingest_ticker(
            request.ticker,
            forms=forms,
            limit_per_form=limit_per_form,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reindex")
def reindex() -> dict:
    return rebuild_index()


@app.get("/api/index")
def index_summary() -> dict:
    filings = {}
    for chunk in INDEX.chunks:
        key = (chunk["ticker"], chunk["form"], chunk.get("report_date") or chunk.get("filing_date"))
        filings[key] = {
            "ticker": chunk["ticker"],
            "company": chunk.get("company"),
            "form": chunk["form"],
            "report_date": chunk.get("report_date"),
            "fiscal_year": chunk.get("fiscal_year"),
            "source_url": chunk.get("source_url"),
        }
    return {
        "chunks": len(INDEX.chunks),
        "tables": sum(1 for chunk in INDEX.chunks if chunk.get("chunk_type") == "table"),
        "tickers": INDEX.indexed_tickers(),
        "filings": sorted(filings.values(), key=lambda item: (item["report_date"] or "", item["ticker"]), reverse=True),
    }


@app.get("/api/eval")
def eval_results() -> dict:
    return latest_results() or {"n": 0, "results": []}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    if not INDEX.chunks:
        raise HTTPException(status_code=400, detail="No filings indexed yet. Ingest a ticker first.")
    return answer_question(request.question, ticker=request.ticker, strategy=request.strategy)

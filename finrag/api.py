from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from finrag.agent import answer_question
from finrag.config import WEB_DIR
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


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "provider": provider_status(),
        "chunks": len(INDEX.chunks),
        "tickers": INDEX.indexed_tickers(),
    }


@app.post("/api/ingest")
def ingest(request: IngestRequest) -> dict:
    try:
        return ingest_ticker(
            request.ticker,
            forms=tuple(request.forms),
            limit_per_form=request.limit_per_form,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reindex")
def reindex() -> dict:
    return rebuild_index()


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    if not INDEX.chunks:
        raise HTTPException(status_code=400, detail="No filings indexed yet. Ingest a ticker first.")
    return answer_question(request.question, ticker=request.ticker, strategy=request.strategy)

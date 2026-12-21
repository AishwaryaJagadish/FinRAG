from __future__ import annotations

import json
from pathlib import Path

from finrag.config import DEMO_CHUNKS, INDEX_DIR, RAW_DIR
from finrag.edgar import EdgarClient
from finrag.parse import chunk_filing, load_filing_meta, naive_chunks
from finrag.retrieve import INDEX, HybridIndex


def ingest_ticker(
    ticker: str,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
    limit_per_form: int = 3,
    rebuild: bool = True,
    years: list[int] | None = None,
) -> dict:
    client = EdgarClient()
    try:
        filings = client.list_filings(ticker, forms=forms, limit_per_form=limit_per_form, years=years)
        downloaded = []
        for filing in filings:
            path = client.download_filing(filing)
            downloaded.append(
                {
                    "ticker": filing.ticker,
                    "form": filing.form,
                    "report_date": filing.report_date,
                    "path": str(path),
                    "url": filing.source_url,
                }
            )
    finally:
        client.close()
    stats = rebuild_index() if rebuild else {"chunks": 0}
    return {"downloaded": downloaded, **stats}


def iter_raw_filings() -> list[Path]:
    paths: list[Path] = []
    if not RAW_DIR.exists():
        return paths
    for path in RAW_DIR.rglob("*"):
        if path.suffix.lower() in {".htm", ".html", ".txt"} and not path.name.endswith(".json"):
            paths.append(path)
    return sorted(paths)


def rebuild_index(mode: str = "finrag", name: str = "default") -> dict:
    chunks = []
    filings = 0
    for path in iter_raw_filings():
        meta = load_filing_meta(path)
        html = path.read_text(errors="ignore")
        if mode == "naive":
            chunks.extend(naive_chunks(html, meta))
        else:
            chunks.extend(chunk_filing(html, meta))
        filings += 1
    index = HybridIndex()
    if chunks:
        index.build(chunks, mode=mode)
        index.save(name)
        if name == "default":
            INDEX.chunks = index.chunks
            INDEX.bm25 = index.bm25
            INDEX.vectorizer = index.vectorizer
            INDEX.svd = index.svd
            INDEX.dense = index.dense
            INDEX.mode = index.mode
    summary = {
        "filings": filings,
        "chunks": len(chunks),
        "tables": sum(1 for chunk in chunks if chunk.chunk_type == "table"),
        "tickers": sorted({chunk.ticker for chunk in chunks}),
        "mode": mode,
    }
    (INDEX_DIR / name / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_default_index() -> bool:
    if INDEX.load("default"):
        return True
    if not DEMO_CHUNKS.exists():
        return False
    chunks = json.loads(DEMO_CHUNKS.read_text())
    if not chunks:
        return False
    INDEX.build(chunks, mode="finrag")
    INDEX.save("default")
    return True

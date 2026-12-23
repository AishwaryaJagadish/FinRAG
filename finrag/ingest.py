from __future__ import annotations

import gc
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
    if not rebuild:
        return {"downloaded": downloaded, "chunks": 0}
    stats = _merge_downloaded(downloaded)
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
    raw_tickers = {_chunk_value(chunk, "ticker") for chunk in chunks}
    base = list(INDEX.chunks)
    if not base and DEMO_CHUNKS.exists():
        base = json.loads(DEMO_CHUNKS.read_text())
    kept = [chunk for chunk in base if _chunk_value(chunk, "ticker") not in raw_tickers]
    chunks = kept + chunks
    filings = len({(_chunk_value(chunk, "ticker"), _chunk_value(chunk, "form"), _chunk_value(chunk, "report_date")) for chunk in chunks})
    index = HybridIndex()
    if chunks:
        index.build(chunks, mode=mode, name=name)
        index.save(name)
        if name == "default":
            INDEX.chunks = index.chunks
            INDEX.bm25 = index.bm25
            INDEX.vectorizer = index.vectorizer
            INDEX.svd = index.svd
            INDEX.dense = index.dense
            INDEX.chroma = index.chroma
            INDEX.index_name = index.index_name
            INDEX.mode = index.mode
    summary = {
        "filings": filings,
        "chunks": len(chunks),
        "tables": sum(1 for chunk in chunks if _chunk_value(chunk, "chunk_type") == "table"),
        "tickers": sorted({_chunk_value(chunk, "ticker") for chunk in chunks}),
        "mode": mode,
    }
    (INDEX_DIR / name / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _merge_downloaded(downloaded: list[dict]) -> dict:
    new_chunks = []
    for item in downloaded:
        path = Path(item["path"])
        meta = load_filing_meta(path)
        html = path.read_text(errors="ignore")
        new_chunks.extend(chunk.to_dict() for chunk in chunk_filing(html, meta))
        del html
        gc.collect()
    if not new_chunks:
        raise RuntimeError("No filing text could be parsed from the download.")
    new_tickers = {chunk["ticker"] for chunk in new_chunks}
    kept = [chunk for chunk in INDEX.chunks if chunk.get("ticker") not in new_tickers]
    merged = kept + new_chunks
    INDEX.bm25 = None
    INDEX.vectorizer = None
    INDEX.svd = None
    INDEX.dense = None
    INDEX.chroma = None
    gc.collect()
    INDEX.build(merged, mode="finrag", name="default")
    INDEX.save("default")
    summary = {
        "filings": len({(chunk.get("ticker"), chunk.get("form"), chunk.get("report_date")) for chunk in merged}),
        "chunks": len(merged),
        "tables": sum(1 for chunk in merged if chunk.get("chunk_type") == "table"),
        "tickers": sorted({chunk["ticker"] for chunk in merged}),
        "mode": "finrag",
    }
    (INDEX_DIR / "default" / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _chunk_value(chunk, name: str):
    return chunk.get(name) if isinstance(chunk, dict) else getattr(chunk, name)


def load_default_index() -> bool:
    if INDEX.load("default"):
        return True
    if not DEMO_CHUNKS.exists():
        return False
    chunks = json.loads(DEMO_CHUNKS.read_text())
    if not chunks:
        return False
    INDEX.build(chunks, mode="finrag", name="default")
    INDEX.save("default")
    return True

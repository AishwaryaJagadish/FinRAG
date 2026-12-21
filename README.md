# FinRAG

FinRAG answers complex financial questions from SEC filings and shows its work.

Ask: *How did Apple’s services margin change over the last three years, and what did management say drove it?*

FinRAG retrieves the relevant 10-K and 10-Q sections from EDGAR, runs the calculations, and answers with page-level citations for every number.

## Why this exists

Analyst questions usually need three things at once: the right table, the surrounding MD&A, and arithmetic that can be checked. Plain LLMs guess numbers. Basic RAG often splits tables across chunks. FinRAG keeps filings structured, retrieves the exact passages, and computes every derived figure.

## Features

- **EDGAR ingest** for recent 10-K and 10-Q filings
- **Table-aware chunking** so financial tables, footnotes, and MD&A stay intact
- **Hybrid retrieval** with BM25 keyword search, dense vectors, and reranking
- **Calculator tools** for margins, percent changes, and other arithmetic
- **Page-level citations** with ticker, form, fiscal year, section, and page
- **FinanceBench eval** comparing plain LLM, basic RAG, and FinRAG

## Demo

```text
Services margin from the filings: FY2024 = 73.90%, FY2025 = 75.40%, FY2026 = 76.20%
[AAPL 10-K FY2026 Item 7. Management's Discussion and Analysis p.26].
From FY2024 to FY2026, the figure increased by 2.30 percentage points
using the calculator (76.2 - 73.9).
```

## Setup

```bash
git clone https://github.com/AishwaryaJagadish/FinRAG.git
cd FinRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `SEC_USER_AGENT` to a string with your real email. SEC EDGAR requires a declared contact.

Optional: set `OPENAI_API_KEY` for generative answers and tool calling. Without a key, FinRAG still retrieves filings, extracts table values, runs calculations, and returns cited answers.

## Run

```bash
source .venv/bin/activate
python -m finrag ingest AAPL
python -m finrag serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

CLI:

```bash
python -m finrag ask "How did Apple's services margin change over the last three years, and what did management say drove it?"
```

FinanceBench:

```bash
python -m finrag eval --company 3M --limit 5
```

## Pipeline

1. **Ingest.** Resolve the ticker to a CIK, download recent 10-K/10-Q HTML from EDGAR, and cache the files.
2. **Parse.** Walk the HTML, convert tables to markdown, keep footnotes with the table, and record Item sections plus page markers.
3. **Index.** Store table-aware chunks, BM25 keyword scores, and dense vectors.
4. **Retrieve.** Fuse keyword and dense ranks, then rerank toward tables for metric questions and MD&A for “what drove it” questions.
5. **Answer.** Extract figures, call the calculator, and attach citations. If an LLM key is present, the model uses the same search and calculator tools.

## Project layout

```text
finrag/          pipeline, retrieval, agent, API, eval
web/             local UI
data/raw/        downloaded filings
data/index/      hybrid index
data/eval/       FinanceBench files and results
```

## Stack

Python, FastAPI, BeautifulSoup, BM25, scikit-learn, SEC EDGAR.

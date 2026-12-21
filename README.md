# FinRAG

FinRAG answers complex financial questions from SEC filings and shows its work.

Ask: *How did Apple’s services margin change over the last three years, and what did management say drove it?*

FinRAG retrieves the relevant 10-K and 10-Q sections from EDGAR, runs the calculations, and answers with page-level citations for every number.

## Why this exists

Analyst questions usually need three things at once: the right table, the surrounding MD&A, and arithmetic that can be checked. Plain LLMs guess numbers. Basic RAG often splits tables across chunks. FinRAG keeps filings structured, retrieves the exact passages, and computes every derived figure.

## Features

- **EDGAR ingest** for recent 10-K and 10-Q filings, including older fiscal years named in a question
- **Table-aware chunking** so financial tables, footnotes, and MD&A stay intact
- **Hybrid retrieval** with BM25 keyword search, dense vectors, query expansion, and reranking
- **Calculator tools** for margins, percent changes, unit conversion, and other arithmetic
- **Page-level citations** with ticker, form, fiscal year, section, and page
- **FinanceBench eval** comparing basic RAG, keyword RAG, and FinRAG

## Demo

```text
Services margin from the filings: FY2024 = 73.90%, FY2025 = 75.40%, FY2026 = 76.20%
[AAPL 10-K FY2026 Item 7. Management's Discussion and Analysis p.26].
From FY2024 to FY2026, the figure increased by 2.30 percentage points
using the calculator (76.2 - 73.9).
```

```text
Purchases of property, plant and equipment (PP&E) from the filings:
FY2016 = 1,420.00, FY2017 = 1,373.00, FY2018 = 1,577.00
[MMM 10-K FY2018 Item 7. Management's Discussion and Analysis p.48].
```

## FinanceBench snapshot

On 8 open-source 3M questions, after ingesting the filing years named in each question:

| System | Hit rate |
| --- | --- |
| Basic RAG, fixed chunks + dense retrieval | 75% |
| Keyword RAG | 75% |
| FinRAG answer | 75% |

A hit means the gold figure, or the distinctive answer tokens, appear in the output. FinRAG’s advantage on this slice is the cited extraction path: it returned 3M’s FY2018 capex as `$1,577 million` and net PP&E as `$8.74 billion` from the filing tables, with page citations. Plain LLM scoring is skipped until `OPENAI_API_KEY` is set.

```bash
python -m finrag eval --company 3M --limit 8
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

## Pipeline

1. **Ingest.** Resolve the ticker to a CIK, download the needed 10-K/10-Q HTML from EDGAR, and cache the files.
2. **Parse.** Walk the HTML, convert tables to markdown, keep footnotes with the table, and record Item sections plus page markers.
3. **Index.** Store table-aware chunks, BM25 keyword scores, and dense vectors.
4. **Retrieve.** Expand metric queries, fuse keyword and dense ranks, then rerank toward tables for metric questions and MD&A for “what drove it” questions.
5. **Answer.** Extract figures, call the calculator, and attach citations. If an LLM key is present, the model uses the same search and calculator tools.

## Project layout

```text
finrag/          pipeline, retrieval, agent, API, eval
web/             local UI
tests/           parser and calculator checks
data/raw/        downloaded filings
data/index/      hybrid index
data/eval/       FinanceBench files and results
```

## Stack

Python, FastAPI, BeautifulSoup, BM25, scikit-learn, SEC EDGAR.

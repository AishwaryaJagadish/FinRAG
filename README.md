# FinRAG

Cited financial question answering over SEC 10-K and 10-Q filings.

Ask a question like *How did Apple’s services margin change over the last three years, and what did management say drove it?* FinRAG retrieves the filing, keeps the tables intact, computes the figure, and cites the page.

![FinRAG answering Apple’s services margin question with page citations](assets/finrag-ui.png)

## Highlights

- EDGAR ingest for the fiscal years named in the question
- Table-aware chunks so MD&A, footnotes, and financial tables stay together
- Hybrid retrieval: BM25 + dense vectors, then reranking
- Calculator tools for margins, percent changes, and unit conversion
- Page-level citations on every extracted figure
- A local UI that shows the answer, the calculation, and the source tables

## Demo

**Apple services margin**

| Year | Services margin |
| --- | --- |
| FY2024 | 73.90% |
| FY2025 | 75.40% |
| FY2026 | 76.20% |

Change from FY2024 to FY2026: **+2.30 percentage points**.  
Source: AAPL 10-K FY2026, Item 7, p.26.

**3M capital expenditure**

FY2018 purchases of property, plant and equipment: **$1,577 million**.  
Source: MMM 10-K FY2018, Item 7, p.48.

## Architecture

```mermaid
flowchart LR
  Q[Question] --> E[EDGAR 10-K / 10-Q]
  E --> C[Table-aware chunks]
  C --> R[Hybrid retrieve + rerank]
  R --> A[Cited answer]
  R --> T[Calculator tools]
  T --> A
```

1. **Ingest.** Resolve the ticker to a CIK and download the needed filings.
2. **Parse.** Convert HTML tables to markdown, keep footnotes, and record Item sections and pages.
3. **Index.** Store chunks with BM25 scores and dense vectors.
4. **Retrieve.** Expand metric queries, fuse keyword and dense ranks, and rerank.
5. **Answer.** Extract figures, run the calculator, and attach citations.

## Quickstart

```bash
git clone https://github.com/AishwaryaJagadish/FinRAG.git
cd FinRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `SEC_USER_AGENT` in `.env` to a string with your real email. SEC EDGAR requires a declared contact.

```bash
python -m finrag ingest AAPL
python -m finrag serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

```bash
python -m finrag ask "How did Apple's services margin change over the last three years, and what did management say drove it?"
python -m finrag eval --company 3M --limit 8
python -m pytest
```

`OPENAI_API_KEY` is optional. With a key, the model uses the same search and calculator tools. Without a key, FinRAG still retrieves filings, extracts table values, and returns cited answers.

## Evaluation

On 8 open-source FinanceBench questions for 3M, cited answers recovered the gold figure 75% of the time. The check is built around extraction: FY2018 capex comes back as `$1,577 million` from the cash-flow table, with the filing page attached.

## Project layout

```text
finrag/     pipeline, retrieval, agent, API, eval
web/        local UI
assets/     README screenshot
tests/      parser and calculator checks
```

## Stack

Python, FastAPI, BeautifulSoup, BM25, scikit-learn, SEC EDGAR.

## License

MIT

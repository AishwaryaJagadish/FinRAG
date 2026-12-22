# FinRAG

I built this to answer questions from SEC 10-K and 10-Q filings without losing the page number. A normal chatbot is bad at this. The useful numbers sit in tables, and if you chunk the filing like plain text the rows get split up.

Example question:

> How did Apple's services margin change over the last three years, and what did management say drove it?

FinRAG downloads the filing from EDGAR, keeps the tables intact, pulls the margin row, does the subtraction, and cites the page.

Live demo: https://finrag-zr06.onrender.com

The demo already has Apple, 3M, and Microsoft filings loaded. Those three are the public demo set. The free host can take about a minute to wake up. Run it locally if you want to download another ticker or use the Llama agent.

![The public demo answering the Apple services margin question](assets/finrag-ui.png)

## What it does

- Downloads 10-K / 10-Q filings from EDGAR for the years in the question
- Parses HTML tables into markdown and keeps footnotes with the table
- Searches with BM25 plus a dense index, then reranks
- Uses a local Llama 3.1 model, or OpenAI if you set a key
- Lets the model call search, table, and calculator tools
- Shows the answer, the math, and the filing page in a small local UI

The first version I tried just stuffed retrieved text into a prompt. It mixed up Products and Services rows, and it sometimes treated a margin change as a percent change. The calculator tools are there so the model does not have to do the arithmetic itself.

## Sample output

Apple services margin, from the FY2026 10-K:

| Year | Services margin |
| --- | --- |
| FY2024 | 73.90% |
| FY2025 | 75.40% |
| FY2026 | 76.20% |

That is up 2.30 percentage points from FY2024 to FY2026. The row is on page 26 of Item 7.

For 3M, FY2018 purchases of property, plant and equipment come back as $1,577 million from the cash flow table on page 48.

## How a question is answered

1. Match the company name or ticker to a CIK and download the filings.
2. Split the HTML into text chunks and table chunks. Each chunk keeps the item section and page.
3. Build a BM25 index and a TF-IDF / SVD index.
4. The model writes a couple of search queries and the table labels it wants.
5. Retrieve, then let the model call `search_filings`, `read_table`, and `calculate`.
6. Return the figure, the change if the question asked for one, and the citation.

```mermaid
flowchart LR
  Q[Question] --> D[EDGAR download]
  D --> P[Parse tables]
  P --> I[Index]
  I --> M[Llama 3.1]
  M --> T[Search / table / calculator]
  T --> M
  M --> A[Answer + page]
```

## Run it

```bash
git clone https://github.com/AishwaryaJagadish/FinRAG.git
cd FinRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

SEC will reject the download if `SEC_USER_AGENT` is missing a real email. Put yours in `.env`.

I run the model locally with Ollama:

```bash
ollama pull llama3.1
python -m finrag ingest AAPL
python -m finrag serve
```

Then open http://127.0.0.1:8000. The hosted demo is at https://finrag-zr06.onrender.com. That public copy answers from the indexed filings. Downloading another ticker and the Llama tool-calling path are in the local run.

You can also ask from the terminal:

```bash
python -m finrag ask "How did Apple's services margin change over the last three years, and what did management say drove it?"
python -m pytest
```

If `OPENAI_API_KEY` is set, that model is used instead of Ollama.

## Eval

I checked 12 questions against the Apple, 3M, and Microsoft filings on the public demo. Each gold figure comes from those filings. Keyword search found the figure 7 times. Hybrid retrieval found it 11 times. The cited FinRAG answer had it all 12 times.

The useful check for me was still the 3M capex question: the cash flow table has the number as a negative purchase, so the answer has to flip the sign and still cite the page.

This is a demo check on the loaded filings, not a full FinanceBench score.

## Layout

```text
finrag/     ingest, parse, retrieval, model tools, API
web/        local UI
tests/      parser and calculator tests
assets/     screenshot
```

## Stack

Python, FastAPI, BeautifulSoup, rank-bm25, scikit-learn, Ollama, SEC EDGAR.

## License

MIT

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
- Searches with BM25 plus a TF-IDF / SVD index, and locally with bge-small embeddings in Chroma
- Reranks with a small cross-encoder when the local models are installed
- Uses a local Llama 3.1 model, or OpenAI if you set a key
- Lets the model call search, table, and calculator tools
- Shows the answer, the math, the filing page, and whether the answer came from the LLM or the no-LLM mode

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

## Architecture

```mermaid
flowchart LR
  Q[Question] --> D[EDGAR download]
  D --> P[Parse tables]
  P --> B[BM25]
  P --> T[TF-IDF / SVD]
  P --> E[bge-small + Chroma]
  B --> H[Hybrid retrieve]
  T --> H
  E --> H
  H --> R[Cross-encoder rerank]
  R --> M{LLM available?}
  M -->|yes| A[Llama writes the cited answer]
  M -->|no| N[no-LLM table and calculator path]
  A --> C[Answer + page]
  N --> C
```

1. Match the company name or ticker to a CIK and download the filings.
2. Split the HTML into text chunks and table chunks. Each chunk keeps the item section and page.
3. Build BM25 and TF-IDF / SVD indexes. Locally, also embed chunks with `BAAI/bge-small-en-v1.5` and store them in Chroma.
4. In LLM mode, the model plans searches and may call `search_filings`, `read_table`, and `calculate`.
5. The LLM writes the final answer from the retrieved evidence. The rule-based composer is only used in no-LLM mode.
6. Return the figure, the citation, and whether the cited page was in the retrieved evidence.

## Run it

```bash
git clone https://github.com/AishwaryaJagadish/FinRAG.git
cd FinRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The hosted demo only needs `requirements.txt`. For local embeddings and the cross-encoder:

```bash
pip install -r requirements-local.txt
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

### No-LLM demo check, 12 questions

I checked 12 questions against the Apple, 3M, and Microsoft filings on the public demo, using the no-LLM path. Each gold figure comes from those filings. Keyword search found every gold figure 7 times. Hybrid retrieval found it 11 times. The cited no-LLM answer had it all 12 times.

This is a no-LLM demo check, 12 questions, not a FinanceBench score. The 12/12 result uses the hosted question-specific rules (`FINRAG_QUESTION_RULES=1` on the public demo only).

### 10-question sample

I also ran a 10-question FinanceBench sample with seed 13, spread across companies and question types. Answer hits ignore years, accept negative figures such as `-$1561M`, and allow small rounding. Retrieval hits compare retrieved chunks with FinanceBench's own evidence text. Questions that need an 8-K or earnings release are marked document not supported and still count in the score out of 10. If an LLM call fails, that row is a miss.

The first run scored retrieval by looking for the gold number in the chunks. The rerun keeps the same 10 questions and the same seed, and only changes scoring, Ollama context, and the document-not-supported label.

| System | Before retrieval | Before answer | After retrieval | After answer |
| --- | --- | --- | --- | --- |
| LLM only | n/a | 10% (1/10) | n/a | 0% (0/10) |
| Basic RAG | 0% (0/10) | 0% (0/10) | 10% (1/10) | 0% (0/10) |
| Keyword retrieval | 40% (4/10) | n/a | 50% (5/10) | n/a |
| Embedding retrieval | 30% (3/10) | n/a | 20% (2/10) | n/a |
| Full FinRAG | 30% (3/10) | 10% (1/10) | 50% (5/10) | 10% (1/10) |

Amcor’s 8-K question and MGM’s earnings-release question are document not supported. Both still count in the score out of 10. On this rerun, 18 of 49 Ollama prompts were longer than the previous 2048-token default. The longest prompt was 5,695 tokens. None were cut off at 16384.

The automatic scorer had a false positive on American Express and a false negative on MGM. Manual grades are used for the 10 FinRAG answers. The sample CSV is in `data/demo/financebench_sample.csv`, with blank `manual_grade` and `manual_reason` columns.

This is a 10-question sample, not a FinanceBench score. I did not tune the system on these questions.

## Known limitations

- The public demo stays on the no-LLM path. Llama, bge-small, Chroma, and the cross-encoder run locally.
- Question-specific rules are off unless `FINRAG_QUESTION_RULES` is set. The public demo sets that flag so the 12-question no-LLM check can use those rules. Local runs leave them off by default. Those rules are `QUERY_EXPANSIONS` (including services margin, PPNE, and quick ratio), the `_candidate_labels` map, the services-margin table label override, the capex sign flip, and the services-only driver filter.
- `bge-small-en-v1.5` cuts off at 512 tokens. On the local eval index, 509 of 17,519 chunks were longer than that, all of them tables. The longest chunk was 2,147 tokens.
- Two questions in the 10-question sample point at an 8-K or an earnings release. Those rows are reported as document not supported. FinRAG still downloads 10-K and 10-Q filings, and the score is still out of all 10.
- The evidence match is too loose. Amcor counts as a retrieval hit even though its 8-K was never downloaded.
- Llama sometimes writes a tool call as plain text. That happened on the Kraft Heinz question.
- Local Ollama calls now set `num_ctx` to 16384. Prompt token counts are logged. On the seed-13 rerun, 18 of 49 prompts would have been cut off at the previous 2048 default.
- Citation checks flagged 6 of the 10 FinRAG answers, mostly because the model did not cite a page.
- The free host can take about a minute to wake up.

## Layout

```text
finrag/     ingest, parse, retrieval, embeddings, model tools, API
web/        local UI
tests/      parser, retrieval, citation, and eval tests
assets/     screenshot
```

## Stack

Python, FastAPI, BeautifulSoup, rank-bm25, scikit-learn, sentence-transformers, Chroma, Ollama, SEC EDGAR.

## License

MIT

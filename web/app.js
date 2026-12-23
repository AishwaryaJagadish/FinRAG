const statusEl = document.getElementById("status");
const statusNote = document.getElementById("status-note");
const ingestForm = document.getElementById("ingest-form");
const askForm = document.getElementById("ask-form");
const ingestLog = document.getElementById("ingest-log");
const answerEl = document.getElementById("answer");
const evidenceEl = document.getElementById("evidence");
const calcEl = document.getElementById("calculations");
const questionEl = document.getElementById("question");
const filingsEl = document.getElementById("filings");
const citationsEl = document.getElementById("citations");
const traceEl = document.getElementById("trace");
const stepsEl = document.getElementById("agent-steps");
const evalEl = document.getElementById("eval");
const askButton = askForm.querySelector("button");
const pipelineSteps = [...document.querySelectorAll(".step")];
const sampleButtons = [...document.querySelectorAll(".sample")];
const defaultQuestion = questionEl.value;
let askedOnce = false;

async function refreshStatus() {
  const [health, index] = await Promise.all([
    fetch("/api/health").then((response) => response.json()),
    fetch("/api/index").then((response) => response.json()),
  ]);
  const names = { AAPL: "Apple", MMM: "3M", MSFT: "Microsoft" };
  const tickers = health.tickers.length
    ? health.tickers.map((ticker) => names[ticker] || ticker).join(", ")
    : "none yet";
  statusEl.textContent = `${tickers} · ${health.chunks} passages`;
  statusNote.textContent = health.hosted
    ? "Public demo. If it just woke up, give it a minute."
    : health.provider.agent
      ? `${health.provider.model} is ready with filing tools.`
      : "Local run. Download another ticker if you want more filings.";
  const ingestNote = document.getElementById("ingest-note");
  const ingestHeading = document.getElementById("ingest-heading");
  if (health.hosted) {
    ingestNote.textContent = "These three companies are loaded on the public demo.";
    ingestHeading.textContent = "Loaded companies";
    ingestForm.hidden = true;
    document.getElementById("lede").textContent =
      "Ask a question about Apple, 3M, or Microsoft. FinRAG finds the table, does the math, and cites the page.";
  } else if (health.can_ingest) {
    ingestForm.hidden = false;
    ingestHeading.textContent = "Index a company";
    ingestNote.textContent = "Apple, 3M, and Microsoft are already loaded. Add another ticker if you want more filings.";
  }
  renderFilings(index.filings || []);
  return health;
}

function renderFilings(filings) {
  const groups = new Map();
  for (const item of filings) {
    const key = item.ticker;
    if (!groups.has(key)) groups.set(key, { company: item.company || item.ticker, items: [] });
    const group = groups.get(key);
    if (group.items.some((row) => row.form === item.form && row.fiscal_year === item.fiscal_year)) continue;
    group.items.push(item);
  }
  filingsEl.innerHTML = [...groups.values()]
    .map((group) => {
      const rows = group.items
        .slice(0, 3)
        .map(
          (item) => `
          <div class="filing">
            <strong>${escapeHtml(item.form)} FY${escapeHtml(item.fiscal_year || "")}</strong>
            <div class="muted">${escapeHtml(item.report_date || "")}</div>
          </div>`
        )
        .join("");
      return `<div class="company"><h3>${escapeHtml(group.company)}</h3>${rows}</div>`;
    })
    .join("") || `<p class="muted">No filings indexed yet.</p>`;
}

async function refreshEval() {
  const response = await fetch("/api/eval");
  const data = await response.json();
  if (!data.n) {
    evalEl.innerHTML = "";
    return;
  }
  evalEl.innerHTML = `
    <div class="scoreboard">
      <div class="score"><strong>${formatRate(data.keyword_rag)}</strong>Keyword</div>
      <div class="score"><strong>${formatRate(data.finrag_retrieval)}</strong>Hybrid</div>
      <div class="score"><strong>${formatRate(data.finrag)}</strong>FinRAG</div>
    </div>
    <p>No-LLM demo check, 12 questions, from the ${data.company || "loaded"} filings. A hit means every gold figure shows up in the result.</p>
  `;
}

ingestForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const ticker = document.getElementById("ticker").value.trim();
  ingestLog.textContent = `Downloading ${ticker} from EDGAR…`;
  const response = await fetch("/api/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticker }),
  });
  const data = await response.json();
  if (!response.ok) {
    ingestLog.textContent = data.detail || "Ingest failed";
    return;
  }
  ingestLog.textContent = `Indexed ${data.chunks} passages from ${data.filings} filings, including ${data.tables} tables.`;
  await refreshStatus();
});

askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question) return;
  askedOnce = true;
  setPipeline(1);
  answerEl.classList.remove("empty");
  answerEl.classList.add("loading");
  answerEl.textContent = "Give me a moment. I’m finding the filing, reading the table, and checking the page number.";
  evidenceEl.innerHTML = `<div class="empty-card">I’ll put the table and the cited page here as soon as the answer is ready.</div>`;
  calcEl.innerHTML = "";
  citationsEl.innerHTML = "";
  traceEl.textContent = "";
  stepsEl.innerHTML = "";
  const modeEl = document.getElementById("answer-mode");
  modeEl.hidden = true;
  modeEl.textContent = "";
  askButton.disabled = true;
  markSample(question);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) {
      answerEl.classList.remove("loading");
      answerEl.textContent = data.detail || "Question failed";
      evidenceEl.innerHTML = `<div class="empty-card">No evidence came back for that question.</div>`;
      setPipeline(0);
      return;
    }
    answerEl.classList.remove("loading");
    answerEl.innerHTML = renderAnswer(data.answer || data.error || "The answer did not come back.");
    const modeEl = document.getElementById("answer-mode");
    if (data.failed) {
      modeEl.hidden = false;
      modeEl.textContent = "The LLM call failed, so this is not an LLM answer.";
    } else if (data.mode === "llm") {
      modeEl.hidden = false;
      modeEl.textContent = "This answer came from the LLM.";
    } else {
      modeEl.hidden = false;
      modeEl.textContent = "This answer came from the no-LLM mode.";
    }
    if (data.citation_flag) {
      modeEl.textContent += ` ${data.citation_flag}`;
    }
    const pipeline = data.pipeline || {};
    const pages = (pipeline.pages || []).join(", ") || "n/a";
    traceEl.textContent = `${pipeline.ticker || "Filing"} · pages ${pages}`;
    stepsEl.innerHTML = (data.trace || [])
      .map(
        (item) => `
        <li>
          <strong>${escapeHtml(item.title || item.kind || "step")}</strong>
          <span>${escapeHtml(item.detail || "")}</span>
        </li>`
      )
      .join("");
    calcEl.innerHTML = (data.calculations || [])
      .map((item) => `<p class="calc">${escapeHtml(formatCalc(item))}</p>`)
      .join("");
    const seenCites = new Set();
    citationsEl.innerHTML = (data.citations || [])
      .filter((item) => {
        if (!item.label || seenCites.has(item.label)) return false;
        seenCites.add(item.label);
        return true;
      })
      .slice(0, 4)
      .map((item) => `<div class="chip">${escapeHtml(item.label)}</div>`)
      .join("");
    const cards = (data.evidence || []).slice(0, 4);
    evidenceEl.innerHTML = cards.length
      ? cards
          .map(
            (item) => `
            <div class="card">
              <div class="chip">${escapeHtml(item.label)}</div>
              <div class="muted">${item.chunk_type === "table" ? "Table" : "Filing text"} · <a href="${item.source_url}" target="_blank" rel="noreferrer">Open on EDGAR</a></div>
              ${renderEvidenceBody(item.text || "")}
            </div>`
          )
          .join("")
      : `<div class="empty-card">No filing passages were returned.</div>`;
    setPipeline(4);
  } catch (error) {
    answerEl.classList.remove("loading");
    answerEl.textContent = "The demo could not finish that question. Try again in a moment.";
    evidenceEl.innerHTML = `<div class="empty-card">The filing search did not finish.</div>`;
    setPipeline(0);
  } finally {
    askButton.disabled = false;
  }
});

sampleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    questionEl.value = button.dataset.q;
    askForm.requestSubmit();
  });
});

questionEl.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    askForm.requestSubmit();
  }
});

function markSample(question) {
  sampleButtons.forEach((button) => {
    button.classList.toggle("active", button.dataset.q === question);
  });
}

function setPipeline(step) {
  pipelineSteps.forEach((item) => {
    const value = Number(item.dataset.step);
    item.classList.toggle("done", step > 0 && value < step);
    item.classList.toggle("active", value === step || (step === 4 && value === 4));
  });
}

function renderAnswer(text) {
  return escapeHtml(text).replace(/\[([^\]]+)\]/g, ' <span class="cite">$1</span>');
}

function formatCalc(item) {
  const label = item.detail || item.expression || item.label || "calculation";
  if (item.result && typeof item.result === "object") {
    const years = Object.entries(item.result)
      .sort(([left], [right]) => String(left).localeCompare(String(right)))
      .map(([year, value]) => `FY${year} ${value}`)
      .join(", ");
    return `${label}: ${years}`;
  }
  return `${label} = ${item.result}`;
}

function cleanCell(cell) {
  return String(cell || "")
    .replace(/\(\s+/g, "(")
    .replace(/\s+\)/g, ")")
    .replace(/\s+,/g, ",")
    .trim();
}

function renderEvidenceBody(text) {
  const raw = String(text || "").trim();
  const lines = raw.split(/\n/).map((line) => line.trim()).filter(Boolean);
  const tableLines = lines.filter((line) => line.includes("|"));
  if (tableLines.length >= 2 && tableLines.length >= Math.ceil(lines.length * 0.6)) {
    const rows = tableLines
      .filter((line) => !/^[-:| ]+$/.test(line.replace(/\|/g, "")))
      .map((line) => line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cleanCell(cell)));
    if (rows.length >= 2) {
      const [head, ...body] = rows;
      return `<div class="table-wrap"><table class="filing-table"><thead><tr>${head
        .map((cell) => `<th>${escapeHtml(cell)}</th>`)
        .join("")}</tr></thead><tbody>${body
        .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table></div>`;
    }
  }
  return `<pre>${escapeHtml(raw.slice(0, 900))}</pre>`;
}

function formatRate(value) {
  if (value === null || value === undefined) return "n/a";
  return `${Math.round(value * 100)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function boot() {
  const health = await refreshStatus();
  await refreshEval();
  if (!askedOnce && questionEl.value.trim() === defaultQuestion) {
    askForm.requestSubmit();
  }
  return health;
}

boot();

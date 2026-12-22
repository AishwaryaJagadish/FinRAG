const statusEl = document.getElementById("status");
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

async function refreshStatus() {
  const [health, index] = await Promise.all([
    fetch("/api/health").then((response) => response.json()),
    fetch("/api/index").then((response) => response.json()),
  ]);
  const tickers = health.tickers.length ? health.tickers.join(", ") : "none yet";
  const mode = health.provider.agent
    ? `${health.provider.model} with filing tools`
    : "cited filing search";
  statusEl.textContent = `${tickers} · ${health.chunks} passages · ${mode}`;
  const ingestNote = document.getElementById("ingest-note");
  if (health.hosted) {
    if (ingestNote) {
      ingestNote.textContent = "Apple, 3M, and Microsoft are the companies loaded on this public demo. Ask a question about any of them.";
    }
    const ingestHeading = document.getElementById("ingest-heading");
    if (ingestHeading) ingestHeading.textContent = "Loaded companies";
    ingestForm.hidden = true;
  }
  const latestByTicker = [];
  const seen = new Set();
  for (const item of index.filings || []) {
    const key = `${item.ticker}-${item.form}`;
    if (seen.has(key)) continue;
    seen.add(key);
    latestByTicker.push(item);
  }
  filingsEl.innerHTML = latestByTicker
    .slice(0, 8)
    .map(
      (item) => `
      <div class="filing">
        <strong>${item.company || item.ticker} ${item.form}</strong>
        <div class="muted">${item.ticker} · FY${item.fiscal_year || ""} · ${item.report_date || ""}</div>
      </div>`
    )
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
    <p>Checked on ${data.n} questions from the ${data.company || "loaded"} filings. A hit means the filing figure shows up in the result.</p>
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
  answerEl.classList.remove("empty");
  answerEl.textContent = "Looking through the filings…";
  evidenceEl.innerHTML = "";
  calcEl.innerHTML = "";
  citationsEl.innerHTML = "";
  traceEl.textContent = "";
  stepsEl.innerHTML = "";
  askButton.disabled = true;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) {
      answerEl.textContent = data.detail || "Question failed";
      return;
    }
    answerEl.innerHTML = renderAnswer(data.answer || "");
    const pipeline = data.pipeline || {};
    const provider = data.provider || {};
    const source = provider.agent ? provider.model : "cited search";
    traceEl.textContent = `${pipeline.ticker || "Filing"} · ${source} · pages ${(pipeline.pages || []).join(", ") || "n/a"}`;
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
    evidenceEl.innerHTML = (data.evidence || [])
      .slice(0, 4)
      .map(
        (item) => `
        <div class="card">
          <div class="chip">${escapeHtml(item.label)}</div>
          <div class="muted">${item.chunk_type === "table" ? "Table" : "Filing text"} · <a href="${item.source_url}" target="_blank" rel="noreferrer">EDGAR</a></div>
          ${renderEvidenceBody(item.text || "")}
        </div>`
      )
      .join("");
  } finally {
    askButton.disabled = false;
  }
});

document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", () => {
    questionEl.value = button.dataset.q;
    askForm.requestSubmit();
  });
});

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

function renderEvidenceBody(text) {
  const raw = String(text || "").trim();
  const lines = raw.split(/\n/).map((line) => line.trim()).filter(Boolean);
  const tableLines = lines.filter((line) => line.includes("|"));
  if (tableLines.length >= 2 && tableLines.length >= Math.ceil(lines.length * 0.6)) {
    const rows = tableLines
      .filter((line) => !/^[-:| ]+$/.test(line.replace(/\|/g, "")))
      .map((line) => line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim()));
    if (rows.length >= 2) {
      const [head, ...body] = rows;
      return `<table class="filing-table"><thead><tr>${head
        .map((cell) => `<th>${escapeHtml(cell)}</th>`)
        .join("")}</tr></thead><tbody>${body
        .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table>`;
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

refreshStatus();
refreshEval();

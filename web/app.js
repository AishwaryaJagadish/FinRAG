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
    ? `${health.provider.provider}/${health.provider.model}`
    : "filing search";
  statusEl.textContent = `${health.chunks} chunks · ${index.tables || 0} tables · ${tickers} · ${mode}`;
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
        <strong>${item.ticker} ${item.form}</strong>
        <div class="muted">FY${item.fiscal_year || ""} · ${item.report_date || ""}</div>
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
      <div class="score"><strong>${formatRate(data.basic_rag)}</strong>Basic RAG</div>
      <div class="score"><strong>${formatRate(data.keyword_rag)}</strong>Keyword</div>
      <div class="score"><strong>${formatRate(data.finrag)}</strong>FinRAG</div>
    </div>
    <p>FinanceBench check on ${data.n} questions${data.company ? ` for ${data.company}` : ""}.</p>
  `;
}

ingestForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const ticker = document.getElementById("ticker").value.trim();
  ingestLog.textContent = `Downloading ${ticker} filings from EDGAR…`;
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
  ingestLog.textContent = `Indexed ${data.chunks} chunks from ${data.filings} filings (${data.tables} tables).`;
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
    traceEl.textContent = `${provider.provider || "local"}/${provider.model || "extractive"} · ${pipeline.ticker || "Filing"} · ${pipeline.retrieved || 0} passages · ${pipeline.tables || 0} tables · pages ${(pipeline.pages || []).join(", ") || "n/a"}`;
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
      .map((item) => `<p class="calc">Calc: ${escapeHtml(formatCalc(item))}</p>`)
      .join("");
    citationsEl.innerHTML = (data.citations || [])
      .slice(0, 6)
      .map((item) => `<div class="chip">${escapeHtml(item.label)}</div>`)
      .join("");
    evidenceEl.innerHTML = (data.evidence || [])
      .map(
        (item) => `
        <div class="card">
          <div class="chip">${escapeHtml(item.label)}</div>
          <div class="muted">${item.chunk_type || "text"} · <a href="${item.source_url}" target="_blank" rel="noreferrer">EDGAR</a></div>
          <pre>${escapeHtml(item.text || "")}</pre>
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
  });
});

function renderAnswer(text) {
  return escapeHtml(text).replace(/\[([^\]]+)\]/g, ' <span class="cite">$1</span>');
}

function formatCalc(item) {
  const label = item.detail || item.expression || item.label || "calculation";
  const result = typeof item.result === "object" ? JSON.stringify(item.result) : item.result;
  return `${label} = ${result}`;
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

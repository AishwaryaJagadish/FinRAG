const statusEl = document.getElementById("status");
const ingestForm = document.getElementById("ingest-form");
const askForm = document.getElementById("ask-form");
const ingestLog = document.getElementById("ingest-log");
const answerEl = document.getElementById("answer");
const evidenceEl = document.getElementById("evidence");
const calcEl = document.getElementById("calculations");
const questionEl = document.getElementById("question");

async function refreshStatus() {
  const response = await fetch("/api/health");
  const data = await response.json();
  const tickers = data.tickers.length ? data.tickers.join(", ") : "none yet";
  statusEl.textContent = `${data.chunks} chunks · ${tickers} · ${data.provider.provider}/${data.provider.model}`;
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
  answerEl.textContent = "Retrieving passages, tables, and citations…";
  evidenceEl.innerHTML = "";
  calcEl.innerHTML = "";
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
  answerEl.textContent = data.answer;
  calcEl.innerHTML = (data.calculations || [])
    .map((item) => `<p class="calc">Calc: ${item.detail || item.expression || item.label} = ${item.result}</p>`)
    .join("");
  evidenceEl.innerHTML = (data.evidence || [])
    .map(
      (item) => `
      <div class="card">
        <div class="chip">${item.label}</div>
        <div class="muted">${item.chunk_type || "text"} · <a href="${item.source_url}" target="_blank" rel="noreferrer">EDGAR</a></div>
        <pre>${escapeHtml(item.text || "")}</pre>
      </div>`
    )
    .join("");
});

document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", () => {
    questionEl.value = button.dataset.q;
  });
});

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

refreshStatus();

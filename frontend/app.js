const $ = (id) => document.getElementById(id);
const SAMPLE = `MASTER SERVICES AGREEMENT. This Master Services Agreement ("Agreement") is entered into on 1 October 2026 by and between ACME Corporation, a Delaware corporation ("Client"), and Globex Limited, a company incorporated in England and Wales ("Provider"). The Provider shall deliver software development and support services as described in each Statement of Work. The total consideration payable under this Agreement shall be $1,250,000, payable by the Client to the Provider in four equal quarterly instalments commencing 1 October 2026. Each invoice shall be paid within thirty (30) days of receipt; late payments shall accrue interest at 1.5% per month. The Provider shall keep all Confidential Information of the Client strictly confidential and shall not disclose it to any third party without the Client's prior written consent. Either Party may terminate this Agreement upon sixty (60) days' prior written notice. Upon termination, the Provider shall return all Client materials within ten (10) business days. The Provider shall indemnify the Client against third-party claims arising from the Provider's breach of this Agreement. This Agreement shall be governed by the laws of the State of Delaware, and the courts of Delaware shall have exclusive jurisdiction.`;

const words = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function showError(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; }

async function checkHealth() {
  try {
    const r = await (await fetch("/api/health")).json();
    const s = $("status");
    if (r.status === "ok") { s.textContent = `Model ready · ${r.device}`; s.classList.add("ready"); }
    else { s.textContent = "Loading model…"; setTimeout(checkHealth, 2000); }
  } catch { $("status").textContent = "Server offline"; setTimeout(checkHealth, 3000); }
}

$("source").addEventListener("input", () => $("srcCount").textContent = `${words($("source").value)} words`);
$("comp").addEventListener("input", () => $("compVal").textContent = `${$("comp").value}%`);
$("sampleBtn").addEventListener("click", () => { $("source").value = SAMPLE; $("source").dispatchEvent(new Event("input")); });

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  showError("");
  const fd = new FormData(); fd.append("file", f);
  try {
    const r = await fetch("/api/extract", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || "Upload failed");
    $("source").value = j.text; $("source").dispatchEvent(new Event("input"));
  } catch (err) { showError(err.message); }
  e.target.value = "";
});

$("go").addEventListener("click", async () => {
  showError("");
  const text = $("source").value;
  if (words(text) < 5) return showError("Please enter a longer document.");
  const btn = $("go"); btn.disabled = true; btn.textContent = "Summarizing…";
  try {
    const r = await fetch("/api/summarize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, compression: $("comp").value / 100, reference: $("reference").value || null }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "Request failed");
    render(j);
  } catch (err) { showError(err.message); }
  finally { btn.disabled = false; btn.textContent = "Summarize"; }
});

function stat(v, l) { return `<div class="stat"><b>${v}</b><span>${l}</span></div>`; }

function render(j) {
  $("resultCard").hidden = false;
  $("summary").textContent = j.summary;
  $("stats").innerHTML =
    stat(j.input_tokens, "input tokens") + stat(j.summary_tokens, "summary tokens") +
    stat((j.compression_achieved * 100).toFixed(0) + "%", "compression achieved") +
    stat(j.trace.num_chunks, j.trace.chunked ? "chunks (map-reduce)" : "chunk (direct)");

  const f = j.faithfulness;
  if (!f.grounded.length && !f.ungrounded.length) {
    $("faith").innerHTML = "<p class='hint'>No amounts, dates or named parties detected in the summary.</p>";
  } else {
    $("faith").innerHTML =
      `<p><b>Grounded precision: ${(f.precision * 100).toFixed(0)}%</b></p>` +
      f.grounded.map((x) => `<span class="tag ok">✓ ${esc(x)}</span>`).join("") +
      f.ungrounded.map((x) => `<span class="tag bad">✗ ${esc(x)} — not in source</span>`).join("");
  }

  $("rougeBox").hidden = !j.rouge;
  if (j.rouge) $("rouge").innerHTML = stat(j.rouge.rouge1, "ROUGE-1") + stat(j.rouge.rouge2, "ROUGE-2") + stat(j.rouge.rougeL, "ROUGE-L");

  const t = j.trace;
  $("trace").innerHTML =
    `<p class="hint">1. Preprocess: ${t.raw_chars} → ${t.clean_chars} characters (whitespace and page markers cleaned; casing preserved)</p>` +
    `<p class="hint">2. Tokenize (byte-level BPE): ${t.input_tokens} tokens. First tokens:</p><pre>${esc(t.sample_tokens.join("  "))}</pre>` +
    `<p class="hint">3. Encode + decode with BART (beam search, 4 beams, no-repeat 3-gram)${t.chunked ? ` over ${t.num_chunks} chunks, then a reduce pass` : ""}</p>` +
    t.chunk_summaries.map((s, i) => `<pre>Chunk ${i + 1}: ${esc(s)}</pre>`).join("");
  $("resultCard").scrollIntoView({ behavior: "smooth" });
}

$("copy").addEventListener("click", () => navigator.clipboard.writeText($("summary").textContent));
$("download").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([$("summary").textContent], { type: "text/plain" }));
  a.download = "summary.txt"; a.click();
});

checkHealth();

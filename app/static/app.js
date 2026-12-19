// PhishLens front end: plain JavaScript, no build step.

const LABELS = {
  dangerous: "Very likely phishing",
  suspicious: "Suspicious - be careful",
  uncertain: "Not sure - check it another way",
  likely_safe: "Looks like a normal site",
};

const $ = (sel) => document.querySelector(sel);

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || "Something went wrong.");
  return body;
}

// Tabs
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", t === tab);
    });
    document.querySelectorAll(".panel").forEach((p) =>
      p.classList.toggle("active", p.id === tab.dataset.tab));
    if (tab.dataset.tab === "history") loadHistory();
  });
});

function list(items) {
  return "<ul>" + items.map((i) => `<li>${escapeHtml(i.text || i)}</li>`).join("") + "</ul>";
}

function renderResult(r) {
  const box = $("#result");
  box.className = `card result v-${r.verdict}`;
  let html = `
    <div class="verdict">
      <div class="gauge" aria-label="Risk score ${r.risk} out of 100">${Math.round(r.risk)}</div>
      <div><h2>${LABELS[r.verdict]}</h2><p>Site name checked: <code>${escapeHtml(r.host)}</code></p></div>
    </div><div class="reasons">`;
  const risky = r.risk >= 50;
  const main = risky ? r.reasons_risky : r.reasons_safe;
  const other = risky ? r.reasons_safe : r.reasons_risky;
  if (main.length) html += `<h3>${risky ? "Why this looks risky" : "Why this looks normal"}</h3>${list(main)}`;
  if (other.length) html += `<h3>Factors pulling the other way</h3>${list(other)}`;
  if (r.advisories.length) html += `<h3>Other things to notice in this link</h3>${list(r.advisories)}`;
  html += `</div><p class="meta">Risk score ${r.risk}/100 · checked in ${r.elapsed_ms} ms ·
    the page itself was not opened.</p>`;
  box.innerHTML = html;
}

$("#check-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = $("#url").value.trim();
  const btn = $("#check-btn");
  btn.disabled = true;
  try {
    renderResult(await api("/api/check", { method: "POST", body: JSON.stringify({ url }) }));
  } catch (err) {
    const box = $("#result");
    box.className = "card result";
    box.innerHTML = `<p class="error">${escapeHtml(err.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
});

document.querySelectorAll(".sample").forEach((a) =>
  a.addEventListener("click", (e) => {
    e.preventDefault();
    $("#url").value = a.textContent;
    $("#check-form").requestSubmit();
  }));

$("#batch-btn").addEventListener("click", async () => {
  const urls = $("#batch-input").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const out = $("#batch-result");
  try {
    const { results } = await api("/api/batch", { method: "POST", body: JSON.stringify({ urls }) });
    out.innerHTML = `<table><thead><tr><th>Link</th><th>Risk</th><th>Verdict</th></tr></thead><tbody>${
      results.map((r) => r.error
        ? `<tr><td class="url">${escapeHtml(r.url)}</td><td>-</td><td class="error">${escapeHtml(r.error)}</td></tr>`
        : `<tr><td class="url">${escapeHtml(r.url)}</td><td>${r.risk}</td><td><span class="pill ${r.verdict}">${LABELS[r.verdict]}</span></td></tr>`
      ).join("")}</tbody></table>`;
  } catch (err) {
    out.innerHTML = `<p class="error">${escapeHtml(err.message)}</p>`;
  }
});

async function loadHistory() {
  const box = $("#history-list");
  const { history } = await api("/api/history");
  if (!history.length) { box.innerHTML = "<p>No checks yet.</p>"; return; }
  box.innerHTML = `<table><thead><tr><th>When</th><th>Link</th><th>Risk</th><th>Verdict</th></tr></thead><tbody>${
    history.map((h) => `<tr><td>${escapeHtml(h.checked_at.replace("T", " "))}</td>
      <td class="url">${escapeHtml(h.url)}</td><td>${h.risk}</td>
      <td><span class="pill ${h.verdict}">${LABELS[h.verdict]}</span></td></tr>`).join("")}</tbody></table>`;
}

$("#clear-btn").addEventListener("click", async () => {
  await api("/api/history", { method: "DELETE" });
  loadHistory();
});

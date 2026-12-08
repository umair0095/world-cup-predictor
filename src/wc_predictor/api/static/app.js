/**
 * World Cup 2026 match list UI
 *
 * Flow:
 * 1. GET /matches — render scrollable list (teams + date only)
 * 2. On click — GET /predict/{match_id} — show modal with full statistics
 *
 * Predictions are cached in memory after the first fetch per match.
 */

const matchListEl = document.getElementById("match-list");
const overlayEl = document.getElementById("overlay");
const modalContentEl = document.getElementById("modal-content");
const closeModalBtn = document.getElementById("close-modal");
const statusEl = document.getElementById("status");

const predictionsById = {};

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function pct(n) {
  return `${(n * 100).toFixed(1)}%`;
}

function renderMatchList(matches) {
  matchListEl.innerHTML = "";

  const sorted = [...matches].sort((a, b) => {
    if (a.date && b.date) return a.date.localeCompare(b.date);
    return a.match_id.localeCompare(b.match_id);
  });

  sorted.forEach((match, index) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "match-row";
    btn.dataset.matchId = match.match_id;

    btn.innerHTML = `
      <span class="match-num">${index + 1}</span>
      <div class="match-body">
        <div class="match-teams">
          <span class="team">${match.home}</span>
          <span class="vs">vs</span>
          <span class="team">${match.away}</span>
        </div>
        <div class="match-meta">${match.date || ""}</div>
      </div>
      <span class="chevron" aria-hidden="true">›</span>
    `;

    btn.addEventListener("click", () => openMatchModal(match));
    matchListEl.appendChild(btn);
  });
}

function openMatchModal(match) {
  overlayEl.classList.remove("hidden");
  overlayEl.setAttribute("aria-hidden", "false");
  document.body.classList.add("modal-open");
  modalContentEl.innerHTML = '<div class="loading-modal">Loading prediction…</div>';

  const cached = predictionsById[match.match_id];
  if (cached) {
    renderModal(match, cached);
    return;
  }

  fetch(`/predict/${match.match_id}`)
    .then((r) => {
      if (!r.ok) throw new Error("Prediction failed");
      return r.json();
    })
    .then((pred) => {
      predictionsById[match.match_id] = pred;
      renderModal(match, pred);
    })
    .catch(() => {
      modalContentEl.innerHTML =
        '<div class="loading-modal">Could not load prediction. Make sure models are trained.</div>';
    });
}

function renderModal(match, pred) {
  modalContentEl.innerHTML = `
    <h2 id="modal-title" class="modal-title">${pred.home} vs ${pred.away}</h2>
    <p class="modal-meta">${match.date || ""} · ${match.match_id}</p>

    <div class="stat-grid">
      <div class="stat-box">
        <div class="stat-label">Expected goals</div>
        <div class="stat-value">${pred.lambda_home.toFixed(2)}</div>
        <div class="stat-team">${pred.home}</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Expected goals</div>
        <div class="stat-value">${pred.lambda_away.toFixed(2)}</div>
        <div class="stat-team">${pred.away}</div>
      </div>
    </div>

    <p class="likely-banner">Most likely score: <strong>${pred.most_likely_score}</strong></p>

    <section class="outcomes">
      <h3>Win / Draw / Loss</h3>
      ${outcomeRow(pred.home, pred.prob_home_win, "home")}
      ${outcomeRow("Draw", pred.prob_draw, "draw")}
      ${outcomeRow(pred.away, pred.prob_away_win, "away")}
    </section>

    <section class="scorelines">
      <h3>Top scorelines</h3>
      <ul class="scoreline-list">
        ${pred.top_scorelines
          .map(
            (s) => `
          <li>
            <span class="scoreline-score">${s.score}</span>
            <span class="scoreline-prob">${pct(s.probability)}</span>
          </li>
        `
          )
          .join("")}
      </ul>
    </section>
  `;
}

function outcomeRow(label, prob, cssClass) {
  return `
    <div class="outcome-row">
      <span class="outcome-label">${label}</span>
      <div class="outcome-track">
        <div class="outcome-fill ${cssClass}" style="width:${prob * 100}%"></div>
      </div>
      <span class="outcome-pct">${pct(prob)}</span>
    </div>
  `;
}

function closeModal() {
  overlayEl.classList.add("hidden");
  overlayEl.setAttribute("aria-hidden", "true");
  document.body.classList.remove("modal-open");
}

closeModalBtn.addEventListener("click", closeModal);
overlayEl.addEventListener("click", (e) => {
  if (e.target === overlayEl) closeModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeModal();
});

async function init() {
  try {
    setStatus("Loading matches…");
    const res = await fetch("/matches");
    if (!res.ok) throw new Error("Failed to load matches");
    const matches = await res.json();
    renderMatchList(matches);
    setStatus(`${matches.length} matches`);
  } catch (err) {
    setStatus(err.message || "Failed to load", true);
    matchListEl.innerHTML =
      '<p class="error-msg">Start the server with <code>wc-predictor serve</code></p>';
  }
}

init();

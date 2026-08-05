/**
 * PhishGuard — Main JavaScript
 * ==============================
 * Handles:
 *  - URL scanning form (AJAX + loading state)
 *  - Threat gauge / doughnut chart (Chart.js)
 *  - Feature radar chart
 *  - Batch CSV drag-and-drop upload
 *  - Batch results table rendering
 *  - General micro-animations
 */

"use strict";

/* ==========================================================================
   Utility helpers
   ========================================================================== */

/**
 * Shorthand selector
 * @param {string} sel - CSS selector
 * @param {Element} [ctx=document] - Context element
 * @returns {Element|null}
 */
const $ = (sel, ctx = document) => ctx.querySelector(sel);
const $$ = (sel, ctx = document) => [...ctx.querySelectorAll(sel)];

/**
 * Format a float as a percentage string (e.g. 0.943 → "94.3%")
 * @param {number} val
 * @returns {string}
 */
const fmtPct = (val) => `${(val * 100).toFixed(1)}%`;


/* ==========================================================================
   Threat Gauge Chart
   ========================================================================== */

/**
 * Render the doughnut threat-level gauge on the result page.
 *
 * @param {string} canvasId - ID of the <canvas> element
 * @param {number} confidence - Phishing probability [0, 1]
 * @param {string} riskColor  - "danger" | "warning" | "success"
 */
function renderThreatGauge(canvasId, confidence, riskColor) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || typeof Chart === "undefined") return;

  const colourMap = {
    danger:  { fill: "#ef4444", track: "rgba(239,68,68,0.12)" },
    warning: { fill: "#f59e0b", track: "rgba(245,158,11,0.12)" },
    success: { fill: "#10b981", track: "rgba(16,185,129,0.12)" },
  };

  const colours = colourMap[riskColor] || colourMap.success;
  const pct     = Math.max(0, Math.min(1, confidence));

  new Chart(canvas, {
    type: "doughnut",
    data: {
      datasets: [{
        data:            [pct, 1 - pct],
        backgroundColor: [colours.fill, colours.track],
        borderWidth:     0,
        hoverOffset:     0,
      }],
    },
    options: {
      cutout:    "80%",
      rotation:  -90,
      circumference: 360,
      responsive:    true,
      animation: { duration: 1200, easing: "easeOutQuart" },
      plugins: {
        legend:  { display: false },
        tooltip: { enabled: false },
      },
    },
  });
}


/* ==========================================================================
   Feature Radar Chart
   ========================================================================== */

/**
 * Render a radar chart showing the top suspicious feature values.
 *
 * @param {string} canvasId
 * @param {Object} features - Feature name → float value map
 */
function renderFeatureRadar(canvasId, features) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || typeof Chart === "undefined" || !features) return;

  // Pick a curated set of the most informative features for the radar
  const radar_keys = [
    "url_length", "num_dots_url", "num_hyphens_url",
    "url_entropy", "num_phishing_keywords_url",
    "has_ip_address", "has_at_symbol", "has_suspicious_tld",
  ];

  // Normalise each feature to [0, 1] using known approximate max values
  const maxValues = {
    url_length:                 500,
    num_dots_url:               15,
    num_hyphens_url:            10,
    url_entropy:                5,
    num_phishing_keywords_url:  5,
    has_ip_address:             1,
    has_at_symbol:              1,
    has_suspicious_tld:         1,
  };

  const labels = radar_keys.map(k => k.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase()));
  const data   = radar_keys.map(k => {
    const raw = features[k] ?? 0;
    return Math.min(1, raw / (maxValues[k] || 1));
  });

  new Chart(canvas, {
    type: "radar",
    data: {
      labels,
      datasets: [{
        label:           "Threat Indicators",
        data,
        backgroundColor: "rgba(0, 212, 255, 0.08)",
        borderColor:     "rgba(0, 212, 255, 0.7)",
        pointBackgroundColor: "#00d4ff",
        pointBorderColor:     "#0a0e1a",
        pointRadius:     5,
        borderWidth:     2,
        fill:            true,
      }],
    },
    options: {
      responsive: true,
      animation:  { duration: 900 },
      scales: {
        r: {
          min:  0,
          max:  1,
          ticks: {
            stepSize:  0.25,
            color:     "#64748b",
            font:      { size: 10 },
            backdropColor: "transparent",
          },
          grid:        { color: "rgba(255,255,255,0.06)" },
          angleLines:  { color: "rgba(255,255,255,0.06)" },
          pointLabels: { color: "#94a3b8", font: { size: 11 } },
        },
      },
      plugins: {
        legend: { display: false },
      },
    },
  });
}


/* ==========================================================================
   AJAX Single URL Prediction (index page)
   ========================================================================== */

function initAjaxPredict() {
  const form   = document.getElementById("url-scan-form");
  const input  = document.getElementById("url-input");
  const btn    = document.getElementById("scan-btn");
  const result = document.getElementById("ajax-result");

  if (!form) return;   // Only run on pages with this form

  form.addEventListener("submit", async (e) => {
    // If the form has action=/predict, let it POST normally for the result page.
    // AJAX mode is activated by the data-ajax attribute.
    if (!form.dataset.ajax) return;

    e.preventDefault();
    const url = input?.value?.trim();
    if (!url) return;

    // Loading state
    btn?.classList.add("loading");
    if (result) result.innerHTML = "";

    try {
      const res  = await fetch("/api/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ url }),
      });
      const json = await res.json();

      if (!json.success) {
        showInlineError(result, json.error || "Prediction failed.");
        return;
      }

      renderInlineResult(result, json.data);
    } catch (err) {
      showInlineError(result, "Network error — please try again.");
    } finally {
      btn?.classList.remove("loading");
    }
  });
}

function showInlineError(container, msg) {
  if (!container) return;
  container.innerHTML = `
    <div class="alert-danger-custom p-3 mt-3 animate-in">
      ⚠️ ${escapeHtml(msg)}
    </div>`;
}

function renderInlineResult(container, data) {
  if (!container) return;
  const colorClass = data.risk_color;
  container.innerHTML = `
    <div class="glass-card mt-4 animate-in">
      <div class="glass-card-inner text-center py-4">
        <div class="result-badge ${colorClass} mb-3">
          ${data.risk_icon} ${data.risk_level}
        </div>
        <p class="text-secondary mb-1" style="font-size:0.9rem">Phishing probability</p>
        <p style="font-size:2.5rem;font-weight:800;color:var(--accent-cyan)">${data.confidence_pct}%</p>
        <a href="/predict" class="btn btn-ghost btn-sm mt-2">View full details →</a>
      </div>
    </div>`;
}


/* ==========================================================================
   Batch CSV Upload
   ========================================================================== */

function initBatchUpload() {
  const dropZone    = document.getElementById("drop-zone");
  const fileInput   = document.getElementById("csv-file-input");
  const uploadBtn   = document.getElementById("upload-btn");
  const resultsArea = document.getElementById("batch-results");
  const progressBar = document.getElementById("upload-progress");

  if (!dropZone) return;

  // ── Drag-and-drop ───────────────────────────────────────────────────────
  ["dragenter", "dragover"].forEach(ev =>
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    })
  );

  ["dragleave", "drop"].forEach(ev =>
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    })
  );

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  dropZone.addEventListener("click", () => fileInput?.click());

  fileInput?.addEventListener("change", () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  uploadBtn?.addEventListener("click", () => {
    if (fileInput?.files[0]) handleFile(fileInput.files[0]);
  });

  // ── Handle file upload ──────────────────────────────────────────────────
  async function handleFile(file) {
    if (!file.name.endsWith(".csv")) {
      showBatchError("Please upload a CSV file.");
      return;
    }

    if (progressBar) progressBar.style.display = "block";
    if (resultsArea) resultsArea.innerHTML = `
      <div class="text-center py-5">
        <div class="spinner-border" style="color:var(--accent-cyan)" role="status"></div>
        <p class="text-secondary mt-3">Analysing URLs…</p>
      </div>`;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res  = await fetch("/api/batch", { method: "POST", body: formData });
      const json = await res.json();

      if (!json.success) {
        showBatchError(json.error || "Batch prediction failed.");
        return;
      }

      renderBatchResults(resultsArea, json.data);
    } catch (err) {
      showBatchError("Network error — please try again.");
    } finally {
      if (progressBar) progressBar.style.display = "none";
    }
  }

  function showBatchError(msg) {
    if (resultsArea) {
      resultsArea.innerHTML = `<div class="alert-danger-custom p-3 animate-in">⚠️ ${escapeHtml(msg)}</div>`;
    }
  }

  function renderBatchResults(container, data) {
    if (!container) return;

    const phishingPct = data.total > 0
      ? ((data.phishing / data.total) * 100).toFixed(1)
      : 0;

    const rows = data.results.map((r, i) => `
      <tr class="animate-in" style="animation-delay:${Math.min(i * 20, 400)}ms">
        <td class="url-cell" title="${escapeHtml(r.url)}">${escapeHtml(truncate(r.url, 70))}</td>
        <td>
          <span class="risk-pill ${r.risk_color}">
            ${r.risk_icon} ${r.risk_level}
          </span>
        </td>
        <td class="mono" style="font-size:0.88rem">${(r.confidence * 100).toFixed(1)}%</td>
        <td>
          <div class="conf-bar" style="width:80px">
            <div class="conf-bar-fill ${r.risk_color}"
                 style="width:${(r.confidence * 100).toFixed(1)}%"></div>
          </div>
        </td>
      </tr>
    `).join("");

    container.innerHTML = `
      <div class="animate-in">
        <!-- Summary cards -->
        <div class="row g-3 mb-4">
          <div class="col-sm-4">
            <div class="metric-card">
              <div class="metric-value">${data.total}</div>
              <div class="metric-label">Total Analysed</div>
            </div>
          </div>
          <div class="col-sm-4">
            <div class="metric-card">
              <div class="metric-value" style="color:var(--accent-red)">${data.phishing}</div>
              <div class="metric-label">Phishing Detected</div>
            </div>
          </div>
          <div class="col-sm-4">
            <div class="metric-card">
              <div class="metric-value" style="color:var(--accent-green)">${data.legitimate}</div>
              <div class="metric-label">Legitimate</div>
            </div>
          </div>
        </div>

        <!-- Phishing rate bar -->
        <div class="glass-card mb-4">
          <div class="glass-card-inner py-3">
            <div class="d-flex justify-content-between mb-1">
              <span class="text-secondary" style="font-size:0.85rem">Phishing Rate</span>
              <span class="mono" style="color:var(--accent-red);font-size:0.85rem">${phishingPct}%</span>
            </div>
            <div class="conf-bar">
              <div class="conf-bar-fill danger" style="width:${phishingPct}%"></div>
            </div>
          </div>
        </div>

        <!-- Results table -->
        <div class="glass-card">
          <div class="glass-card-inner p-0" style="overflow-x:auto">
            <table class="history-table">
              <thead>
                <tr>
                  <th>URL</th>
                  <th>Risk Level</th>
                  <th>Confidence</th>
                  <th>Bar</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>

        <!-- Download CSV button -->
        <div class="mt-3 text-end">
          <button onclick="downloadBatchCSV(${JSON.stringify(JSON.stringify(data.results))})"
                  class="btn btn-outline-cyan btn-sm">
            ⬇ Download Results CSV
          </button>
        </div>
      </div>`;
  }
}

/**
 * Trigger a CSV download of batch results in the browser.
 * @param {string} jsonStr - JSON-encoded array of result objects
 */
function downloadBatchCSV(jsonStr) {
  const results = JSON.parse(jsonStr);
  const header  = ["url", "label", "risk_level", "confidence"].join(",");
  const rows    = results.map(r =>
    [
      `"${r.url.replace(/"/g, '""')}"`,
      r.label,
      r.risk_level,
      (r.confidence * 100).toFixed(2) + "%",
    ].join(",")
  );
  const csv  = [header, ...rows].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url  = URL.createObjectURL(blob);
  const a    = Object.assign(document.createElement("a"), {
    href: url, download: "phishguard_batch_results.csv",
  });
  a.click();
  URL.revokeObjectURL(url);
}


/* ==========================================================================
   Confidence bar animation
   ========================================================================== */

function animateConfidenceBars() {
  $$(".conf-bar-fill[data-width]").forEach(el => {
    const w = el.dataset.width;
    requestAnimationFrame(() => {
      setTimeout(() => { el.style.width = w; }, 100);
    });
  });
}


/* ==========================================================================
   Copy URL to clipboard
   ========================================================================== */

function copyToClipboard(text) {
  navigator.clipboard?.writeText(text).then(() => {
    const btn = document.getElementById("copy-url-btn");
    if (btn) {
      const orig = btn.textContent;
      btn.textContent = "✓ Copied!";
      setTimeout(() => { btn.textContent = orig; }, 2000);
    }
  });
}


/* ==========================================================================
   Security helpers
   ========================================================================== */

/** Escape HTML special characters to prevent XSS. */
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = String(str);
  return div.innerHTML;
}

/** Truncate a string to *max* characters. */
function truncate(str, max) {
  return str.length > max ? str.slice(0, max) + "…" : str;
}


/* ==========================================================================
   Floating particles background (subtle, CSS-based)
   ========================================================================== */

function initParticles() {
  const hero = document.querySelector(".hero-section");
  if (!hero) return;

  for (let i = 0; i < 20; i++) {
    const p = document.createElement("div");
    const size = Math.random() * 4 + 2;
    Object.assign(p.style, {
      position:   "absolute",
      width:      size + "px",
      height:     size + "px",
      borderRadius: "50%",
      background: `rgba(0, 212, 255, ${Math.random() * 0.3 + 0.05})`,
      left:       Math.random() * 100 + "%",
      top:        Math.random() * 100 + "%",
      animation:  `floatParticle ${6 + Math.random() * 8}s ease-in-out infinite`,
      animationDelay: `-${Math.random() * 8}s`,
      pointerEvents: "none",
    });
    hero.appendChild(p);
  }

  // Inject keyframes once
  if (!document.getElementById("particle-keyframes")) {
    const style = document.createElement("style");
    style.id = "particle-keyframes";
    style.textContent = `
      @keyframes floatParticle {
        0%, 100% { transform: translateY(0px) translateX(0px); opacity: 0.3; }
        33%       { transform: translateY(-20px) translateX(10px); opacity: 0.7; }
        66%       { transform: translateY(10px)  translateX(-8px); opacity: 0.2; }
      }`;
    document.head.appendChild(style);
  }
}


/* ==========================================================================
   Bootstrap flash message auto-dismiss
   ========================================================================== */

function initFlashAutoDismiss() {
  $$(".alert.auto-dismiss").forEach(el => {
    setTimeout(() => {
      el.style.transition = "opacity 0.4s";
      el.style.opacity    = "0";
      setTimeout(() => el.remove(), 400);
    }, 4000);
  });
}


/* ==========================================================================
   Bootstrap tooltips initialisation
   ========================================================================== */

function initTooltips() {
  if (typeof bootstrap !== "undefined") {
    $$('[data-bs-toggle="tooltip"]').forEach(el =>
      new bootstrap.Tooltip(el, { trigger: "hover" })
    );
  }
}


/* ==========================================================================
   Page-specific initialisers
   (Called from inline <script> in each template)
   ========================================================================== */

/** Initialise everything on the result page. */
window.initResultPage = function (confidence, riskColor, features) {
  renderThreatGauge("threat-gauge", confidence, riskColor);
  renderFeatureRadar("feature-radar", features);
  animateConfidenceBars();
};

/** Initialise the batch page. */
window.initBatchPage = function () {
  initBatchUpload();
};


/* ==========================================================================
   Boot on DOMContentLoaded
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  initAjaxPredict();
  initParticles();
  initFlashAutoDismiss();
  initTooltips();
  animateConfidenceBars();
});

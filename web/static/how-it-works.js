/* Frontend controller for Page 2 (How It Works & Live Dynamic Plots) */

const expState = {
  payload: null,
  candidates: [],
  selectedId: null,
  plotMetrics: null,
  extraFilters: {
    neighborhood: null,
    near_landmark: null,
    max_distance_miles: null,
    min_stars: 0.0,
  },
};

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function mountArtwork() {
  if (!window.FoodArt) return;
  const vibeIcon = $("tokenLegendVibe");
  if (vibeIcon) vibeIcon.innerHTML = window.FoodArt.candle(18);

  const foodIcon = $("tokenLegendFood");
  if (foodIcon) foodIcon.innerHTML = window.FoodArt.ramen(18);
}

function hydrateParams() {
  const qs = new URLSearchParams(window.location.search);
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem("philly_last_query") || "null");
  } catch (_) {}

  const q = qs.get("q") || (saved && saved.query) || "dimly lit vibe that serves tacos";
  $("explainQueryInput").value = q;

  const fw = qs.get("food_weight") || (saved && saved.food_weight);
  if (fw) $("expFoodWeight").value = fw;

  const qw = qs.get("quality_weight") || (saved && saved.quality_weight);
  if (qw) $("expQualityWeight").value = qw;

  const openParam = qs.get("open_only");
  if (openParam != null) $("expOpenOnly").checked = openParam === "true";
  else if (saved && typeof saved.open_only === "boolean") $("expOpenOnly").checked = saved.open_only;

  expState.extraFilters.neighborhood = qs.get("neighborhood") || (saved && saved.neighborhood) || null;
  expState.extraFilters.near_landmark = qs.get("near_landmark") || (saved && saved.near_landmark) || null;
  const distParam = qs.get("max_distance_miles") || (saved && saved.max_distance_miles);
  expState.extraFilters.max_distance_miles = distParam ? parseFloat(distParam) : null;
  const msParam = qs.get("min_stars") || (saved && saved.min_stars);
  expState.extraFilters.min_stars = msParam != null ? parseFloat(msParam) : 0.0;
}

function updateLabels() {
  const fw = Math.round(parseFloat($("expFoodWeight").value) * 100);
  $("expFoodWeightVal").textContent = `${fw}% / ${100 - fw}%`;
  $("expQualityWeightVal").textContent = parseFloat($("expQualityWeight").value).toFixed(2);
}

function syncBackLinks() {
  const q = $("explainQueryInput").value.trim() || "dimly lit vibe that serves tacos";
  const fw = parseFloat($("expFoodWeight").value);
  const qw = parseFloat($("expQualityWeight").value);
  const openOnly = $("expOpenOnly").checked;
  const qs = new URLSearchParams({
    q,
    food_weight: String(fw),
    quality_weight: String(qw),
    open_only: String(openOnly),
  });
  const url = `/?${qs.toString()}`;
  $("backToSearchBtn").href = url;
  $("navBackSearch").href = url;
}

async function runExplain() {
  syncBackLinks();
  const fw = parseFloat($("expFoodWeight").value);
  const body = {
    query: $("explainQueryInput").value.trim() || "dimly lit vibe that serves tacos",
    top_k: 5,
    food_weight: fw,
    vibe_weight: Number((1 - fw).toFixed(2)),
    quality_weight: parseFloat($("expQualityWeight").value),
    scoring_mode: $("scoringModeSelect").value,
    open_only: $("expOpenOnly").checked,
    neighborhood: expState.extraFilters.neighborhood,
    near_landmark: expState.extraFilters.near_landmark,
    max_distance_miles: expState.extraFilters.max_distance_miles,
    min_stars: expState.extraFilters.min_stars,
  };

  try {
    const resp = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      $("explainStatus").textContent = data.error || "Error";
      return;
    }
    expState.payload = data;
    expState.candidates = data.candidates || [];
    const top1 = (data.results && data.results[0]) || expState.candidates[0] || null;
    expState.selectedId = top1 ? top1.id : null;

    $("explainStatus").textContent = `${data.latency_ms} ms (${data.backend}, ${expState.candidates.length} candidates)`;
    renderPipeline(data);
    renderTokenChart(data.analysis);
    drawScatterPlot();
    renderInspector(top1);
    renderDecompChart(data.results || []);
  } catch (err) {
    $("explainStatus").textContent = `Error: ${err.message}`;
  }
}

function renderPipeline(data) {
  const a = data.analysis;
  const p = data.params;
  const fixes = Object.entries(a.corrections || {});
  const exps = Object.entries(a.expansions_applied || {});

  const fixStr = fixes.length
    ? fixes.map(([k, v]) => `<strong>${esc(k)}</strong> to <strong>${esc(v)}</strong>`).join(", ")
    : "No typos detected";
  const expStr = exps.length
    ? exps.map(([k, v]) => `<strong>${esc(k)}</strong> (+${esc(v)})`).join(", ")
    : "No cuisine gloss needed";
  const locStr = p.neighborhood
    ? `Filtered to <strong>${esc(p.neighborhood)}</strong>`
    : p.near_landmark
    ? `Within <strong>${p.max_distance_miles} mi</strong> of <strong>${esc(p.near_landmark)}</strong>`
    : "Citywide Philadelphia (4,287 spots)";

  const fwPct = Math.round(p.food_weight * 100);
  const vwPct = 100 - fwPct;
  const modeLabel =
    p.scoring_mode === "harmonic"
      ? "Harmonic fusion"
      : p.scoring_mode === "arithmetic"
      ? "Arithmetic mean"
      : "Holistic baseline";

  $("pipelineGrid").innerHTML = `
    <div class="step-card">
      <div class="step-num">01</div>
      <h3>Location and spelling</h3>
      <p class="step-detail">${locStr}<br/>Typos: ${fixStr}<br/>Gloss: ${expStr}</p>
    </div>
    <div class="step-card">
      <div class="step-num">02</div>
      <h3>Zero-shot aspect routing</h3>
      <p class="step-detail">Vibe: <strong>"${esc(a.vibe_aspect)}"</strong><br/>Food: <strong>"${esc(a.food_aspect)}"</strong></p>
    </div>
    <div class="step-card">
      <div class="step-num">03</div>
      <h3>Quantized snippet scan</h3>
      <p class="step-detail">Scored top <strong>${expState.candidates.length}</strong> candidates against precomputed int8 review vectors in <strong>${data.latency_ms} ms</strong>.</p>
    </div>
    <div class="step-card">
      <div class="step-num">04</div>
      <h3>${esc(modeLabel)}</h3>
      <p class="step-detail">Food <strong>${fwPct}%</strong> / Vibe <strong>${vwPct}%</strong><br/>Rating boost &gamma; = <strong>${p.quality_weight.toFixed(2)}</strong> (prior ${p.prior_mean.toFixed(2)}&#9733;)</p>
    </div>
  `;
}

function renderTokenChart(analysis) {
  const tokens = analysis.token_scores || [];
  if (!tokens.length) {
    $("tokenChart").innerHTML = '<div class="empty-state">No content words to display for this query.</div>';
    return;
  }
  const maxVal = Math.max(0.5, ...tokens.map((t) => Math.max(t.vibe_sim, t.food_sim)));

  $("tokenChart").innerHTML = tokens
    .map((t) => {
      const vPct = Math.max(2, (Math.max(t.vibe_sim, 0) / maxVal) * 100);
      const fPct = Math.max(2, (Math.max(t.food_sim, 0) / maxVal) * 100);
      const cls =
        t.routed_to === "vibe" ? "route-vibe" : t.routed_to === "food" ? "route-food" : "route-both";
      const label =
        t.routed_to === "vibe" ? "Vibe" : t.routed_to === "food" ? "Food" : "Both";
      return `
        <div class="token-row">
          <div class="token-word">${esc(t.token)}</div>
          <div class="dual-bars">
            <div class="bar-track" title="Vibe cosine: ${t.vibe_sim.toFixed(3)}">
              <div class="bar-fill-vibe" style="width: ${vPct.toFixed(1)}%"></div>
            </div>
            <div class="bar-track" title="Food cosine: ${t.food_sim.toFixed(3)}">
              <div class="bar-fill-food" style="width: ${fPct.toFixed(1)}%"></div>
            </div>
            <div class="bar-caption">
              <span>Vibe ${t.vibe_sim.toFixed(3)}</span>
              <span>Food ${t.food_sim.toFixed(3)}</span>
            </div>
          </div>
          <div class="route-tag ${cls}">${label}</div>
        </div>
      `;
    })
    .join("");
}

function colorForBayesian(stars) {
  // Monotonic luminance ramp: light sky (#93c5fd) -> periwinkle (#5e6cc4) -> deep indigo (#37308a)
  const t = Math.max(0, Math.min(1, (stars - 3.2) / 1.2));
  if (t < 0.5) {
    const u = t * 2;
    const r = Math.round(147 + u * (94 - 147));
    const g = Math.round(197 + u * (108 - 197));
    const b = Math.round(253 + u * (196 - 253));
    return `rgb(${r},${g},${b})`;
  }
  const u = (t - 0.5) * 2;
  const r = Math.round(94 + u * (55 - 94));
  const g = Math.round(108 + u * (48 - 108));
  const b = Math.round(196 + u * (138 - 196));
  return `rgb(${r},${g},${b})`;
}

function drawScatterPlot() {
  const canvas = $("scatterCanvas");
  const candidates = expState.candidates;
  const params = (expState.payload && expState.payload.params) || {
    vibe_weight: 0.25,
    food_weight: 0.75,
    scoring_mode: "harmonic",
  };

  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 640;
  const cssH = 440;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { left: 54, right: 20, top: 20, bottom: 44 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;

  let minX = 0.0;
  let maxX = 1.0;
  let minY = 0.0;
  let maxY = 1.0;
  if (candidates.length > 0) {
    const xs = candidates.map((c) => c.vibe_score);
    const ys = candidates.map((c) => c.food_score);
    minX = Math.max(0, Math.floor((Math.min(...xs) - 0.05) * 10) / 10);
    maxX = Math.min(1, Math.ceil((Math.max(...xs) + 0.05) * 10) / 10);
    minY = Math.max(0, Math.floor((Math.min(...ys) - 0.05) * 10) / 10);
    maxY = Math.min(1, Math.ceil((Math.max(...ys) + 0.05) * 10) / 10);
    if (maxX - minX < 0.25) maxX = Math.min(1, minX + 0.35);
    if (maxY - minY < 0.25) maxY = Math.min(1, minY + 0.35);
  }

  const toPxX = (x) => pad.left + ((x - minX) / (maxX - minX)) * plotW;
  const toPxY = (y) => pad.top + plotH - ((y - minY) / (maxY - minY)) * plotH;

  // Background hairline grid
  ctx.strokeStyle = "#dde2f2";
  ctx.lineWidth = 1;
  ctx.font = '11.5px "Plus Jakarta Sans", -apple-system, sans-serif';
  ctx.fillStyle = "#5a6282";
  for (let i = 0; i <= 4; i++) {
    const xv = minX + (i / 4) * (maxX - minX);
    const px = toPxX(xv);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(xv.toFixed(2), px, pad.top + plotH + 17);

    const yv = minY + (i / 4) * (maxY - minY);
    const py = toPxY(yv);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(yv.toFixed(2), pad.left - 8, py + 4);
  }

  // Axis labels
  ctx.fillStyle = "#252a42";
  ctx.font = '600 12px "Plus Jakarta Sans", -apple-system, sans-serif';
  ctx.textAlign = "center";
  ctx.fillText("Vibe snippet match (cosine)", pad.left + plotW / 2, cssH - 8);
  ctx.save();
  ctx.translate(15, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Food snippet match (cosine)", 0, 0);
  ctx.restore();

  // Dynamic Iso-Score Contours
  if (params.scoring_mode !== "holistic") {
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    const wv = params.vibe_weight;
    const wf = params.food_weight;
    const levels = [0.35, 0.50, 0.65, 0.80];

    levels.forEach((c) => {
      ctx.beginPath();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = "rgba(118, 132, 214, 0.42)";
      ctx.lineWidth = 1.25;
      let started = false;
      let labelPos = null;
      for (let step = 0; step <= 180; step++) {
        const x = minX + (step / 180) * (maxX - minX);
        let y = null;
        if (params.scoring_mode === "arithmetic") {
          if (wf > 1e-6) y = (c - wv * x) / wf;
        } else {
          const denom = x - wv * c;
          if (denom > 0.004) {
            y = (wf * c * x) / denom;
          }
        }
        if (y !== null && Number.isFinite(y) && y >= minY - 0.2 && y <= maxY + 0.5) {
          const px = toPxX(x);
          const py = toPxY(y);
          if (!started) {
            ctx.moveTo(px, py);
            started = true;
          } else {
            ctx.lineTo(px, py);
          }
          if (y >= minY + 0.03 && y <= maxY - 0.03) {
            labelPos = { px, py };
          }
        } else {
          started = false;
        }
      }
      ctx.stroke();

      if (labelPos) {
        ctx.setLineDash([]);
        ctx.font = '600 10.5px "Plus Jakarta Sans", -apple-system, sans-serif';
        ctx.textAlign = "right";
        const lx = Math.min(labelPos.px - 4, pad.left + plotW - 6);
        const ly = Math.max(labelPos.py - 4, pad.top + 12);
        ctx.lineJoin = "round";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
        ctx.strokeText(c.toFixed(2), lx, ly);
        ctx.fillStyle = "rgba(90, 98, 130, 0.9)";
        ctx.fillText(c.toFixed(2), lx, ly);
      }
    });
    ctx.restore();
  }

  // Plot candidate dots, placing Top-5 winners on top
  const points = [];
  const topItems = [];
  const ordered = [...candidates].sort((a, b) => (a.rank ? 1 : 0) - (b.rank ? 1 : 0));

  ordered.forEach((cand) => {
    const px = toPxX(cand.vibe_score);
    const py = toPxY(cand.food_score);
    const r = Math.max(4.5, Math.min(10.5, 3.2 + Math.log10(Math.max(cand.review_count, 10)) * 2.1));
    const isTop = cand.rank != null;
    const isSelected = cand.id === expState.selectedId;

    ctx.beginPath();
    if (isTop) {
      const d = r + 3.5;
      ctx.moveTo(px, py - d);
      ctx.lineTo(px + d, py);
      ctx.lineTo(px, py + d);
      ctx.lineTo(px - d, py);
      ctx.closePath();
    } else {
      ctx.arc(px, py, r, 0, Math.PI * 2);
    }
    ctx.fillStyle = colorForBayesian(cand.bayesian_stars);
    ctx.globalAlpha = isTop ? 0.96 : 0.72;
    ctx.fill();
    ctx.globalAlpha = 1.0;

    if (isSelected) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#24669e";
      ctx.stroke();
    } else if (isTop) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#252a42";
      ctx.stroke();
    } else {
      ctx.lineWidth = 0.8;
      ctx.strokeStyle = "rgba(37, 42, 66, 0.35)";
      ctx.stroke();
    }

    if (isTop) {
      topItems.push({ px, py, r: r + 3.5, cand, isSelected });
    }

    points.push({ px, py, r: r + 4, cand });
  });

  const labelBoxes = drawNonOverlappingLabels(ctx, topItems, {
    minX: pad.left + 4,
    maxX: pad.left + plotW - 4,
    minY: pad.top + 4,
    maxY: pad.top + plotH - 4,
  });

  expState.plotMetrics = { points, labelBoxes };
}

function drawRoundedRect(ctx, x, y, w, h, radius) {
  const r = Math.min(radius, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawNonOverlappingLabels(ctx, topItems, bounds) {
  if (!topItems.length) return [];

  ctx.font = '600 11.5px "Plus Jakarta Sans", -apple-system, sans-serif';
  const sorted = [...topItems].sort((a, b) => a.cand.rank - b.cand.rank);
  const placed = [];
  const gap = 6;

  function clampBox(b) {
    b.x = Math.max(bounds.minX, Math.min(bounds.maxX - b.w, b.x));
    b.y = Math.max(bounds.minY, Math.min(bounds.maxY - b.h, b.y));
  }

  function overlapArea(a, b, pad) {
    const ox = Math.max(0, Math.min(a.x + a.w + pad, b.x + b.w + pad) - Math.max(a.x - pad, b.x - pad));
    const oy = Math.max(0, Math.min(a.y + a.h + pad, b.y + b.h + pad) - Math.max(a.y - pad, b.y - pad));
    return ox * oy;
  }

  // Initial greedy anchor choice from 12 candidate offsets around each diamond
  sorted.forEach((item) => {
    const rawName = item.cand.name || "";
    const shortName = rawName.length > 18 ? `${rawName.slice(0, 17).trim()}...` : rawName;
    const text = `#${item.cand.rank} ${shortName}`;
    const w = Math.ceil(ctx.measureText(text).width) + 14;
    const h = 22;

    const offsets = [
      [item.r + 12, -h / 2],
      [-w - item.r - 12, -h / 2],
      [-w / 2, -h - item.r - 10],
      [-w / 2, item.r + 10],
      [item.r + 10, -h - 8],
      [-w - item.r - 10, -h - 8],
      [item.r + 10, 8],
      [-w - item.r - 10, 8],
      [item.r + 22, -h - 20],
      [-w - item.r - 22, -h - 20],
      [item.r + 22, 22],
      [-w - item.r - 22, 22],
    ];

    let bestBox = null;
    let bestScore = Infinity;

    offsets.forEach(([dx, dy]) => {
      const box = {
        x: item.px + dx,
        y: item.py + dy,
        w,
        h,
        px: item.px,
        py: item.py,
        r: item.r,
        text,
        cand: item.cand,
        isSelected: item.isSelected,
      };
      clampBox(box);

      let penalty = 0;
      placed.forEach((other) => {
        penalty += overlapArea(box, other, gap) * 12;
      });
      // Discourage covering any Top-5 diamond marker
      sorted.forEach((pt) => {
        const mr = pt.r + 4;
        const markerBox = { x: pt.px - mr, y: pt.py - mr, w: mr * 2, h: mr * 2 };
        penalty += overlapArea(box, markerBox, 2) * 8;
      });
      const cx = box.x + box.w / 2;
      const cy = box.y + box.h / 2;
      penalty += Math.hypot(cx - item.px, cy - item.py) * 0.15;

      if (penalty < bestScore) {
        bestScore = penalty;
        bestBox = box;
      }
    });

    placed.push(bestBox);
  });

  // Iterative pairwise AABB push-apart + bounds clamping to guarantee zero overlap
  for (let iter = 0; iter < 35; iter++) {
    let moved = false;
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const ox = Math.min(a.x + a.w + gap, b.x + b.w + gap) - Math.max(a.x, b.x);
        const oy = Math.min(a.y + a.h + gap, b.y + b.h + gap) - Math.max(a.y, b.y);
        if (ox > 0 && oy > 0) {
          moved = true;
          if (oy <= ox) {
            const push = oy / 2 + 0.5;
            if (a.y + a.h / 2 <= b.y + b.h / 2) {
              a.y -= push;
              b.y += push;
            } else {
              a.y += push;
              b.y -= push;
            }
          } else {
            const push = ox / 2 + 0.5;
            if (a.x + a.w / 2 <= b.x + b.w / 2) {
              a.x -= push;
              b.x += push;
            } else {
              a.x += push;
              b.x -= push;
            }
          }
          clampBox(a);
          clampBox(b);
        }
      }
    }
    if (!moved) break;
  }

  // Draw leader lines first, then rounded pill labels on top
  placed.forEach((box) => {
    const edgeX = Math.max(box.x, Math.min(box.px, box.x + box.w));
    const edgeY = Math.max(box.y, Math.min(box.py, box.y + box.h));
    if (Math.hypot(edgeX - box.px, edgeY - box.py) > box.r + 2) {
      ctx.beginPath();
      ctx.moveTo(box.px, box.py);
      ctx.lineTo(edgeX, edgeY);
      ctx.strokeStyle = box.isSelected ? "#24669e" : "rgba(90, 98, 130, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  });

  placed.forEach((box) => {
    drawRoundedRect(ctx, box.x, box.y, box.w, box.h, 6);
    ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
    ctx.fill();
    ctx.lineWidth = box.isSelected ? 1.8 : 1;
    ctx.strokeStyle = box.isSelected ? "#24669e" : "#7e87af";
    ctx.stroke();

    ctx.font = '600 11.5px "Plus Jakarta Sans", -apple-system, sans-serif';
    ctx.fillStyle = "#252a42";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(box.text, box.x + 7, box.y + box.h / 2 + 0.5);
  });
  ctx.textBaseline = "alphabetic";

  return placed;
}

function renderInspector(cand) {
  const box = $("venueInspector");
  if (!cand) {
    const art = window.FoodArt ? window.FoodArt.emptyPlate(48) : "";
    box.innerHTML = `<div class="empty-state">${art}<div>Select a candidate point on the scatter plot.</div></div>`;
    return;
  }
  const rankBadge = cand.rank
    ? `<span class="match-pill">Winner #${cand.rank}</span>`
    : `<span class="amb-tag">Candidate pool</span>`;
  const stamp = window.FoodArt ? window.FoodArt.forCategories(cand.categories, 34) : "";

  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;">
      <div style="display:flex;gap:10px;align-items:center;">
        ${stamp}
        <div>
          <h3 style="margin:0;font-family:var(--font-display);font-size:17px;">${esc(cand.name)}</h3>
          <div style="font-size:12.5px;color:var(--muted-ink);margin-top:2px;">${esc(cand.neighborhood)}, ${cand.bayesian_stars.toFixed(2)}&#9733; Bayesian (${cand.review_count.toLocaleString()} reviews)</div>
        </div>
      </div>
      ${rankBadge}
    </div>
    <div class="kv-grid">
      <div class="kv-item"><div class="kv-label">Final score</div><div class="kv-val">${(cand.final_score * 100).toFixed(1)}%</div></div>
      <div class="kv-item"><div class="kv-label">Aspect fusion</div><div class="kv-val">${cand.aspect_score.toFixed(3)}</div></div>
      <div class="kv-item"><div class="kv-label">Vibe max-sim</div><div class="kv-val" style="color:var(--periwinkle-deep);">${cand.vibe_score.toFixed(3)}</div></div>
      <div class="kv-item"><div class="kv-label">Food max-sim</div><div class="kv-val" style="color:var(--sky-ink);">${cand.food_score.toFixed(3)}</div></div>
      <div class="kv-item"><div class="kv-label">Holistic base</div><div class="kv-val">${cand.base_sim.toFixed(3)}</div></div>
      <div class="kv-item"><div class="kv-label">Rating boost</div><div class="kv-val">&times;${cand.quality_factor.toFixed(3)}</div></div>
    </div>
    ${cand.best_vibe_snippet ? `<div class="quote-box quote-vibe"><span class="quote-label">Matched vibe note</span>"${esc(cand.best_vibe_snippet)}"</div>` : ""}
    ${cand.best_food_snippet ? `<div class="quote-box quote-food"><span class="quote-label">Matched food note</span>"${esc(cand.best_food_snippet)}"</div>` : ""}
  `;
}

function renderDecompChart(results) {
  const container = $("decompChart");
  if (!results.length) {
    container.innerHTML = '<div class="empty-state">No results to decompose.</div>';
    return;
  }
  const maxSem = Math.max(0.5, ...results.map((r) => r.semantic_score));
  const mode = (expState.payload && expState.payload.params.scoring_mode) || "harmonic";

  container.innerHTML = results
    .map((r, idx) => {
      const basePart = mode === "holistic" ? r.base_sim : 0.35 * r.base_sim;
      const aspPart = mode === "holistic" ? 0 : 0.60 * r.aspect_score;
      const attrPart = mode === "holistic" ? 0 : r.attr_bonus;

      const wBase = (basePart / maxSem) * 100;
      const wAsp = (aspPart / maxSem) * 100;
      const wAttr = (attrPart / maxSem) * 100;

      return `
        <div class="decomp-row">
          <div><strong>${idx + 1}. ${esc(r.name)}</strong><br/><span style="font-size:12px;color:var(--muted-ink);">Bayesian ${r.bayesian_stars.toFixed(2)}&#9733; (&times;${r.quality_factor.toFixed(2)})</span></div>
          <div class="decomp-bar" title="Base: ${basePart.toFixed(3)} | Aspect: ${aspPart.toFixed(3)} | Ambience: ${attrPart.toFixed(3)}">
            <div class="seg-base" style="width:${wBase.toFixed(1)}%"></div>
            <div class="seg-aspect" style="width:${wAsp.toFixed(1)}%"></div>
            <div class="seg-attr" style="width:${wAttr.toFixed(1)}%"></div>
          </div>
          <div style="text-align:right;font-weight:700;color:var(--indigo-ink);">${(r.final_score * 100).toFixed(1)}%</div>
        </div>
      `;
    })
    .join("");
}

function handleCanvasPointer(evt) {
  if (!expState.plotMetrics) return;
  const canvas = $("scatterCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = evt.clientX - rect.left;
  const y = evt.clientY - rect.top;

  let nearest = null;
  let bestDist = Infinity;
  for (const pt of expState.plotMetrics.points) {
    const d = Math.hypot(x - pt.px, y - pt.py);
    if (d <= Math.max(pt.r, 12) && d < bestDist) {
      bestDist = d;
      nearest = pt.cand;
    }
  }
  if (!nearest && expState.plotMetrics.labelBoxes) {
    for (const box of expState.plotMetrics.labelBoxes) {
      if (x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h) {
        nearest = box.cand;
        break;
      }
    }
  }
  if (nearest && nearest.id !== expState.selectedId) {
    expState.selectedId = nearest.id;
    drawScatterPlot();
    renderInspector(nearest);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  mountArtwork();
  hydrateParams();
  updateLabels();

  $("explainForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runExplain();
  });

  ["expFoodWeight", "expQualityWeight"].forEach((id) => {
    $(id).addEventListener("input", updateLabels);
    $(id).addEventListener("change", runExplain);
  });

  ["scoringModeSelect", "expOpenOnly"].forEach((id) => {
    $(id).addEventListener("change", runExplain);
  });

  const canvas = $("scatterCanvas");
  canvas.addEventListener("click", handleCanvasPointer);
  canvas.addEventListener("mousemove", handleCanvasPointer);
  window.addEventListener("resize", () => {
    if (expState.candidates.length) drawScatterPlot();
  });

  runExplain();
});

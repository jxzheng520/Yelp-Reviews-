/* Frontend controller for Page 1 (Philly Table Finder) */

const state = {
  landmarks: [],
  map: null,
  tileLayer: null,
  markersLayer: null,
  radiusCircle: null,
  markersById: {},
  lastResults: [],
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function mountArtwork() {
  const heroStrip = el("heroArtStrip");
  if (!heroStrip) return;
  const logoHtml =
    '<img class="hero-logo" src="/static/img/logo-badge.png" alt="Jolin\'s Vibe &amp; Byte Guide logo" />';
  if (!window.FoodArt) {
    heroStrip.innerHTML = logoHtml;
    return;
  }
  heroStrip.innerHTML = [
    window.FoodArt.taco(40),
    window.FoodArt.nigiri(40),
    logoHtml,
    window.FoodArt.ramen(40),
    window.FoodArt.cocktail(40),
  ].join("");
}

function getSearchParamsPayload() {
  const foodW = parseFloat(el("foodWeightSlider").value);
  const nearLandmark = el("landmarkSelect").value;
  return {
    query: el("queryInput").value.trim() || "dimly lit vibe that serves tacos",
    top_k: 5,
    food_weight: foodW,
    vibe_weight: Number((1 - foodW).toFixed(2)),
    quality_weight: parseFloat(el("qualityWeightSlider").value),
    neighborhood: el("neighborhoodSelect").value || null,
    near_landmark: nearLandmark || null,
    max_distance_miles: nearLandmark ? parseFloat(el("radiusSlider").value) : null,
    min_stars: parseFloat(el("minStarsSlider").value),
    open_only: el("openOnlyCheck").checked,
  };
}

function buildQueryString(payload) {
  const qs = new URLSearchParams();
  qs.set("q", payload.query);
  qs.set("food_weight", String(payload.food_weight));
  qs.set("quality_weight", String(payload.quality_weight));
  qs.set("min_stars", String(payload.min_stars));
  qs.set("open_only", String(payload.open_only));
  if (payload.neighborhood) qs.set("neighborhood", payload.neighborhood);
  if (payload.near_landmark) {
    qs.set("near_landmark", payload.near_landmark);
    qs.set("max_distance_miles", String(payload.max_distance_miles));
  }
  return qs.toString();
}

function syncLinks(payload) {
  const qs = buildQueryString(payload);
  localStorage.setItem("philly_last_query", JSON.stringify(payload));
  const target = `/how-it-works?${qs}`;
  el("explainCta").href = target;
  el("navHowItWorks").href = target;
}

function setDrawerOpen(open) {
  const drawer = el("filterDrawer");
  const btn = el("filterToggleBtn");
  if (!drawer || !btn) return;
  drawer.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
  btn.textContent = open ? "Hide filters" : "Refine filters";
}

function initMap() {
  const mapEl = el("map");
  if (!window.L || !mapEl) {
    if (mapEl) {
      mapEl.innerHTML =
        '<div class="empty-state" style="height:100%;justify-content:center;">Map tiles are unavailable offline; search results on the left stay active.</div>';
    }
    return;
  }

  state.map = L.map("map", { zoomControl: true }).setView([39.9526, -75.1652], 12);

  const osmLayer = L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }
  );

  let tileErrors = 0;
  let switchedToEsri = false;
  osmLayer.on("tileerror", () => {
    tileErrors += 1;
    if (tileErrors >= 3 && !switchedToEsri && state.map) {
      switchedToEsri = true;
      state.map.removeLayer(osmLayer);
      state.tileLayer = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        {
          attribution: "Tiles &copy; Esri",
          maxZoom: 18,
        }
      ).addTo(state.map);
    }
  });

  state.tileLayer = osmLayer.addTo(state.map);
  state.markersLayer = L.layerGroup().addTo(state.map);

  const refreshSize = () => {
    if (state.map) state.map.invalidateSize({ pan: false });
  };
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(refreshSize);
    ro.observe(mapEl);
  }
  window.addEventListener("resize", refreshSize);
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(refreshSize);
  }
  setTimeout(refreshSize, 150);
}

function updateMap(results, payload) {
  if (!state.map || !window.L) return;
  state.map.invalidateSize({ pan: false });
  state.markersLayer.clearLayers();
  if (state.radiusCircle) {
    state.map.removeLayer(state.radiusCircle);
    state.radiusCircle = null;
  }
  state.markersById = {};

  const coords = [];
  results.forEach((r, idx) => {
    if (r.latitude == null || r.longitude == null) return;
    const rank = idx + 1;
    const latlng = [r.latitude, r.longitude];
    coords.push(latlng);

    const icon = L.divIcon({
      className: "custom-rank-pin",
      html: `<div style="background:#505db5;color:#fff;width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:12px;border:2px solid #fff;box-shadow:0 2px 6px rgba(37,42,66,.28);">${rank}</div>`,
      iconSize: [26, 26],
      iconAnchor: [13, 13],
    });

    const marker = L.marker(latlng, { icon })
      .bindPopup(
        `<strong>#${rank} ${escapeHtml(r.name)}</strong><br/>` +
          `${escapeHtml(r.neighborhood)}, ${(r.final_score * 100).toFixed(1)}% match<br/>` +
          `Bayesian ${r.bayesian_stars.toFixed(2)}&#9733; (${r.review_count} reviews)`,
        { autoPan: false }
      )
      .addTo(state.markersLayer);

    marker.on("click", () => highlightCard(r.id));
    state.markersById[r.id] = marker;
  });

  if (payload.near_landmark && payload.max_distance_miles) {
    const lm = state.landmarks.find((x) => x.name === payload.near_landmark);
    if (lm) {
      state.radiusCircle = L.circle([lm.lat, lm.lon], {
        radius: payload.max_distance_miles * 1609.34,
        color: "#24669e",
        fillColor: "#5b9bd5",
        fillOpacity: 0.1,
        weight: 1.5,
        dashArray: "5,5",
      }).addTo(state.map);
    }
  }

  if (coords.length === 1 && !state.radiusCircle) {
    state.map.setView(coords[0], 15, { animate: false });
  } else if (coords.length > 0 || state.radiusCircle) {
    const bounds = coords.length > 0 ? L.latLngBounds(coords) : state.radiusCircle.getBounds();
    if (coords.length > 0 && state.radiusCircle) {
      bounds.extend(state.radiusCircle.getBounds());
    }
    state.map.fitBounds(bounds.pad(0.18), { maxZoom: 15, animate: false });
  }
  el("mapSummary").textContent = `${coords.length} pinned`;
}

function highlightCard(venueId) {
  document.querySelectorAll(".venue-card").forEach((c) => {
    c.classList.toggle("highlighted", c.dataset.id === venueId);
  });
  const card = document.querySelector(`.venue-card[data-id="${CSS.escape(venueId)}"]`);
  if (card) {
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function renderAnalysisStrip(data) {
  const a = data.analysis;
  const badges = [];
  badges.push(`<span class="badge badge-vibe">Vibe: "${escapeHtml(a.vibe_aspect)}"</span>`);
  badges.push(`<span class="badge badge-food">Food: "${escapeHtml(a.food_aspect)}"</span>`);

  const fixes = Object.entries(a.corrections || {});
  if (fixes.length) {
    const txt = fixes.map(([k, v]) => `${escapeHtml(k)} to ${escapeHtml(v)}`).join(", ");
    badges.push(`<span class="badge badge-fix">Typo fix: ${txt}</span>`);
  }

  const exps = Object.entries(a.expansions_applied || {});
  if (exps.length) {
    const txt = exps.map(([k, v]) => `${escapeHtml(k)} (+${escapeHtml(v)})`).join(", ");
    badges.push(`<span class="badge badge-fix">Cuisine gloss: ${txt}</span>`);
  }

  if (data.params.neighborhood) {
    badges.push(`<span class="badge badge-loc">Area: ${escapeHtml(data.params.neighborhood)}</span>`);
  }
  if (data.params.near_landmark) {
    badges.push(
      `<span class="badge badge-loc">Within ${data.params.max_distance_miles} mi of ${escapeHtml(
        data.params.near_landmark
      )}</span>`
    );
  }
  badges.push(`<span class="badge badge-latency">${data.latency_ms} ms (${escapeHtml(data.backend)})</span>`);

  el("analysisBadges").innerHTML = badges.join("");
  el("analysisStrip").style.display = "flex";
}

function renderResults(results) {
  const container = el("resultsList");
  if (!results.length) {
    const art = window.FoodArt ? window.FoodArt.emptyPlate(56) : "";
    container.innerHTML = `
      <div class="empty-state">
        ${art}
        <div>No open restaurants matched all of your active filters. Open Refine filters above to widen the distance radius or lower Minimum stars.</div>
      </div>`;
    return;
  }

  container.innerHTML = results
    .map((r, idx) => {
      const rank = idx + 1;
      const price = /^\d+$/.test(String(r.price)) ? "$".repeat(Number(r.price)) : escapeHtml(r.price || "$$");
      const dist = r.distance_miles != null ? ` (${r.distance_miles.toFixed(2)} mi away)` : "";
      const tags = (r.ambience || [])
        .map((t) => `<span class="amb-tag">${escapeHtml(t)}</span>`)
        .join("");
      const stamp = window.FoodArt ? window.FoodArt.forCategories(r.categories, 38) : "";
      const vibeQuote = r.best_vibe_snippet
        ? `<div class="quote-box quote-vibe"><span class="quote-label">Vibe note</span>"${escapeHtml(
            r.best_vibe_snippet
          )}"</div>`
        : "";
      const foodQuote = r.best_food_snippet
        ? `<div class="quote-box quote-food"><span class="quote-label">Food note</span>"${escapeHtml(
            r.best_food_snippet
          )}"</div>`
        : "";

      return `
        <article class="venue-card" data-id="${escapeHtml(r.id)}">
          <div class="venue-stamp">${stamp}</div>
          <div class="venue-body">
            <div class="venue-header">
              <div>
                <h2 class="venue-title">${rank}. ${escapeHtml(r.name)}</h2>
                <div class="venue-meta">
                  <span>${r.stars.toFixed(1)}&#9733;</span>
                  <span class="bayesian-pill">Bayesian ${r.bayesian_stars.toFixed(2)}&#9733; (${r.review_count.toLocaleString()} reviews)</span>
                  <span>${price}</span>
                </div>
              </div>
              <div class="score-box">
                <span class="match-pill">${(r.final_score * 100).toFixed(1)}% match</span>
                <div class="subscores">Vibe ${r.vibe_score.toFixed(2)} / Food ${r.food_score.toFixed(2)}</div>
              </div>
            </div>
            <div class="venue-loc">${escapeHtml(r.address)}, ${escapeHtml(r.neighborhood)} (${escapeHtml(
        r.postal_code
      )})${dist}</div>
            <div class="venue-cats">${escapeHtml(r.categories)}</div>
            ${tags ? `<div class="tag-row">${tags}</div>` : ""}
            ${vibeQuote}
            ${foodQuote}
          </div>
        </article>
      `;
    })
    .join("");

  document.querySelectorAll(".venue-card").forEach((card) => {
    card.addEventListener("mouseenter", () => {
      const m = state.markersById[card.dataset.id];
      if (m) m.openPopup();
    });
  });
}

async function runSearch() {
  const payload = getSearchParamsPayload();
  syncLinks(payload);

  try {
    const resp = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      el("resultsList").innerHTML = `<div class="empty-state">${escapeHtml(data.error || "Search error")}</div>`;
      return;
    }
    state.lastResults = data.results || [];
    renderAnalysisStrip(data);
    renderResults(state.lastResults);
    updateMap(state.lastResults, payload);
  } catch (err) {
    el("resultsList").innerHTML = `<div class="empty-state">Network error: ${escapeHtml(err.message)}</div>`;
  }
}

function hydrateFromUrlOrStorage() {
  const qs = new URLSearchParams(window.location.search);
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem("philly_last_query") || "null");
  } catch (_) {}

  const q = qs.get("q") || (saved && saved.query);
  if (q) el("queryInput").value = q;

  const fw = qs.get("food_weight") || (saved && saved.food_weight);
  if (fw) el("foodWeightSlider").value = fw;

  const qw = qs.get("quality_weight") || (saved && saved.quality_weight);
  if (qw) el("qualityWeightSlider").value = qw;

  const ms = qs.get("min_stars") || (saved && saved.min_stars);
  if (ms != null) el("minStarsSlider").value = ms;

  const openParam = qs.get("open_only");
  if (openParam != null) el("openOnlyCheck").checked = openParam === "true";
  else if (saved && typeof saved.open_only === "boolean") el("openOnlyCheck").checked = saved.open_only;

  const neigh = qs.get("neighborhood");
  if (neigh) el("neighborhoodSelect").value = neigh;

  const lm = qs.get("near_landmark");
  if (lm) el("landmarkSelect").value = lm;

  const dist = qs.get("max_distance_miles");
  if (dist) el("radiusSlider").value = dist;

  if (neigh || lm) {
    setDrawerOpen(true);
  }
}

function updateControlLabels() {
  const fw = Math.round(parseFloat(el("foodWeightSlider").value) * 100);
  el("foodWeightVal").textContent = `${fw}% / ${100 - fw}%`;
  el("qualityWeightVal").textContent = parseFloat(el("qualityWeightSlider").value).toFixed(2);
  el("minStarsVal").innerHTML = `${parseFloat(el("minStarsSlider").value).toFixed(1)}&#9733;`;
  el("radiusVal").textContent = `${parseFloat(el("radiusSlider").value).toFixed(2)} mi`;
  el("radiusGroup").style.display = el("landmarkSelect").value ? "flex" : "none";
}

async function init() {
  mountArtwork();
  initMap();

  const toggleBtn = el("filterToggleBtn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const isOpen = !el("filterDrawer").hidden;
      setDrawerOpen(!isOpen);
    });
  }

  try {
    const metaResp = await fetch("/api/meta");
    const meta = await metaResp.json();
    state.landmarks = meta.landmarks || [];

    const nSel = el("neighborhoodSelect");
    (meta.neighborhoods || []).forEach((n) => {
      const opt = document.createElement("option");
      opt.value = n;
      opt.textContent = n;
      nSel.appendChild(opt);
    });

    const lSel = el("landmarkSelect");
    state.landmarks.forEach((lm) => {
      const opt = document.createElement("option");
      opt.value = lm.name;
      opt.textContent = lm.name;
      lSel.appendChild(opt);
    });

    const presetBar = el("presetBar");
    (meta.presets || []).forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = p;
      btn.addEventListener("click", () => {
        el("queryInput").value = p;
        runSearch();
      });
      presetBar.appendChild(btn);
    });

    const st = meta.stats || {};
    el("serverStatus").textContent = `${(st.venues || 0).toLocaleString()} venues ready (${st.rss_mb || "?"} MB)`;
  } catch (_) {
    el("serverStatus").textContent = "Server ready";
  }

  hydrateFromUrlOrStorage();
  updateControlLabels();

  el("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  ["foodWeightSlider", "qualityWeightSlider", "minStarsSlider", "radiusSlider"].forEach((id) => {
    el(id).addEventListener("input", updateControlLabels);
    el(id).addEventListener("change", runSearch);
  });

  ["neighborhoodSelect", "landmarkSelect", "openOnlyCheck"].forEach((id) => {
    el(id).addEventListener("change", () => {
      updateControlLabels();
      runSearch();
    });
  });

  runSearch();
}

document.addEventListener("DOMContentLoaded", init);

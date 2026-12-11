/* ==========================================================================
   AgriSense Dashboard — script.js
   Vanilla JS + Chart.js. All data currently comes from a simulator, but every
   value flows through the single `ingest(reading)` entry point below, so the
   simulator can be swapped for a Flask/MQTT/WebSocket feed later without
   touching any rendering code. See "FUTURE EXPANSION" at the bottom.
   ========================================================================== */

(() => {
  "use strict";

  /* ------------------------------------------------------------------
     1. CONFIG — sensor metadata, ranges, and visual metadata
     ------------------------------------------------------------------ */
  const HISTORY_LENGTH = 30;      // points kept for charts
  const TABLE_ROWS = 10;          // rows kept in historical table
  const TICK_MS = 1000;           // simulation + render cadence

  const SENSORS = {
    soilMoisture: {
      label: "Soil Moisture", icon: "🌱", unit: "%",
      min: 30, max: 80, precision: 1,
      warn: (v) => v < 35 || v > 75, crit: (v) => v < 30 || v > 80,
      color: "#22C55E"
    },
    soilTemp: {
      label: "Soil Temperature", icon: "🌡", unit: "°C",
      min: 20, max: 35, precision: 1,
      warn: (v) => v > 32, crit: (v) => v > 34,
      color: "#F59E0B"
    },
    soilPh: {
      label: "Soil pH", icon: "🧪", unit: "pH",
      min: 5.5, max: 7.5, precision: 2,
      warn: (v) => v < 6.0 || v > 7.2, crit: (v) => v < 5.7 || v > 7.4,
      color: "#38BDF8"
    },
    airTemp: {
      label: "Air Temperature", icon: "🌬", unit: "°C",
      min: 25, max: 40, precision: 1,
      warn: (v) => v > 36, crit: (v) => v > 38.5,
      color: "#EF4444"
    },
    humidity: {
      label: "Relative Humidity", icon: "💧", unit: "%",
      min: 40, max: 90, precision: 0,
      warn: (v) => v < 45 || v > 85, crit: (v) => v < 42,
      color: "#38BDF8"
    },
    light: {
      label: "Light Intensity", icon: "☀", unit: "lux",
      min: 1000, max: 40000, precision: 0,
      warn: (v) => v > 34000, crit: (v) => v > 38000,
      color: "#F59E0B"
    }
  };

  const NODES = [
    { id: "stm32", name: "STM32 Sensor Node", detail: "Cortex-M4 · 168MHz" },
    { id: "rpi", name: "Raspberry Pi Gateway", detail: "Edge compute" },
    { id: "db", name: "Database", detail: "Time-series store" },
    { id: "comm", name: "Communication Link", detail: "LoRa / Wi-Fi" },
    { id: "network", name: "Sensor Network", detail: "6 active sensors" }
  ];

  /* ------------------------------------------------------------------
     2. STATE
     ------------------------------------------------------------------ */
  const state = {
    current: {},      // latest value per sensor key
    history: {},      // arrays of recent values per sensor key (for sparklines/charts)
    timestamps: [],    // matching timestamps for chart x-axis
    tableRows: [],     // last N full readings for the historical table
    nodeStatus: {}
  };

  Object.keys(SENSORS).forEach((key) => {
    // seed each sensor near the middle of its healthy range
    const s = SENSORS[key];
    state.current[key] = s.min + (s.max - s.min) * 0.5;
    state.history[key] = [];
  });
  NODES.forEach((n) => (state.nodeStatus[n.id] = true));

  /* ------------------------------------------------------------------
     3. SIMULATED DATA SOURCE
     Smooth random-walk generator so values drift realistically instead
     of jumping. This whole block is the ONLY thing that needs to be
     replaced to move to live hardware — see bottom of file.
     ------------------------------------------------------------------ */
  function nextSimulatedReading(prev) {
    const reading = {};
    Object.keys(SENSORS).forEach((key) => {
      const s = SENSORS[key];
      const range = s.max - s.min;
      const stepSize = range * 0.015; // max ~1.5% of range drift per tick
      let value = prev[key] + (Math.random() - 0.5) * 2 * stepSize;

      // gentle pull back toward the mid-range so values don't wander off forever
      const mid = s.min + range * 0.5;
      value += (mid - value) * 0.01;

      value = Math.min(s.max, Math.max(s.min, value));
      reading[key] = Number(value.toFixed(s.precision === 0 ? 0 : s.precision));
    });
    return reading;
  }

  /* ------------------------------------------------------------------
     4. DERIVED ENVIRONMENTAL INDICES
     ------------------------------------------------------------------ */
  function closeness(value, optimalMin, optimalMax, hardMin, hardMax) {
    // returns 1.0 inside optimal band, decaying linearly to 0 at hard bounds
    if (value >= optimalMin && value <= optimalMax) return 1;
    if (value < optimalMin) {
      return Math.max(0, (value - hardMin) / (optimalMin - hardMin));
    }
    return Math.max(0, (hardMax - value) / (hardMax - optimalMax));
  }

  function computeSHI(r) {
    const moistureScore = closeness(r.soilMoisture, 45, 65, 25, 85);
    const phScore = closeness(r.soilPh, 6.2, 7.0, 5.0, 8.0);
    const tempScore = closeness(r.soilTemp, 22, 29, 15, 38);
    const score = (moistureScore * 0.45 + phScore * 0.35 + tempScore * 0.2) * 100;
    return Math.round(Math.min(100, Math.max(0, score)));
  }

  function computeVPD(r) {
    // Tetens equation for saturation vapor pressure (kPa)
    const svp = 0.6108 * Math.exp((17.27 * r.airTemp) / (r.airTemp + 237.3));
    const vpd = svp * (1 - r.humidity / 100);
    return Math.round(vpd * 100) / 100;
  }

  function computeMCSI(r) {
    // 0 (calm) -> 1 (extreme) composite of heat, dryness and light load
    const heatLoad = closeness(r.airTemp, 25, 30, 25, 40) === 1 ? 0 : Math.min(1, (r.airTemp - 30) / 10);
    const dryLoad = r.humidity < 55 ? Math.min(1, (55 - r.humidity) / 25) : 0;
    const lightLoad = r.light > 30000 ? Math.min(1, (r.light - 30000) / 10000) : 0;
    const composite = Math.max(0, heatLoad) * 0.5 + dryLoad * 0.3 + lightLoad * 0.2;
    if (composite < 0.25) return { level: "low", label: "Low" };
    if (composite < 0.5) return { level: "moderate", label: "Moderate" };
    if (composite < 0.75) return { level: "high", label: "High" };
    return { level: "critical", label: "Critical" };
  }

  function interpretVPD(vpd) {
    if (vpd < 0.8) return "Ideal";
    if (vpd < 1.5) return "Slight Stress";
    return "High Stress";
  }

  function computeCSRI(shi, mcsi, vpd) {
    let riskScore = (100 - shi) * 0.4;
    riskScore += { low: 5, moderate: 30, high: 60, critical: 90 }[mcsi.level] * 0.4;
    riskScore += Math.min(100, vpd * 40) * 0.2;

    if (riskScore < 25) return { level: "safe", label: "Safe" };
    if (riskScore < 50) return { level: "watch", label: "Watch" };
    if (riskScore < 75) return { level: "warning", label: "Warning" };
    return { level: "critical", label: "Critical" };
  }

  /* ------------------------------------------------------------------
     5. DOM: SENSOR CARDS (built once, updated every tick)
     ------------------------------------------------------------------ */
  const sensorGrid = document.getElementById("sensor-grid");

  function buildSensorCards() {
    Object.entries(SENSORS).forEach(([key, s]) => {
      const card = document.createElement("article");
      card.className = "sensor-card";
      card.id = `sensor-${key}`;
      card.innerHTML = `
        <div class="sensor-card__top">
          <span class="sensor-card__label"><span class="sensor-card__icon">${s.icon}</span>${s.label}</span>
          <span class="sensor-card__status" data-role="status">Nominal</span>
        </div>
        <div class="sensor-card__value-row">
          <span class="sensor-card__value" data-role="value">--</span>
          <span class="sensor-card__unit">${s.unit}</span>
        </div>
        <div class="sensor-card__foot">
          <span class="sensor-card__trend flat" data-role="trend">→ steady</span>
          <svg class="sparkline" width="90" height="30" viewBox="0 0 90 30" data-role="spark">
            <path class="fill" fill="${s.color}"></path>
            <path class="line" stroke="${s.color}"></path>
          </svg>
        </div>
      `;
      sensorGrid.appendChild(card);
    });
  }

  function buildSparklinePaths(values, width = 90, height = 30) {
    if (values.length < 2) return { line: "", fill: "" };
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const stepX = width / (values.length - 1);

    const points = values.map((v, i) => {
      const x = i * stepX;
      const y = height - ((v - min) / span) * (height - 4) - 2;
      return [x, y];
    });

    const line = points.map((p, i) => (i === 0 ? `M${p[0]},${p[1]}` : `L${p[0]},${p[1]}`)).join(" ");
    const fill = `${line} L${width},${height} L0,${height} Z`;
    return { line, fill };
  }

  function updateSensorCards(reading) {
    Object.entries(SENSORS).forEach(([key, s]) => {
      const card = document.getElementById(`sensor-${key}`);
      if (!card) return;
      const value = reading[key];
      const hist = state.history[key];

      const statusEl = card.querySelector('[data-role="status"]');
      const valueEl = card.querySelector('[data-role="value"]');
      const trendEl = card.querySelector('[data-role="trend"]');
      const sparkEl = card.querySelector('[data-role="spark"]');

      valueEl.textContent = s.precision === 0 ? Math.round(value).toLocaleString() : value.toFixed(s.precision);

      statusEl.classList.remove("warn", "crit");
      if (s.crit(value)) { statusEl.textContent = "Critical"; statusEl.classList.add("crit"); }
      else if (s.warn(value)) { statusEl.textContent = "Warning"; statusEl.classList.add("warn"); }
      else { statusEl.textContent = "Nominal"; }

      const prev = hist[hist.length - 2];
      trendEl.classList.remove("up", "down", "flat");
      if (prev === undefined || Math.abs(value - prev) < (s.max - s.min) * 0.002) {
        trendEl.textContent = "→ steady"; trendEl.classList.add("flat");
      } else if (value > prev) {
        trendEl.textContent = "↑ rising"; trendEl.classList.add("up");
      } else {
        trendEl.textContent = "↓ falling"; trendEl.classList.add("down");
      }

      const { line, fill } = buildSparklinePaths(hist.slice(-20));
      sparkEl.querySelector(".line").setAttribute("d", line);
      sparkEl.querySelector(".fill").setAttribute("d", fill);
    });
  }

  /* ------------------------------------------------------------------
     6. DOM: KPI CARDS
     ------------------------------------------------------------------ */
  const shiRing = document.getElementById("shi-ring");
  const shiValue = document.getElementById("shi-value");
  const shiStatus = document.getElementById("shi-status");
  const RING_CIRCUMFERENCE = 2 * Math.PI * 50;

  function updateSHI(score) {
    const offset = RING_CIRCUMFERENCE * (1 - score / 100);
    shiRing.style.strokeDashoffset = offset;
    shiValue.textContent = score;

    let color = "#22C55E", label = "Healthy";
    if (score < 40) { color = "#EF4444"; label = "Poor"; }
    else if (score < 70) { color = "#F59E0B"; label = "Moderate"; }
    shiRing.style.stroke = color;
    shiStatus.textContent = label;
    shiStatus.style.color = color;
  }

  const mcsiBadge = document.getElementById("mcsi-badge");
  const mcsiDesc = document.getElementById("mcsi-desc");
  const MCSI_COPY = {
    low: "Ambient conditions are calm; minimal transpiration stress expected.",
    moderate: "Mild heat/dryness building — monitor canopy temperature.",
    high: "Elevated heat and vapor demand — plants likely under active stress.",
    critical: "Severe micro-climate stress — irrigation or shading action advised now."
  };

  function updateMCSI(mcsi) {
    mcsiBadge.textContent = mcsi.label;
    mcsiBadge.className = `badge level-${mcsi.level}`;
    mcsiDesc.textContent = MCSI_COPY[mcsi.level];
  }

  const vpdValueEl = document.getElementById("vpd-value");
  const vpdDescEl = document.getElementById("vpd-desc");
  const VPD_COPY = {
    "Ideal": "Vapor demand is well matched to healthy transpiration.",
    "Slight Stress": "Air is drawing moisture faster than ideal — watch soil supply.",
    "High Stress": "High evaporative demand — irrigation likely needed soon."
  };

  function updateVPD(vpd) {
    vpdValueEl.textContent = vpd.toFixed(2);
    const interp = interpretVPD(vpd);
    vpdDescEl.textContent = `${interp} — ${VPD_COPY[interp]}`;
  }

  const csriBadge = document.getElementById("csri-badge");
  const csriDesc = document.getElementById("csri-desc");
  const CSRI_COPY = {
    safe: "Crop stress probability is low across all monitored parameters.",
    watch: "One or more parameters drifting from optimal — keep observing.",
    warning: "Combined stress factors elevated — intervention recommended.",
    critical: "High probability of yield-impacting stress — act immediately."
  };

  function updateCSRI(csri) {
    csriBadge.textContent = csri.label;
    csriBadge.className = `badge level-${csri.level}`;
    csriDesc.textContent = CSRI_COPY[csri.level];
  }

  /* ------------------------------------------------------------------
     7. DOM: ALERTS PANEL
     ------------------------------------------------------------------ */
  const alertsList = document.getElementById("alerts-list");
  const alertsCount = document.getElementById("alerts-count");

  function computeAlerts(r) {
    const alerts = [];

    if (SENSORS.soilPh.crit(r.soilPh) || SENSORS.soilPh.warn(r.soilPh)) {
      alerts.push({ level: SENSORS.soilPh.crit(r.soilPh) ? "crit" : "warn", text: "Soil pH drifting outside optimal range." });
    } else {
      alerts.push({ level: "ok", text: "Soil pH within optimal range." });
    }

    const moistHist = state.history.soilMoisture;
    const moistTrendDown = moistHist.length >= 4 &&
      moistHist[moistHist.length - 1] < moistHist[moistHist.length - 4] - 1.2;
    if (SENSORS.soilMoisture.crit(r.soilMoisture)) {
      alerts.push({ level: "crit", text: "Soil moisture critically low — irrigation required." });
    } else if (moistTrendDown || SENSORS.soilMoisture.warn(r.soilMoisture)) {
      alerts.push({ level: "warn", text: "Soil moisture decreasing — monitor irrigation schedule." });
    }

    if (SENSORS.airTemp.crit(r.airTemp)) {
      alerts.push({ level: "crit", text: "Air temperature critically high — heat stress likely." });
    } else if (SENSORS.airTemp.warn(r.airTemp)) {
      alerts.push({ level: "warn", text: "High air temperature detected." });
    }

    if (SENSORS.humidity.crit(r.humidity)) {
      alerts.push({ level: "crit", text: "Relative humidity critically low." });
    } else if (SENSORS.humidity.warn(r.humidity) && r.humidity < 50) {
      alerts.push({ level: "warn", text: "Relative humidity trending low." });
    }

    if (SENSORS.light.crit(r.light)) {
      alerts.push({ level: "warn", text: "Light intensity unusually high — check for sensor exposure." });
    }

    const anyIssue = alerts.some((a) => a.level !== "ok");
    if (!anyIssue) alerts.push({ level: "ok", text: "All sensors functioning normally." });

    return alerts;
  }

  function renderAlerts(alerts) {
    alertsList.innerHTML = "";
    alerts.forEach((a) => {
      const li = document.createElement("li");
      li.className = `alert-item alert-item--${a.level}`;
      const icon = a.level === "ok" ? "&#10003;" : a.level === "warn" ? "&#9888;" : "&#10071;";
      li.innerHTML = `<span class="alert-item__icon">${icon}</span><span class="alert-item__text">${a.text}</span>`;
      alertsList.appendChild(li);
    });
    const activeCount = alerts.filter((a) => a.level !== "ok").length;
    alertsCount.textContent = `${activeCount} active`;
  }

  /* ------------------------------------------------------------------
     8. DOM: AI RECOMMENDATION PANEL (rule-based)
     ------------------------------------------------------------------ */
  const recoIcon = document.getElementById("reco-icon");
  const recoTitle = document.getElementById("reco-title");
  const recoBody = document.getElementById("reco-body");

  function computeRecommendation(r, shi, mcsi, vpd, csri) {
    if (SENSORS.soilMoisture.crit(r.soilMoisture) || r.soilMoisture < 38) {
      return { icon: "💧", title: "Increase irrigation", body: `Soil moisture is at ${r.soilMoisture.toFixed(1)}% — below the healthy range for most crops. Schedule irrigation within the next cycle.` };
    }
    if (csri.level === "critical" || csri.level === "warning") {
      return { icon: "⚠️", title: "Monitor crop stress closely", body: `Combined stress indicators (VPD ${vpd.toFixed(2)} kPa, ${mcsi.label.toLowerCase()} micro-climate stress) suggest yield risk — consider shading or supplemental irrigation.` };
    }
    if (SENSORS.soilPh.warn(r.soilPh)) {
      return { icon: "🧪", title: "Monitor pH levels", body: `Soil pH reads ${r.soilPh.toFixed(2)}, drifting from the 6.2–7.0 optimum. Consider amendments if the trend continues.` };
    }
    if (r.humidity >= 55 && r.humidity <= 85) {
      return { icon: "🌾", title: "Humidity is sufficient", body: `Relative humidity at ${Math.round(r.humidity)}% supports normal transpiration — no action needed.` };
    }
    if (shi >= 70 && r.soilMoisture >= 55 && r.soilMoisture <= 75) {
      return { icon: "🌾", title: "Ideal conditions for rice cultivation", body: `Soil health index is ${shi}/100 with favorable moisture — conditions currently suit water-intensive crops.` };
    }
    return { icon: "✅", title: "Crop stress probability is low", body: `All monitored parameters are within acceptable range. Soil Health Index: ${shi}/100.` };
  }

  function updateRecommendation(reco) {
    recoIcon.textContent = reco.icon;
    recoTitle.textContent = reco.title;
    recoBody.textContent = reco.body;
  }


  /* ------------------------------------------------------------------
     AI YIELD PREDICTION — LOCAL PYTHON MODEL
     The browser sends the exact feature vector expected by the uploaded
     rice_yield_rf.joblib pipeline to the local Flask API.
     ------------------------------------------------------------------ */
  const AI_API_URL = "/api/predict";

  const aiFields = {
    district: document.getElementById("ai-district"),
    season: document.getElementById("ai-season"),
    area: document.getElementById("ai-area"),
    nitrogen: document.getElementById("ai-nitrogen"),
    phosphorus: document.getElementById("ai-phosphorus"),
    potassium: document.getElementById("ai-potassium"),
    ph: document.getElementById("ai-ph")
  };

  const aiPredictBtn = document.getElementById("ai-predict-btn");
  const aiYieldValue = document.getElementById("ai-yield-value");
  const aiResultStatus = document.getElementById("ai-result-status");
  const aiPredictMessage = document.getElementById("ai-predict-message");
  const aiModelStatus = document.getElementById("ai-model-status");

  function numberFrom(el) {
    const n = Number(el.value);
    return Number.isFinite(n) ? n : null;
  }

  function collectAIFeatures() {
    return {
      district: aiFields.district.value,
      season: aiFields.season.value,
      area: numberFrom(aiFields.area),
      nitrogen: numberFrom(aiFields.nitrogen),
      phosphorus: numberFrom(aiFields.phosphorus),
      potassium: numberFrom(aiFields.potassium),
      ph: numberFrom(aiFields.ph)
    };
  }

  function validateAIFeatures(features) {
    return Object.entries(features).every(([key, value]) => {
      if (key === "district" || key === "season") return Boolean(value);
      return Number.isFinite(value);
    });
  }

  async function runAIPrediction() {
    const features = collectAIFeatures();

    if (!validateAIFeatures(features)) {
      aiResultStatus.textContent = "Enter valid values for all model inputs.";
      aiPredictMessage.textContent = "Prediction not submitted.";
      return;
    }

    aiPredictBtn.disabled = true;
    aiPredictBtn.textContent = "Running...";
    aiResultStatus.textContent = "Executing local Random Forest...";
    aiPredictMessage.textContent = "Sending the model feature vector to the Python API.";

    try {
      const response = await fetch(AI_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(features)
      });

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error || "Prediction request failed.");
      }

      aiYieldValue.textContent = Number(result.predicted_yield).toFixed(3);
      aiResultStatus.textContent = "Prediction completed successfully";
      aiPredictMessage.textContent =
        `Local inference completed at ${new Date().toLocaleTimeString()}.`;
      aiModelStatus.textContent = "MODEL ONLINE";
      aiModelStatus.classList.add("online");
    } catch (error) {
      aiResultStatus.textContent = "Model unavailable";
      aiPredictMessage.textContent =
        error.message.includes("Failed to fetch")
          ? "Start app.py in VS Code, then refresh the dashboard."
          : error.message;
      aiModelStatus.textContent = "MODEL OFFLINE";
      aiModelStatus.classList.remove("online");
    } finally {
      aiPredictBtn.disabled = false;
      aiPredictBtn.textContent = "Run AI Prediction";
    }
  }

  if (aiPredictBtn) {
    aiPredictBtn.addEventListener("click", runAIPrediction);
  }

  /* ------------------------------------------------------------------
     9. DOM: NODE STATUS
     ------------------------------------------------------------------ */
  const nodeGrid = document.getElementById("node-grid");

  function buildNodeCards() {
    NODES.forEach((n) => {
      const card = document.createElement("div");
      card.className = "node-card";
      card.id = `node-${n.id}`;
      card.innerHTML = `
        <div class="node-card__name">
          <strong>${n.name}</strong>
          <span>${n.detail}</span>
        </div>
        <span class="node-indicator" data-role="indicator"></span>
      `;
      nodeGrid.appendChild(card);
    });
  }

  function renderNodeStatus() {
    NODES.forEach((n) => {
      const el = document.querySelector(`#node-${n.id} [data-role="indicator"]`);
      if (!el) return;
      el.classList.toggle("offline", !state.nodeStatus[n.id]);
    });
  }

  /* ------------------------------------------------------------------
     10. DOM: HISTORICAL TABLE
     ------------------------------------------------------------------ */
  const historyBody = document.getElementById("history-body");

  function pushTableRow(reading, timestamp) {
    state.tableRows.push({ ...reading, timestamp });
    if (state.tableRows.length > TABLE_ROWS) state.tableRows.shift();
  }

  function renderTable() {
    historyBody.innerHTML = "";
    // newest first
    [...state.tableRows].reverse().forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${row.timestamp}</td>
        <td>${row.soilMoisture.toFixed(1)}</td>
        <td>${row.soilTemp.toFixed(1)}</td>
        <td>${row.soilPh.toFixed(2)}</td>
        <td>${row.airTemp.toFixed(1)}</td>
        <td>${Math.round(row.humidity)}</td>
        <td>${Math.round(row.light).toLocaleString()}</td>
      `;
      historyBody.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------------
     11. CHARTS (Chart.js)
     ------------------------------------------------------------------ */
  const chartDefaults = {
    type: "line",
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      interaction: { intersect: false, mode: "index" },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#64748B", maxTicksLimit: 6 }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { ticks: { color: "#64748B" }, grid: { color: "rgba(148,163,184,0.08)" } }
      }
    }
  };

  function makeLineChart(canvasId, label, color) {
    const ctx = document.getElementById(canvasId).getContext("2d");
    const gradient = ctx.createLinearGradient(0, 0, 0, 220);
    gradient.addColorStop(0, `${color}55`);
    gradient.addColorStop(1, `${color}00`);

    return new Chart(ctx, {
      ...chartDefaults,
      data: {
        labels: [],
        datasets: [{
          label,
          data: [],
          borderColor: color,
          backgroundColor: gradient,
          fill: true,
          tension: 0.35,
          pointRadius: 0,
          borderWidth: 2
        }]
      }
    });
  }

  const charts = {
    soilMoisture: makeLineChart("chart-moisture", "Soil Moisture (%)", "#22C55E"),
    airTemp: makeLineChart("chart-airtemp", "Air Temperature (°C)", "#EF4444"),
    humidity: makeLineChart("chart-humidity", "Humidity (%)", "#38BDF8"),
    light: makeLineChart("chart-light", "Light (lux)", "#F59E0B")
  };

  function updateCharts(timeLabel) {
    Object.entries(charts).forEach(([key, chart]) => {
      chart.data.labels = state.timestamps;
      chart.data.datasets[0].data = state.history[key];
      chart.update("none");
    });
  }

  /* ------------------------------------------------------------------
     12. CLOCK
     ------------------------------------------------------------------ */
  const clockEl = document.getElementById("live-clock");
  const dateEl = document.getElementById("live-date");

  function updateClock() {
    const now = new Date();
    clockEl.textContent = now.toLocaleTimeString([], { hour12: false });
    dateEl.textContent = now.toLocaleDateString([], { year: "numeric", month: "short", day: "2-digit" });
  }

  /* ------------------------------------------------------------------
     13. MAIN INGEST PIPELINE
     Every reading — simulated today, live tomorrow — flows through here.
     ------------------------------------------------------------------ */
  function ingest(reading) {
    const now = new Date();
    const timeLabel = now.toLocaleTimeString([], { hour12: false });

    // update rolling history buffers
    Object.keys(SENSORS).forEach((key) => {
      state.history[key].push(reading[key]);
      if (state.history[key].length > HISTORY_LENGTH) state.history[key].shift();
    });
    state.timestamps.push(timeLabel);
    if (state.timestamps.length > HISTORY_LENGTH) state.timestamps.shift();

    state.current = reading;
    pushTableRow(reading, timeLabel);

    // derived indices
    const shi = computeSHI(reading);
    const mcsi = computeMCSI(reading);
    const vpd = computeVPD(reading);
    const csri = computeCSRI(shi, mcsi, vpd);

    // render
    updateSensorCards(reading);
    updateSHI(shi);
    updateMCSI(mcsi);
    updateVPD(vpd);
    updateCSRI(csri);
    renderAlerts(computeAlerts(reading));
    updateRecommendation(computeRecommendation(reading, shi, mcsi, vpd, csri));
    renderTable();
    updateCharts(timeLabel);
  }

  /* ------------------------------------------------------------------
     14. INIT + TICK LOOP
     ------------------------------------------------------------------ */
  function init() {
    buildSensorCards();
    buildNodeCards();
    renderNodeStatus();
    updateClock();
    ingest(state.current); // first paint with seed values

    setInterval(updateClock, 1000);

    // Live readings from the existing Raspberry Pi sensor gateway (port 5000).
    // Keep the AI prediction API separate on port 5001.
    const gatewayBase = `${window.location.protocol}//${window.location.hostname}:5000`;

    async function pollLiveSensors() {
      try {
        const response = await fetch(`${gatewayBase}/api/latest`, { cache: "no-store" });
        if (!response.ok) throw new Error(`Gateway returned HTTP ${response.status}`);
        const data = await response.json();

        // The gateway currently provides these verified fields. Other sensor
        // fields remain null if they are not yet emitted by the ESP32.
        const reading = {
          soilMoisture: data.soilMoisture ?? null,
          soilTemp: data.soilTemp ?? null,
          soilPh: data.soilPh ?? null,
          airTemp: data.airTemp ?? null,
          humidity: data.humidity ?? null,
          light: data.light ?? null,
          pressure: data.pressure ?? null,
          timestamp: data.timestamp ?? new Date().toISOString(),
          connected: Boolean(data.connected)
        };
        ingest(reading);
      } catch (error) {
        console.warn("Live sensor gateway unavailable:", error.message);
      }
    }

    pollLiveSensors();
    setInterval(pollLiveSensors, TICK_MS);
  }

  document.addEventListener("DOMContentLoaded", init);

  /* ==========================================================================
     FUTURE EXPANSION NOTE
     --------------------------------------------------------------------
     To move from simulation to live hardware, replace the setInterval call
     in init() with one of:

       // Flask REST polling:
       setInterval(async () => {
         const res = await fetch('/api/latest-reading');
         ingest(await res.json());
       }, TICK_MS);

       // WebSocket push:
       const socket = new WebSocket('ws://<raspberry-pi-ip>:8765');
       socket.onmessage = (event) => ingest(JSON.parse(event.data));

       // MQTT over WebSockets (e.g. via mqtt.js):
       client.on('message', (topic, payload) => ingest(JSON.parse(payload)));

     As long as the object passed into ingest() has the same six keys used
     in SENSORS (soilMoisture, soilTemp, soilPh, airTemp, humidity, light),
     no other code in this file needs to change.
     ========================================================================== */
})();

const API_BASE = window.location.origin;
const charts = new Map();
let modelInformation = null;
let currentAnalysis = null;
let mapInstance = null;
let mapLayers = [];
let historyRequestId = 0;

const $ = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const percentFormat = new Intl.NumberFormat(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 2 });

async function apiRequest(path, options = {}) {
    let response;
    try {
        response = await fetch(`${API_BASE}${path}`, {
            ...options,
            headers: { Accept: "application/json", ...(options.headers || {}) }
        });
    } catch {
        throw new Error("Cannot reach the ADS-B service. Confirm the Flask app is running and try again.");
    }

    let body;
    try {
        body = await response.json();
    } catch {
        throw new Error("The server returned an unreadable response.");
    }
    if (!response.ok || body.status !== "success") {
        const apiError = body.error || {};
        const details = apiError.details && typeof apiError.details === "object"
            ? Object.entries(apiError.details).map(([key, value]) => `${key}: ${Array.isArray(value) ? value.join(", ") : value}`).join("; ")
            : "";
        throw new Error([apiError.message || `Request failed (${response.status})`, details].filter(Boolean).join(". "));
    }
    return body.data;
}

function setBusy(button, busy, label) {
    button.disabled = busy;
    button.classList.toggle("is-loading", busy);
    const labelElement = button.querySelector(".button-label");
    if (labelElement && label) labelElement.textContent = busy ? "Loading…" : label;
}

function showError(element, message) {
    element.textContent = message;
    element.hidden = false;
}

function clearError(element) {
    element.textContent = "";
    element.hidden = true;
}

function formatNumber(value, digits = 0) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
    return new Intl.NumberFormat(undefined, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
    }).format(Number(value));
}

function formatTimestamp(value, options = {}) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return new Intl.DateTimeFormat(undefined, {
        year: "numeric", month: "short", day: "2-digit",
        hour: "2-digit", minute: "2-digit", second: "2-digit",
        hour12: false, ...options
    }).format(date);
}

function setStatus(element, online) {
    element.classList.toggle("is-online", online);
    element.classList.toggle("is-offline", !online);
}

function setModelStatus(online, model) {
    setStatus($("rail-model-light"), online);
    setStatus($("api-light"), online);
    $("rail-model-name").textContent = online ? (model?.algorithm || "Model ready") : "Model unavailable";
    $("rail-model-detail").textContent = online ? "Saved artifacts loaded" : "Check Flask service";
    $("api-status").textContent = online ? "Backend connected" : "Backend unavailable";
}

function setMetric(id, value) {
    $(id).textContent = value;
}

function renderDashboardSummary(summary) {
    setMetric("metric-observations", numberFormat.format(summary.total_observations));
    setMetric("metric-aircraft", numberFormat.format(summary.unique_aircraft));
    setMetric("metric-normal", numberFormat.format(summary.normal_observations));
    setMetric("metric-anomalies", numberFormat.format(summary.anomalous_observations));
    setMetric("metric-rate", `${percentFormat.format(summary.anomaly_percentage)}%`);
    $("metric-observations-note").textContent = summary.ground_truth_labels_available
        ? "Labelled observations"
        : "Unsupervised model output";

    const period = summary.dataset_period || {};
    $("dataset-period").textContent = period.start && period.end
        ? `${formatTimestamp(period.start, { second: undefined })} – ${formatTimestamp(period.end, { second: undefined })}`
        : "Dataset period unavailable";
    $("recent-meta").textContent = period.label || "Historical dataset";
    renderRecent(summary.recent_suspicious_observations || []);
}

function appendCell(row, value, className = "") {
    const cell = document.createElement("td");
    if (className) cell.className = className;
    cell.textContent = value;
    row.append(cell);
    return cell;
}

function createAircraftButton(aircraftId) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "id-action";
    button.textContent = aircraftId;
    button.setAttribute("aria-label", `Open historical analysis for aircraft ${aircraftId}`);
    button.addEventListener("click", () => openAircraftHistory(aircraftId));
    return button;
}

function renderRecent(items) {
    const body = $("recent-body");
    body.replaceChildren();
    if (!items.length) {
        const row = body.insertRow();
        appendCell(row, "No anomalous observations are present in the dataset summary.", "table-empty").colSpan = 6;
        return;
    }
    items.forEach((item) => {
        const row = body.insertRow();
        const idCell = row.insertCell();
        idCell.append(createAircraftButton(item.aircraft_id));
        appendCell(row, formatTimestamp(item.timestamp));
        appendCell(row, `${formatNumber(item.altitude_ft)} ft`);
        appendCell(row, `${formatNumber(item.ground_speed_kts, 1)} kt`);
        appendCell(row, formatNumber(item.anomaly_score, 5), "score-cell");
        const actionCell = row.insertCell();
        const action = document.createElement("button");
        action.type = "button";
        action.className = "quiet-button table-action";
        action.textContent = "History";
        action.addEventListener("click", () => openAircraftHistory(item.aircraft_id));
        actionCell.append(action);
    });
}

async function loadDashboard() {
    const refresh = $("refresh-dashboard");
    refresh.disabled = true;
    clearError($("dashboard-error"));
    const [modelResult, healthResult, patternsResult] = await Promise.allSettled([
        apiRequest("/api/model"),
        apiRequest("/health"),
        apiRequest("/api/patterns")
    ]);

    if (modelResult.status === "fulfilled") {
        modelInformation = modelResult.value;
        renderDashboardSummary(modelInformation.dashboard_summary || {});
        setModelStatus(true, modelInformation);
        $("model-footer").textContent = `${modelInformation.algorithm} · dataset ${modelInformation.dataset?.version || "version unavailable"}`;
    } else {
        setModelStatus(false, null);
        showError($("dashboard-error"), modelResult.reason.message);
    }

    if (patternsResult.status === "fulfilled") {
        renderPatterns(patternsResult.value);
    } else {
        $("patterns-content").textContent = "Pattern discovery is unavailable.";
    }

    if (healthResult.status === "fulfilled") {
        const data = healthResult.value;
        if (!data.model_loaded || !data.historical_dataset_loaded) {
            setModelStatus(false, modelInformation);
            showError($("dashboard-error"), "The backend is running, but its model or historical dataset is not ready.");
        }
    } else if (modelResult.status === "fulfilled") {
        $("api-status").textContent = "Health check unavailable";
    }
    refresh.disabled = false;
}

function switchMode(mode) {
    const isManual = mode === "manual";
    $("manual-panel").hidden = !isManual;
    $("history-panel").hidden = isManual;
    $("tab-manual").classList.toggle("is-selected", isManual);
    $("tab-history").classList.toggle("is-selected", !isManual);
    $("tab-manual").setAttribute("aria-selected", String(isManual));
    $("tab-history").setAttribute("aria-selected", String(!isManual));
    if (!isManual && mapInstance) window.setTimeout(() => mapInstance.invalidateSize(), 50);
}

function getManualPayload(form) {
    const formData = new FormData(form);
    const payload = { aircraft_id: String(formData.get("aircraft_id")).trim() };
    ["altitude_ft", "ground_speed_kts", "heading_deg", "latitude", "longitude", "range_nm", "bearing_deg"].forEach((name) => {
        const value = formData.get(name);
        payload[name] = value === "" ? null : Number(value);
    });
    return payload;
}

function friendlyFeatureName(name) {
    const names = {
        heading_sin: "Heading · sine",
        heading_cos: "Heading · cosine",
        bearing_sin: "Bearing · sine",
        bearing_cos: "Bearing · cosine",
        log_time_delta_seconds: "Time since prior observation",
        altitude_change_ft: "Altitude change",
        vertical_rate_fpm: "Vertical rate",
        speed_change_kts: "Speed change",
        heading_change_deg: "Circular heading change",
        track_speed_kts: "Geographic track speed",
        ground_speed_discrepancy_kts: "Track / ground-speed difference",
        altitude_is_gnss: "GNSS altitude source",
        data_age_sec: "Data age"
    };
    return names[name] || name.replaceAll("_", " ");
}

function renderManualResult(data, payload) {
    $("manual-empty").hidden = true;
    const content = $("manual-result-content");
    content.replaceChildren();
    content.hidden = false;
    const finalPrediction = data.decision.final_prediction;
    const anomalous = finalPrediction === "ANOMALY";
    const unknown = finalPrediction === "UNKNOWN";

    const header = document.createElement("div");
    header.className = "result-header";
    const classification = document.createElement("div");
    classification.className = "result-classification";
    const dot = document.createElement("span");
    dot.className = `result-dot${anomalous ? " anomaly" : unknown ? " unknown" : ""}`;
    dot.setAttribute("aria-hidden", "true");
    const title = document.createElement("h3");
    title.textContent = finalPrediction;
    classification.append(dot, title);
    const aircraft = document.createElement("span");
    aircraft.className = "result-aircraft";
    aircraft.textContent = `ID ${data.aircraft_id}`;
    header.append(classification, aircraft);
    content.append(header);

    const decisionSummary = document.createElement("p");
    decisionSummary.className = `result-decision ${finalPrediction.toLowerCase()}`;
    decisionSummary.textContent = `${data.decision.severity.toUpperCase()} · ${data.decision.explanation}`;
    content.append(decisionSummary);

    const scores = document.createElement("div");
    scores.className = "score-block";
    const scoreItems = [
        ["ANOMALY SCORE · HIGHER = MORE UNUSUAL", data.scores.anomaly_score],
        ["DECISION SCORE · THRESHOLD 0", data.scores.decision_score]
    ];
    scoreItems.forEach(([label, value]) => {
        const item = document.createElement("div");
        item.className = "score-item";
        const labelElement = document.createElement("span");
        labelElement.textContent = label;
        const valueElement = document.createElement("strong");
        valueElement.textContent = formatNumber(value, 6);
        item.append(labelElement, valueElement);
        scores.append(item);
    });
    content.append(scores);

    const detectionSection = document.createElement("section");
    detectionSection.className = "result-section";
    const detectionTitle = document.createElement("h4");
    detectionTitle.textContent = "DETECTION RESULTS";
    const detectionList = document.createElement("ul");
    detectionList.className = "detection-list";
    [
        ["Isolation Forest", data.isolation_forest.prediction],
        ["Physical thresholds", data.threshold_validation.threshold_violation
            ? `${data.threshold_validation.violations.length} violation(s)`
            : "No violations"],
        ["Severity", data.decision.severity]
    ].forEach(([label, value]) => {
        const item = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = label;
        const result = document.createElement("strong");
        result.textContent = value;
        item.append(name, result);
        detectionList.append(item);
    });
    detectionSection.append(detectionTitle, detectionList);
    if (data.threshold_validation.violations.length) {
        const violations = document.createElement("ul");
        violations.className = "violation-list";
        data.threshold_validation.violations.forEach((violation) => {
            const item = document.createElement("li");
            item.textContent = `${friendlyFeatureName(violation.feature)}: ${formatNumber(violation.actual_value, 2)} ${violation.threshold.unit}; configured ${JSON.stringify(violation.threshold)} — ${violation.reason}`;
            item.classList.add(violation.severity);
            violations.append(item);
        });
        detectionSection.append(violations);
    }
    content.append(detectionSection);

    const measurementSection = document.createElement("section");
    measurementSection.className = "result-section";
    const measurementTitle = document.createElement("h4");
    measurementTitle.textContent = "SUBMITTED MEASUREMENTS";
    const measurementList = document.createElement("ul");
    measurementList.className = "measurement-list";
    const units = { altitude_ft: "ft", ground_speed_kts: "kt", heading_deg: "°", latitude: "°", longitude: "°", range_nm: "nm", bearing_deg: "°" };
    Object.entries(units).forEach(([name, unit]) => {
        const item = document.createElement("li");
        const key = document.createElement("span");
        key.textContent = friendlyFeatureName(name);
        const value = document.createElement("strong");
        value.textContent = `${formatNumber(payload[name], 2)} ${unit}`;
        item.append(key, value);
        measurementList.append(item);
    });
    measurementSection.append(measurementTitle, measurementList);
    content.append(measurementSection);

    const explanation = document.createElement("section");
    explanation.className = "result-section";
    const explanationTitle = document.createElement("h4");
    explanationTitle.textContent = "LOCAL MODEL SENSITIVITY";
    const explanationList = document.createElement("ul");
    explanationList.className = "explanation-list";
    (data.explanation.top_features || []).forEach((feature) => {
        const item = document.createElement("li");
        const label = document.createElement("span");
        label.textContent = friendlyFeatureName(feature.feature);
        const value = document.createElement("strong");
        const delta = Number(feature.anomaly_score_delta);
        value.textContent = `${delta >= 0 ? "+" : ""}${formatNumber(delta, 5)} vs median`;
        value.title = feature.direction;
        item.append(label, value);
        explanationList.append(item);
    });
    explanation.append(explanationTitle, explanationList);
    content.append(explanation);

    const context = document.createElement("p");
    context.className = `result-context${data.context.data_quality_flags.length ? "" : " is-clear"}`;
    const flags = [];
    if (data.model_input.missing_measurements.length) {
        flags.push(`Insufficient measurements: ${data.model_input.missing_measurements.join(", ")}.`);
    }
    if (data.threshold_validation.threshold_violation) {
        flags.push("Configured threshold findings are listed above.");
    }
    if (data.context.data_quality_flags.length) {
        flags.push(`Data-quality review: ${data.context.data_quality_flags.join(", ")}.`);
    }
    if (!flags.length) flags.push("No additional data-quality flags for the submitted values.");
    context.textContent = `${flags.join(" ")} ${data.prediction.scope} ${data.context.potentially_unusual_flight_behavior}.`;
    content.append(context);
}

async function submitManual(event) {
    event.preventDefault();
    const form = $("manual-form");
    const error = $("manual-error");
    clearError(error);
    if (!form.checkValidity()) {
        form.reportValidity();
        return;
    }
    const payload = getManualPayload(form);
    const button = $("manual-submit");
    setBusy(button, true, "Analyze observation");
    try {
        const result = await apiRequest("/api/predict/manual", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        renderManualResult(result, payload);
    } catch (requestError) {
        showError(error, requestError.message);
    } finally {
        setBusy(button, false, "Analyze observation");
    }
}

function resetManual() {
    clearError($("manual-error"));
    $("manual-empty").hidden = false;
    $("manual-result-content").replaceChildren();
    $("manual-result-content").hidden = true;
}

function setHistoryBusy(busy) {
    setBusy($("history-submit"), busy, "Load history");
}

async function openAircraftHistory(aircraftId) {
    switchMode("history");
    $("history-aircraft-id").value = String(aircraftId);
    await loadHistory(String(aircraftId));
    $("analysis").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function submitHistory(event) {
    event.preventDefault();
    if (!$("history-form").checkValidity()) {
        $("history-form").reportValidity();
        return;
    }
    await loadHistory($("history-aircraft-id").value.trim());
}

async function loadHistory(aircraftId) {
    const error = $("history-error");
    clearError(error);
    const requestId = ++historyRequestId;
    setHistoryBusy(true);
    try {
        const encodedId = encodeURIComponent(aircraftId);
        const [history, analysis] = await Promise.all([
            apiRequest(`/api/aircraft/${encodedId}/history`),
            apiRequest(`/api/aircraft/${encodedId}/analysis`)
        ]);
        if (requestId !== historyRequestId) return;
        currentAnalysis = analysis;
        renderHistory(history, analysis);
    } catch (requestError) {
        if (requestId === historyRequestId) {
            $("history-content").hidden = true;
            showError(error, requestError.message);
        }
    } finally {
        if (requestId === historyRequestId) setHistoryBusy(false);
    }
}

function renderHistory(history, analysis) {
    $("history-content").hidden = false;
    $("history-aircraft-title").textContent = `Aircraft ${history.aircraft_id}`;
    const observations = analysis.observations || history.observations || [];
    const anomalyCount = analysis.anomaly_frequency.anomalous_observations;
    const normalCount = observations.filter((item) => item.prediction === "Normal").length;
    const unknownCount = observations.filter((item) => item.prediction === "Unknown").length;
    $("history-total").textContent = numberFormat.format(history.observation_count);
    $("history-anomalies").textContent = numberFormat.format(anomalyCount);
    $("history-normal").textContent = numberFormat.format(normalCount);
    $("history-unknown").textContent = numberFormat.format(unknownCount);
    $("history-rate").textContent = `${percentFormat.format(analysis.anomaly_frequency.rate * 100)}%`;
    $("history-assessment").textContent = analysis.historical_assessment.summary;
    const dates = observations.map((item) => item.timestamp).filter(Boolean).sort();
    $("history-date-range").textContent = dates.length
        ? `${formatTimestamp(dates[0], { second: undefined })} – ${formatTimestamp(dates[dates.length - 1], { second: undefined })}`
        : "No timestamps";
    currentAnalysis = analysis;
    renderFingerprint(analysis.behavior_fingerprint);
    renderPriority(analysis.monitoring_priority);
    renderCharts(observations, analysis);
    renderMap(observations);
    renderSuspicious(analysis.most_suspicious_observations || []);
    renderObservationTable();
}

function destroyChart(name) {
    const chart = charts.get(name);
    if (chart) chart.destroy();
    charts.delete(name);
}

function chartUnavailable(canvasId, name) {
    const canvas = $(canvasId);
    if (!canvas || typeof Chart !== "undefined") return;
    const message = document.createElement("p");
    message.className = "chart-fallback";
    message.textContent = "Chart library unavailable. Observation records remain available below.";
    canvas.replaceWith(message);
}

function renderCharts(observations, analysis) {
    if (typeof Chart === "undefined") {
        ["distribution-chart", "altitude-chart", "speed-chart", "heading-chart", "timeline-chart"].forEach((id) => chartUnavailable(id));
        return;
    }
    const colors = getComputedStyle(document.documentElement);
    const cyan = colors.getPropertyValue("--cyan").trim();
    const blue = colors.getPropertyValue("--blue").trim();
    const red = colors.getPropertyValue("--red").trim();
    const green = colors.getPropertyValue("--green").trim();
    const amber = colors.getPropertyValue("--amber").trim();
    const dim = colors.getPropertyValue("--dim").trim();
    const grid = "rgba(143, 164, 177, .12)";
    const sorted = [...observations].sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
    const labels = sorted.map((item) => formatTimestamp(item.timestamp));
    const pointColors = sorted.map((item) => item.is_anomaly ? red : item.prediction === "Unknown" ? amber : cyan);
    const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 250 },
        plugins: {
            legend: { display: false },
            tooltip: { backgroundColor: "#101923", borderColor: "#3a4d5b", borderWidth: 1, titleColor: "#e7edf1", bodyColor: "#cbd5da" }
        },
        scales: {
            x: { ticks: { color: dim, maxTicksLimit: 7, maxRotation: 0, autoSkip: true, font: { size: 9 } }, grid: { display: false }, border: { color: grid } },
            y: { ticks: { color: dim, maxTicksLimit: 5, font: { size: 9 } }, grid: { color: grid }, border: { display: false } }
        }
    };

    destroyChart("distribution");
    charts.set("distribution", new Chart($("distribution-chart"), {
        type: "doughnut",
        data: { labels: ["Normal", "Anomalous", "Unknown"], datasets: [{ data: [observations.filter((item) => item.prediction === "Normal").length, analysis.anomaly_frequency.anomalous_observations, observations.filter((item) => item.prediction === "Unknown").length], backgroundColor: [green, red, amber], borderColor: ["#17232e", "#17232e", "#17232e"], borderWidth: 3, hoverOffset: 4 }] },
        options: { responsive: true, maintainAspectRatio: false, cutout: "72%", plugins: { legend: { display: true, position: "right", labels: { color: "#b3c0c8", boxWidth: 8, boxHeight: 8, padding: 18, font: { size: 10 } } }, tooltip: commonOptions.plugins.tooltip } }
    }));

    const lineChart = (name, canvasId, label, values, color, unit) => {
        destroyChart(name);
        charts.set(name, new Chart($(canvasId), {
            type: "line",
            data: { labels, datasets: [{ label, data: values, borderColor: color, backgroundColor: `${color}22`, borderWidth: 1.5, pointRadius: 2, pointHoverRadius: 4, pointBackgroundColor: pointColors, pointBorderWidth: 0, tension: 0.18, spanGaps: false, fill: false }] },
            options: {
                ...commonOptions,
                plugins: { ...commonOptions.plugins, tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (context) => `${formatNumber(context.parsed.y, 2)} ${unit}` } } },
                scales: { ...commonOptions.scales, y: { ...commonOptions.scales.y, title: { display: true, text: unit, color: dim, font: { size: 9, weight: "normal" } } } }
            }
        }));
    };

    lineChart("altitude", "altitude-chart", "Altitude", sorted.map((item) => item.features.altitude_ft), blue, "ft");
    lineChart("speed", "speed-chart", "Ground speed", sorted.map((item) => item.features.ground_speed_kts), cyan, "kt");

    const headingDeltas = sorted.map((item, index) => {
        if (index === 0) return null;
        const previous = Number(sorted[index - 1].features.heading_deg);
        const current = Number(item.features.heading_deg);
        if (!Number.isFinite(previous) || !Number.isFinite(current)) return null;
        return ((current - previous + 540) % 360) - 180;
    });
    lineChart("heading", "heading-chart", "Circular heading change", headingDeltas, "#c1a977", "deg");

    destroyChart("timeline");
    const timelinePoints = sorted.map((item) => ({ x: new Date(item.timestamp).getTime(), y: item.scores.anomaly_score, anomaly: item.is_anomaly, prediction: item.prediction }));
    charts.set("timeline", new Chart($("timeline-chart"), {
        type: "scatter",
        data: { datasets: [{ data: timelinePoints, showLine: true, borderColor: "#628596", borderWidth: 1, pointRadius: 3, pointHoverRadius: 5,         pointBackgroundColor: timelinePoints.map((point) => point.anomaly ? red : point.prediction === "Unknown" ? amber : cyan), pointBorderWidth: 0 }] },
        options: {
            ...commonOptions,
            parsing: false,
            scales: {
                ...commonOptions.scales,
                x: { ...commonOptions.scales.x, type: "linear", ticks: { ...commonOptions.scales.x.ticks, callback: (value) => formatTimestamp(Number(value), { year: undefined, second: undefined }) } },
                y: { ...commonOptions.scales.y, title: { display: true, text: "Anomaly score", color: dim, font: { size: 9, weight: "normal" } } }
            },
            plugins: { ...commonOptions.plugins, tooltip: { ...commonOptions.plugins.tooltip, callbacks: { title: (items) => formatTimestamp(items[0]?.parsed.x), label: (context) => `Score ${formatNumber(context.parsed.y, 5)}${context.raw.anomaly ? " · model flagged" : ""}` } } }
        }
    }));
}

function renderMap(observations) {
    const caption = $("map-caption");
    const points = observations.filter((item) => Number.isFinite(Number(item.features.latitude)) && Number.isFinite(Number(item.features.longitude)));
    if (typeof L === "undefined") {
        caption.textContent = "Map library unavailable. Coordinates remain in the observation records.";
        return;
    }
    if (!mapInstance) {
        mapInstance = L.map("history-map", { scrollWheelZoom: false, zoomControl: true });
        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
            maxZoom: 18,
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        }).addTo(mapInstance);
    }
    mapLayers.forEach((layer) => mapInstance.removeLayer(layer));
    mapLayers = [];
    if (!points.length) {
        caption.textContent = "No valid geographic coordinates are available for this aircraft.";
        return;
    }
    const latLngs = points.map((item) => [Number(item.features.latitude), Number(item.features.longitude)]);
    const track = L.polyline(latLngs, { color: "#6fc5cf", weight: 2, opacity: .8 }).addTo(mapInstance);
    mapLayers.push(track);
    points.forEach((item) => {
        const marker = L.circleMarker([Number(item.features.latitude), Number(item.features.longitude)], {
            radius: item.is_anomaly ? 6 : 4,
            color: item.is_anomaly ? "#e47d77" : item.prediction === "Unknown" ? "#e4b96c" : "#79b9d1",
            weight: 1,
            fillColor: item.is_anomaly ? "#e47d77" : item.prediction === "Unknown" ? "#e4b96c" : "#79b9d1",
            fillOpacity: .85
        }).bindPopup(`${formatTimestamp(item.timestamp)}<br>${item.prediction} · score ${formatNumber(item.scores.anomaly_score, 5)}`);
        marker.addTo(mapInstance);
        mapLayers.push(marker);
    });
    mapInstance.fitBounds(track.getBounds(), { padding: [20, 20], maxZoom: 12 });
    window.setTimeout(() => mapInstance.invalidateSize(), 50);
    caption.textContent = `${numberFormat.format(points.length)} timestamped positions · red points are model-flagged observations.`;
}

function renderSuspicious(items) {
    const container = $("suspicious-list");
    container.replaceChildren();
    if (!items.length) {
        const empty = document.createElement("p");
        empty.className = "suspicious-empty";
        empty.textContent = "No observations available for score ranking.";
        container.append(empty);
        return;
    }
    items.forEach((item) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "suspicious-item suspicious-button";
        card.dataset.observationId = String(item.observation_id);
        const time = document.createElement("time");
        time.dateTime = item.timestamp || "";
        time.textContent = formatTimestamp(item.timestamp);
        const score = document.createElement("strong");
        score.textContent = formatNumber(item.scores.anomaly_score, 5);
        const label = document.createElement("span");
        label.textContent = `${item.prediction} · altitude ${formatNumber(item.features.altitude_ft)} ft`;
        card.append(time, score, label);
        card.addEventListener("click", () => {
            $("observation-filter").value = "all";
            $("observation-sort").value = "score";
            renderObservationTable();
            const row = document.querySelector(`[data-observation-row="${Number(item.observation_id)}"]`);
            row?.scrollIntoView({ behavior: "smooth", block: "center" });
        });
        container.append(card);
    });
}

function renderObservationTable() {
    if (!currentAnalysis) return;
    const filter = $("observation-filter").value;
    const sort = $("observation-sort").value;
    let observations = [...currentAnalysis.observations];
    if (filter === "anomaly") observations = observations.filter((item) => item.is_anomaly);
    if (filter === "normal") observations = observations.filter((item) => item.prediction === "Normal");
    if (filter === "unknown") observations = observations.filter((item) => item.prediction === "Unknown");
    if (sort === "newest") observations.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
    if (sort === "oldest") observations.sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
    if (sort === "score") observations.sort((a, b) => b.scores.anomaly_score - a.scores.anomaly_score);

    const body = $("observation-body");
    body.replaceChildren();
    if (!observations.length) {
        const row = body.insertRow();
        appendCell(row, "No observations match this filter.", "table-empty").colSpan = 10;
        return;
    }
    observations.forEach((item) => {
        const row = body.insertRow();
        row.dataset.observationRow = String(item.observation_id);
        appendCell(row, formatTimestamp(item.timestamp));
        const statusCell = row.insertCell();
        const status = document.createElement("span");
        status.className = `status-badge${item.is_anomaly ? " anomaly" : item.prediction === "Unknown" ? " unknown" : ""}`;
        status.textContent = item.prediction;
        statusCell.append(status);
        const isolationForestCell = row.insertCell();
        const isolationForestStatus = document.createElement("span");
        isolationForestStatus.className = `status-badge${item.isolation_forest.is_anomaly ? " anomaly" : ""}`;
        isolationForestStatus.textContent = item.isolation_forest.prediction;
        isolationForestCell.append(isolationForestStatus);
        const violations = item.threshold_validation.violations || [];
        const thresholdCell = appendCell(
            row,
            violations.length ? `${violations.length} violation(s)` : "Clear",
            violations.some((violation) => violation.severity === "critical") ? "quality-count" : ""
        );
        thresholdCell.title = violations.map((violation) => `${violation.feature}: ${violation.reason}`).join("; ");
        appendCell(row, item.decision.severity);
        appendCell(row, `${formatNumber(item.features.altitude_ft)} ft`);
        appendCell(row, `${formatNumber(item.features.ground_speed_kts, 1)} kt`);
        appendCell(row, `${formatNumber(item.features.heading_deg, 1)}°`);
        appendCell(row, formatNumber(item.scores.anomaly_score, 5), item.is_anomaly ? "score-cell" : "");
        const flags = item.data_quality_flags || [];
        appendCell(row, flags.length ? `${flags.length} flag${flags.length === 1 ? "" : "s"}` : "—", flags.length ? "quality-count" : "").title = flags.join(", ");
    });
}

function renderPatterns(data) {
    const container = $("patterns-content");
    container.replaceChildren();
    const cards = [
        ["Frequently anomalous movement", (data.frequently_anomalous_features || []).slice(0, 5).map((item) => `${friendlyFeatureName(item.feature)}: ${formatNumber(item.count)} (${percentFormat.format(item.share_of_anomalies * 100)}%)`).join(" · ") || "No supporting features"],
        ["Repeated unusual aircraft", (data.repeated_unusual_aircraft || []).slice(0, 5).map((item) => `${item.aircraft_id}: ${item.anomalous_observation_count}`).join(" · ") || "No aircraft met the repeat threshold"],
        ["Time pattern", (data.time_patterns || []).sort((a, b) => b.anomalous_observations - a.anomalous_observations).slice(0, 5).map((item) => `${String(item.hour_utc).padStart(2, "0")}:00 UTC · ${item.anomalous_observations}`).join(" · ") || "No timestamp pattern"],
        ["Geographic clusters", (data.geographic_clusters || []).slice(0, 5).map((item) => `${formatNumber(item.latitude_bucket, 1)}, ${formatNumber(item.longitude_bucket, 1)} · ${item.anomalous_observations}`).join(" · ") || "No cluster met the minimum count"]
    ];
    cards.forEach(([title, detail]) => {
        const card = document.createElement("article");
        card.className = "pattern-card";
        const heading = document.createElement("h3");
        heading.textContent = title;
        const text = document.createElement("p");
        text.textContent = detail;
        card.append(heading, text);
        container.append(card);
    });
}

function renderFingerprint(data) {
    const container = $("fingerprint-content");
    container.replaceChildren();
    if (!data) return;
    const altitude = data.typical_altitude_range || {};
    const speed = data.typical_speed_range || {};
    const latest = data.latest_vs_overall_training_distribution || {};
    const individual = data.latest_vs_individual_profile || {};
    const items = [
        ["Typical altitude", `${formatNumber(altitude.q25)}–${formatNumber(altitude.q75)} ft`],
        ["Typical speed", `${formatNumber(speed.q25, 1)}–${formatNumber(speed.q75, 1)} kt`],
        ["Typical heading", `${formatNumber(data.typical_heading_deg, 1)}° · span ${formatNumber(data.heading_span_deg, 1)}°`],
        ["Latest vs training", `Altitude percentile ${formatNumber(latest.altitude_ft?.training_percentile, 1)}; speed percentile ${formatNumber(latest.ground_speed_kts?.training_percentile, 1)}`],
        ["Latest vs aircraft", individual.available ? `Altitude robust z ${formatNumber(individual.altitude_robust_z, 2)}; speed robust z ${formatNumber(individual.speed_robust_z, 2)}` : individual.reason]
    ];
    items.forEach(([label, value]) => {
        const row = document.createElement("div");
        row.className = "advanced-row";
        const key = document.createElement("span");
        key.textContent = label;
        const strong = document.createElement("strong");
        strong.textContent = value;
        row.append(key, strong);
        container.append(row);
    });
}

function renderPriority(data) {
    const container = $("priority-content");
    container.replaceChildren();
    if (!data) return;
    const badge = document.createElement("div");
    badge.className = `priority-badge priority-${String(data.label).toLowerCase()}`;
    badge.innerHTML = `<strong>${formatNumber(data.priority_index_0_100, 1)}</strong><span>${data.label} review priority</span>`;
    container.append(badge);
    const components = data.components || {};
    Object.entries(components).forEach(([key, value]) => {
        const row = document.createElement("div");
        row.className = "advanced-row";
        const label = document.createElement("span");
        label.textContent = key.replaceAll("_", " ");
        const strong = document.createElement("strong");
        strong.textContent = formatNumber(value, 1);
        row.append(label, strong);
        container.append(row);
    });
    const scope = document.createElement("p");
    scope.className = "advanced-disclaimer";
    scope.textContent = data.scope;
    container.append(scope);
}

async function downloadAircraftReport() {
    if (!currentAnalysis) return;
    const id = encodeURIComponent(currentAnalysis.aircraft_id);
    try {
        const report = await apiRequest(`/api/aircraft/${id}/report`);
        const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `${currentAnalysis.aircraft_id}_behavior_report.json`;
        link.click();
        URL.revokeObjectURL(url);
    } catch (error) {
        showError($("history-error"), error.message);
    }
}

function exportAircraftCsv() {
    if (!currentAnalysis) return;
    const link = document.createElement("a");
    link.href = `${API_BASE}/api/aircraft/${encodeURIComponent(currentAnalysis.aircraft_id)}/export.csv`;
    link.click();
}

function bindEvents() {
    document.querySelectorAll(".mode-tab").forEach((tab) => tab.addEventListener("click", () => switchMode(tab.dataset.mode)));
    document.querySelectorAll(".rail-link").forEach((link) => link.addEventListener("click", () => {
        document.querySelectorAll(".rail-link").forEach((item) => item.classList.remove("is-active"));
        link.classList.add("is-active");
        if (link.hash === "#analysis") switchMode("manual");
    }));
    $("manual-form").addEventListener("submit", submitManual);
    $("manual-form").addEventListener("reset", () => window.setTimeout(resetManual, 0));
    $("history-form").addEventListener("submit", submitHistory);
    $("observation-filter").addEventListener("change", renderObservationTable);
    $("observation-sort").addEventListener("change", renderObservationTable);
    $("refresh-dashboard").addEventListener("click", loadDashboard);
    $("export-aircraft-csv").addEventListener("click", exportAircraftCsv);
    $("download-aircraft-report").addEventListener("click", downloadAircraftReport);
}

bindEvents();
loadDashboard();
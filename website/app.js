(function () {
  "use strict";
  var ENDPOINT = "/dashboard.json";
  var DATASET_MANIFEST_URL = "/datasets/inventory.json";
  var BENCHMARK_STORAGE_BASE = "https://pub-c982d552b8044578b4a79e653700ec73.r2.dev/";
  var BENCHMARK_COMPETITIONS = ["main", "main2", "main3", "main4", "mini1", "mini2", "mini3", "mini4", "mix01", "mix02", "mix03", "mix04", "mix05", "mix06", "mix07", "mix08", "mix09", "mix10"];
  var MODEL_STORAGE_BASE = "https://pub-0821d4e196224864af220294345fd141.r2.dev/";
  var POLL_MS = 15000;
  var DATASET_POLL_MS = 60000;
  var BENCHMARK_POLL_MS = 60000;
  var lastPayload = null;
  var mainQueueFailed = false;
  var livePayload = null;
  var livePolling = false;
  var liveFailed = false;
  var benchmarkView = null;
  var benchmarkHistoryVisible = false;
  var benchmarkHistoryCompetitions = new Set();
  var benchmarkSortKey = "timestamp";
  var benchmarkSortDirection = "descending";
  var benchmarkSources = new Map();
  var benchmarkLoading = false;
  var historyShowErrors = false;
  var historyCompetition = "current";
  var historyExpandedDetails = new Set(new URLSearchParams(location.search).getAll("evaluation"));
  var numberFormats = new Map();
  var dateFormat = new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  var shortDateFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "2-digit" });
  var pendingJson = new Map();
  var sharedRenderFrame = null;
  var historyRenderTimer = null;
  var smoothingCache = new Map();
  var mainPolling = false;
  var kingsOnly = false;
  var smoothMode = localStorage.getItem("smoothMode") || "lowess";
  if (smoothMode !== "lowess" && smoothMode !== "normal") smoothMode = "lowess";
  function el(id) { return document.getElementById(id); }
  function text(id, value) { el(id).textContent = value == null || value === "" ? "--" : String(value); }
  function finite(value) { if (value == null || value === "") return null; var n = Number(value); return Number.isFinite(n) ? n : null; }
  function number(value, digits) { var n = finite(value); if (n == null) return "--"; digits = digits || 0; if (!numberFormats.has(digits)) numberFormats.set(digits, new Intl.NumberFormat(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })); return numberFormats.get(digits).format(n); }
  function metric(value, digits) { var n = finite(value); return n == null ? "--" : n.toFixed(digits == null ? 6 : digits); }
  function percent(value) { var n = finite(value); return n == null ? "--" : (n * 100).toFixed(1) + "%"; }
  function usd(value) { var n = finite(value); return n == null ? "--" : "$" + n.toFixed(2); }
  function short(value, head, tail) { var s = String(value || ""); head = head || 9; tail = tail || 5; return s.length > head + tail + 1 ? s.slice(0, head) + "…" + s.slice(-tail) : (s || "--"); }
  function date(value) { if (!value) return "--"; var d = new Date(value); return Number.isNaN(d.getTime()) ? "--" : dateFormat.format(d); }
  function shortDate(value) { if (!value) return "--"; var d = new Date(value); return Number.isNaN(d.getTime()) ? "--" : shortDateFormat.format(d); }
  function age(value) { if (!value) return "--"; var seconds = Math.max(0, Math.floor((Date.now() - new Date(value).getTime()) / 1000)); if (seconds < 60) return seconds + "S AGO"; if (seconds < 3600) return Math.floor(seconds / 60) + "M AGO"; if (seconds < 86400) return Math.floor(seconds / 3600) + "H AGO"; return Math.floor(seconds / 86400) + "D AGO"; }
  function identity(row) { if (!row) return "--"; if (row.model_identity === "hidden_until_promotion") return TeutonicDashboardV1.HIDDEN; return row.challenger_repo || row.model_repo || (row.model_digest ? "SHA256 " + short(row.model_digest, 10, 4) : "PUBLIC MODEL"); }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function cell(row, value, className, title) { var td = document.createElement("td"); td.textContent = value == null ? "--" : value; if (className) td.className = className; if (title) td.title = title; row.appendChild(td); return td; }
  function hotkeyLink(hotkey, head, tail) { var value = String(hotkey || ""), href = TeutonicDashboardV1.taoMarketCapHotkeyUrl(value), node = document.createElement(href ? "a" : "span"); node.textContent = short(value, head, tail); node.title = value ? "Open " + value + " on Tao Market Cap" : ""; if (href) { node.href = href; node.target = "_blank"; node.rel = "noopener"; } return node; }
  function hotkeyCell(row, hotkey) { var td = cell(row, "", "mono", hotkey); td.appendChild(hotkeyLink(hotkey, 4, 4)); return td; }
  function coldkeyLink(coldkey, head, tail) {
    var value = String(coldkey || ""), href = TeutonicDashboardV1.taoMarketCapColdkeyUrl(value), node = document.createElement(href ? "a" : "span");
    node.textContent = short(value, head, tail); node.title = value ? "Open " + value + " on Tao Market Cap" : "";
    if (href) { node.href = href; node.target = "_blank"; node.rel = "noopener"; }
    return node;
  }
  function coldkeyCell(row, coldkey) { var td = cell(row, "", "mono", coldkey); td.appendChild(coldkeyLink(coldkey, 4, 4)); return td; }
  function hotkeyText(id, prefix, hotkey, head, tail) { var node = el(id); clear(node); node.title = hotkey || ""; node.appendChild(document.createTextNode(prefix)); node.appendChild(hotkeyLink(hotkey, head, tail)); }
  function emptyRow(body, columns, message) { clear(body); var row = document.createElement("tr"); var td = cell(row, message, "empty-cell"); td.colSpan = columns; body.appendChild(row); }
  function historyDetailKey(item, index) { return String(item.challenge_id || item.upload_id || item.timestamp || "evaluation-" + index); }
  function historySourceScores(item, byCategory) {
    var view = byCategory ? TeutonicDashboardV1.categoryScoresPresentation(item) : TeutonicDashboardV1.sourceScoresPresentation(item);
    if (!byCategory && !view.count) return null;
    var section = document.createElement("section"), heading = document.createElement("h3"), wrap = document.createElement("div"), table = document.createElement("table"), head = document.createElement("thead"), headRow = document.createElement("tr"), body = document.createElement("tbody");
    var unit = TeutonicDashboardV1.lossUnit(item), channel = TeutonicDashboardV1.miniChannel(item);
    var hasReference = channel ? channel === 1 || channel === 4 : unit === "bits/byte" && item.policy_version !== "main4-raw-bpb";
    var showWins = byCategory && (channel === 3 || channel === 4);
    section.className = "history-source-scores"; section.dataset.breakdown = byCategory ? "category" : "dataset"; heading.textContent = (byCategory ? "LOSS BY CATEGORY · " : "LOSS BY DATASET · ") + view.count + " · " + unit; section.appendChild(heading);
    if (!view.count) { var empty = document.createElement("p"); empty.className = "history-shards-empty"; empty.textContent = item.category_scores_pending ? "CATEGORY LOSS IS BEING PREPARED" : "CATEGORY LOSS UNAVAILABLE FOR THIS EVALUATION"; section.appendChild(empty); return section; }
    wrap.className = "history-source-score-wrap"; table.className = "history-source-score-table";
    var headers = [byCategory ? "CATEGORY" : "DATASET", "KING LOSS", "CHALL LOSS"];
    if (hasReference) headers.push("HORIZON LOSS", "DEFICIT REDUCTION");
    if (!hasReference || channel === 4) headers.push(channel ? "RAW Δ" : "Δ");
    if (showWins) headers.push("CHALL WINS", "WIN RATE");
    headers.push(byCategory ? "DOCUMENTS" : "N");
    headers.forEach(function (label) {
      var th = document.createElement("th"); th.textContent = label;
      if (label.endsWith("Δ")) th.title = "King loss minus challenger loss";
      if (label === "DEFICIT REDUCTION") th.title = "Byte-weighted reduction in loss above Horizon";
      headRow.appendChild(th);
    });
    head.appendChild(headRow); table.appendChild(head);
    view.rows.forEach(function (score) {
      var row = document.createElement("tr");
      function deltaCell(delta) {
        cell(row, delta == null ? "--" : (delta > 0 ? "+" : "") + delta.toFixed(5), "mono history-source-delta " + (delta > 0 ? "positive" : delta < 0 ? "negative" : "neutral"));
      }
      cell(row, score.source, "history-source-name");
      cell(row, metric(score.kingLoss, 5), "mono");
      cell(row, metric(score.challengerLoss, 5), "mono");
      if (hasReference) cell(row, metric(score.referenceLoss, 5), "mono");
      deltaCell(score.muHat);
      if (channel === 4) deltaCell(score.rawDelta);
      if (showWins) {
        cell(row, number(score.documentWins), "mono");
        cell(row, score.nSequences && score.documentWins != null ? percent(score.documentWins / score.nSequences) : "--", "mono");
      }
      cell(row, number(score.nSequences), "mono"); body.appendChild(row);
    });
    table.appendChild(body); wrap.appendChild(table); section.appendChild(wrap); return section;
  }
  function historyShardRow(item, index, detailKey) {
    var view = TeutonicDashboardV1.shardPresentation(item), uploadFailure = TeutonicDashboardV1.uploadFailurePresentation(item), run = TeutonicDashboardV1.evaluationHistoryMetricsPresentation(item), decision = TeutonicDashboardV1.decisionPresentation(item), row = document.createElement("tr"), td = cell(row, "", "history-shards-cell"), panel = document.createElement("div"), reason = document.createElement("div"), reasonLabel = document.createElement("strong"), reasonCopy = document.createElement("div"), reasonSummary = document.createElement("p"), reasonDetail = document.createElement("span"), detailType = uploadFailure ? "Upload failure" : "Evaluation";
    row.className = "history-shards-row"; row.id = "history-shards-" + detailKey.replace(/[^a-zA-Z0-9_-]/g, "") + "-" + index; row.hidden = !historyExpandedDetails.has(detailKey); row.setAttribute("role", "region"); row.setAttribute("aria-label", detailType + " details for " + (item.challenge_id || item.upload_id || index + 1)); td.colSpan = 11; panel.className = "history-shards-panel";
    reason.className = "history-decision " + decision.kind; reasonLabel.textContent = decision.label; reasonSummary.textContent = decision.summary; reasonDetail.textContent = decision.detail; reasonCopy.appendChild(reasonSummary); if (decision.detail) reasonCopy.appendChild(reasonDetail); reason.appendChild(reasonLabel); reason.appendChild(reasonCopy); panel.appendChild(reason);
    if (uploadFailure) {
      var metadata = document.createElement("dl"); metadata.className = "history-error-metadata";
      [["REGISTRATION", uploadFailure.registration], ["UPLOAD", uploadFailure.uploadId], ["UPLOAD STATE", uploadFailure.uploadState], ["FAILURE CODE", uploadFailure.failureCode]].forEach(function (entry) { var group = document.createElement("div"), label = document.createElement("dt"), value = document.createElement("dd"); label.textContent = entry[0]; value.textContent = entry[1]; group.appendChild(label); group.appendChild(value); metadata.appendChild(group); });
      panel.appendChild(metadata); td.appendChild(panel); return row;
    }
    var evaluationMetadata = document.createElement("dl"); evaluationMetadata.className = "history-error-metadata history-eval-metadata";
    [["SAMPLES", run.samples, run.samplesTitle], ["EARLY STOP", run.earlyStopLabel, "Whether evaluation stopped before all planned samples"]].forEach(function(entry) { var group = document.createElement("div"), label = document.createElement("dt"), value = document.createElement("dd"); label.textContent = entry[0]; value.textContent = entry[1]; value.title = entry[2]; group.appendChild(label); group.appendChild(value); evaluationMetadata.appendChild(group); });
    var units = document.createElement("p");
    var lossUnit = TeutonicDashboardV1.lossUnit(item);
    if (TeutonicDashboardV1.miniChannel(item)) {
      units.textContent = "Losses are in bits per byte. Positive reductions favor the challenger.";
    } else if (item.policy_version === "main4-raw-bpb") {
      units.textContent = "Improvement = king loss − challenger loss in bits/byte, weighted by document bytes.";
    } else {
      units.textContent = "Loss and reward units: " + lossUnit + (lossUnit === "bits/byte" ? " · Horizon loss: " + metric(item.avg_reference_loss, 5) + " · Reward: byte-weighted Horizon-deficit reduction" : " · Historical raw-loss reduction");
    }
    panel.appendChild(units);
    panel.appendChild(evaluationMetadata);
    var receipt = item.sample_receipt;
    if (receipt && /^\/(?:competitions\/[a-z0-9_-]+\/)?evaluations\/[a-f0-9-]+\/samples\/[a-f0-9]{64}\.jsonl\.gz$/.test(receipt.url)) {
      var verification = document.createElement("div"), link = document.createElement("a");
      verification.className = "history-shards-summary";
      var count = document.createElement("strong");
      count.textContent = "SELECTED DOCUMENTS · " + number(receipt.documents);
      count.title = Object.entries(receipt.sources).map(function (entry) { return entry[0] + ": " + number(entry[1]); }).join(" · ");
      link.className = "history-shards-download"; link.href = receipt.url; link.download = "";
      link.textContent = "VERIFY SAMPLES (.JSONL.GZ)"; link.title = "SHA-256 " + receipt.sha256;
      verification.appendChild(count); verification.appendChild(link); panel.appendChild(verification);
    }
    panel.appendChild(historySourceScores(item, true));
    var datasetScores = historySourceScores(item, false);
    if (datasetScores) panel.appendChild(datasetScores);
    if (view.count) {
      var shardSummary = document.createElement("div"); shardSummary.className = "history-shards-summary";
      var heading = document.createElement("strong"); heading.className = "history-shards-heading";
      heading.textContent = "SHARDS USED · " + number(view.count); shardSummary.appendChild(heading); panel.appendChild(shardSummary);
      var download = document.createElement("button"); download.type = "button"; download.className = "history-shards-download"; download.textContent = "DOWNLOAD SHARD LIST (.TXT)";
      download.addEventListener("click", function () {
        var evaluationId = String(item.challenge_id || item.timestamp || "evaluation-" + (index + 1));
        var lines = ["TEUTONIC — SHARDS USED", "Evaluation: " + evaluationId, "Total shards: " + view.count, ""];
        view.groups.forEach(function (group) { lines.push(group.source + " · " + group.names.length); group.names.forEach(function (name) { lines.push(name); }); lines.push(""); });
        var url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" })), link = document.createElement("a");
        link.href = url; link.download = "shards-" + evaluationId.replace(/[^a-zA-Z0-9_-]/g, "-") + ".txt";
        document.body.appendChild(link); link.click(); link.remove(); setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      });
      shardSummary.appendChild(download);
    }
    td.appendChild(panel); return row;
  }
  function makeHistoryRowExpandable(row, item, index, detailKey) {
    var details = null, detailType = item.upload_id ? "upload failure" : "evaluation", labelId = item.challenge_id || item.upload_id || "", initiallyExpanded = historyExpandedDetails.has(detailKey);
    function ensureDetails() {
      if (!details) { details = historyShardRow(item, index, detailKey); row.after(details); row.setAttribute("aria-controls", details.id); }
      details.hidden = false;
    }
    row.classList.add("history-row"); row.tabIndex = 0; row.setAttribute("aria-expanded", String(initiallyExpanded)); row.setAttribute("aria-label", (initiallyExpanded ? "Hide" : "Show") + " details for " + detailType + " " + labelId); row.title = "Click to " + (initiallyExpanded ? "hide" : "show") + " " + detailType + " details";
    if (initiallyExpanded) ensureDetails();
    function toggle(event) { if (event.type === "click" && event.target.closest("a,button")) return; if (event.type === "keydown" && event.key !== "Enter" && event.key !== " ") return; if (event.type === "keydown") event.preventDefault(); var expanded = row.getAttribute("aria-expanded") === "true"; if (expanded) historyExpandedDetails.delete(detailKey); else { historyExpandedDetails.add(detailKey); ensureDetails(); } row.setAttribute("aria-expanded", expanded ? "false" : "true"); row.setAttribute("aria-label", (expanded ? "Show" : "Hide") + " details for " + detailType + " " + labelId); row.title = expanded ? "Click to show " + detailType + " details" : "Click to hide " + detailType + " details"; if (details) details.hidden = expanded; }
    row.addEventListener("click", toggle); row.addEventListener("keydown", toggle);
  }
  function ema(values, alpha) { if (alpha >= 1 || !values.length) return values.slice(); var output = [values[0]]; for (var i = 1; i < values.length; i++) output.push(alpha * values[i] + (1 - alpha) * output[i - 1]); return output; }
  function lowess(values, strength) { var n = values.length; if (n < 3 || strength <= 0) return values.slice(); var span = Math.min(n, Math.max(3, Math.ceil(n * (.12 + strength * .58)))), output = []; for (var i = 0; i < n; i++) { var distances = []; for (var j = 0; j < n; j++) distances.push({ index: j, distance: Math.abs(j - i) }); distances.sort(function (a, b) { return a.distance - b.distance; }); var bandwidth = distances[span - 1].distance || 1, sw = 0, swx = 0, swy = 0, swxx = 0, swxy = 0; for (var k = 0; k < span; k++) { var index = distances[k].index, u = distances[k].distance / bandwidth, weight = Math.pow(1 - Math.pow(u, 3), 3), xValue = index, yValue = values[index]; sw += weight; swx += weight * xValue; swy += weight * yValue; swxx += weight * xValue * xValue; swxy += weight * xValue * yValue; } var denominator = sw * swxx - swx * swx; output.push(Math.abs(denominator) < 1e-12 || sw === 0 ? (sw ? swy / sw : values[i]) : (swy - ((sw * swxy - swx * swy) / denominator) * swx) / sw + ((sw * swxy - swx * swy) / denominator) * i); } return output; }
  function smoothSeries(values, amount) {
    if (amount <= 0) return values.slice();
    var key = smoothMode + ":" + amount + ":" + values.length + ":" + values.join(",");
    if (smoothingCache.has(key)) return smoothingCache.get(key);
    var series = smoothMode === "normal" ? ema(values, 1 / (1 + amount * 20)) : lowess(values, amount);
    if (smoothingCache.size >= 4) smoothingCache.delete(smoothingCache.keys().next().value);
    smoothingCache.set(key, series);
    return series;
  }

  function compactNumber(value) {
    var n = finite(value); if (n == null) return "--";
    var abs = Math.abs(n), units = [{ value: 1e12, suffix: "T" }, { value: 1e9, suffix: "B" }, { value: 1e6, suffix: "M" }, { value: 1e3, suffix: "K" }];
    for (var i = 0; i < units.length; i++) { if (abs >= units[i].value) { var scaled = n / units[i].value; return scaled.toFixed(Math.abs(scaled) >= 100 ? 0 : 2).replace(/\.00$/, "") + units[i].suffix; } }
    return number(n);
  }
  function datasetWeight(value) { var n = finite(value); if (n == null) return "--"; var pct = n * 100; return (Math.abs(pct - Math.round(pct)) < .05 ? String(Math.round(pct)) : pct.toFixed(1)) + "%"; }
  function smallPercent(value) { var n = finite(value); if (n == null) return "--"; if (n === 0) return "0%"; if (Math.abs(n) < .01) return n.toPrecision(2) + "%"; return (Math.abs(n) >= 10 ? n.toFixed(1) : n.toFixed(3)).replace(/0+$/, "").replace(/\.$/, "") + "%"; }
  function revision(value) { var parts = String(value || "").split(":"); return parts.length === 2 ? parts[0] + ":" + parts[1].slice(0, 16) : short(value, 16, 0); }
  function compactTimestamp(value) { if (!value) return "--"; var d = new Date(value); return Number.isNaN(d.getTime()) ? "--" : d.toISOString().replace(/:\d{2}\.\d{3}Z$/, "Z"); }
  function setLink(id, label, href) { var node = el(id); node.textContent = label || "--"; node.href = href || "#"; if (href) { node.target = "_blank"; node.rel = "noopener"; } else { node.removeAttribute("target"); node.removeAttribute("rel"); } }
  function huggingFaceUrl(repo, digest) { var base = repo ? "https://huggingface.co/" + repo : ""; var raw = String(digest || "").replace(/^hf:/, ""); return base && raw ? base + "/tree/" + raw : base; }
  function datasetCell(row, value, subtext, href) {
    var td = document.createElement("td"), main;
    if (href && !href.startsWith("s3://")) { main = document.createElement("a"); main.href = href; main.target = "_blank"; main.rel = "noopener"; main.textContent = value || "--"; td.appendChild(main); }
    else td.textContent = value || "--";
    if (subtext) { var sub = document.createElement("span"); sub.className = "dataset-sub"; sub.textContent = subtext; td.appendChild(sub); }
    row.appendChild(td);
  }
  function fetchJson(url, cacheMode) {
    if (pendingJson.has(url)) return pendingJson.get(url);
    var cacheable = /\/datasets\/manifest\.json$|\/results\.json$/.test(url);
    var request = fetch(url, { cache: cacheMode || (cacheable ? "default" : "no-cache"), credentials: "omit" }).then(function (response) {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    }).finally(function () { pendingJson.delete(url); });
    pendingJson.set(url, request);
    return request;
  }
  async function fetchFirstJson(urls, cacheMode) {
    var lastError;
    for (var i = 0; i < urls.length; i++) { try { return await fetchJson(urls[i], cacheMode); } catch (error) { lastError = error; } }
    throw lastError || new Error("no JSON endpoint available");
  }
  function benchmarkSparkline(series) {
    var namespace = "http://www.w3.org/2000/svg", svg = document.createElementNS(namespace, "svg"), points = series.points || [], W = 220, H = 50, left = 8, right = 8, top = 5, bottom = 14;
    function node(name, attributes) { var item = document.createElementNS(namespace, name); Object.keys(attributes || {}).forEach(function(key) { item.setAttribute(key, attributes[key]); }); return item; }
    svg.classList.add("bench-sparkline"); svg.setAttribute("viewBox", "0 0 " + W + " " + H); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", series.name + " score history across " + points.length + (points.length === 1 ? " reign" : " reigns"));
    svg.appendChild(node("line", { x1: left, y1: H - bottom, x2: W - right, y2: H - bottom, class: "bench-sparkline-axis" }));
    if (!points.length) { var empty = node("text", { x: W / 2, y: H / 2, class: "bench-sparkline-empty", "text-anchor": "middle" }); empty.textContent = "NO SCORES"; svg.appendChild(empty); return svg; }
    var values = points.map(function(point) { return point.score; }), min = Math.min.apply(null, values), max = Math.max.apply(null, values), spread = max - min, padding = spread ? spread * .18 : Math.max(Math.abs(max) * .05, .01); min -= padding; max += padding;
    function x(index) { return points.length === 1 ? W / 2 : left + index / (points.length - 1) * (W - left - right); }
    function y(value) { return top + (max - value) / (max - min) * (H - top - bottom); }
    if (points.length > 1) svg.appendChild(node("polyline", { points: points.map(function(point, index) { return x(index).toFixed(1) + "," + y(point.score).toFixed(1); }).join(" "), class: "bench-sparkline-line" }));
    // Leave room for each marker's outline, including when the SVG scales down.
    var spacing = points.length > 1 ? (W - left - right) / (points.length - 1) : Infinity, pointRadius = Math.min(2.7, spacing * .24);
    points.forEach(function(point, index) { var dot = node("circle", { cx: x(index).toFixed(3), cy: y(point.score).toFixed(3), r: pointRadius.toFixed(3), class: "bench-sparkline-point", "data-competition": point.competition, "data-date": point.timestamp || "" }), title = node("title"); dot.style.strokeWidth = (pointRadius * .6).toFixed(3); title.textContent = date(point.timestamp) + " · " + point.competition.toUpperCase() + " · REIGN #" + point.reignNumber + " · " + percent(point.score); dot.appendChild(title); svg.appendChild(dot); });
    var first = node("text", { x: left, y: H - 3, class: "bench-sparkline-label", "text-anchor": "start" }); first.textContent = shortDate(points[0].timestamp); svg.appendChild(first);
    if (points.length > 1) { var last = node("text", { x: W - right, y: H - 3, class: "bench-sparkline-label", "text-anchor": "end" }); last.textContent = shortDate(points[points.length - 1].timestamp); svg.appendChild(last); }
    return svg;
  }
  function createCompetitionFilter(key, controls) {
    var button = document.createElement("button");
    button.type = "button";
    button.dataset.competition = key;
    button.textContent = key.toUpperCase();
    button.setAttribute("aria-controls", controls);
    return button;
  }
  function showBenchmarkCompetition(key) {
    return !benchmarkHistoryCompetitions.size || benchmarkHistoryCompetitions.has(key);
  }
  function renderBenchmarkHistoryFilters(view) {
    var filters = el("benchmark-history-filters");
    var available = new Set(view.kings.map(function (king) { return king.competition; }));
    filters.querySelectorAll('button:not([data-competition="all"])').forEach(function (button) {
      var key = button.dataset.competition;
      if (available.has(key)) return;
      benchmarkHistoryCompetitions.delete(key);
      button.remove();
    });
    BENCHMARK_COMPETITIONS.forEach(function (key) {
      if (available.has(key) && !filters.querySelector('[data-competition="' + key + '"]')) {
        filters.appendChild(createCompetitionFilter(key, "benchmark-history-graphs benchmark-history-body"));
      }
    });
    filters.querySelectorAll("button").forEach(function (button) {
      var key = button.dataset.competition;
      button.setAttribute("aria-pressed", String(key === "all" ? !benchmarkHistoryCompetitions.size : benchmarkHistoryCompetitions.has(key)));
    });
  }
  function renderBenchmarkHistory(view) {
    var panel = el("benchmark-history"), graphs = el("benchmark-history-graphs"), toggle = el("benchmark-history-toggle");
    panel.hidden = !benchmarkHistoryVisible; toggle.textContent = benchmarkHistoryVisible ? "HIDE HISTORY" : "SHOW HISTORY"; toggle.setAttribute("aria-pressed", benchmarkHistoryVisible ? "true" : "false");
    if (!benchmarkHistoryVisible) return;
    renderBenchmarkHistoryFilters(view);
    clear(graphs);
    view.series.forEach(function (series) {
      var points = series.points.filter(function (point) { return showBenchmarkCompetition(point.competition); });
      var tile = document.createElement("article"), heading = document.createElement("div");
      var name = document.createElement("strong"), latest = document.createElement("span"), lastPoint = points[points.length - 1];
      tile.className = "bench-history-graph";
      heading.className = "bench-history-graph-head";
      name.textContent = series.name;
      latest.textContent = lastPoint ? "LATEST " + percent(lastPoint.score) : "NO SCORES";
      heading.append(name, latest);
      tile.append(heading, benchmarkSparkline({ name: series.name, points: points }));
      graphs.appendChild(tile);
    });
    renderBenchmarkHistoryRows(view);
  }
  function renderBenchmarkHistoryRows(view) {
    var body = el("benchmark-history-body");
    el("benchmark-history-head").querySelectorAll("button[data-sort]").forEach(function (button) {
      if (button.dataset.sort === benchmarkSortKey) button.parentElement.setAttribute("aria-sort", benchmarkSortDirection);
      else button.parentElement.removeAttribute("aria-sort");
    });
    var kings = view.kings.filter(function (king) { return showBenchmarkCompetition(king.competition); });
    if (!kings.length) return emptyRow(body, view.series.length + 6, "NO BENCHMARK HISTORY YET");
    var scoreIndex = view.series.findIndex(function (series) { return series.name === benchmarkSortKey; });
    var direction = benchmarkSortDirection === "ascending" ? 1 : -1;
    function sortValue(king) {
      if (scoreIndex !== -1) return king.benchmarks[scoreIndex].score;
      if (benchmarkSortKey === "timestamp") return finite(Date.parse(king.timestamp));
      return king[benchmarkSortKey];
    }
    kings.sort(function (a, b) {
      var left = sortValue(a), right = sortValue(b);
      if (left == null) return right == null ? 0 : 1;
      if (right == null) return -1;
      return direction * (typeof left === "string" ? left.localeCompare(right, undefined, { numeric: true, sensitivity: "base" }) : left - right);
    });
    var fragment = document.createDocumentFragment();
    kings.forEach(function(king) {
      var row = document.createElement("tr"), byName = {};
      row.dataset.king = king.key; row.dataset.competition = king.competition; row.dataset.date = king.timestamp || "";
      if (king.current) row.classList.add("bench-history-current");
      if (view.best && king.key === view.best.key) row.classList.add("bench-history-best");
      king.benchmarks.forEach(function(benchmark) { byName[benchmark.name] = benchmark; });
      cell(row, king.competition.toUpperCase()); cell(row, date(king.timestamp)); cell(row, "#" + king.reignNumber); cell(row, king.uid);
      var modelCell = cell(row, "", "", king.hotkey);
      if (king.detailsKey) { var link = document.createElement("a"); link.textContent = king.modelRepo; link.href = BENCHMARK_STORAGE_BASE + king.detailsKey; link.target = "_blank"; link.rel = "noopener"; modelCell.appendChild(link); }
      else modelCell.textContent = king.modelRepo;
      if (king.average == null) {
        var progress = document.createElement("span"); progress.className = "dataset-sub";
        progress.textContent = (king.status === "completed" ? "INCOMPLETE" : king.status.toUpperCase()) + " · " + king.scored + "/" + view.benchmarkCount + " SCORED";
        modelCell.appendChild(progress);
      }
      cell(row, percent(king.average), "mono bench-average", king.average == null ? king.scored + "/" + view.benchmarkCount + " SCORED · AVERAGE REQUIRES ALL BENCHMARKS" : "MEAN OF " + view.benchmarkCount + " COMPLETED BENCHMARKS");
      view.series.forEach(function(series) { var benchmark = byName[series.name]; cell(row, benchmark && benchmark.score != null ? percent(benchmark.score) : "--", "mono", benchmark ? benchmark.status.toUpperCase() : "PENDING"); });
      fragment.appendChild(row);
    });
    body.replaceChildren(fragment);
  }
  function renderBenchmarks(payload) {
    var view = TeutonicDashboardV1.benchmarkPresentation(payload), selected = view.selected, meta = el("benchmark-meta"), grid = el("benchmark-grid");
    benchmarkView = view;
    meta.textContent = view.kingCount + (view.kingCount === 1 ? " KING" : " KINGS") + " · " + view.benchmarkResultCount + " RESULTS · " + age(view.generatedAt);
    renderBenchmarkHistory(view);
    if (!selected) { text("benchmark-model", "NO KING BENCHMARK RESULTS YET"); text("benchmark-identity", "NO PUBLIC KING RESULT HAS BEEN PUBLISHED"); clear(grid); var none = document.createElement("p"); none.className = "bench-empty"; none.textContent = "WAITING FOR THE FIRST KING RESULT"; grid.appendChild(none); return; }
    text("benchmark-model", selected.modelRepo);
    var identityNode = el("benchmark-identity"), selectionLabel = selected.average == null ? "BEST AVAILABLE · AWAITING A COMPLETE KING" : "BEST AVG " + percent(selected.average);
    clear(identityNode); identityNode.appendChild(document.createTextNode(selectionLabel + " · " + selected.competition.toUpperCase() + " · REIGN #" + selected.reignNumber + " · UID " + selected.uid + " · ")); identityNode.appendChild(hotkeyLink(selected.hotkey, 12, 6)); identityNode.appendChild(document.createTextNode(" · " + selected.scored + "/" + view.benchmarkCount + " SCORED · UPDATED " + age(selected.updatedAt)));
    el("benchmark-results-link").href = selected.detailsKey ? BENCHMARK_STORAGE_BASE + selected.detailsKey : BENCHMARK_STORAGE_BASE + "king-benchmark-daily/all-kings/results.json";
    grid.dataset.king = selected.key;
    clear(grid);
    selected.benchmarks.forEach(function (benchmark) { var card = document.createElement("article"), name = document.createElement("div"), score = document.createElement("div"), status = document.createElement("div"), state = document.createElement("span"), shots = document.createElement("span"); card.className = "bench-card"; card.dataset.status = benchmark.status; name.className = "bench-name"; name.textContent = benchmark.name; score.className = "bench-score"; score.textContent = benchmark.score == null ? "--" : percent(benchmark.score); score.title = [benchmark.metric, finite(benchmark.wallTimeSeconds) == null ? "" : metric(benchmark.wallTimeSeconds, 0) + " seconds"].filter(Boolean).join(" · "); status.className = "bench-status"; state.textContent = benchmark.status.replaceAll("_", " "); shots.textContent = benchmark.fewshot + "-SHOT"; status.appendChild(state); status.appendChild(shots); card.appendChild(name); card.appendChild(score); card.appendChild(status); grid.appendChild(card); });
  }
  function loadBenchmarkJson(key) {
    return fetchFirstJson([BENCHMARK_STORAGE_BASE + key, "/benchmarks/" + key], "no-cache");
  }
  async function loadCompetitionBenchmarks(competition) {
    var previous = benchmarkSources.get(competition) || {}, prefix = competition === "main" ? "king-benchmark-daily" : "competitions/" + competition;
    var source = Object.assign({}, previous, { competition: competition, warnings: [] });
    var publications = await Promise.allSettled([loadBenchmarkJson(prefix + "/all-kings/results.json"), loadBenchmarkJson(prefix + "/all-kings/latest.json")]);
    if (publications[0].status === "fulfilled") {
      try { TeutonicDashboardV1.benchmarkPresentation(publications[0].value); source.results = publications[0].value; }
      catch (error) { source.warnings.push("HISTORY"); }
    } else source.warnings.push("HISTORY");
    if (publications[1].status === "fulfilled" && publications[1].value.schema_version === "teutonic-king-benchmark-index.v1") source.latest = publications[1].value;
    else source.warnings.push("LIVE UPDATES");
    var requests = TeutonicDashboardV1.benchmarkDetailRequests(source);
    var details = await Promise.allSettled(requests.map(function(request) { return loadBenchmarkJson(request.key); }));
    var knownDetails = new Map((previous.details || []).map(function(item) { return [item.king_id, item]; }));
    details.forEach(function(result, index) {
      var request = requests[index];
      if (result.status === "fulfilled" && result.value.model && result.value.model.king_id === request.kingId && Array.isArray(result.value.benchmarks)) knownDetails.set(request.kingId, { king_id: request.kingId, details_key: request.key, result: result.value });
      else source.warnings.push("RUNNING RESULT");
    });
    source.details = Array.from(knownDetails.values());
    benchmarkSources.set(competition, source);
  }
  async function loadBenchmarks() {
    if (benchmarkLoading) return;
    benchmarkLoading = true;
    try {
      await Promise.all(BENCHMARK_COMPETITIONS.map(loadCompetitionBenchmarks));
      var sources = Array.from(benchmarkSources.values());
      if (!sources.some(function(source) { return source.results || source.latest; })) throw new Error("no public benchmark feed is available");
      renderBenchmarks(TeutonicDashboardV1.mergeBenchmarkSources(sources));
      var warnings = sources.filter(function(source) { return source.warnings.length; }).map(function(source) { return source.competition.toUpperCase() + " " + source.warnings.join(" / "); });
      var status = el("benchmark-feed-status"); status.hidden = !warnings.length;
      status.textContent = warnings.length ? "PUBLIC UPDATES UNAVAILABLE: " + warnings.join(" · ") + ". SHOWING AVAILABLE PUBLISHED RESULTS." : "";
    }
    catch (error) { if (!benchmarkView) { text("benchmark-meta", "BENCHMARK RESULTS UNAVAILABLE"); clear(el("benchmark-grid")); var empty = document.createElement("p"); empty.className = "bench-empty"; empty.textContent = "LIVE BENCHMARK RESULTS COULD NOT BE LOADED"; el("benchmark-grid").appendChild(empty); } }
    finally { benchmarkLoading = false; }
  }
  function renderDatasetManifest(manifest) {
    var view = TeutonicDashboardV1.mainDatasetPresentation(manifest), summary = [view.rows.length + (view.rows.length === 1 ? " DATASET" : " DATASETS")];
    if (view.totalTokens) summary.push(compactNumber(view.totalTokens) + " TOKENS");
    if (view.tokenCountBasis === "original_mimo_token_count") summary.push("MIMO TOKENS · STACK-EDU AND NEMOTRON ESTIMATED");
    if (view.sequenceLength) summary.push("SEQ LEN " + number(view.sequenceLength));
    text("dataset-summary", summary.join(" · "));
    if (view.tokenizer) {
      var tokenizer = document.createElement("span"); tokenizer.className = "dataset-tokenizer"; tokenizer.textContent = "TOKENIZER: " + view.tokenizer;
      el("dataset-summary").appendChild(tokenizer);
    }
    var body = el("dataset-sources"); clear(body);
    if (!view.rows.length) return emptyRow(body, 4, "NO DATASETS IN MANIFEST");
    view.rows.forEach(function (source) {
      var tr = document.createElement("tr");
      datasetCell(tr, source.name, source.metadataLoaded ? source.tokenizationMode : "METADATA UNAVAILABLE", source.manifestUrl);
      datasetCell(tr, source.totalTokens ? compactNumber(source.totalTokens) : "--", "");
      datasetCell(tr, source.totalShards ? number(source.totalShards) : "--", "");
      datasetCell(tr, source.totalShards && source.totalTokens ? compactNumber(source.totalTokens / source.totalShards) : "--", "");
      body.appendChild(tr);
    });
  }
  async function loadDatasetManifest() {
    el("dataset-manifest-link").href = DATASET_MANIFEST_URL;
    try {
      var manifest = await fetchJson(DATASET_MANIFEST_URL);
      renderDatasetManifest(manifest);
    } catch (error) {
      text("dataset-summary", "MANIFEST UNAVAILABLE · USE THE MANIFEST LINK");
      emptyRow(el("dataset-sources"), 4, "DATASET MANIFEST COULD NOT BE LOADED");
    }
  }

  function primaryDashboard(d) {
    var next = (specialists || []).find(function (s) { return (s.key === "main2" || s.key === "main3" || s.key === "main4") && s.active !== false; });
    if (!next) return d;
    var view = next.dashboard || {};
    var king = view.king || (next.startingKing && TeutonicDashboardV1.pinnedKingPresentation(
      next.startingKing, [d].concat(specialists.map(function (s) { return s.dashboard; }))));
    return Object.assign({}, d, view, { king: king || null,
      history: view.history || [], primaryCompetition: next.key.toUpperCase() });
  }
  function renderHeader(d) {
    d = primaryDashboard(d);
    text("primary-king-label", (d.primaryCompetition || "MAIN") + " KING:");
    var chain = d.chain || {}, king = d.king || {}, market = d.market || {};
    text("tao-price", finite(market.tao_price_usd) == null ? "--" : usd(market.tao_price_usd));
    var change = finite(market.tao_change_24h), changeNode = el("tao-change");
    changeNode.textContent = change == null ? "" : (change > 0 ? "+" : "") + change.toFixed(1) + "%";
    changeNode.className = change == null ? "" : (change >= 0 ? "is-up" : "is-down");
    text("sn3-alpha", finite(market.sn3_alpha_price_tao) == null ? "--" : metric(market.sn3_alpha_price_tao, 4) + " τ");
    text("sn3-reg", finite(market.sn3_reg_burn_tao) == null ? "--" : metric(market.sn3_reg_burn_tao, 6) + " τ");

    var genesisRepo = chain.seed_repo, genesisDigest = chain.seed_digest;
    var genesisUrl = chain.seed_repo_backend === "hf" ? huggingFaceUrl(genesisRepo, genesisDigest) : "";
    setLink("genesis-link", genesisRepo, genesisUrl);
    setLink("genesis-revision", revision(genesisDigest), genesisUrl);

    var genesisKing = Number(king.reign_number) === 0 || !king.model_repo;
    var kingRepo = genesisKing ? genesisRepo : king.model_repo;
    var kingDigest = genesisKing ? genesisDigest : (king.king_digest || king.model_digest);
    var kingUrl = genesisKing ? genesisUrl : (king.model_reference ? new URL(king.model_reference + "manifest.json", MODEL_STORAGE_BASE).href : "");
    setLink("king-link", d.king ? kingRepo : "Awaiting first winner", d.king ? kingUrl : "");
    setLink("king-revision", d.king ? revision(kingDigest) : "--", d.king ? kingUrl : "");
    el("king-health").classList.toggle("is-live", !!d.king);
    text("king-reign", "REIGN " + (d.king ? "#" + number(king.reign_number) + " — " + compactTimestamp(king.crowned_at) : "--"));
    text("source-watermark", "WATERMARK " + number(d.source_watermark));
    document.title = (chain.name || "Teutonic") + " — Dashboard";
  }
  function competitionSources() {
    return [{ key: "main", dashboard: lastPayload, failed: mainQueueFailed, active: mainMixState ? mainMixState.active : true }].concat(specialists || []);
  }
  function evaluationSources() {
    return TeutonicDashboardV1.liveEvaluationSources(competitionSources(), livePayload, Date.now(), liveFailed);
  }
  async function pollLive() {
    if (livePolling) return;
    livePolling = true;
    var controller = new AbortController(), timeout = setTimeout(function () { controller.abort(); }, 8000);
    try {
      var response = await fetch("/dashboard-live.json", { cache: "no-cache", credentials: "omit", signal: controller.signal });
      if (!response.ok) throw new Error("HTTP " + response.status);
      var payload = TeutonicDashboardV1.validateLive(await response.json());
      if (Date.parse(payload.generated_at) > Date.now() + 30000) throw new Error("future live timestamp");
      if (!livePayload || payload.generation !== livePayload.generation || payload.netuid !== livePayload.netuid
          || (payload.source_watermark >= livePayload.source_watermark && Date.parse(payload.generated_at) >= Date.parse(livePayload.generated_at))) {
        livePayload = payload;
      }
      liveFailed = false;
    } catch (error) { liveFailed = true; }
    finally { clearTimeout(timeout); livePolling = false; renderSharedEvaluation(); }
  }
  function globalQueueRows() {
    var rows = [];
    evaluationSources().forEach(function (source) {
      if (source.dashboard) source.dashboard.queue.forEach(function (item) { rows.push({ competition: source.key, item: item }); });
    });
    return rows.sort(function (a, b) {
      var aPosition = finite(a.item.queue_position), bPosition = finite(b.item.queue_position);
      return (aPosition == null ? Infinity : aPosition) - (bPosition == null ? Infinity : bPosition)
        || Number(a.item.block || 0) - Number(b.item.block || 0)
        || String(a.item.submitted_at || "").localeCompare(String(b.item.submitted_at || ""))
        || String(a.item.challenge_id || a.item.hotkey || "").localeCompare(String(b.item.challenge_id || b.item.hotkey || ""));
    });
  }
  function renderEvaluation() {
    var sources = evaluationSources(), missing = [], stale = [];
    sources.forEach(function (source) { if (!source.dashboard) missing.push(source.key.toUpperCase()); else if (source.failed) stale.push(source.key.toUpperCase()); });
    var notes = [];
    if (missing.length) notes.push("WAITING FOR EVALUATION DATA: " + missing.join(", "));
    if (stale.length) notes.push("LAST KNOWN EVALUATION DATA: " + stale.join(", "));
    text("eval-data-status", notes.join(" · ")); el("eval-data-status").hidden = !notes.length;
    // Publications arrive independently; prefer the freshest active snapshot.
    var active = sources.filter(function (source) { return source.dashboard && source.dashboard.current_eval; }).sort(function (a, b) {
      return Number(a.failed) - Number(b.failed)
        || new Date(b.dashboard.updated_at || b.dashboard.generated_at || 0) - new Date(a.dashboard.updated_at || a.dashboard.generated_at || 0);
    });
    var selected = active[0], d = selected ? selected.dashboard : (sources.find(function (source) { return source.key === "main"; }) || {}).dashboard || {}, ev = d.current_eval;
    var service = d.service_status || {}, card = el("eval-card"), provisionalNode = el("eval-provisional"), coldkeyNode = el("eval-coldkey");
    var mini = selected && /^mini[1-4]$/.test(selected.key);
    if (el("eval-mini")) el("eval-mini").hidden = true;
    var tokenProgress = mini && finite(ev.percent) > 0;
    el("eval-progress").parentElement.hidden = !!mini && !tokenProgress;
    coldkeyNode.hidden = !ev;
    text("validator-phase", "VALIDATOR " + String(service.validator_phase || "--").toUpperCase());
    if (!ev) {
      var next = globalQueueRows()[0];
      card.dataset.active = "false"; provisionalNode.hidden = true;
      text("eval-title", notes.length ? "EVALUATION STATUS INCOMPLETE" : next ? "NEXT CHALLENGE QUEUED · " + next.competition.toUpperCase() : "NO ACTIVE CHALLENGE");
      el("eval-title").title = next ? next.item.hotkey || "" : "";
      if (next) hotkeyText("eval-meta", next.competition.toUpperCase() + " · NEXT HOTKEY ", next.item.hotkey, 16, 8);
      else text("eval-meta", notes.length ? "WAITING FOR ALL COMPETITION PUBLICATIONS" : "THE VALIDATOR IS READY FOR THE NEXT MODEL");
      text("eval-stage", "WAITING"); text("eval-percent", "0%"); el("eval-progress").style.width = "0%"; return;
    }
    var pct = ev.stage === "building_receipt" ? null : finite(ev.percent);
    if (pct == null && finite(ev.total) > 0) pct = finite(ev.progress) / finite(ev.total) * 100;
    pct = Math.max(0, Math.min(100, pct || 0));
    var provisional = TeutonicDashboardV1.currentEvaluationPresentation(ev);
    provisionalNode.hidden = !!mini; text("eval-mu-hat", metric(provisional.muHat)); text("eval-lcb", metric(provisional.lcb)); text("eval-delta", metric(provisional.threshold));
    text("eval-lcb-meta", provisional.available ? number(provisional.sequences) + " PAIRED · " + number(provisional.bootstraps) + " BOOTSTRAPS · UPDATES AT 10% OF PAIRED SCORING" : "WAITING FOR FIRST 10% OF PAIRED SCORING");
    card.dataset.active = "true";
    hotkeyText("eval-title", selected.key.toUpperCase() + " · HOTKEY ", ev.hotkey, 16, 8); el("eval-title").title = ev.hotkey || "";
    coldkeyNode.textContent = "COLDKEY ";
    coldkeyNode.appendChild(coldkeyLink(ev.coldkey, 16, 8));
    text("eval-meta", "UID " + ev.uid + " · MODEL SHA256 " + short(ev.model_digest, 12, 6) + " · " + number(ev.elapsed_seconds) + "S ELAPSED");
    var labels = {
      reference_scoring: ["HORIZON SCORING", " HORIZON DOCUMENTS"],
      paired_scoring: ["KING / CHALLENGER SCORING", " PAIRED DOCUMENTS"],
      building_receipt: ["BUILDING RECEIPT", " RECEIPT ROWS"]
    };
    var phase = Object.hasOwn(labels, ev.stage) ? labels[ev.stage] : [String(ev.stage || "PROCESSING").replaceAll("_", " "), ""];
    el("eval-meta").title = ev.model_digest || "";
    if (mini) {
      if (ev.mini_progress && ev.progress > 0 && el("eval-mini")) renderMiniProgress(selected.key, ev);
      // The sampler stops on scored tokens, so the document total is unknown.
      var docs = number(ev.progress) + (ev.progress === 1 ? " DOCUMENT" : " DOCUMENTS") + " SCORED";
      var tokenLabel = pct === 100 ? "100%" : pct < 0.1 ? "<0.1%" : Math.min(pct, 99.9).toFixed(1) + "%";
      text("eval-stage", ev.stage === "mini_scoring" ? "SCORING" : phase[0]);
      text("eval-percent", tokenProgress ? tokenLabel + " OF TOKEN TARGET · " + docs : docs);
      el("eval-progress").style.width = pct + "%";
      return;
    }
    text("eval-stage", phase[0]);
    text("eval-percent", pct.toFixed(0) + "% · " + number(ev.progress) + "/" + number(ev.total) + phase[1]); el("eval-progress").style.width = pct + "%";
  }
  function renderMiniProgress(key, ev) {
    var p = ev.mini_progress, docs = ev.progress, combined = key === "mini4";
    var info = ["PROVISIONAL", number(p.paired_tokens) + " / " + number(p.target_tokens) + " PAIRED TOKENS"];
    if (combined) info.push("ONE OF THREE RULES REQUIRED");
    if (key !== "mini3") {
      info.push(p.checkpoint_documents ? number(p.bootstraps) + " BOOTSTRAPS · BPB UPDATES EVERY 10%" : "FIRST BPB ESTIMATE AT 10%");
    }
    el("eval-mini").hidden = false;
    text("eval-mini-info", info.join(" · "));
    var showWins = (combined || key === "mini3") && Number.isInteger(p.wins) && Number.isInteger(p.ties);
    el("eval-wins").hidden = !showWins;
    if (showWins) {
      var rate = (100 * p.wins / docs).toFixed(2);
      text("eval-win-count", number(p.wins));
      text("eval-win-rate", (rate === "60.00" && 5 * p.wins < 3 * docs ? "<60" : rate) + "%");
      text("eval-win-meta", number(docs) + " SCORED · " + number(p.ties) + " TIED · TIES COUNT AS NON-WINS");
    }
    ["horizon", "raw"].forEach(function (rule) {
      var id = "eval-" + rule, mean = p[rule + "_mu_hat"], lcb = p[rule + "_lcb"];
      var visible = (combined || key === (rule === "horizon" ? "mini1" : "mini2"))
        && p.checkpoint_documents > 0 && Number.isFinite(mean) && Number.isFinite(lcb) && Number.isFinite(p.threshold);
      el(id).hidden = !visible;
      if (!visible) return;
      text(id + "-mean", metric(mean));
      text(id + "-lcb", metric(lcb));
      text(id + "-required", "> " + metric(p.threshold, 2));
      var eligible = rule === "horizon" ? number(p.horizon_documents) + " ELIGIBLE · " : "";
      text(id + "-meta", eligible + number(p.checkpoint_documents) + " DOCS AT CHECKPOINT");
    });
  }
  function renderSharedEvaluation() { renderQueue(); renderEvaluation(); }
  function scheduleSharedRender() {
    if (sharedRenderFrame != null) return;
    sharedRenderFrame = requestAnimationFrame(function () {
      sharedRenderFrame = null; renderSharedEvaluation(); renderReigns();
      if (historyRenderTimer != null) clearTimeout(historyRenderTimer);
      historyRenderTimer = setTimeout(renderHistory, 150);
    });
  }
  function renderQueue() {
    var sources = evaluationSources(), rows = globalQueueRows(), missing = [], stale = [];
    sources.forEach(function (source) {
      if (!source.dashboard) missing.push(source.key.toUpperCase());
      else if (source.failed) stale.push(source.key.toUpperCase());
    });
    text("queue-count", rows.length + (rows.length === 1 ? " MODEL" : " MODELS"));
    var status = [];
    if (missing.length) status.push("WAITING FOR QUEUE DATA: " + missing.join(", "));
    if (stale.length) status.push("LAST KNOWN QUEUE DATA: " + stale.join(", "));
    text("queue-status", status.length ? status.join(" · ") : "GLOBAL READY-COMMIT ORDER");
    var body = el("queue-body"); clear(body);
    if (!rows.length) return emptyRow(body, 9, missing.length || stale.length ? "QUEUE DATA INCOMPLETE" : "QUEUE EMPTY");
    rows.forEach(function (entry) {
      var item = entry.item, row = document.createElement("tr");
      cell(row, item.queue_position == null ? "--" : "#" + item.queue_position);
      cell(row, entry.competition.toUpperCase()); cell(row, item.uid);
      cell(row, item.model_digest, "mono", item.model_digest); hotkeyCell(row, item.hotkey); coldkeyCell(row, item.coldkey);
      cell(row, number(item.block)); cell(row, String(item.state || "queued").toUpperCase()); cell(row, date(item.submitted_at));
      body.appendChild(row);
    });
  }
  function renderCompetitionStatus(id, sources) {
    var notes = [], missing = [], stale = [];
    sources.forEach(function (source) {
      if (!source.dashboard) missing.push(source.key.toUpperCase());
      else if (source.failed) stale.push(source.key.toUpperCase());
    });
    if (missing.length) notes.push("WAITING FOR DATA: " + missing.join(", "));
    if (stale.length) notes.push("SHOWING LAST PUBLICATION: " + stale.join(", "));
    text(id, notes.join(" · ")); el(id).hidden = !notes.length;
  }
  function historyScoreCells(tr, item) {
    var channel = TeutonicDashboardV1.miniChannel(item), rules = item.mini_rules || {};
    if (channel === 3 || channel === 4) {
      var doc = rules.document_wins;
      var score = doc ? (100 * doc.wins / doc.documents).toFixed(3) + "% DOC WINS" : "--";
      if (channel === 4 && Object.keys(rules).length === 3) {
        score = Object.values(rules).filter(function (rule) { return rule.accepted; }).length + "/3 RULES PASSED";
      }
      cell(tr, score);
      var raw = rules.raw_bpb?.lcb, horizon = rules.horizon_deficit?.lcb;
      if (channel === 4 && Number.isFinite(raw) && Number.isFinite(horizon)) {
        cell(tr, metric(Math.max(raw, horizon)), "", "Higher of the raw BPB and Horizon deficit LCBs");
      } else {
        cell(tr, "--");
      }
      return;
    }
    cell(tr, metric(item.mu_hat) + " " + TeutonicDashboardV1.lossUnit(item));
    cell(tr, metric(item.lcb));
  }
  function renderHistory() {
    if (historyRenderTimer != null) clearTimeout(historyRenderTimer);
    historyRenderTimer = null;
    var sources = competitionSources().filter(function (source) {
      if (historyCompetition === "all") return true;
      if (historyCompetition === "current") return historyCompetitionButtons.has(source.key);
      if (historyCompetition === "retired") return source.active === false;
      return source.key === historyCompetition;
    });
    var history = [];
    sources.forEach(function (source) {
      if (source.dashboard) (source.dashboard.history || []).forEach(function (item) {
        history.push(Object.assign({}, item, { competition: source.key }));
      });
    });
    renderCompetitionStatus("history-status", sources);
    var body = el("history-body"), view = TeutonicDashboardV1.historyPresentation(history, historyShowErrors), rows = view.rows.slice().sort(function (a, b) { return new Date(b.timestamp || 0) - new Date(a.timestamp || 0); });
    var countLabel = rows.length + (rows.length === 1 ? " RESULT" : " RESULTS");
    if (!historyShowErrors && view.errorCount) countLabel += " · " + view.errorCount + (view.errorCount === 1 ? " ERROR HIDDEN" : " ERRORS HIDDEN");
    text("history-count", countLabel);
    var toggle = el("history-errors-toggle"); toggle.textContent = historyShowErrors ? "HIDE ERRORS" : "SHOW ERRORS"; toggle.setAttribute("aria-pressed", historyShowErrors ? "true" : "false");
    if (!rows.length) return emptyRow(body, 11, view.errorCount && !historyShowErrors ? "NO NON-ERROR EVALUATIONS — ERRORS HIDDEN" : "NO EVALUATIONS YET"); clear(body);
    var fragment = document.createDocumentFragment();
    rows.forEach(function (item, index) { var detailKey = item.competition + "-" + historyDetailKey(item, index), tr = document.createElement("tr"); cell(tr, item.competition.toUpperCase()); cell(tr, item.uid); cell(tr, identity(item), "", item.challenger_repo || item.challenge_id); hotkeyCell(tr, item.hotkey); coldkeyCell(tr, item.coldkey); cell(tr, TeutonicDashboardV1.verdictLabel(item.verdict), "verdict " + (item.verdict || ""), item.error_message); historyScoreCells(tr, item); cell(tr, metric(item.avg_king_loss, 4)); cell(tr, metric(item.avg_challenger_loss, 4)); var when = age(item.timestamp) + (finite(item.wall_time_s) == null ? "" : " (" + metric(item.wall_time_s, 0) + "S)"); cell(tr, when, "", date(item.timestamp)); fragment.appendChild(tr); makeHistoryRowExpandable(tr, item, index, detailKey); });
    body.appendChild(fragment);
  }
  function renderReigns() {
    var body = el("reigns-body"), rows = [], sources = competitionSources();
    var dashboards = sources.map(function (source) { return source.dashboard; });
    sources.forEach(function (source) {
      var rewardState = mainMixState && mainMixState.rewardTransition || {};
      var rewardShares = TeutonicDashboardV1.competitionRewardShares(rewardState);
      var rewardMixes = rewardShares || rewardState.mixes || {};
      if (source.active === false && !rewardMixes[source.key]) return;
      var d = source.dashboard;
      if (!d) return;
      if (source.key === "main" && !(mainMixState && mainMixState.rewardTransition)) {
        var seenHotkeys = new Set(), count = 0;
        (d.king_chain || []).slice().sort(function (a, b) { return (b.reign_number || 0) - (a.reign_number || 0); }).forEach(function (item) {
          var key = item.hotkey || "reign:" + item.reign_number;
          if (count < 2 && !seenHotkeys.has(key)) {
            seenHotkeys.add(key); count++;
            rows.push(Object.assign({}, item, { competition: source.key }));
          }
        });
      } else if (d.king) {
        rows.push(Object.assign({}, d.king, d.king_payout || {}, { competition: source.key },
          rewardShares ? { weight: rewardShares[source.key] || 0 } : {}));
      } else if (source.startingKing) {
        var rewardHotkey = (rewardState.kings || {})[source.key] ||
          (rewardState.previous && rewardState.previous.kings[source.key]);
        var pinned = TeutonicDashboardV1.pinnedKingPresentation(source.startingKing, dashboards, rewardHotkey);
        rows.push(Object.assign(pinned, { competition: source.key, pinned: true },
          rewardShares ? { weight: rewardShares[source.key] || 0 } : {}));
      } else {
        rows.push({ competition: source.key, awaitingWinner: true });
      }
    });
    renderCompetitionStatus("reigns-status", sources);
    var kingCount = rows.filter(function (item) { return !item.awaitingWinner; }).length;
    text("reign-count", kingCount + (kingCount === 1 ? " KING" : " KINGS"));
    if (!rows.length) return emptyRow(body, 11, "NO REIGNS YET"); clear(body);
    rows.forEach(function (item, index) {
      var tr = document.createElement("tr"); cell(tr, index + 1); cell(tr, item.competition.toUpperCase());
      if (item.awaitingWinner) {
        tr.className = "muted";
        ["--", "--", "--", "--", "AWAITING FIRST WINNER", "--", "--", "--", "--"].forEach(function (value) { cell(tr, value); });
        body.appendChild(tr); return;
      }
      cell(tr, item.pinned ? "PINNED" : "#" + number(item.reign_number)); cell(tr, item.uid); hotkeyCell(tr, item.hotkey); coldkeyCell(tr, item.coldkey); var modelCell = cell(tr, identity(item), "", item.model_digest); if (item.model_reference) { var link = document.createElement("a"); link.href = new URL(item.model_reference + "manifest.json", MODEL_STORAGE_BASE).href; link.target = "_blank"; link.rel = "noopener"; link.textContent = identity(item); link.title = "Open model manifest"; modelCell.textContent = ""; modelCell.appendChild(link); } cell(tr, percent(item.weight)); cell(tr, metric(item.alpha_per_hour, 3)); cell(tr, usd(item.usd_per_hour)); cell(tr, date(item.crowned_at)); body.appendChild(tr);
    });
  }
  function renderWeightStatus(d) {
    var weight = d.weight_status || {}; text("weight-state", String(weight.state || weight.latest_attempt_state || "NOT SCHEDULED").toUpperCase()); text("weight-block", number(weight.latest_finalized_block || weight.last_attempted_block)); text("weight-next", number(weight.next_due_block)); text("weight-finalized", date(weight.finalized_at));
  }
  function renderChart(d) {
    var main2 = (specialists || []).find(function (s) { return s.key === "main2"; });
    var main3 = specialists.find(function (s) { return s.key === "main3"; });
    var main4 = specialists.find(function (s) { return s.key === "main4"; });
    d = Object.assign({}, d, TeutonicDashboardV1.combinedMainHistory(d, main2 && main2.dashboard, main3 && main3.dashboard, main4 && main4.dashboard));
    var svg = el("loss-chart"), tooltip = el("dataset-change-tooltip");
    tooltip.hidden = true;
    var amount = finite(el("smooth-slider").value) || 0;
    var smoothLabel = amount > 0 ? "SMOOTH " + smoothMode.toUpperCase() + " " + amount.toFixed(2) : "SMOOTH OFF";
    text("smooth-status", smoothLabel);
    var chart = TeutonicDashboardV1.lossChartPresentation(d.history || []), points = chart.points;
    text("performance-heading", "MAIN LOSS HISTORY");
    var kingPoints = [];
    points.forEach(function (p, i) { if (p.accepted && p.publication_disposition === "winner" && p.model_identity === "public") kingPoints.push({ index: i, loss: finite(p.avg_challenger_loss) }); });
    var evaluationCount = points.length + (points.length === 1 ? " EVALUATION" : " EVALUATIONS");
    var kingCount = kingPoints.length + (kingPoints.length === 1 ? " KING" : " KINGS");
    text("chart-count", kingsOnly ? kingCount : evaluationCount);
    var empty = kingsOnly ? !kingPoints.length : !points.length;
    el("chart-empty").hidden = !empty;
    text("chart-empty", kingsOnly ? "NO CROWNED KING LOSS DATA" : "NO COMPLETED LOSS DATA");
    if (empty) { svg.innerHTML = ""; return; }

    var bounds = svg.getBoundingClientRect();
    var W = Math.max(320, Math.round(bounds.width || 1000)), H = Math.max(180, Math.round(bounds.height || 280)), left = 48, right = 8, top = 16, bottom = 42, plotBottom = H - bottom;
    var rawChallengers = kingsOnly ? [] : points.map(function (p) { return finite(p.avg_challenger_loss); });
    var rawKings = kingPoints.map(function (p) { return p.loss; });
    var challengers = smoothSeries(rawChallengers, amount);
    var kings = smoothSeries(rawKings, amount);
    var min = 0, max = chart.maximum;
    var datasetChanges = TeutonicDashboardV1.datasetChangePresentation(points, d.dataset_versions);
    var axisCount = kingsOnly ? kingPoints.length : points.length;
    var axisStart = 0, axisEnd = axisCount - 1;
    if (kingsOnly && datasetChanges.length) {
      if (datasetChanges[0].index <= kingPoints[0].index) axisStart--;
      if (datasetChanges[datasetChanges.length - 1].index > kingPoints[axisEnd].index) axisEnd++;
    }

    function x(i) { return axisStart === axisEnd ? (left + W - right) / 2 : left + (i - axisStart) / (axisEnd - axisStart) * (W - left - right); }
    function kingX(i) { return x(kingsOnly ? i : kingPoints[i].index); }
    function datasetChangeX(index) {
      var boundary = index - .5;
      if (!kingsOnly) return x(boundary);
      var next = kingPoints.findIndex(function (point) { return point.index >= index; });
      if (next === -1) next = kingPoints.length;
      var before = next === 0 ? 0 : kingPoints[next - 1].index;
      var after = next === kingPoints.length ? points.length - 1 : kingPoints[next].index;
      // Preserve the change's position within the evaluation gap between crowns.
      return x(next - 1 + (boundary - before) / (after - before));
    }
    function y(v) { var visible = Math.max(min, Math.min(max, v)); return top + (max - visible) / (max - min) * (H - top - bottom); }
    function challengerLine(series) { return series.map(function (value, i) { return x(i).toFixed(1) + "," + y(value).toFixed(1); }).join(" "); }
    function kingLine(series) { return series.map(function (value, i) { return kingX(i).toFixed(1) + "," + y(value).toFixed(1); }).join(" "); }
    var styles = getComputedStyle(document.documentElement), ink = styles.getPropertyValue("--ink").trim(), muted = styles.getPropertyValue("--muted").trim(), paper = styles.getPropertyValue("--paper").trim(), markup = "";
    var yDigits = max - min < .01 ? 4 : max - min < .1 ? 3 : 2;
    for (var tick = 0; tick <= 5; tick++) { var value = min + (max - min) * tick / 5, yy = y(value); markup += '<line x1="' + left + '" y1="' + yy + '" x2="' + (W - right) + '" y2="' + yy + '" stroke="' + muted + '" opacity=".24" stroke-dasharray="3 5"/><line x1="' + (left - 4) + '" y1="' + yy + '" x2="' + left + '" y2="' + yy + '" stroke="' + ink + '"/><text x="' + (left - 9) + '" y="' + (yy + 3) + '" fill="' + muted + '" font-family="Space Mono" font-size="9" text-anchor="end">' + value.toFixed(yDigits) + '</text>'; }
    var xTickCount = Math.min(7, axisCount), xTicks = [];
    if (xTickCount === 1) xTicks.push(0); else for (var xTick = 0; xTick < xTickCount; xTick++) { var xIndex = Math.round(xTick * (axisCount - 1) / (xTickCount - 1)); if (xTicks.indexOf(xIndex) === -1) xTicks.push(xIndex); }
    xTicks.forEach(function(index) { var xx = x(index); markup += '<line x1="' + xx + '" y1="' + top + '" x2="' + xx + '" y2="' + plotBottom + '" stroke="' + muted + '" opacity=".18" stroke-dasharray="2 6"/><line x1="' + xx + '" y1="' + plotBottom + '" x2="' + xx + '" y2="' + (plotBottom + 4) + '" stroke="' + ink + '"/><text x="' + xx + '" y="' + (plotBottom + 17) + '" fill="' + muted + '" font-family="Space Mono" font-size="9" text-anchor="middle">' + (index + 1) + '</text>'; });
    if (kingsOnly) markup += '<text x="' + ((left + W - right) / 2) + '" y="' + (plotBottom + 34) + '" fill="' + muted + '" font-family="Space Mono" font-size="9" text-anchor="middle">CORONATION ORDER</text>';
    markup += '<line x1="' + left + '" y1="' + top + '" x2="' + left + '" y2="' + plotBottom + '" stroke="' + ink + '" opacity=".8"/><line x1="' + left + '" y1="' + plotBottom + '" x2="' + (W - right) + '" y2="' + plotBottom + '" stroke="' + ink + '" opacity=".8"/>';
    if (amount > 0 && rawChallengers.length > 1) markup += '<polyline points="' + challengerLine(rawChallengers) + '" fill="none" stroke="' + muted + '" stroke-width="1" opacity=".24" stroke-dasharray="2 5"/>';
    if (amount > 0 && kingPoints.length > 1) markup += '<polyline points="' + kingLine(rawKings) + '" fill="none" stroke="' + ink + '" stroke-width="1" opacity=".2" stroke-dasharray="2 5"/>';
    if (challengers.length > 1) markup += '<polyline points="' + challengerLine(challengers) + '" fill="none" stroke="' + muted + '" stroke-width="1.5" stroke-dasharray="6 5"/>';
    if (kingPoints.length > 1) markup += '<polyline points="' + kingLine(kings) + '" fill="none" stroke="' + ink + '" stroke-width="2"/>';
    var pointRadius = TeutonicDashboardV1.graphPointRadius(axisCount, W - left - right, 0.75, 2.5), kingPointRadius = Math.min(3, pointRadius + 0.5);
    challengers.forEach(function (value, i) { markup += '<circle cx="' + x(i) + '" cy="' + y(value) + '" r="' + pointRadius.toFixed(2) + '" fill="' + paper + '" stroke="' + muted + '"/>'; });
    kings.forEach(function (value, i) { markup += '<circle cx="' + kingX(i) + '" cy="' + y(value) + '" r="' + kingPointRadius.toFixed(2) + '" fill="' + ink + '"/>'; });
    svg.setAttribute("viewBox", "0 0 " + W + " " + H); svg.innerHTML = markup;
    var namespace = "http://www.w3.org/2000/svg";
    function tooltipContent(change) {
      clear(tooltip);
      var heading = document.createElement("strong"), versions = document.createElement("span"), list = document.createElement("ul");
      heading.textContent = "DATASET CHANGED";
      versions.textContent = change.fromLabel + " [" + change.fromVersion.slice(0, 8) + "] → " + change.toLabel + " [" + change.toVersion.slice(0, 8) + "]";
      change.changes.forEach(function(description) { var item = document.createElement("li"); item.textContent = description; list.appendChild(item); });
      tooltip.appendChild(heading); tooltip.appendChild(versions); tooltip.appendChild(list);
    }
    function positionTooltip(clientX) {
      var shell = svg.parentElement, bounds = shell.getBoundingClientRect(), requested = clientX - bounds.left + 10;
      tooltip.style.top = "8px"; tooltip.style.left = "8px"; tooltip.hidden = false;
      tooltip.style.left = Math.max(8, Math.min(requested, bounds.width - tooltip.offsetWidth - 8)) + "px";
    }
    function showTooltip(change, clientX) { tooltipContent(change); positionTooltip(clientX); }
    function hideTooltip() { tooltip.hidden = true; }
    datasetChanges.forEach(function(change) {
      var marker = document.createElementNS(namespace, "g"), line = document.createElementNS(namespace, "line"), hit = document.createElementNS(namespace, "line"), flag = document.createElementNS(namespace, "rect"), label = document.createElementNS(namespace, "text"), xx = datasetChangeX(change.index), flagWidth = 68, flagX = Math.max(left, Math.min(xx - flagWidth / 2, W - right - flagWidth));
      marker.setAttribute("class", "dataset-change-marker"); marker.setAttribute("tabindex", "0"); marker.setAttribute("role", "img"); marker.setAttribute("aria-label", "Dataset changed from " + change.fromLabel + " to " + change.toLabel + ". " + change.changes.join(". "));
      [line, hit].forEach(function(node) { node.setAttribute("x1", xx); node.setAttribute("x2", xx); node.setAttribute("y1", top); node.setAttribute("y2", plotBottom); });
      line.setAttribute("class", "dataset-change-line"); line.setAttribute("stroke", muted); line.setAttribute("stroke-width", "1.5"); line.setAttribute("stroke-dasharray", "5 4");
      hit.setAttribute("class", "dataset-change-hit");
      flag.setAttribute("class", "dataset-change-flag"); flag.setAttribute("x", flagX); flag.setAttribute("y", 2); flag.setAttribute("width", flagWidth); flag.setAttribute("height", 14); flag.setAttribute("fill", paper); flag.setAttribute("stroke", muted);
      label.setAttribute("class", "dataset-change-label"); label.setAttribute("x", flagX + flagWidth / 2); label.setAttribute("y", 12); label.setAttribute("fill", muted); label.setAttribute("text-anchor", "middle"); label.textContent = "DATASET Δ";
      marker.appendChild(line); marker.appendChild(hit); marker.appendChild(flag); marker.appendChild(label); svg.appendChild(marker);
      marker.addEventListener("pointerenter", function(event) { showTooltip(change, event.clientX); });
      marker.addEventListener("pointermove", function(event) { positionTooltip(event.clientX); });
      marker.addEventListener("pointerleave", hideTooltip);
      marker.addEventListener("focus", function() { var markerBounds = marker.getBoundingClientRect(); showTooltip(change, markerBounds.left + markerBounds.width / 2); });
      marker.addEventListener("blur", hideTooltip);
    });
  }
  function render(d) { TeutonicDashboardV1.validate(d); lastPayload = d; mainQueueFailed = false; renderHeader(d); renderChart(d); scheduleSharedRender(); renderWeightStatus(d); text("last-refresh", "LAST REFRESH " + new Date().toLocaleTimeString()); el("error-banner").hidden = true; }
  async function poll() { if (mainPolling) return; mainPolling = true; try { render(await fetchJson(ENDPOINT)); } catch (error) { mainQueueFailed = true; scheduleSharedRender(); var banner = el("error-banner"); banner.textContent = "DATA REFRESH FAILED — " + error.message + (lastPayload ? " — SHOWING LAST GOOD PUBLICATION" : ""); banner.hidden = false; } finally { mainPolling = false; } }
  function setTheme(theme) { document.documentElement.dataset.theme = theme; el("theme-toggle").textContent = theme === "dark" ? "LIGHT" : "DARK"; if (lastPayload) renderChart(lastPayload); }
  var savedTheme = localStorage.getItem("dashboard-theme"); setTheme(savedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")); el("theme-toggle").addEventListener("click", function () { var next = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("dashboard-theme", next); setTheme(next); });
  var smoothSlider = el("smooth-slider"), savedSmoothing = localStorage.getItem("smoothing");
  if (savedSmoothing != null && finite(savedSmoothing) != null) smoothSlider.value = savedSmoothing;
  function updateSmoothControls() { var value = Number(smoothSlider.value); text("smooth-value", value.toFixed(2).replace(/0$/, "").replace(/\.$/, "")); el("smooth-mode-toggle").textContent = smoothMode === "normal" ? "NORMAL" : "LOWESS"; el("smooth-mode-toggle").title = smoothMode === "normal" ? "Normal EMA smoothing; click for LOWESS" : "LOWESS smoothing; click for normal EMA"; }
  updateSmoothControls();
  smoothSlider.addEventListener("input", function () { localStorage.setItem("smoothing", smoothSlider.value); updateSmoothControls(); if (lastPayload) renderChart(lastPayload); });
  el("smooth-mode-toggle").addEventListener("click", function () { smoothMode = smoothMode === "lowess" ? "normal" : "lowess"; localStorage.setItem("smoothMode", smoothMode); updateSmoothControls(); if (lastPayload) renderChart(lastPayload); });
  el("loss-chart-kings-only").addEventListener("click", function (event) {
    kingsOnly = !kingsOnly;
    event.currentTarget.setAttribute("aria-pressed", String(kingsOnly));
    el("loss-chart-challenger-legend").hidden = kingsOnly;
    el("loss-chart").setAttribute("aria-label", kingsOnly ? "Crowned king average loss in nats per token, in coronation order" : "King and challenger average loss in nats per token over completed evaluations");
    if (lastPayload) renderChart(lastPayload);
  });
  var chartTabs = Array.from(document.querySelectorAll('.history-chart-tabs [role="tab"]'));
  function selectChartTab(tab) {
    chartTabs.forEach(function (item) {
      var active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
      el(item.getAttribute('aria-controls')).hidden = !active;
    });
    if (tab.id === 'performance-heading' && lastPayload) renderChart(lastPayload);
    if (tab.id === 'horizon-history-tab') window.HorizonComparison.render();
  }
  chartTabs.forEach(function (tab, index) {
    tab.addEventListener('click', function () { selectChartTab(tab); });
    tab.addEventListener('keydown', function (event) {
      var next;
      if (event.key === 'ArrowRight') next = (index + 1) % chartTabs.length;
      else if (event.key === 'ArrowLeft') next = (index + chartTabs.length - 1) % chartTabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = chartTabs.length - 1;
      else return;
      event.preventDefault(); selectChartTab(chartTabs[next]); chartTabs[next].focus();
    });
  });
  if (window.location && window.location.hash === '#horizon-history-panel') selectChartTab(chartTabs[1]);
  el("history-errors-toggle").addEventListener("click", function () { historyShowErrors = !historyShowErrors; renderHistory(); });
  var historyFilterContainer = el("history-competition-filters");
  var historyCompetitionButtons = new Map();
  function updateHistoryFilterSelection() {
    historyFilterContainer.querySelectorAll("button").forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.competition === historyCompetition));
    });
  }
  function updateHistoryCompetitionButtons(currentCompetitions) {
    historyCompetitionButtons.forEach(function (button, key) {
      if (currentCompetitions.has(key)) return;
      historyCompetitionButtons.delete(key);
      if (historyCompetition === key) historyCompetition = "current";
      if (document.activeElement === button) historyFilterContainer.querySelector('[data-competition="current"]').focus();
      button.remove();
    });
    currentCompetitions.forEach(function (key) {
      if (historyCompetitionButtons.has(key)) return;
      var button = createCompetitionFilter(key, "history-body");
      historyCompetitionButtons.set(key, button);
      historyFilterContainer.appendChild(button);
    });
    updateHistoryFilterSelection();
  }
  historyFilterContainer.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-competition]");
    if (!button) return;
    historyCompetition = button.dataset.competition;
    updateHistoryFilterSelection();
    renderHistory();
  });
  el("benchmark-history-toggle").addEventListener("click", function () {
    benchmarkHistoryVisible = !benchmarkHistoryVisible;
    if (benchmarkView) renderBenchmarkHistory(benchmarkView);
  });
  el("benchmark-history-filters").addEventListener("click", function (event) {
    var button = event.target.closest("button[data-competition]");
    if (!button) return;
    var key = button.dataset.competition;
    if (key === "all") benchmarkHistoryCompetitions.clear();
    else if (!benchmarkHistoryCompetitions.delete(key)) benchmarkHistoryCompetitions.add(key);
    renderBenchmarkHistory(benchmarkView);
  });
  el("benchmark-history-head").addEventListener("click", function (event) {
    var button = event.target.closest("button[data-sort]");
    if (!button) return;
    var key = button.dataset.sort;
    if (key === benchmarkSortKey) {
      benchmarkSortDirection = benchmarkSortDirection === "ascending" ? "descending" : "ascending";
    } else {
      benchmarkSortKey = key;
      benchmarkSortDirection = key === "competition" || key === "modelRepo" ? "ascending" : "descending";
    }
    renderBenchmarkHistoryRows(benchmarkView);
  });
  var datasetHelp = el("competition-dataset-help"), datasetHelpButton = datasetHelp.querySelector("button"), datasetHelpTooltip = el("competition-dataset-tooltip");
  function showDatasetHelp() { datasetHelpTooltip.hidden = false; }
  datasetHelp.addEventListener("pointerenter", showDatasetHelp);
  datasetHelp.addEventListener("pointerleave", function () { if (document.activeElement !== datasetHelpButton) datasetHelpTooltip.hidden = true; });
  datasetHelpButton.addEventListener("focus", showDatasetHelp);
  datasetHelpButton.addEventListener("click", showDatasetHelp);
  datasetHelpButton.addEventListener("blur", function () { if (!datasetHelp.matches(":hover")) datasetHelpTooltip.hidden = true; });
  document.addEventListener("keydown", function (event) { if (event.key === "Escape") datasetHelpTooltip.hidden = true; });
  var chartResizeTimer = null;
  window.addEventListener("resize", function () {
    if (chartResizeTimer != null) clearTimeout(chartResizeTimer);
    chartResizeTimer = setTimeout(function () { chartResizeTimer = null; if (lastPayload) renderChart(lastPayload); }, 150);
  });
  var specialists = [];
  var mainMixState = null;
  async function loadCompetitionIndex() {
    try {
      var index = await fetchJson("/competitions.json"), currentCompetitions = new Set();
      index.competitions.forEach(function (item) {
        var key = item.competition;
        if (!/^(main|main2|main3|main4|mini[1-4]|math|code|text|mix(0[1-9]|[1-9][0-9]))$/.test(key)) return;
        var state = key === "main" ? mainMixState : specialists.find(function (s) { return s.key === key; });
        if (!state) {
          state = { key: key, prefix: key === "main" ? "/" : "/competitions/" + key + "/", dashboard: null, failed: false, polling: false, loadingDataset: false, dataset: null, datasetFailed: false, datasetRow: document.createElement("tr") };
          state.datasetRow.id = "dataset-" + key;
          if (key === "main") mainMixState = state; else specialists.push(state);
        }
        state.active = item.active !== false; state.hasKing = item.has_king;
        state.startingKing = item.starting_king;
        state.rewardTransition = item.reward_transition;
        state.documentTokens = item.document_tokens;
        renderCompetitionDataset(state);
        if (state.active) {
          currentCompetitions.add(key);
          loadSpecialistDataset(state);
        }
        if (key !== "main") pollSpecialist(state);
      });
      updateHistoryCompetitionButtons(currentCompetitions);
      currentCompetitions.forEach(window.HorizonComparison.markActiveCompetition);
      scheduleSharedRender();
    } catch (error) { text("queue-status", "Competition index unavailable; showing last publication."); }
  }
  async function pollSpecialist(state) {
    if (state.polling) return;
    state.polling = true;
    try {
      var d = await fetchJson(state.prefix + "dashboard.json");
      TeutonicDashboardV1.validate(d); state.dashboard = d; state.failed = false;
      if (state.key === "main2" || state.key === "main3" || state.key === "main4") window.HorizonComparison.updateMain2(d, state.key);
    } catch (error) { state.failed = true; }
    finally { state.polling = false; scheduleSharedRender(); if ((state.key === "main2" || state.key === "main3" || state.key === "main4") && lastPayload) { renderHeader(lastPayload); renderChart(lastPayload); } }
  }
  function renderCompetitionDataset(state) {
    if (state.active === false) { state.datasetRow.remove(); return; }
    if (!state.datasetRow.parentNode) el("competition-datasets").appendChild(state.datasetRow);
    var row = state.datasetRow, manifest = state.dataset, view = manifest ? TeutonicDashboardV1.datasetPresentation(manifest) : null;
    clear(row);
    var heading = document.createElement("th"); heading.scope = "row"; heading.textContent = state.key.toUpperCase(); row.appendChild(heading);
    if (!view || state.datasetFailed) {
      var status = document.createElement("span"); status.className = "dataset-sub";
      status.textContent = state.datasetFailed ? (view ? "REFRESH FAILED · SHOWING LAST MIX" : "CONFIGURATION UNAVAILABLE · USE THE MANIFEST LINK") : "LOADING DATASET MIX…";
      heading.appendChild(status);
    }
    var categoryCell = cell(row, "");
    if (view) {
      var details = document.createElement("details"), summary = document.createElement("summary"), list = document.createElement("ul");
      summary.textContent = view.rows.length + (view.rows.length === 1 ? " category" : " categories"); details.appendChild(summary);
      view.rows.forEach(function (source) {
        var li = document.createElement("li"), label = source.name;
        if (state.key === "main3" && (label === "3" || label === "4plus")) {
          label = "Nemotron CC Math · " + (label === "3" ? "3" : "4+");
        }
        if (state.key === "main4" || state.key === "mix10") label = source.dataset + " / " + label;
        if (/^mini[1-4]$/.test(state.key) && label === "code") {
          var codeName = { "refinecode": "RefineCode", "stack-edu": "Stack-Edu" }[source.dataset];
          label = "Code · " + (codeName || source.dataset);
        }
        li.textContent = label + ": " + (source.normalizedWeight * 100).toFixed(4) + "%";
        list.appendChild(li);
      });
      details.appendChild(list); categoryCell.appendChild(details);
    }
    var budget = number(manifest && manifest.token_budget || state.documentTokens);
    if (manifest && manifest.discarded_tokens != null) {
      budget = number(manifest.effective_tokens) + " target / " + budget + " nominal";
    }
    cell(row, budget);
    cell(row, state.hasKing ? "OWN KING" : ["main4", "mix10"].includes(state.key) ? "PINNED MAIN3 KING" : ["mix08", "mix09"].includes(state.key) ? "PINNED 5EEZ-V9" : state.key === "mix07" ? "PINNED MIX05 KING" : /^mini[1-4]$/.test(state.key) ? "CHANNEL SEED" : "PINNED MAIN KING");
    var requirement = manifest ? "LCB > " + metric(manifest.delta_threshold, 5) + " " + (manifest.loss_unit || "nats/token") : "--";
    if (state.key === "mini3") requirement = "≥ 60% DOC WINS";
    if (state.key === "mini4") requirement = "HORIZON OR RAW " + requirement + " OR ≥ 60% DOC WINS";
    cell(row, requirement);
    datasetCell(row, "MANIFEST", "", state.prefix + "datasets/manifest.json");
  }
  async function loadSpecialistDataset(state) {
    if (state.loadingDataset) return;
    state.loadingDataset = true;
    try {
      var manifest = await fetchJson(state.prefix + "datasets/manifest.json");
      TeutonicDashboardV1.datasetPresentation(manifest);
      state.dataset = manifest; state.datasetFailed = false;
    } catch (error) { state.datasetFailed = true; }
    finally { state.loadingDataset = false; renderCompetitionDataset(state); }
  }
  function pollSpecialists() { specialists.forEach(pollSpecialist); }
  function loadSpecialistDatasets() { specialists.filter(function (state) { return state.active !== false; }).forEach(loadSpecialistDataset); }
  loadCompetitionIndex(); setInterval(loadCompetitionIndex, DATASET_POLL_MS);
  pollSpecialists(); setInterval(pollSpecialists, POLL_MS);
  loadSpecialistDatasets(); setInterval(loadSpecialistDatasets, DATASET_POLL_MS);
  poll(); setInterval(poll, POLL_MS);
  pollLive(); setInterval(pollLive, 5000);
  loadDatasetManifest(); setInterval(loadDatasetManifest, DATASET_POLL_MS);
  loadBenchmarks(); setInterval(loadBenchmarks, BENCHMARK_POLL_MS);
})();

"use strict";
const assert = require("node:assert/strict");
const api = require("../../website/dashboard-v1.js");
const stamp = "2026-11-12T20:36:20Z", now = Date.parse(stamp);
const identity = {challenge_id: "75f8c3e10931a158", model_identity: "hidden_until_promotion"};
function snapshot() {
    return {schema_version: 1, generated_at: stamp, netuid: 3, generation: "test", source_watermark: 10,
        competitions: [
            {key: "main", name: "Teutonic", queue: [identity], current_eval: null, service_status: {}},
            {key: "mix01", name: "mix01", queue: [], current_eval: identity, service_status: {}}
        ]};
}
const base = [{key: "main", failed: true, dashboard: {
    chain: {netuid: 3, generation: "test"}, generated_at: "2026-11-12T20:20:00Z",
    source_watermark: 5, queue: [], current_eval: identity, history: [{old: true}]
}}];
const merged = api.liveEvaluationSources(base, snapshot(), now, false);
assert.equal(merged[0].dashboard.queue.length, 1);
assert.equal(merged[0].dashboard.current_eval, null); // Clear stale active MAIN.
assert.equal(merged[0].failed, false); // Slow history failure does not poison live status.
assert.equal(merged[1].dashboard.current_eval, identity); // Works before competition index loads.
assert.deepEqual(base[0].dashboard.queue, []); // History payload is not mutated.
assert.equal(merged[0].dashboard.history, base[0].dashboard.history);
assert.equal(api.liveEvaluationSources(base, snapshot(), now + 31000, false)[0].failed, true);
assert.equal(api.liveEvaluationSources(base, snapshot(), now, true)[0].failed, true);
const empty = snapshot(); empty.competitions.forEach(item => {item.queue = []; item.current_eval = null;});
assert(api.liveEvaluationSources(base, empty, now, false).every(item => item.dashboard.current_eval === null && !item.dashboard.queue.length));
const newer = structuredClone(base); newer[0].dashboard.generated_at = "2026-11-12T20:37:00Z"; newer[0].dashboard.source_watermark = 11;
assert.equal(api.liveEvaluationSources(newer, snapshot(), now, false)[0].dashboard.current_eval, null);
const wrong = snapshot(); wrong.generation = "other";
assert.equal(api.liveEvaluationSources(base, wrong, now, false), base);
assert.equal(api.liveEvaluationSources(base, null, now, true), base);
assert.equal(api.liveEvaluationSources(base, snapshot(), now - 60000, false), base);
const invalid = snapshot(); invalid.competitions.push(invalid.competitions[0]);
assert.throws(() => api.validateLive(invalid));
const doubleActive = snapshot(); doubleActive.competitions[0].current_eval = identity;
assert.throws(() => api.validateLive(doubleActive));

// The scoring checkpoint stays at 100%; the active card displays receipt rows instead.
const app = require("node:fs").readFileSync(require.resolve("../../website/app.js"), "utf8");
const render = app.slice(app.indexOf("  function renderEvaluation()"), app.indexOf("  function renderSharedEvaluation()"));
const nodes = {};
const el = id => (nodes[id] ||= {dataset: {}, style: {}, parentElement: {}, appendChild() {}});
function renderCard(overrides) {
    const ev = {key: "mini3", stage: "mini_scoring", progress: 2816, total: 0, percent: 0, ...overrides};
    require("node:vm").runInNewContext(render + "\nrenderEvaluation();", {
        evaluationSources: () => [{key: ev.key, dashboard: {current_eval: ev}}],
        el, text: (id, value) => { el(id).textContent = value; }, finite: Number, number: String,
        metric: String, short: String, hotkeyText() {}, coldkeyLink() {}, TeutonicDashboardV1: api
    });
}
renderCard({key: "main4", stage: "building_receipt", progress: 256, total: 1024, percent: 100});
assert.equal(el("eval-stage").textContent, "BUILDING RECEIPT");
assert.equal(el("eval-percent").textContent, "25% · 256/1024 RECEIPT ROWS");
assert.equal(el("eval-progress").style.width, "25%");
renderCard();
assert.equal(el("eval-percent").textContent, "2816 DOCUMENTS SCORED");
assert.equal(el("eval-progress").parentElement.hidden, true);
assert.equal(el("eval-provisional").hidden, true);
renderCard({stage: "model_loading", percent: 15.26});
assert.equal(el("eval-percent").textContent, "15.3% OF TOKEN TARGET · 2816 DOCUMENTS SCORED");
assert.equal(el("eval-progress").parentElement.hidden, false);
assert.equal(el("eval-progress").style.width, "15.26%");
renderCard({key: "mini4", percent: 100});
assert.equal(el("eval-percent").textContent, "100% OF TOKEN TARGET · 2816 DOCUMENTS SCORED");
assert.equal(el("eval-mini").hidden, true);
const tokens = {paired_tokens: 12000, target_tokens: 60000};
const mini = {...tokens, wins: 3, ties: 1, checkpoint_documents: 4, bootstraps: 1000,
    horizon_documents: 0, horizon_mu_hat: 0, horizon_lcb: 0,
    raw_mu_hat: 0.02, raw_lcb: -0.003, threshold: 0.01};
for (const key of ["mini4", "mini1", "mini2", "mini3"]) {
    renderCard({key, progress: 5, percent: 20, mini_progress: mini});
    assert.equal(el("eval-provisional").hidden, true);
    assert.equal(el("eval-mini").hidden, false);
    assert.equal(el("eval-wins").hidden, !["mini3", "mini4"].includes(key));
    assert.equal(el("eval-raw").hidden, !["mini2", "mini4"].includes(key));
    assert.equal(el("eval-horizon").hidden, !["mini1", "mini4"].includes(key));
    assert.match(el("eval-mini-info").textContent, /PROVISIONAL.*12000 \/ 60000/);
    assert.equal(el("eval-mini-info").textContent.includes("BOOTSTRAPS"), key !== "mini3");
}
assert.equal(el("eval-win-rate").textContent, "60.00%");
assert.match(el("eval-win-meta").textContent, /5 SCORED · 1 TIED/);
assert.match(el("eval-horizon-meta").textContent, /0 ELIGIBLE · 4 DOCS/);
assert.equal(el("eval-raw-lcb").textContent, "-0.003");
assert.equal(el("eval-raw-required").textContent, "> 0.01");
renderCard({key: "mini4", percent: 5, mini_progress: {...tokens, wins: 0, ties: 0}});
assert.equal(el("eval-raw").hidden, true);
assert.equal(el("eval-wins").hidden, false);
assert.equal(el("eval-win-rate").textContent, "0.00%");
assert.match(el("eval-mini-info").textContent, /FIRST BPB ESTIMATE AT 10%/);
renderCard({key: "main4"});
assert.equal(el("eval-mini").hidden, true);
assert.equal(el("eval-provisional").hidden, false);
const historyCells = app.slice(app.indexOf("  function historyScoreCells("), app.indexOf("  function renderHistory()"));
function mini4Lcb(raw, horizon) {
    const cells = [];
    require("node:vm").runInNewContext(historyCells + "\nhistoryScoreCells(null, item);", {
        item: {policy_version: "teutonic-mini-channel4-v1", mini_rules: {
            raw_bpb: {lcb: raw}, horizon_deficit: {lcb: horizon}
        }},
        TeutonicDashboardV1: api, cell: (_, value) => cells.push(value), metric: value => value.toFixed(6)
    });
    return cells[1];
}
assert.equal(mini4Lcb(3.288364, 3.288205), "3.288364");
assert.equal(mini4Lcb(-0.2, -0.1), "-0.100000");
assert.equal(mini4Lcb(0, 0), "0.000000");
assert.equal(mini4Lcb(null, -0.1), "--");
console.log("dashboard live contract tests passed");

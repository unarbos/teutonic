'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '../../website');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const app = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
const chart = fs.readFileSync(path.join(root, 'horizon-history.js'), 'utf8');
const data = JSON.parse(fs.readFileSync(path.join(root, 'horizon-history.json'), 'utf8'));
assert.ok(!html.includes('id="king-health"'));
assert.ok(!app.includes('king-health'));
assert.ok(html.includes('id="loss-history-panel" role="tabpanel" aria-labelledby="performance-heading" hidden'));
assert.equal((html.match(/<details class="dataset-panel"[^>]*>/g) || []).length, 2);
assert.doesNotMatch(html, /<details class="dataset-panel"[^>]*\bopen\b/);
const panels = {'mini-loss-panel': {hidden:false}, 'loss-history-panel': {hidden:true}, 'mini-loss-actions': {hidden:false}};
const tabs = ['mini-loss-heading', 'performance-heading'].map((id,i) => {
  const match = html.match(new RegExp('<button[^>]*id="' + id + '"[^>]*role="tab"[^>]*>'));
  assert.ok(match);
  assert.ok(match[0].includes('aria-selected="' + (i===0) + '"'));
  return {id, attrs:{'aria-controls':match[0].match(/aria-controls="([^"]+)"/)[1]}, events:{},
    setAttribute(k,v) {this.attrs[k]=v;}, getAttribute(k) {return this.attrs[k];},
    addEventListener(k,fn) {this.events[k]=fn;}, focus() {this.focused=true;}};
});
let draws = 0;
const switching = app.slice(app.indexOf("  var chartTabs ="),app.indexOf('  el("history-errors-toggle")'));
vm.runInNewContext(switching, {
  document:{querySelectorAll:()=>tabs}, el:id=>panels[id], window:{}, renderMainChart:()=>draws++
});
tabs[1].events.click();
assert.ok(panels['mini-loss-panel'].hidden && panels['mini-loss-actions'].hidden);
assert.equal(panels['loss-history-panel'].hidden,false);
assert.equal(tabs[1].attrs['aria-selected'],'true');
assert.equal(draws,1);
tabs[1].events.keydown({key:'ArrowLeft',preventDefault(){}});
assert.ok(!panels['mini-loss-panel'].hidden && !panels['mini-loss-actions'].hidden);
assert.ok(panels['loss-history-panel'].hidden && tabs[0].focused);
assert.equal(tabs[1].tabIndex,-1);
assert.equal(tabs[0].tabIndex,0);
assert.ok(!html.includes('horizon-history'));
assert.ok(!app.includes('HorizonComparison'));
assert.ok(html.includes('id="mini-loss-chart"'));
assert.ok(html.includes('mini-loss.js'));
assert.ok(!html.includes('VECTORS'));
// Keep validating the archived snapshot independently of the current UI.
assert.ok(!chart.includes('trend-readout'));
assert.ok(!chart.includes('trend-coverage'));
assert.equal(data.unit, 'bits/byte');
assert.equal(data.kings.length, 14);
for (const king of data.kings) {
  assert.equal(king.complete, true);
  assert.equal(king.documents, king.expected_documents);
  assert.ok(Number.isFinite(king.king) && Number.isFinite(king.horizon));
  assert.ok(Math.abs(king.king - king.horizon - king.gap) < 1e-12);
}
console.log('MINI and MAIN charts switch by mouse and keyboard. The archived 14-king snapshot remains intact.');

const historyData = require('../../website/horizon-history-data.js');
function winner(overrides) {
  return Object.assign({accepted: true, publication_disposition: 'winner', model_identity: 'public',
    loss_unit: 'bits/byte', challenge_id: 'new-main2', challenger_digest: 'model-a', challenger_repo: 'MAIN2 king',
    avg_challenger_loss: .25, avg_king_loss: .8, avg_reference_loss: .22,
    avg_challenger_token_loss: .9, n_sequences: 200, n_sequences_evaluated: null,
    early_stopped: false, timestamp: '2026-11-20T10:00:00Z'}, overrides);
}
const first = winner();
const second = winner({challenge_id: 'newer-main2', challenger_digest: 'model-b', timestamp: '2026-11-21T10:00:00Z'});
const payload = {history: [second, first, first,
  winner({accepted: false}), winner({publication_disposition: 'pending'}),
  winner({avg_reference_loss: null}), winner({loss_unit: 'nats/token'}),
  winner({early_stopped: true}), winner({n_sequences_evaluated: 100})],
  king_chain: [{model_digest: 'model-a', crowned_at: '2026-11-20T10:05:00Z'}]};
const liveKings = historyData.main2Kings(payload);
assert.equal(liveKings.length, 2);
assert.equal(liveKings[0].challenge_id, first.challenge_id);
assert.equal(liveKings[0].timestamp, '2026-11-20T10:05:00Z');
assert.equal(liveKings[0].king, .25); // Winning challenger, not baseline king or token loss.
assert.equal(liveKings[0].horizon, .22);
assert.equal(liveKings[0].documents, 200);
const merged = historyData.merge(data.kings, liveKings);
assert.equal(merged.length, 16);
assert.deepEqual(historyData.merge(merged, liveKings), merged); // Refresh cannot duplicate kings.
assert.equal(historyData.merge([{...liveKings[0], competition: 'main'}], liveKings).length, 3);
assert.equal(historyData.main2Kings(payload, 'main3')[0].competition, 'main3');
assert.ok(!chart.includes("'>#'+(i+1)"));
console.log('New MAIN2 crowned winners append automatically; rejected/incomplete/missing-reference rows are excluded; no numbered axis labels.');

async function verifyCutovers() {
  const panel = {clientWidth: 280, querySelectorAll: () => []};
  const context = {
    window: {HorizonHistoryData: historyData}, document: {getElementById: () => panel},
    fetch: async () => ({ok: true, json: async () => data}),
    setInterval() {}, ResizeObserver: class { observe() {} }
  };
  vm.runInNewContext(chart, context);
  const view = context.window.HorizonComparison;
  await view.render();
  view.markActiveCompetition('main3');
  assert.match(panel.innerHTML, /NEMOTRON MATH/);
  assert.doesNotMatch(panel.innerHTML, /MAIN4 DATA UPDATE/);
  view.markActiveCompetition('main4');
  const positions = () => [...panel.innerHTML.matchAll(/class="dataset-change-line" x1="([\d.]+)"/g)].map(m => Number(m[1]));
  const lines = positions();
  assert.equal(lines.length, 3);
  assert.ok(lines[0] < lines[1] && lines[1] < lines[2]);
  assert.match(panel.innerHTML, /MAIN4 DATA UPDATE/);
  view.updateMain2(payload, 'main4');
  assert.ok(positions()[2] < lines[2]); // The first MAIN4 kings appear beyond the marker.
}
verifyCutovers().catch(error => { console.error(error); process.exitCode = 1; });

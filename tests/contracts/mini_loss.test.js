"use strict";
const assert = require("node:assert/strict");
const {seriesFor, bounds, labelLevels} = require("../../website/mini-loss.js");

const stamp = day => new Date(Date.UTC(2026, 11, day)).toISOString();
function crown(day) {
  return {model_digest:"model-"+day, reign_number:day, crowned_at:stamp(day), uid:100+day};
}
function result(day, overrides = {}) {
  return {
    challenger_digest:"model-"+day, timestamp: stamp(day-1), publication_disposition:"winner",
    verdict:"accepted", loss_unit:"bits/byte", avg_challenger_loss:.8,
    avg_king_loss:.9, n_sequences:100, avg_challenger_token_loss:3.2,
    mu_hat:.123, mini_rules:{horizon_deficit:{n_scoring_sequences:8}},
    ...overrides
  };
}
const sources = ["main4","mini4","mini2","mini3","mini1","mix10"].map(key => ({
  key, dashboard: {history:[result(1)],king_chain:[crown(1)]}
}));
sources[4].dashboard = {
  king_chain:[crown(2),crown(0),crown(1),crown(1),crown(3),crown(4),crown(5),
    crown(6),{...crown(7),crowned_at:"invalid"},crown(8),crown(9),crown(10)],
  history:[
    result(0),result(3,{verdict:"rejected",avg_king_loss:.71,avg_challenger_loss:1.04}),
    result(2,{avg_challenger_loss:.7}),result(1),result(1),
    result(4,{verdict:"error"}),result(5,{loss_unit:"nats/token"}),
    result(6,{avg_challenger_loss:null}),result(7),
    result(8,{n_sequences_evaluated:99}),result(9,{early_stopped:true}),
    result(10,{publication_disposition:"pending"}),result(11)
  ]
};
const series = seriesFor(sources);
assert.deepEqual(series.map(s=>s.key),["mini1","mini2","mini3","mini4"]);
assert.deepEqual(series[0].points.map(p=>p.loss),[.8,.7]);
assert.deepEqual(series[0].points[1],{time:Date.parse(stamp(2)),uid:102,reign:2,docs:100,loss:.7});
assert.ok(seriesFor([]).every(s=>s.loading && s.points.length===0));
const points = series.flatMap(s=>s.points).sort((a,b)=>a.time-b.time);
const single = bounds([points[0]]);
assert.ok(single.high>single.low && single.start<single.end);
const current = [{time:1,loss:2.74},{time:2,loss:.79},{time:3,loss:.76619}];
const fixed = bounds(current);
const wide = bounds(current,true);
assert.deepEqual(fixed,{start:1,end:3,low:.7,high:1.1,tick:.05});
assert.equal(fixed.start,wide.start);
assert.equal(fixed.end,wide.end);
assert.ok(wide.low<.76619 && wide.high>=2.74);
const improved = bounds([...current,{time:4,loss:.67}]);
assert.ok(improved.low < .67 && improved.low < fixed.low && improved.high===1.1);
for (const loss of [0,.001,.1,.38,.55,.72,.81,1,1.1,1.2]) {
  const axis = bounds([{time:1,loss}]);
  assert.ok(axis.low>=0 && axis.low<=loss && axis.high>=loss);
  if (loss < 1.1) assert.equal(axis.high,1.1);
}
assert.deepEqual(labelLevels([20,50,80],10,100,20),[20,50,80]);
for (const positions of [[10,10,10,10],[80,82,85,90],[55,55,55,55]]) {
  const labels = labelLevels(positions,10,100,20);
  assert.ok(labels[0]>=10 && labels.at(-1)<=100);
  assert.ok(labels.slice(1).every((v,i)=>v-labels[i]>=20));
}
console.log("MINI chart keeps the full crown timeline, adapts the lower bound and separates latest king labels.");

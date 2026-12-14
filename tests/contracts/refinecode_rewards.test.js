const assert = require('node:assert/strict');
const ui = require('../../website/dashboard-v1.js');
const initial = {version:'refinecode-replacement-v6', kings:{main2:'main',mix07:'seven'},legacy:[{id:'mix01',hotkey:'one'},{id:'mix06',hotkey:'six'}]};
assert.deepEqual(ui.competitionRewardShares(initial),{main2:.4,mix07:.2,mix01:.2,mix06:.2});
assert.equal(ui.competitionRewardShares(initial).mix08,undefined);
const first = {...initial,kings:{...initial.kings,mix09:'winner'},legacy:initial.legacy.slice(1)};
assert.deepEqual(ui.competitionRewardShares(first),{main2:.4,mix07:.2,mix09:.2,mix06:.2});
const last = {...first,kings:{...first.kings,mix08:'winner'},legacy:[]};
assert.deepEqual(ui.competitionRewardShares(last),{main2:.4,mix07:.2,mix09:.2,mix08:.2});
assert.equal(ui.competitionRewardShares({version:'four-competition-v3'}),null);
assert.deepEqual(ui.competitionRewardShares({version:'refinecode-competitions-v5',kings:{main2:'main',mix07:'seven',mix08:'v9',mix09:'v9'}}),{main2:.4,mix07:.2,mix08:.2,mix09:.2});

const previous = {
    version: "stack-edu-main3-v7",
    kings: {main3: "old-main", mix07: "seven", mix08: "eight", mix09: "nine"},
    legacy: []
};
const cutover = {version: "main4-v8", previous, kings: {}};
assert.deepEqual(ui.competitionRewardShares(cutover), {main3: .4, mix07: .2, mix08: .2, mix09: .2});
cutover.kings.main4 = "winner";
assert.deepEqual(ui.competitionRewardShares(cutover), {main4: .5, mix07: .1, mix08: .2, mix09: .2});
cutover.kings.mix10 = "ten";
assert.deepEqual(ui.competitionRewardShares(cutover), {main4: .5, mix08: .2, mix10: .3});
delete cutover.kings.main4;
assert.deepEqual(ui.competitionRewardShares(cutover), {main3: .4, mix07: .1, mix08: .2, mix10: .3});

cutover.kings.main4 = "winner";
const channels = {version: "mini-channels-v9", previous: cutover, kings: {}};
assert.deepEqual(ui.competitionRewardShares(channels), {main4: .5, mix08: .2, mix10: .3});
channels.kings.mini3 = "challenger";
assert.deepEqual(ui.competitionRewardShares(channels), {main4: .5, mix08: .15, mix10: .225, mini3: .125});
for (const key of ["mini1", "mini2", "mini4"]) channels.kings[key] = "shared";
assert.deepEqual(ui.competitionRewardShares(channels), {main4: .5, mini1: .125, mini2: .125, mini3: .125, mini4: .125});

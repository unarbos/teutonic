"use strict";

const assert = require("assert");
const dashboard = require("../../website/dashboard-v1.js");

function base() {
    return {
        schema_version: 1,
        publication_id: "11111111-1111-4111-8111-111111111111",
        generated_at: "2026-08-18T12:00:00Z",
        updated_at: "2026-08-18T12:00:00Z",
        source_watermark: 1,
        chain: {
            name: "Teutonic", netuid: 306, generation: "test", competition: "quasar",
            seed_repo: "owner/genesis", seed_digest: "hf:" + "b".repeat(40), seed_repo_backend: "hf"
        },
        king: null,
        king_payout: { weight: null, alpha_per_hour: null, usd_per_hour: null },
        king_chain: [],
        stats: {},
        current_eval: null,
        queue: [],
        history: [],
        dataset_versions: [],
        weight_status: {},
        service_status: { overall: "healthy" },
        market: null
    };
}

function hiddenRecord() {
    return { model_identity: "hidden_until_promotion", challenger_repo: null };
}

const idle = dashboard.presentation(base());
assert.strictEqual(idle.idle, true);
assert.strictEqual(idle.historyEmpty, true);

const pinned = { hotkey: "king-hotkey", model_digest: "a".repeat(64), reign_number: 6, coldkey: null };
const priorReign = {
    ...pinned, coldkey: "king-coldkey", crowned_at: "2026-11-30T05:43:10Z",
    alpha_per_hour: 43.2, usd_per_hour: 132.4
};
const kingChain = [{ ...base(), king_chain: [
    { ...priorReign, reign_number: 7, coldkey: "other-coldkey" },
    priorReign
] }];
assert.deepStrictEqual(dashboard.pinnedKingPresentation(pinned, kingChain, pinned.hotkey), priorReign);
assert.deepStrictEqual(dashboard.pinnedKingPresentation(pinned, kingChain, "new-reward-recipient"), {
    ...priorReign, alpha_per_hour: null, usd_per_hour: null
});
assert.deepStrictEqual(dashboard.pinnedKingPresentation(pinned, [null], pinned.hotkey), {
    ...pinned, crowned_at: null, alpha_per_hour: null, usd_per_hour: null
});

const queuedPayload = base();
queuedPayload.queue = [hiddenRecord()];
const queued = dashboard.presentation(queuedPayload);
assert.strictEqual(queued.idle, false);
assert.strictEqual(queued.duelIdentity, dashboard.HIDDEN);

const evaluatingPayload = base();
evaluatingPayload.current_eval = hiddenRecord();
assert.strictEqual(dashboard.presentation(evaluatingPayload).duelIdentity, dashboard.HIDDEN);
assert.deepStrictEqual(
    dashboard.currentEvaluationPresentation({
        provisional_mu_hat: 0.72,
        provisional_lcb: 0.61,
        delta_threshold: 0.5,
        provisional_n_sequences: 400,
        provisional_n_bootstrap: 1000
    }),
    {
        available: true,
        lcb: 0.61,
        muHat: 0.72,
        threshold: 0.5,
        sequences: 400,
        bootstraps: 1000,
        clearsThreshold: true
    }
);
assert.strictEqual(dashboard.currentEvaluationPresentation({}).available, false);
assert.strictEqual(
    dashboard.currentEvaluationPresentation({ provisional_lcb: null }).available,
    false
);

const rejectedPayload = base();
rejectedPayload.history = [hiddenRecord()];
assert.strictEqual(dashboard.presentation(rejectedPayload).historyIdentity[0], dashboard.HIDDEN);

const winnerPayload = base();
winnerPayload.history = [{ model_identity: "public", challenger_repo: "owner/winner" }];
assert.strictEqual(dashboard.presentation(winnerPayload).historyIdentity[0], "owner/winner");

const nonWinnerPayload = base();
nonWinnerPayload.history = [{ model_identity: "public", challenger_repo: "owner/non-winner" }];
assert.strictEqual(dashboard.presentation(nonWinnerPayload).historyIdentity[0], "owner/non-winner");

const degradedPayload = base();
degradedPayload.service_status.overall = "degraded";
assert.strictEqual(dashboard.presentation(degradedPayload).degraded, true);

const staleMarketPayload = base();
staleMarketPayload.market = { stale: true };
assert.strictEqual(dashboard.presentation(staleMarketPayload).marketStale, true);

const historyRows = [
    { verdict: "accepted", challenge_id: "accepted" },
    { verdict: "error", challenge_id: "failed" },
    { verdict: "rejected", challenge_id: "rejected" }
];
const hiddenErrors = dashboard.historyPresentation(historyRows, false);
assert.deepStrictEqual(hiddenErrors.rows.map((row) => row.challenge_id), ["accepted", "rejected"]);
assert.strictEqual(hiddenErrors.errorCount, 1);
assert.strictEqual(dashboard.historyPresentation(historyRows, true).rows.length, 3);
assert.strictEqual(dashboard.verdictLabel("accepted"), "CHALLENGER");
assert.strictEqual(dashboard.verdictLabel("rejected"), "KING");
assert.strictEqual(dashboard.verdictLabel("error"), "ERROR");
assert.deepStrictEqual(
    dashboard.evaluationHistoryMetricsPresentation({
        n_sequences_evaluated: 600,
        n_sequences: 2000,
        early_stopped: true
    }),
    {
        samples: "600 / 2000",
        samplesTitle: "600 of 2000 samples evaluated",
        earlyStopped: true,
        earlyStopLabel: "YES"
    }
);
assert.strictEqual(
    dashboard.evaluationHistoryMetricsPresentation({ n_sequences: 2000 }).samples,
    "2000"
);
assert.deepStrictEqual(
    dashboard.evaluationHistoryMetricsPresentation({}),
    {
        samples: "--",
        samplesTitle: "Sample count unavailable",
        earlyStopped: false,
        earlyStopLabel: "--"
    }
);
assert.deepStrictEqual(
    dashboard.sourceScoresPresentation({
        source_scores: [
            { source: "finewebedu", n_sequences: 600, avg_king_loss: 2.1, avg_challenger_loss: 2.09, mu_hat: 0.01 },
            { source: "broken", n_sequences: null, avg_king_loss: 1, avg_challenger_loss: 1, mu_hat: 0 }
        ]
    }),
    {
        count: 1,
        rows: [{ source: "finewebedu", nSequences: 600, kingLoss: 2.1, challengerLoss: 2.09, muHat: 0.01 }]
    }
);
assert.deepStrictEqual(dashboard.categoryScoresPresentation({ source_scores: [
    { source: "mix06", n_sequences: 100, avg_king_loss: 1, avg_challenger_loss: .9, mu_hat: .1 }
] }), { rows: [], count: 0 }, "A whole-mix score is not a category breakdown");
assert.deepStrictEqual(dashboard.categoryScoresPresentation({ category_scores: [
    { source: "pretrain-behaviors/games", n_sequences: 2, avg_king_loss: 5, avg_challenger_loss: 2.5, mu_hat: 2.5 },
    { source: "broken", n_sequences: null, avg_king_loss: 1, avg_challenger_loss: 1, mu_hat: 0 }
] }), { count: 1, rows: [
    { source: "pretrain-behaviors/games", nSequences: 2, kingLoss: 5, challengerLoss: 2.5, muHat: 2.5 }
] });

assert.strictEqual(
    dashboard.taoMarketCapHotkeyUrl("5MinerHotkey"),
    "https://taomarketcap.com/hotkey/5MinerHotkey/metagraph"
);
assert.strictEqual(
    dashboard.taoMarketCapHotkeyUrl("5Miner Hotkey"),
    "https://taomarketcap.com/hotkey/5Miner%20Hotkey/metagraph"
);
assert.strictEqual(dashboard.taoMarketCapHotkeyUrl(""), "");
assert.strictEqual(
    dashboard.taoMarketCapColdkeyUrl("5Ek5KoE56Y5vj4gDMLARUS6UmKhPZBJBS7z2aBkQWZtr57gG"),
    "https://taomarketcap.com/coldkey/5Ek5KoE56Y5vj4gDMLARUS6UmKhPZBJBS7z2aBkQWZtr57gG"
);
assert.strictEqual(
    dashboard.taoMarketCapColdkeyUrl("5Cold Key"),
    "https://taomarketcap.com/coldkey/5Cold%20Key"
);
assert.strictEqual(dashboard.taoMarketCapColdkeyUrl(""), "");

const shards = dashboard.shardPresentation({
    shards_used: [
        { source: "finewebedu", names: ["part-001.npy", "part-002.npy", "part-001.npy"] },
        { source: " ", names: ["part-003.npy", ""] },
        { source: "ignored", names: [] }
    ]
});
assert.strictEqual(shards.count, 3);
assert.deepStrictEqual(shards.groups, [
    { source: "finewebedu", names: ["part-001.npy", "part-002.npy"] },
    { source: "dataset", names: ["part-003.npy"] }
]);
assert.deepStrictEqual(dashboard.shardPresentation({}).groups, []);

assert.deepStrictEqual(
    dashboard.uploadFailurePresentation({
        uid: 170,
        registration_state: "active",
        upload_id: "9452d08b-b3bb-4bc9-9c45-01889fff6fa8",
        upload_state: "verification_failed",
        error_code: "ArtifactIntegrityError"
    }),
    {
        registration: "UID 170 · ACTIVE",
        uploadId: "9452d08b-b3bb-4bc9-9c45-01889fff6fa8",
        uploadState: "verification_failed",
        failureCode: "ArtifactIntegrityError"
    }
);
assert.strictEqual(dashboard.uploadFailurePresentation({ verdict: "error" }), null);

assert.deepStrictEqual(
    dashboard.decisionPresentation({ verdict: "accepted", lcb: 0.64, delta: 0.5 }),
    {
        kind: "win",
        label: "WIN REASON",
        summary: "LCB 0.640000 > REQUIRED 0.500000 · MARGIN +0.140000",
        detail: "The confidence-adjusted improvement was high enough to replace the king."
    }
);
assert.deepStrictEqual(
    dashboard.decisionPresentation({ verdict: "rejected", lcb: 0.38, delta_threshold: 0.5 }),
    {
        kind: "loss",
        label: "LOSS REASON",
        summary: "LCB 0.380000 ≤ REQUIRED 0.500000 · SHORTFALL 0.120000",
        detail: "The measured improvement was not confident enough to replace the king."
    }
);
assert.strictEqual(dashboard.decisionPresentation({ verdict: "error" }).kind, "error");
const miniRules = {
    horizon_deficit: {accepted: false, lcb: 0.01, delta_threshold: 0.01, n_scoring_sequences: 0},
    raw_bpb: {accepted: true, lcb: 0.012, delta_threshold: 0.01},
    document_wins: {accepted: true, wins: 3, documents: 5, required_fraction: 0.6, ties: 1}
};
function miniReason(channel, accepted, rules = miniRules) {
    return dashboard.decisionPresentation({policy_version: "teutonic-mini-channel" + channel + "-v1",
        accepted, mini_rules: rules, lcb: null, delta: null});
}
assert.match(miniReason(1, false).summary, /HORIZON DEFICIT LCB 0.010000 ≤ 0.010000 BPB/);
assert.match(miniReason(2, true).summary, /RAW BPB LCB 0.012000 > 0.010000 BPB/);
assert.match(miniReason(3, true).summary, /3 \/ 5 · 60.000% ≥ 60% · 1 TIED/);
assert.doesNotMatch(miniReason(3, true).summary, /LCB/);
assert.match(miniReason(3, false, {}).summary, /UNAVAILABLE/);
assert.match(miniReason(4, true).summary, /PASSED RAW BPB \+ DOCUMENT WINS/);
assert.match(miniReason(4, true).detail, /HORIZON DEFICIT.*RAW BPB.*DOCUMENT WINS/);
assert.doesNotMatch(dashboard.decisionPresentation({accepted:true, lcb:null, delta:null}).summary, /LCB/);

const invalid = base();
invalid.schema_version = 2;
assert.throws(() => dashboard.presentation(invalid), /unsupported dashboard schema/);

const datasetManifest = {
    schema_version: 1,
    dataset_label: "fixture-mix",
    eval_n: 300,
    sources: [{
        name: "fixture",
        proportion: 1,
        manifest_url: "https://datasets.example/fixture/manifest.json",
        manifest_sha256: "b".repeat(64),
        source_repo: "owner/dataset",
        tokenizer: "owner/tokenizer",
        dtype: "uint32",
        tokenization_mode: "seq_packed_shards",
        sequence_length: 2048,
        total_tokens: 2_048_000,
        total_shards: 4,
        estimated_sequences: 1000
    }]
};
const dataset = dashboard.datasetPresentation(datasetManifest);
assert.strictEqual(dataset.rows.length, 1);
assert.strictEqual(dataset.totalTokens, 2_048_000);
assert.strictEqual(dataset.totalSequences, 1000);
assert.strictEqual(dataset.evalTokens, 614_400);
assert.strictEqual(dataset.rows[0].normalizedWeight, 1);
assert.strictEqual(dataset.rows[0].source, "owner/dataset");
assert.strictEqual(dataset.rows[0].metadataLoaded, true);
assert.throws(() => dashboard.datasetPresentation({}, {}), /sources must be an array/);

// The corpus panel uses the verified inventory, not a competition sampling mix.
const packedInventory = require("../../website/datasets/inventory.json");
const packedCorpus = dashboard.mainDatasetPresentation(packedInventory);
assert.strictEqual(packedCorpus.rows.length, 16);
assert.strictEqual(packedCorpus.totalTokens, 26479160054684);
assert.strictEqual(packedCorpus.totalShards, 850140);
assert.strictEqual(packedCorpus.tokenCountBasis, "original_mimo_token_count");
const refineCode = packedCorpus.rows.find(row => row.name === "refinecode");
assert.strictEqual(refineCode.totalTokens, 1032944291389);
assert.strictEqual(refineCode.totalShards, 23986);
const packedCode = packedCorpus.rows.find(row => row.name === "code-reasoning");
assert.strictEqual(packedCode.totalTokens, 2453168714086);
assert.strictEqual(packedCode.totalShards, 72466);
assert.ok(packedCorpus.rows.every(row => row.metadataLoaded && row.totalTokens > 0 && row.totalShards > 0));

const benchmarkResults = dashboard.benchmarkPresentation({
    schema_version: "teutonic-king-benchmark-all-results.v2",
    generated_at: "2026-08-26T10:30:39Z",
    benchmark_result_count: 3,
    kings: [
        {
            king_id: "reign-6",
            status: "partial",
            updated_at: "2026-08-26T09:00:00Z",
            result: {
                model: { reign_number: 6, uid: 22, hotkey: "prior", model_repo: "owner/prior" },
                benchmarks: [
                    { name: "bbh_cot", fewshot: 3, status: "completed", metric: { name: "exact_match,get-answer", value: 0.25 } },
                    { name: "MMLU", fewshot: 0, status: "completed", metric: { name: "acc,none", value: 0.2 } }
                ]
            }
        },
        {
            king_id: "reign-7",
            status: "completed",
            updated_at: "2026-08-26T10:29:18Z",
            result: {
                model: { reign_number: 7, uid: 226, hotkey: "current", model_repo: "owner/current", is_current: true },
                benchmarks: [
                    { name: "bbh_cot", fewshot: 3, status: "completed", metric: { name: "exact_match,get-answer", value: 0.297344 } },
                    { name: "MMLU_v2", fewshot: 5, status: "completed", metric: { name: "acc,none", value: 0.7395 } },
                    { name: "HellaSwag_v2", fewshot: 10, status: "completed", metric: { name: "acc_norm,none", value: 0.8419 } },
                    { name: "WinoGrande_v2", fewshot: 5, status: "completed", metric: { name: "acc,none", value: 0.7695 } },
                    { name: "GSM8K", fewshot: 4, status: "completed", metric: { name: "exact_match,strict-match", value: 0 } },
                    { name: "ARC-C_v2", fewshot: 25, status: "completed", metric: { name: "acc_norm,none", value: 0.657 } },
                    { name: "GPQA Diamond_v2", fewshot: 5, status: "completed", metric: { name: "acc,none", value: 0.3535 } },
                    { name: "MATH-500", fewshot: 4, status: "completed", metric: { name: "exact_match,none", value: 0.38 } },
                    { name: "HumanEval Sampled n=3", fewshot: 0, status: "completed", metric: { name: "pass_at_1,n=3,evalplus_sanitize", value: 0.4431 } },
                    { name: "MBPP-Sanitized 3-shot n=3", fewshot: 3, status: "completed", metric: { name: "pass_at_1,n=3,evalplus_sanitized", value: 0.6316 } }
                ]
            }
        }
    ]
});
assert.deepStrictEqual(benchmarkResults.kings.map((king) => king.kingId), ["reign-7", "reign-6"]);
assert.strictEqual(benchmarkResults.selected.kingId, "reign-7");
assert.strictEqual(benchmarkResults.selected.benchmarks.length, 12);
assert.strictEqual(benchmarkResults.selected.benchmarks[0].name, "BBH CoT");
assert.strictEqual(benchmarkResults.selected.benchmarks[0].score, 0.297344);
assert.deepStrictEqual(
    benchmarkResults.selected.benchmarks.slice(1, 4).map((benchmark) => [benchmark.name, benchmark.score, benchmark.fewshot]),
    [["MMLU", 0.7395, 5], ["HellaSwag", 0.8419, 10], ["WinoGrande", 0.7695, 5]]
);
assert.strictEqual(benchmarkResults.selected.benchmarks[4].name, "GSM8K");
assert.strictEqual(benchmarkResults.selected.benchmarks[4].score, 0);
assert.deepStrictEqual(
    [benchmarkResults.selected.benchmarks[6].name, benchmarkResults.selected.benchmarks[6].score, benchmarkResults.selected.benchmarks[6].fewshot],
    ["ARC-C", 0.657, 25]
);
assert.strictEqual(benchmarkResults.selected.benchmarks[8].name, "GPQA Diamond");
assert.strictEqual(benchmarkResults.selected.benchmarks[8].score, 0.3535);
assert.strictEqual(benchmarkResults.selected.benchmarks[8].fewshot, 5);
assert.strictEqual(benchmarkResults.selected.benchmarks[9].name, "MATH-500");
assert.strictEqual(benchmarkResults.selected.benchmarks[9].score, 0.38);
assert.strictEqual(benchmarkResults.selected.benchmarks[9].fewshot, 4);
assert.strictEqual(benchmarkResults.selected.benchmarks[10].name, "HumanEval-Sanitized");
assert.strictEqual(benchmarkResults.selected.benchmarks[10].score, 0.4431);
assert.strictEqual(benchmarkResults.selected.benchmarks[10].fewshot, 0);
assert.strictEqual(benchmarkResults.selected.benchmarks[11].name, "MBPP-Sanitized");
assert.strictEqual(benchmarkResults.selected.benchmarks[11].score, 0.6316);
assert.strictEqual(benchmarkResults.selected.benchmarks[11].fewshot, 3);
assert.strictEqual(benchmarkResults.kings[1].benchmarks[1].score, 0.2);
assert.strictEqual(benchmarkResults.kings[1].benchmarks[2].status, "pending");
assert.strictEqual(benchmarkResults.kings[1].benchmarks[2].fewshot, 10);
assert.deepStrictEqual(
    benchmarkResults.series[0].points.map((point) => [point.reignNumber, point.score]),
    [[6, 0.25], [7, 0.297344]]
);
assert.strictEqual(benchmarkResults.series[4].points[0].score, 0);
assert.doesNotThrow(() => dashboard.benchmarkPresentation({
    schema_version: "teutonic-king-benchmark-all-results.v1",
    kings: []
}));
assert.throws(
    () => dashboard.benchmarkPresentation({ schema_version: "wrong", kings: [] }),
    /unsupported benchmark results schema/
);
const benchmarkNames = ["BBH CoT", "MMLU", "HellaSwag", "WinoGrande", "GSM8K", "PIQA", "ARC-C", "ARC-E", "GPQA Diamond", "MATH-500", "HumanEval-Sanitized", "MBPP-Sanitized"];
// Original BBH scores must never fill the CoT card or history.
const legacyOnly = dashboard.benchmarkPresentation({
    schema_version: "teutonic-king-benchmark-all-results.v2",
    kings: [{ king_id: "legacy", result: { benchmarks: [
        { name: "BBH", status: "completed", metric: { value: 0.55 } }
    ] } }]
});
assert.strictEqual(legacyOnly.selected.benchmarks[0].score, null);
assert.strictEqual(legacyOnly.selected.benchmarks[0].status, "pending");
assert.deepStrictEqual(legacyOnly.series[0].points, []);
assert.deepStrictEqual(
    dashboard.benchmarkPresentation({ schema_version: "teutonic-king-benchmark-all-results.v2", kings: [] }).series.map((series) => series.name),
    benchmarkNames
);
assert.strictEqual(dashboard.graphPointRadius(1, 1000, 0.75, 2.5), 2.5);
assert.strictEqual(dashboard.graphPointRadius(1000, 200, 0.75, 2.5), 0.75);
assert.ok(dashboard.graphPointRadius(200, 800, 0.75, 2.5) < 2.5);
const lossChart = dashboard.lossChartPresentation([
    { timestamp: "2026-08-18T12:02:00Z", avg_king_loss: 3.1, avg_challenger_loss: 2.7 },
    { timestamp: "2026-08-18T12:00:00Z", avg_king_loss: 2.6, avg_challenger_loss: 2.5 },
    { timestamp: "2026-08-18T12:01:00Z", avg_king_loss: 2.4, avg_challenger_loss: 2.3 },
    { timestamp: "2026-08-18T12:03:00Z", avg_king_loss: null, avg_challenger_loss: 2.1 }
]);
assert.strictEqual(lossChart.maximum, 2.5);
assert.deepStrictEqual(lossChart.points.map((point) => point.avg_challenger_loss), [2.5, 2.3]);
assert.deepStrictEqual(dashboard.lossChartPresentation([]), { points: [], maximum: null });
const datasetChanges = dashboard.datasetChangePresentation(
    [{ dataset_version: "a".repeat(64) }, { dataset_version: "b".repeat(64) }],
    [
        { config_version: "a".repeat(64), dataset_label: "mix-v1", eval_n: 1000, delta_threshold: 0.5, sources: [{ name: "fixture", proportion: 1, manifest_sha256: "c".repeat(64), total_tokens: 1000, total_shards: 1, sequence_length: 100 }] },
        { config_version: "b".repeat(64), dataset_label: "mix-v2", eval_n: 2000, delta_threshold: 0.5, sources: [{ name: "fixture", proportion: 1, manifest_sha256: "d".repeat(64), total_tokens: 2000, total_shards: 2, sequence_length: 100 }] }
    ]
);
assert.strictEqual(datasetChanges.length, 1);
assert.strictEqual(datasetChanges[0].index, 1);
assert.strictEqual(datasetChanges[0].fromLabel, "mix-v1");
assert.strictEqual(datasetChanges[0].toLabel, "mix-v2");
assert.ok(datasetChanges[0].changes.some((change) => change.includes("EVAL SAMPLES")));
assert.ok(datasetChanges[0].changes.some((change) => change.includes("fixture CONTENT")));
require("./benchmark_sources.test.js");
console.log("dashboard-v1 representative render states passed");

// History stays in ordinary token NLL across reward-policy changes.
const mixedUnits = dashboard.lossChartPresentation([
    { timestamp: "2026-11-11", avg_king_loss: 2, avg_challenger_loss: 1.9 },
    { timestamp: "2026-11-12", policy_version: "horizon-deficit-bpb", avg_king_loss: .4, avg_challenger_loss: .39,
      avg_king_token_loss: 1.9, avg_challenger_token_loss: 1.8 },
    { timestamp: "2026-11-13", policy_version: "horizon-deficit-bpb", avg_king_loss: .3, avg_challenger_loss: .29 }
]);
assert.deepStrictEqual(mixedUnits.points.map(p => p.avg_challenger_loss), [1.9, 1.8]);
assert.strictEqual(mixedUnits.unit, "nats/token");
assert.strictEqual(mixedUnits.points[1].avg_king_loss, 1.9);
assert.strictEqual(dashboard.lossUnit({}), "nats/token");
assert.strictEqual(dashboard.lossUnit({policy_version:"token-weighted-observed-quantile-v1"}), "nats/token");
assert.strictEqual(dashboard.lossUnit({policy_version:"main4-raw-bpb"}), "bits/byte");
for (const accepted of [true, false]) {
    const decision = dashboard.decisionPresentation({accepted, policy_version:"main4-raw-bpb"});
    assert.match(decision.detail, /raw bits\/byte improvement across all sampled documents/);
    assert.doesNotMatch(decision.detail, /Horizon/);
}
assert.strictEqual(dashboard.lossUnit({policy_version:"horizon-deficit-bpb"}), "bits/byte");
assert.strictEqual(dashboard.lossUnit({policy_version:"horizon-deficit-active-bpb"}), "bits/byte");
assert.match(dashboard.decisionPresentation({accepted:true, policy_version:"horizon-deficit-active-bpb"}).detail, /excluded from the reward and bootstrap/);
assert.match(dashboard.decisionPresentation({accepted:true, policy_version:"horizon-deficit-bpb"}).detail, /Horizon/);
const packedCategory = dashboard.categoryScoresPresentation({category_scores:[{
    source:"codeio",n_sequences:2,avg_king_loss:.4,avg_challenger_loss:.39,mu_hat:.002,avg_reference_loss:.3
}]}).rows[0];
assert.strictEqual(packedCategory.referenceLoss,.3);
assert.strictEqual(packedCategory.muHat,.002); // Reward is not raw loss subtraction.

// MAIN2 extends the original MAIN loss chart rather than replacing its history.
const originalMain = {history:[{timestamp:'2026-11-01',avg_king_loss:2,avg_challenger_loss:1.9}],
    dataset_versions:[{config_version:'main-config'}]};
const successorMain = {history:[{timestamp:'2026-11-20',loss_unit:'bits/byte',avg_king_loss:.4,
    avg_challenger_loss:.3,avg_king_token_loss:1.8,avg_challenger_token_loss:1.7,
    accepted:true,publication_disposition:'winner',model_identity:'public'}],
    dataset_versions:[{config_version:'main2-config'}]};
assert.deepStrictEqual(dashboard.combinedMainHistory(originalMain,null),originalMain);
const combinedMain = dashboard.combinedMainHistory(originalMain,successorMain);
assert.deepStrictEqual(combinedMain.dataset_versions.map(c=>c.config_version),['main-config','main2-config']);
assert.deepStrictEqual(dashboard.lossChartPresentation(combinedMain.history).points.map(p=>p.avg_challenger_loss),[1.9,1.7]);
assert.strictEqual(originalMain.history.length,1);
assert.strictEqual(successorMain.history[0].avg_challenger_loss,.3);

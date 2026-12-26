import unittest
from collector import allocation, build, fee, timeline, START


def block(i):
    return dict(
        block=START + i,
        ms=i * 12000,
        commitments=[],
        miner_share_u64=str(2**64 - 1),
        mechanisms=1,
        mechanism_split=None,
        alpha_out_rao=10**9,
        pool_alpha_rao=100,
        tao_rao=2,
        registration_rao=0,
        fee_config=dict(
            enabled=True,
            last_update_block=START,
            half_life=25,
            burn=2000000,
            min_burn=1000000,
            max_burn=10000000,
        ),
    )


class DashboardTests(unittest.TestCase):
    def test_window(self):
        bs = [block(i) for i in range(301)]
        for i in [0, 1, 300]:
            bs[i]["commitments"] = [dict(tao_rao=1000000)]
        r = timeline(bs)[-1]
        self.assertEqual((r["blocks"], r["count"], r["complete"]), (300, 2, True))
        self.assertAlmostEqual(r["paid"], 0.002 / 300)
        self.assertAlmostEqual(r["reward"], 0.02)
        self.assertAlmostEqual(r["hourly"], 6)
        self.assertEqual(fee(bs[0]), 0.002)
        self.assertEqual(fee(bs[25]), 0.001)
        self.assertEqual(fee(bs[-1]), 0.001)

    def test_split(self):
        b = block(0)
        b["mechanisms"] = 2
        self.assertIsNone(allocation(b))
        b["mechanism_split"] = [21845, 43690]
        self.assertAlmostEqual(allocation(b), 0.02 / 3)

    def test_snapshot(self):
        b = block(1)
        b["commitments"] = [dict(index=5, uid=1, hotkey="a", stream=True, tao_rao=500)]
        update = dict(
            seq=1,
            uid=1,
            hotkey="a",
            block_number=START,
            extrinsic_index=2,
            head_hash="b",
            prev_head_hash="a",
            commit_timestamp_utc="t",
            applied_at_utc="t",
            norm_capped_count=0,
            update_sha256="d" * 64,
            public_key="stream/updates/00000001_dddddddddddddddd.teu",
        )
        score = dict(
            seq=1,
            hotkey="a",
            loss_before=1,
            loss_after=2,
            delta_loss=-1,
            scored_at_utc="u",
            se=0.1,
        )
        d = dict(
            mode="async_stream",
            updated_at_utc="t",
            network=dict(netuid=3),
            stream=dict(head_seq=1, head_hash="b", updates_scored=0, queue_depth=1),
            recent_updates=[dict(seq=1, status="applied")],
            miners=[dict(uid=1, hotkey="a", weight=0, submissions_scored=0)],
        )

        def snapshot():
            return build(d, [dict(head_hash="a"), update], [score], [b], {})

        self.assertEqual(snapshot()["updates"][0]["status"], "scoring")
        self.assertEqual(snapshot()["miners"][0]["commits"], 2)
        d["recent_updates"] = [dict(score, status="scored")]
        d["stream"]["updates_scored"] = 1
        d["miners"][0]["submissions_scored"] = 1
        self.assertEqual(snapshot()["miners"][0]["wins"], 0)
        self.assertEqual(snapshot()["miners"][0]["total_loss"], -1)
        self.assertNotIn("eval_samples", snapshot()["updates"][0])
        d["updated_at_utc"] = "v"
        score.update(n_seqs=32, total_tokens=49911)
        row = snapshot()["updates"][0]
        self.assertEqual(
            (row["eval_samples"], row["eval_batches"], row["eval_tokens"]),
            (32, 1, 49911),
        )
        for batches in (1, 3):
            score.update(eval_batches=batches)
            row = snapshot()["updates"][0]
            self.assertEqual(row["eval_tokens"], 49911)
            self.assertEqual(row["eval_batches"], batches)
        newer = dict(score, scored_at_utc="w", total_tokens=61000)
        cached = build(d, [dict(head_hash="a"), update], [newer], [b], {}, [{1: score}])
        self.assertEqual(cached["updates"][0]["eval_tokens"], 49911)
        score.update(eval_batches=0)
        self.assertNotIn("eval_tokens", snapshot()["updates"][0])
        score.update(eval_batches=1)
        d["recent_updates"][0].update(
            eval_samples=96, eval_batches=3, eval_tokens=151000
        )
        row = snapshot()["updates"][0]
        self.assertEqual(
            (row["eval_samples"], row["eval_batches"], row["eval_tokens"]),
            (96, 3, 151000),
        )
        d["recent_updates"] = []
        self.assertEqual(snapshot()["updates"][0]["eval_batches"], 1)
        d["recent_updates"] = [dict(score, status="scored", scored_at_utc="v")]
        self.assertNotIn("eval_samples", snapshot()["updates"][0])
        update["public_key"] = "../bad"
        with self.assertRaises(ValueError):
            snapshot()

from __future__ import annotations

import asyncio
import hashlib
import os
import unittest
from datetime import datetime, timedelta, timezone

try:
    import psycopg
except ImportError:
    psycopg = None

from teutonic.evaluation import (
    EarlyStoppingPolicy,
    EvaluatorJobNotFoundError,
)
from teutonic.evaluation.configuration import DatasetManifestSnapshot, canonical_manifest_bytes
from teutonic.evaluation.protocol_v3 import EvaluationRequestV3, result_provenance
from teutonic.validator import (
    EvaluationPolicyConfig,
    SchedulerLockUnavailable,
    ValidatorRepository,
    ValidatorScheduler,
)

DATABASE_URL = os.environ.get("TEUTONIC_TEST_DATABASE_URL")
NOW = datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc)


def policy(**overrides) -> EvaluationPolicyConfig:
    competition = overrides.pop("competition", "main")
    manifest = {
        "format": "teutonic-packed-text-mix", "competition": competition,
        "dataset": {"bucket": "dataset", "key": "teutonic-text/manifest.json", "sha256": "a"*64},
        "sampling": {"bucket": "dataset", "key": "teutonic-text/sampling/test.json", "sha256": "b"*64},
        "categories": [{"dataset": "test", "category": "text", "weight": 1.0}],
        "token_budget": 35000000,
    }
    snapshot = DatasetManifestSnapshot(
        name="fixture",
        manifest_url=f"s3://dataset/teutonic-text/splits/{competition}/" + hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest() + ".json",
        manifest_sha256=hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest(),
        proportion=1.0,
        manifest=manifest,
    )
    values = {
        "policy_version": "horizon-deficit-active-bpb",
        "code_version": "phase5-test",
        "dataset_version": "b" * 64,
        "evaluator_version": "document-evaluator-v3",
        "sampling_seed": 7,
        "bootstrap_seed": 11,
        "n": 0,
        "seq_len": 64,
        "n_bootstrap": 128,
        "alpha": 0.05,
        "delta_threshold": 0.0015,
        "dataset_source": "packed_text",
        "dataset_label": "fixture-v1",
        "shards_per_dataset": 1,
        "dataset_manifests": (snapshot,),
        "long_documents": manifest,
        "lease": timedelta(minutes=2),
        "retry_base_delay": timedelta(seconds=5),
        "max_attempts": 3,
    }
    values.update(overrides)
    return EvaluationPolicyConfig(**values)


def terminal_result(request_payload, *, accepted: bool):
    request = EvaluationRequestV3.from_mapping(request_payload)
    result = result_provenance(
        request,
        started_at=NOW.isoformat(),
        completed_at=(NOW + timedelta(minutes=1)).isoformat(),
        requested_sequences=32,
        completed_sequences=32,
        early_stopped=False,
        hardware={"worker": "fixture-gpu"},
    )
    result.update(
        {
            "accepted": accepted,
            "verdict": "challenger" if accepted else "king",
            "mu_hat": request.limits["delta_threshold"] + .0015 if accepted else 0.0,
            "lcb": request.limits["delta_threshold"] + .0005 if accepted else -0.001,
            "delta_threshold": request.limits["delta_threshold"],
            "scoring_policy": "horizon-deficit-active-bpb", "loss_unit": "bits/byte",
            "aggregation": "byte-weighted", "retention_gates": False, "avg_reference_loss": 1.1,
            "sample_filter": "exclude-both-zero-deficits", "n_sequences": 32,
            "n_scoring_sequences": 20, "n_skipped_sequences": 12,
            "scoring_bytes": 2000, "skipped_bytes": 1200,
            "avg_king_loss": 1.2,
            "avg_challenger_loss": 1.197 if accepted else 1.201,
            "wall_time_s": 60.0,
            "result_artifact_sha256": "f" * 64,
        }
    )
    return result


class FakeEvaluator:
    def __init__(self, result):
        self.result = result
        self.started = []

    async def health(self):
        return {"status": "ok"}

    async def start_attempt(self, request):
        parsed = EvaluationRequestV3.from_mapping(request)
        self.started.append(parsed.request_payload)
        return {"eval_id": parsed.eval_id, "duplicate": False}

    async def events(self, eval_id):
        request = EvaluationRequestV3.from_mapping(self.started[-1])
        yield {
            "evaluation_id": request.evaluation_id,
            "attempt_number": request.attempt_number,
            "type": "progress",
            "data": {
                "phase": "scoring",
                "done": 16,
                "total": 32,
                "provisional_mu_hat": 0.003,
                "provisional_lcb": 0.002,
                "provisional_n_sequences": 16,
                "provisional_n_bootstrap": 128,
                "private_worker_hostname": "must-not-persist",
            },
        }
        yield {
            "evaluation_id": request.evaluation_id,
            "attempt_number": request.attempt_number,
            "type": "verdict",
            "data": self.result(request.request_payload),
        }

    async def status(self, eval_id):
        return {"eval_id": eval_id, "state": "running"}


class RecoveryEvaluator:
    def __init__(self, request, *, lost=False):
        self.request = request
        self.lost = lost

    async def health(self):
        return {"status": "ok"}

    async def status(self, eval_id):
        if self.lost:
            raise EvaluatorJobNotFoundError(eval_id)
        return {
            "eval_id": eval_id,
            "state": "completed",
            "verdict": terminal_result(self.request, accepted=False),
        }


class UnavailableEvaluator:
    async def health(self):
        raise ConnectionError("GPU tunnel unavailable")


class ReuseLimitEvaluator(FakeEvaluator):
    async def events(self, eval_id):
        request = EvaluationRequestV3.from_mapping(self.started[-1])
        yield {
            "evaluation_id": request.evaluation_id,
            "attempt_number": request.attempt_number,
            "type": "error",
            "data": {
                "error": (
                    "challenger safetensors SHA-256 private-digest has already completed "
                    "3 evals; maximum allowed is 3"
                ),
            },
        }


class LegacyDuplicateEvaluator(FakeEvaluator):
    async def events(self, eval_id):
        request = EvaluationRequestV3.from_mapping(self.started[-1])
        yield {
            "evaluation_id": request.evaluation_id,
            "attempt_number": request.attempt_number,
            "type": "error",
            "data": {
                "code": "evaluation_failed",
                "error": "challenger .safetensors are identical to the king",
            },
        }


class DispatchOutageEvaluator(FakeEvaluator):
    def __init__(self, result):
        super().__init__(result)
        self.dispatches = []

    async def start_attempt(self, request):
        parsed = EvaluationRequestV3.from_mapping(request)
        self.dispatches.append(parsed.request_payload)
        if len(self.dispatches) == 1:
            raise ConnectionError("connecterror: GPU tunnel unavailable")
        self.started.append(parsed.request_payload)
        return {"eval_id": parsed.eval_id, "duplicate": False}


class AbsentEvaluator(FakeEvaluator):
    def __init__(self, result):
        super().__init__(result)
        self.lookups = []

    async def status(self, eval_id):
        self.lookups.append(eval_id)
        raise EvaluatorJobNotFoundError(eval_id)


class AcceptedEvaluator(FakeEvaluator):
    def __init__(self, request, result, *, state="running"):
        super().__init__(result)
        self.started = [request]
        self.posts = []
        self.lookups = []
        self.state = state

    async def start_attempt(self, request):
        self.posts.append(request)
        parsed = EvaluationRequestV3.from_mapping(request)
        for existing in self.started:
            if existing["evaluation_id"] == request["evaluation_id"]:
                assert existing == request, "payload mutated under existing evaluator identity"
                return {"eval_id": parsed.eval_id, "duplicate": True}
        return await super().start_attempt(request)

    async def status(self, eval_id):
        self.lookups.append(eval_id)
        return {"state": self.state, "verdict": self.result(self.started[-1]), "code": "worker_lost"}


class InterruptedEvaluator(AcceptedEvaluator):
    def __init__(self, request, result, *, fail_status):
        super().__init__(request, result)
        self.fail_status = fail_status
        self.interrupted = True

    async def status(self, eval_id):
        if self.interrupted and self.fail_status:
            raise ConnectionError("connecterror")
        return await super().status(eval_id)

    async def events(self, eval_id):
        if self.interrupted:
            raise ConnectionError("connecterror")
        async for event in super().events(eval_id):
            yield event


@unittest.skipUnless(DATABASE_URL and psycopg, "TEUTONIC_TEST_DATABASE_URL and psycopg required")
class ValidatorSchedulerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.connection = psycopg.connect(DATABASE_URL, autocommit=True)
        cls.second_connection = psycopg.connect(DATABASE_URL, autocommit=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.second_connection.close()
        cls.connection.close()

    def setUp(self) -> None:
        self.connection.execute(
            """
            TRUNCATE TABLE
                control_plane.service_instances,
                control_plane.notification_outbox,
                control_plane.weight_publications,
                control_plane.model_promotions,
                control_plane.evaluations,
                control_plane.king_reigns,
                control_plane.competitions,
                control_plane.controller_jobs,
                control_plane.verified_uploads,
                control_plane.upload_files,
                control_plane.uploads,
                control_plane.credential_generations,
                control_plane.r2_parent_tokens,
                control_plane.registrations,
                control_plane.metagraph_uid_assignments,
                control_plane.metagraph_snapshots,
                control_plane.chain_cursors
            RESTART IDENTITY CASCADE
            """
        )
        for block in (100, 101, 103):
            snapshot = self.connection.execute(
                """
                INSERT INTO control_plane.metagraph_snapshots (
                    netuid, chain_generation, finalized_block, finalized_block_hash,
                    snapshot_checksum, uid_count, is_complete, observed_at
                ) VALUES (306, 'test', %s, %s, %s, 4, true, %s)
                RETURNING snapshot_id
                """,
                (block, f"0x{block:064x}", f"{block:064x}", NOW),
            ).fetchone()[0]
            with self.connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO control_plane.metagraph_uid_assignments
                        (snapshot_id, uid, hotkey, coldkey, registration_block)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    [
                        (snapshot, uid, f"hotkey-{uid}", f"coldkey-{uid}", block)
                        for uid in (1, 2, 3, 4)
                    ],
                )
        competition = self.connection.execute(
            """
            INSERT INTO control_plane.competitions (netuid, chain_generation, name)
            VALUES (306, 'test', 'quasar') RETURNING competition_id
            """
        ).fetchone()[0]
        king = self.connection.execute(
            """
            INSERT INTO control_plane.king_reigns (
                competition_id, reign_number, model_digest, public_bucket, public_prefix,
                hotkey, uid, crowned_at, crowned_finalized_block, operator_provenance
            ) VALUES (%s, 0, %s, 'public-models', %s, 'genesis-hotkey', 0, %s, 100, 'test')
            RETURNING reign_id
            """,
            (competition, "a" * 64, f"models/sha256/{'a' * 64}/", NOW),
        ).fetchone()[0]
        self.connection.execute(
            "UPDATE control_plane.competitions SET current_reign_id = %s WHERE competition_id = %s",
            (king, competition),
        )
        self.competition_id = competition
        self.connection.execute(
            """
            INSERT INTO control_plane.evaluation_early_stopping_policies (
                competition_id, enabled, min_fraction, advantage_quantile,
                margin, check_interval
            ) VALUES (%s, false, 0.4, 0.95, 0.0, 100)
            """,
            (competition,),
        )
        self.genesis_reign_id = king
        self.uploads = [
            self._seed_upload(uid=uid, block=block, extrinsic=extrinsic, event=event)
            for uid, block, extrinsic, event in (
                (1, 103, 0, 0),
                (2, 101, 2, 1),
                (3, 101, 2, 0),
            )
        ]
        self.repository = self._repository(self.connection, "validator-a")
        self.repository.acquire_lock()

    def tearDown(self) -> None:
        self.repository.release_lock()

    def _repository(self, connection, instance_id):
        return ValidatorRepository(
            connection,
            netuid=306,
            chain_generation="test",
            competition="quasar",
            instance_id=instance_id,
            public_model_bucket="public-models",
        )

    def _seed_upload(self, *, uid, block, extrinsic, event):
        registration_id = f"{uid:064x}"
        digest = f"{uid + 1:064x}"
        self.connection.execute(
            """
            INSERT INTO control_plane.registrations (
                registration_id, netuid, chain_generation, uid, hotkey,
                first_seen_finalized_block, last_seen_finalized_block, model_prefix, state
            ) VALUES (%s, 306, 'test', %s, %s, 100, 103, %s, 'active')
            """,
            (registration_id, uid, f"hotkey-{uid}", f"models/registrations/{registration_id}/"),
        )

        self.connection.execute(
            """
            INSERT INTO control_plane.r2_parent_tokens (
                registration_id, cloudflare_token_id, access_key_id, state, activated_at
            ) VALUES (%s, %s, %s, 'active', %s)
            """,
            (registration_id, f"cloudflare-token-{uid}", f"access-key-{uid}", NOW),
        )
        upload = self.connection.execute(
            """
            INSERT INTO control_plane.uploads (
                registration_id, chain_generation, signalling_hotkey, ready_payload,
                ready_finalized_block, ready_extrinsic_index, ready_event_index,
                manifest_sha256, manifest_signature_verified, model_digest, model_name,
                object_count, total_size_bytes, state, ready_at
            ) VALUES (%s, 'test', %s, 'r2ready:v1', %s, %s, %s, %s, true, %s,
                      %s, 2, 1024, 'ready_for_evaluation', %s)
            RETURNING upload_id
            """,
            (
                registration_id,
                f"hotkey-{uid}",
                block,
                extrinsic,
                event,
                f"{uid + 10:064x}",
                digest,
                f"model-{uid}",
                NOW,
            ),
        ).fetchone()[0]
        self.connection.execute(
            """
            INSERT INTO control_plane.verified_uploads (
                upload_id, immutable_bucket, immutable_prefix, model_digest,
                manifest_sha256, object_count, total_size_bytes, verified_at
            ) VALUES (%s, 'private-models', %s, %s, %s, 2, 1024, %s)
            """,
            (
                upload,
                f"models/registrations/{registration_id}/",
                digest,
                f"{uid + 10:064x}",
                NOW,
            ),
        )
        return upload

    def _create_specialist(self, key):
        from psycopg.rows import dict_row

        from teutonic.evaluation.configuration import store_evaluation_configuration

        competition = self.connection.execute(
            "INSERT INTO control_plane.competitions(netuid,chain_generation,name,competition_key,main_competition_id) VALUES (306,'test',%s,%s,%s) RETURNING competition_id",
            (key, key, self.competition_id),
        ).fetchone()[0]
        if key == "main2" or key.startswith("mix"):
            self.connection.execute(
                "UPDATE control_plane.competitions SET starting_reign_id=%s WHERE competition_id=%s",
                (self.genesis_reign_id, competition),
            )
        self.connection.execute(
            "INSERT INTO control_plane.evaluation_early_stopping_policies(competition_id,enabled,check_interval) VALUES (%s,false,8)",
            (competition,),
        )
        original_factory = self.connection.row_factory
        self.connection.row_factory = dict_row
        try:
            store_evaluation_configuration(
                self.connection,
                netuid=306,
                chain_generation="test",
                competition=key,
                dataset_label=key,
                n=0,
                delta_threshold=0.007,
                manifests=policy(competition=key).dataset_manifests,
                shards_per_dataset=1,
                long_documents=policy(competition=key).long_documents,
            )
        finally:
            self.connection.row_factory = original_factory
        return competition

    def test_specialist_first_win_preserves_main_and_publishes_global_weights(self):
        from teutonic.validator.runtime import CrownCoordinator, FinalizedMetagraph
        from teutonic.weights.repository import WeightPublicationRepository

        split = self._create_specialist("math")
        self.connection.execute(
            "UPDATE control_plane.uploads SET competition_key='math' WHERE upload_id=%s",
            (self.uploads[2],),
        )
        self.connection.execute(
            "UPDATE control_plane.competitions SET reward_main_hotkeys=%s WHERE competition_id=%s",
            (["genesis-hotkey", "old-1", "old-2", "old-3", "old-4"], self.competition_id),
        )
        first = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(first.competition_id, str(split))
        self.assertEqual(first.claimed_king_reign_id, str(self.genesis_reign_id))
        self.assertEqual(first.request["limits"]["delta_threshold"], 0.007)
        self.assertEqual(first.request["early_stopping"]["check_interval"], 8)
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
        promotion = self._accept_and_promote(first)

        class Chain:
            def snapshot(self):
                return FinalizedMetagraph(
                    110,
                    {
                        "genesis-hotkey": 0,
                        "old-1": 5,
                        "old-2": 6,
                        "old-3": 7,
                        "old-4": 8,
                        "hotkey-3": 3,
                    },
                )

        reign = CrownCoordinator(self.repository, Chain())(str(promotion))
        self.assertIsNotNone(reign)
        current, ended = self.connection.execute(
            "SELECT c.current_reign_id,k.ended_at FROM control_plane.competitions c JOIN control_plane.king_reigns k ON k.reign_id=c.current_reign_id WHERE c.competition_id=%s",
            (self.competition_id,),
        ).fetchone()
        self.assertEqual(current, self.genesis_reign_id)
        self.assertIsNone(ended)
        self.assertEqual(
            self.connection.execute(
                "SELECT previous_reign_id FROM control_plane.king_reigns WHERE reign_id=%s",
                (reign,),
            ).fetchone()[0],
            None,
        )
        publisher = WeightPublicationRepository(
            self.connection,
            netuid=306,
            chain_generation="test",
            competition="quasar",
            instance_id="test-publisher",
        )
        publisher.acquire_lock()
        try:
            plan = publisher.claim_next(now=NOW, lease=timedelta(minutes=1), current_block=110)
            self.assertEqual(plan.source_reign_id, reign)
            self.assertEqual(plan.competition_id, str(self.competition_id))
            self.assertTrue(publisher.is_current(plan))
            self.assertEqual(plan.normalized_weights, (0.25, 0.2, 0.2, 0.2, 0.15))
        finally:
            publisher.release_lock()
        self.assertEqual(
            self.connection.execute(
                "SELECT current_weight FROM control_plane.dashboard_current_king WHERE competition='quasar'"
            ).fetchone()[0],
            0.25,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT current_weight FROM control_plane.dashboard_current_king WHERE competition='math'"
            ).fetchone()[0],
            0.15,
        )
        second = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(second.competition_id, str(self.competition_id))
        self.assertEqual(second.upload_id, str(self.uploads[1]))

    def test_same_coldkey_reuse_crowns_distinct_hotkeys_and_unblocks_global_queue(self):
        from teutonic.promotion import PromotionRepository, PromotionWorker
        from teutonic.validator.runtime import CrownCoordinator, FinalizedMetagraph

        self.connection.execute(
            """UPDATE control_plane.metagraph_uid_assignments SET coldkey='original-coldkey'
                WHERE uid IN (1,2,3)"""
        )
        for key in ("math", "code"):
            self._create_specialist(key)
        for key, upload in zip(("math", "code", "main"), reversed(self.uploads)):
            self.connection.execute(
                "UPDATE control_plane.uploads SET competition_key=%s,model_digest=%s WHERE upload_id=%s",
                (key, f"{4:064x}", upload),
            )
            self.connection.execute(
                "UPDATE control_plane.verified_uploads SET model_digest=%s WHERE upload_id=%s",
                (f"{4:064x}", upload),
            )
        self.connection.execute(
            "UPDATE control_plane.competitions SET reward_main_hotkeys=%s WHERE competition_id=%s",
            (["genesis-hotkey", "old-1", "old-2", "old-3", "old-4"], self.competition_id),
        )

        class Chain:
            def snapshot(self):
                return FinalizedMetagraph(120, {
                    "genesis-hotkey": 0, "hotkey-1": 1, "hotkey-2": 2, "hotkey-3": 3,
                    "old-1": 5, "old-2": 6, "old-3": 7, "old-4": 8,
                })

        coordinator = CrownCoordinator(self.repository, Chain())
        promotions = PromotionRepository(
            self.connection, netuid=306, chain_generation="test", competition="quasar",
            instance_id="reuse-promotion-worker",
        )
        promotions.acquire_lock()
        try:
            # Storage completion is fixture-controlled here; the worker integration
            # tests cover real copy/verify/delete. Reused artifacts need no I/O.
            worker = PromotionWorker(promotions, object(), object(), clock=lambda: NOW,
                                     on_winner_promoted=coordinator)
            for expected_uid in (3, 2, 1):
                claim = self.repository.claim_next(now=NOW, policy=policy())
                self.assertIsNotNone(claim)
                self.assertEqual(claim.request["miner"]["uid"], expected_uid)
                promotion = self._accept_and_promote(claim)
                if expected_uid == 3:
                    self.connection.execute(
                        "UPDATE control_plane.uploads SET state='promoted' WHERE upload_id=%s",
                        (claim.upload_id,),
                    )
                self.assertEqual(promotions.pending_winner_crowns(), (str(promotion),))
                self.assertTrue(worker.run_one(propagate=True))
                self.assertEqual(self.connection.execute(
                    "SELECT hotkey,uid,accepted_upload_id FROM control_plane.king_reigns WHERE causing_evaluation_id=%s",
                    (claim.evaluation_id,),
                ).fetchone(), (f"hotkey-{expected_uid}", expected_uid, self.uploads[expected_uid - 1]))
                self.assertEqual(self.connection.execute(
                    "SELECT state FROM control_plane.uploads WHERE upload_id=%s", (claim.upload_id,)
                ).fetchone()[0], "accepted")
                self.assertFalse(worker.run_one(propagate=True))
            self.assertEqual(self.connection.execute(
                "SELECT count(*) FROM control_plane.model_promotions"
            ).fetchone()[0], 1)
            rewards = self.repository.current_weight_policy()
            self.assertEqual(dict(zip(rewards["policy_hotkeys"], rewards["policy_weights"])), {
                "hotkey-1": 0.3, "genesis-hotkey": 0.2, "old-1": 0.2,
                "hotkey-3": 0.15, "hotkey-2": 0.15,
            })
            next_upload = self._seed_upload(uid=4, block=103, extrinsic=1, event=0)
            next_claim = self.repository.claim_next(now=NOW, policy=policy())
            self.assertEqual(next_claim.upload_id, str(next_upload))
        finally:
            promotions.release_lock()

    def test_foreign_copy_is_rejected_before_dispatch_and_queue_advances(self):
        from teutonic.validator.runtime import CrownCoordinator, FinalizedMetagraph

        self._create_specialist("math")
        self.connection.execute(
            "UPDATE control_plane.uploads SET competition_key='math' WHERE upload_id=%s",
            (self.uploads[2],),
        )
        first = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(first)

        class Chain:
            def snapshot(self):
                return FinalizedMetagraph(120, {"genesis-hotkey": 0, "hotkey-3": 3})

        CrownCoordinator(self.repository, Chain())(str(promotion))
        for table in ("uploads", "verified_uploads"):
            self.connection.execute(
                f"UPDATE control_plane.{table} SET model_digest=%s WHERE upload_id=%s",
                (f"{4:064x}", self.uploads[1]),
            )
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
        self.assertEqual(self.connection.execute(
            """SELECT e.state,e.public_error_code,e.started_at,e.evaluator_job_id,u.state
                 FROM control_plane.evaluations e JOIN control_plane.uploads u USING(upload_id)
                WHERE e.upload_id=%s""", (self.uploads[1],),
        ).fetchone(), ("terminal_failure", "model_copy", None, None, "evaluation_failed"))
        self.assertEqual(self.connection.execute(
            "SELECT upload_id FROM control_plane.model_promotions WHERE promotion_id=%s",
            (promotion,),
        ).fetchone()[0], self.uploads[2])
        self.assertEqual(self.connection.execute(
            "SELECT count(*) FROM control_plane.weight_publications"
        ).fetchone()[0], 1)
        next_claim = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(next_claim.upload_id, str(self.uploads[0]))

    def test_all_split_crowns_then_main_win_complete_gradual_transition(self):
        from teutonic.validator.runtime import CrownCoordinator, FinalizedMetagraph
        from teutonic.weights.repository import WeightPublicationRepository

        for key, upload in zip(("math", "code", "text"), reversed(self.uploads)):
            self._create_specialist(key)
            self.connection.execute(
                "UPDATE control_plane.uploads SET competition_key=%s WHERE upload_id=%s",
                (key, upload),
            )
        self.connection.execute(
            "UPDATE control_plane.competitions SET reward_main_hotkeys=%s WHERE competition_id=%s",
            (["genesis-hotkey", "old-1", "old-2", "old-3", "old-4"], self.competition_id),
        )

        class Chain:
            def snapshot(self):
                return FinalizedMetagraph(
                    120,
                    {
                        "genesis-hotkey": 0,
                        "old-1": 5,
                        "old-2": 6,
                        "old-3": 7,
                        "old-4": 8,
                        "hotkey-1": 1,
                        "hotkey-2": 2,
                        "hotkey-3": 3,
                        "hotkey-4": 4,
                    },
                )

        coordinator = CrownCoordinator(self.repository, Chain())
        for expected in (
            (0.25, 0.2, 0.2, 0.2, 0.15),
            (0.3, 0.2, 0.2, 0.15, 0.15),
            (0.4, 0.15, 0.15, 0.15, 0.15),
        ):
            claim = self.repository.claim_next(now=NOW, policy=policy())
            promotion = self._accept_and_promote(claim)
            reign = coordinator(str(promotion))
            self.assertEqual(coordinator(str(promotion)), reign)
            state = self.repository.current_weight_policy()
            self.assertEqual(state["policy_weights"], expected)
            self.assertAlmostEqual(sum(state["policy_weights"]), 1)
        self._seed_upload(uid=4, block=103, extrinsic=1, event=0)
        main_claim = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(main_claim.competition_id, str(self.competition_id))
        promotion = self._accept_and_promote(main_claim)
        main_reign = coordinator(str(promotion))
        state = self.repository.current_weight_policy()
        self.assertEqual(
            state["policy_hotkeys"],
            ("hotkey-4", "genesis-hotkey", "hotkey-3", "hotkey-2", "hotkey-1"),
        )
        self.assertEqual(state["policy_weights"], (0.4, 0.15, 0.15, 0.15, 0.15))
        publisher = WeightPublicationRepository(
            self.connection,
            netuid=306,
            chain_generation="test",
            competition="quasar",
            instance_id="aggregate",
        )
        publisher.acquire_lock()
        try:
            plan = publisher.claim_next(now=NOW, lease=timedelta(minutes=1), current_block=120)
            self.assertEqual(plan.source_reign_id, main_reign)
            self.assertEqual(plan.normalized_weights, (0.4, 0.15, 0.15, 0.15, 0.15))
            old_states = self.connection.execute(
                "SELECT state FROM control_plane.weight_publications WHERE source_reign_id<>%s",
                (main_reign,),
            ).fetchall()
            self.assertTrue(all(state == ("superseded",) for state in old_states))
        finally:
            publisher.release_lock()

    def test_specialist_rejection_and_retry_keep_baseline_and_configuration(self):
        self._create_specialist("math")
        self.connection.execute(
            "UPDATE control_plane.uploads SET competition_key='math' WHERE upload_id=%s",
            (self.uploads[2],),
        )
        first = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            first.evaluation_id, evaluator_job_id=first.eval_id, now=NOW, lease=timedelta(minutes=1)
        )
        self.repository.fail_attempt(
            first.evaluation_id,
            now=NOW,
            failure_class="transient_infrastructure",
            public_error_code="worker_lost",
            retry=True,
            retry_delay=timedelta(0),
        )
        self.connection.execute(
            "UPDATE control_plane.evaluation_configs SET delta_threshold=.1 WHERE competition_id=%s",
            (first.competition_id,),
        )
        retry = self.repository.claim_next(now=NOW, policy=policy())
        for key in ("dataset", "limits", "king", "sampling", "versions", "early_stopping"):
            self.assertEqual(retry.request[key], first.request[key])
        self.assertEqual(retry.attempt_number, 2)
        self.repository.complete_verdict(
            retry.evaluation_id,
            result=terminal_result(retry.request, accepted=False),
            now=NOW,
            publish_non_winning=False,
        )
        self.assertIsNone(
            self.connection.execute(
                "SELECT current_reign_id FROM control_plane.competitions WHERE competition_id=%s",
                (first.competition_id,),
            ).fetchone()[0]
        )

    def test_dashboard_queue_does_not_duplicate_main_submissions_into_splits(self):
        self._create_specialist("math")
        self.connection.execute(
            "UPDATE control_plane.uploads SET competition_key='math' WHERE upload_id=%s",
            (self.uploads[2],),
        )
        rows = self.connection.execute(
            "SELECT competition,count(*) FROM control_plane.dashboard_queue GROUP BY competition ORDER BY competition"
        ).fetchall()
        self.assertEqual(rows, [("math", 1), ("quasar", 2)])

    def test_disabled_early_stopping_policy_is_loaded_and_bound_to_claim(self):
        loaded = self.repository.load_early_stopping_policy()
        self.assertEqual(
            loaded,
            EarlyStoppingPolicy(
                enabled=False,
                min_fraction=0.4,
                advantage_quantile=0.95,
                margin=0.0,
                check_interval=100,
            ),
        )
        claim = self.repository.claim_next(
            now=NOW,
            policy=policy(early_stopping=loaded),
        )
        self.assertIsNotNone(claim)
        parsed = EvaluationRequestV3.from_mapping(claim.request)
        self.assertEqual(parsed.early_stopping, loaded.request_dict())
        row = self.connection.execute(
            "SELECT thresholds FROM control_plane.evaluations WHERE evaluation_id = %s",
            (claim.evaluation_id,),
        ).fetchone()
        self.assertEqual(row[0]["early_stopping"], loaded.request_dict())

    def _accept_and_promote(self, claim):
        self.repository.complete_verdict(
            claim.evaluation_id,
            result=terminal_result(claim.request, accepted=True),
            now=NOW + timedelta(minutes=1),
            publish_non_winning=False,
        )
        promotion = self.connection.execute(
            "SELECT promotion_id FROM control_plane.model_promotions WHERE evaluation_id = %s",
            (claim.evaluation_id,),
        ).fetchone()[0]
        self.connection.execute(
            """
            UPDATE control_plane.model_promotions
               SET state = 'promoted', public_verified_at = %s, private_deleted_at = %s,
                   promoted_at = %s
             WHERE promotion_id = %s
            """,
            (NOW, NOW, NOW, promotion),
        )
        return promotion


    def _stale_fixture(self, key):
        # Each subtest gets a fresh database and scheduler lock.
        self.tearDown()
        self.setUp()
        competition = self.competition_id if key == "main" else self._create_specialist(key)
        self.connection.execute(
            "UPDATE control_plane.uploads SET state='rejected' WHERE upload_id<>%s",
            (self.uploads[2],),
        )
        self.connection.execute(
            "UPDATE control_plane.uploads SET competition_key=%s WHERE upload_id=%s",
            (key, self.uploads[2]),
        )
        return competition

    def _replace_test_king(self, competition, digest="e" * 64):
        row = self.connection.execute(
            "SELECT current_reign_id,next_reign_number FROM control_plane.competitions WHERE competition_id=%s",
            (competition,),
        ).fetchone()
        self.connection.execute(
            "UPDATE control_plane.king_reigns SET ended_at=%s,replacement_reason='test' WHERE reign_id=%s",
            (NOW + timedelta(seconds=1), row[0]),
        )
        reign = self.connection.execute(
            """INSERT INTO control_plane.king_reigns (
                   competition_id,reign_number,model_digest,public_bucket,public_prefix,
                   hotkey,uid,previous_reign_id,crowned_at,crowned_finalized_block,operator_provenance)
               VALUES (%s,%s,%s,'public-models',%s,'replacement',99,%s,%s,110,'test')
               RETURNING reign_id""",
            (competition, row[1], digest, f"models/sha256/{digest}/", row[0], NOW),
        ).fetchone()[0]
        self.connection.execute(
            "UPDATE control_plane.competitions SET current_reign_id=%s,next_reign_number=next_reign_number+1 WHERE competition_id=%s",
            (reign, competition),
        )
        return str(reign)

    def _defer_test_claim(self, claim):
        self.repository.defer_dispatch(
            claim.evaluation_id,
            now=NOW,
            public_error_code="connecterror",
            retry_delay=timedelta(0),
        )

    def _stale_scheduler(self, evaluator, *, max_attempts=1):
        async def preflight(_request):
            return None

        return ValidatorScheduler(
            self.repository,
            evaluator,
            policy=policy(max_attempts=max_attempts),
            preflight=preflight,
            clock=lambda: NOW + timedelta(minutes=3),
        )

    @staticmethod
    def _split_result(request, accepted=False):
        result = terminal_result(request, accepted=accepted)
        result["delta_threshold"] = request["limits"]["delta_threshold"]
        return result

    def test_split_deferred_baselines_refresh_after_fallback_and_existing_king(self):
        for key in ("code", "math", "text", "mix06"):
            for own_king in (False, True):
                with self.subTest(key=key, own_king=own_king):
                    competition = self._stale_fixture(key)
                    if own_king:
                        self._replace_test_king(competition, "d" * 64)
                    first = self.repository.claim_next(now=NOW, policy=policy(max_attempts=1))
                    self._defer_test_claim(first)
                    reign = self._replace_test_king(competition)
                    evaluator = AbsentEvaluator(self._split_result)
                    scheduler = self._stale_scheduler(evaluator)
                    self.assertTrue(asyncio.run(scheduler.run_once()))
                    self.assertEqual(evaluator.lookups, [first.eval_id])
                    self.assertEqual(evaluator.started, [])
                    self.assertTrue(asyncio.run(scheduler.run_once()))
                    self.assertEqual(len(evaluator.started), 1)
                    fresh = evaluator.started[0]
                    self.assertNotEqual(fresh["evaluation_id"], first.evaluation_id)
                    self.assertEqual(fresh["king"]["expected_digest"], "e" * 64)
                    self.assertEqual(fresh["limits"]["delta_threshold"], 0.007)
                    rows = self.connection.execute(
                        "SELECT claimed_king_reign_id::text,state,public_error_code,request_payload FROM control_plane.evaluations WHERE upload_id=%s ORDER BY attempt_number",
                        (first.upload_id,),
                    ).fetchall()
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(rows[0][1:3], ("terminal_failure", "stale_king"))
                    self.assertEqual(rows[0][3], first.request)
                    self.assertEqual(rows[1][:3], (reign, "completed", None))
                    self.assertEqual(
                        self.repository.retry_attempt_number(fresh["evaluation_id"]), 1
                    )

    def test_split_unchanged_deferred_baseline_preserves_identity(self):
        for key in ("code", "math", "text", "main"):
            with self.subTest(key=key):
                self._stale_fixture(key)
                first = self.repository.claim_next(now=NOW, policy=policy())
                self._defer_test_claim(first)
                evaluator = AbsentEvaluator(self._split_result)
                self.assertTrue(asyncio.run(self._stale_scheduler(evaluator).run_once()))
                self.assertEqual(evaluator.started, [first.request])
                self.assertEqual(evaluator.lookups, [])

    def test_split_stale_dispatch_reconciles_accepted_work_before_replacement(self):
        for key in ("code", "math", "text"):
            for state in ("running", "completed", "failed"):
                with self.subTest(key=key, state=state):
                    competition = self._stale_fixture(key)
                    first = self.repository.claim_next(now=NOW, policy=policy())
                    self._defer_test_claim(
                        first
                    )  # POST accepted, response lost: started_at is NULL.
                    self._replace_test_king(competition)
                    evaluator = AcceptedEvaluator(first.request, self._split_result, state=state)
                    scheduler = self._stale_scheduler(evaluator)
                    self.assertTrue(asyncio.run(scheduler.run_once()))
                    self.assertEqual(evaluator.posts, [])
                    self.assertEqual(evaluator.lookups, [first.eval_id])
                    row = self.connection.execute(
                        "SELECT state,failure_code FROM control_plane.uploads WHERE upload_id=%s",
                        (first.upload_id,),
                    ).fetchone()
                    self.assertEqual(row, ("retry_pending", "stale_king"))
                    self.assertTrue(asyncio.run(scheduler.run_once()))
                    self.assertEqual(len(evaluator.posts), 1)
                    self.assertNotEqual(evaluator.posts[0]["evaluation_id"], first.evaluation_id)

    def test_split_ambiguous_status_and_stream_failures_preserve_identity(self):
        for fail_status in (True, False):
            with self.subTest(fail_status=fail_status):
                competition = self._stale_fixture("code")
                first = self.repository.claim_next(now=NOW, policy=policy())
                self._defer_test_claim(first)
                self._replace_test_king(competition)
                evaluator = InterruptedEvaluator(
                    first.request, self._split_result, fail_status=fail_status
                )
                scheduler = self._stale_scheduler(evaluator)
                self.assertTrue(asyncio.run(scheduler.run_once()))
                self.assertEqual(evaluator.posts, [])
                self.assertEqual(
                    self.connection.execute(
                        "SELECT count(*) FROM control_plane.evaluations WHERE upload_id=%s",
                        (first.upload_id,),
                    ).fetchone()[0],
                    1,
                )
                evaluator.interrupted = False
                if fail_status:
                    self.connection.execute(
                        "UPDATE control_plane.evaluations SET next_retry_at=%s", (NOW,)
                    )
                    self.assertTrue(asyncio.run(scheduler.run_once()))
                else:
                    self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
                self.assertEqual(evaluator.posts, [])
                self.assertEqual(
                    self.connection.execute(
                        "SELECT failure_code FROM control_plane.uploads WHERE upload_id=%s",
                        (first.upload_id,),
                    ).fetchone()[0],
                    "stale_king",
                )

    def test_split_stale_winning_and_losing_results_requeue_and_keep_history(self):
        for key in ("code", "math", "text"):
            for accepted in (False, True):
                with self.subTest(key=key, accepted=accepted):
                    competition = self._stale_fixture(key)
                    first = self.repository.claim_next(now=NOW, policy=policy())
                    reign = self._replace_test_king(competition)
                    result = self._split_result(first.request, accepted=accepted)
                    self.assertEqual(
                        self.repository.complete_verdict(
                            first.evaluation_id,
                            result=result,
                            now=NOW,
                            publish_non_winning=True,
                        ),
                        "stale_king",
                    )
                    self.assertEqual(
                        self.repository.complete_verdict(
                            first.evaluation_id,
                            result=result,
                            now=NOW,
                            publish_non_winning=True,
                        ),
                        "stale_king",
                    )  # Replay must not create a promotion or overwrite the result.
                    self.assertEqual(
                        self.connection.execute(
                            "SELECT state,verdict_summary,public_error_code FROM control_plane.evaluations WHERE evaluation_id=%s",
                            (first.evaluation_id,),
                        ).fetchone(),
                        ("completed", result, "stale_king"),
                    )
                    self.assertEqual(
                        self.connection.execute(
                            "SELECT count(*) FROM control_plane.model_promotions"
                        ).fetchone()[0],
                        0,
                    )
                    fresh = self.repository.claim_next(now=NOW, policy=policy(max_attempts=1))
                    self.assertEqual(fresh.claimed_king_reign_id, reign)
                    self.assertNotEqual(fresh.evaluation_id, first.evaluation_id)

    def test_split_known_failure_refreshes_frozen_baseline_but_counts_failure(self):
        competition = self._stale_fixture("code")
        first = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            first.evaluation_id, evaluator_job_id=first.eval_id, now=NOW, lease=policy().lease
        )
        self.repository.fail_attempt(
            first.evaluation_id,
            now=NOW,
            failure_class="transient_infrastructure",
            public_error_code="worker_lost",
            retry=True,
        )
        reign = self._replace_test_king(competition)
        second = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(second.claimed_king_reign_id, reign)
        self.assertEqual(second.request["king"]["expected_digest"], "e" * 64)
        self.assertEqual(self.repository.retry_attempt_number(second.evaluation_id), 2)

    def test_split_replacement_preserves_remaining_failure_retry_budget(self):
        competition = self._stale_fixture("code")
        first = self.repository.claim_next(now=NOW, policy=policy())
        self._defer_test_claim(first)
        self._replace_test_king(competition)
        scheduler = self._stale_scheduler(AbsentEvaluator(self._split_result), max_attempts=2)
        asyncio.run(scheduler.run_once())
        second = self.repository.claim_next(now=NOW, policy=policy(max_attempts=2))
        self.repository.start_evaluating(
            second.evaluation_id, evaluator_job_id=second.eval_id, now=NOW, lease=policy().lease
        )
        scheduler._persist_error(second, ConnectionError("connecterror"))
        # A real accepted failure spends one retry; the baseline replacement did not.
        self.connection.execute(
            "UPDATE control_plane.evaluations SET next_retry_at=%s WHERE evaluation_id=%s",
            (NOW, second.evaluation_id),
        )
        third = self.repository.claim_next(now=NOW, policy=policy(max_attempts=2))
        self.assertEqual(self.repository.retry_attempt_number(third.evaluation_id), 2)
        scheduler._persist_error(third, ConnectionError("connecterror"))
        self.assertEqual(
            self.connection.execute(
                "SELECT state FROM control_plane.uploads WHERE upload_id=%s", (first.upload_id,)
            ).fetchone()[0],
            "evaluation_failed",
        )

    def test_split_promotion_and_coronation_gate_deferred_dispatch(self):
        for key in ("code", "math", "text"):
            with self.subTest(key=key):
                self._stale_fixture(key)
                deferred = self.repository.claim_next(now=NOW, policy=policy())
                self._defer_test_claim(deferred)
                self.connection.execute(
                    "UPDATE control_plane.uploads SET ready_finalized_block=103 WHERE upload_id=%s",
                    (deferred.upload_id,),
                )
                self.connection.execute(
                    "UPDATE control_plane.uploads SET state='ready_for_evaluation',competition_key=%s WHERE upload_id=%s",
                    (key, self.uploads[1]),
                )
                winner = self.repository.claim_next(now=NOW, policy=policy())
                self.repository.complete_verdict(
                    winner.evaluation_id,
                    result=terminal_result(winner.request, accepted=True),
                    now=NOW,
                    publish_non_winning=False,
                )
                self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
                promotion = self._accept_and_promote(winner)
                self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
                self.connection.execute(
                    "UPDATE control_plane.uploads SET state='promoted' WHERE upload_id=%s",
                    (winner.upload_id,),
                )
                self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
                reign = self._crown_test_promotion(promotion)
                evaluator = AbsentEvaluator(self._split_result)
                scheduler = self._stale_scheduler(evaluator)
                asyncio.run(scheduler.run_once())
                asyncio.run(scheduler.run_once())
                self.assertEqual(len(evaluator.started), 1)
                self.assertEqual(
                    evaluator.started[0]["king"]["expected_digest"],
                    winner.request["challenger"]["expected_digest"],
                )
                self.assertEqual(
                    self.connection.execute(
                        "SELECT claimed_king_reign_id::text FROM control_plane.evaluations WHERE evaluation_id=%s",
                        (evaluator.started[0]["evaluation_id"],),
                    ).fetchone()[0],
                    reign,
                )

    def _crown_test_promotion(self, promotion):
        return self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=["hotkey-2"],
            target_hotkeys=["hotkey-2"],
            target_uids=[2],
            normalized_weights=[1.0],
        )

    def test_split_stale_coronation_requeues_without_charging_retry(self):
        competition = self._stale_fixture("code")
        first = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(first)
        reign = self._replace_test_king(competition)
        self.assertIsNone(self._crown_test_promotion(promotion))
        second = self.repository.claim_next(now=NOW, policy=policy(max_attempts=1))
        self.assertEqual(second.claimed_king_reign_id, reign)
        self.assertEqual(self.repository.retry_attempt_number(second.evaluation_id), 1)
        self.assertIsNone(self._crown_test_promotion(promotion))
        self.assertEqual(
            self.connection.execute(
                "SELECT state FROM control_plane.uploads WHERE upload_id=%s", (first.upload_id,)
            ).fetchone()[0],
            "evaluation_claimed",
        )

    def test_split_recovered_claim_waits_for_coronation_then_refreshes(self):
        competition = self._stale_fixture("code")
        first = self.repository.claim_next(now=NOW, policy=policy())
        # A pre-existing claim recovered while another winner awaits coronation.
        evaluator = AbsentEvaluator(self._split_result)
        scheduler = self._stale_scheduler(evaluator)
        for state in ("accepted_pending_promotion", "promoted"):
            self.connection.execute(
                "UPDATE control_plane.uploads SET state=%s WHERE upload_id=%s",
                (state, self.uploads[1]),
            )
            self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
            self.assertEqual(evaluator.started, [])
            self.assertEqual(evaluator.lookups, [])
        self._replace_test_king(competition)
        self.connection.execute(
            "UPDATE control_plane.uploads SET state='accepted' WHERE upload_id=%s",
            (self.uploads[1],),
        )
        self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
        self.assertEqual(evaluator.lookups, [first.eval_id])
        self.assertTrue(asyncio.run(scheduler.run_once()))
        self.assertEqual(len(evaluator.started), 1)

    def test_split_uses_main_only_while_it_has_no_king(self):
        for own_king in (False, True):
            with self.subTest(own_king=own_king):
                competition = self._stale_fixture("text")
                if own_king:
                    self._replace_test_king(competition, "d" * 64)
                first = self.repository.claim_next(now=NOW, policy=policy())
                self._defer_test_claim(first)
                self._replace_test_king(self.competition_id)
                evaluator = AbsentEvaluator(self._split_result)
                scheduler = self._stale_scheduler(evaluator)
                asyncio.run(scheduler.run_once())
                if own_king:
                    self.assertEqual(evaluator.started, [first.request])
                    self.assertEqual(evaluator.lookups, [])
                else:
                    self.assertEqual(evaluator.started, [])
                    asyncio.run(scheduler.run_once())
                    self.assertEqual(evaluator.started[0]["king"]["expected_digest"], "e" * 64)

    def test_split_lost_post_response_recovers_one_accepted_job(self):
        competition = self._stale_fixture("code")
        result = self._split_result

        class LostResponseEvaluator(AcceptedEvaluator):
            def __init__(self):
                FakeEvaluator.__init__(self, result)
                self.posts = []
                self.lookups = []
                self.state = "completed"

            async def start_attempt(self, request):
                response = await super().start_attempt(request)
                if len(self.posts) == 1:
                    raise ConnectionError("connecterror: response lost after acceptance")
                return response

        evaluator = LostResponseEvaluator()
        scheduler = self._stale_scheduler(evaluator)
        asyncio.run(scheduler.run_once())
        original = evaluator.started[0]
        self.assertEqual(
            self.connection.execute(
                "SELECT state,started_at FROM control_plane.evaluations WHERE evaluation_id=%s",
                (original["evaluation_id"],),
            ).fetchone(),
            ("retryable_failure", None),
        )
        self._replace_test_king(competition)
        self.connection.execute("UPDATE control_plane.evaluations SET next_retry_at=%s", (NOW,))
        asyncio.run(scheduler.run_once())
        self.assertEqual(evaluator.posts, [original])
        self.assertEqual(evaluator.started, [original])
        asyncio.run(scheduler.run_once())
        self.assertEqual(len(evaluator.started), 2)
        self.assertEqual(len({p["evaluation_id"] for p in evaluator.started}), 2)

    def test_split_unchanged_ambiguous_acceptance_reposts_exact_identity(self):
        self._stale_fixture("math")
        first = self.repository.claim_next(now=NOW, policy=policy())
        self._defer_test_claim(first)
        evaluator = AcceptedEvaluator(first.request, self._split_result)
        asyncio.run(self._stale_scheduler(evaluator).run_once())
        self.assertEqual(evaluator.posts, [first.request])
        self.assertEqual(evaluator.started, [first.request])

    def test_main_frozen_retry_behavior_is_unchanged_after_king_change(self):
        competition = self._stale_fixture("main")
        first = self.repository.claim_next(now=NOW, policy=policy())
        self._defer_test_claim(first)
        self._replace_test_king(competition)
        evaluator = AbsentEvaluator(self._split_result)
        asyncio.run(self._stale_scheduler(evaluator).run_once())
        self.assertEqual(evaluator.started, [first.request])
        self.assertEqual(evaluator.lookups, [])

    def test_next_submission_waits_until_winner_is_crowned(self) -> None:
        first = self.repository.claim_next(now=NOW, policy=policy())
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
        promotion = self._accept_and_promote(first)
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
        self.connection.execute(
            "UPDATE control_plane.uploads SET state = 'promoted' WHERE upload_id = %s",
            (first.upload_id,),
        )
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
        reign = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=["hotkey-3"],
            target_hotkeys=["hotkey-3"],
            target_uids=[3],
            normalized_weights=[1.0],
        )
        second = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(second.upload_id, str(self.uploads[1]))
        self.assertEqual(second.claimed_king_reign_id, reign)

    def test_claim_order_and_competition_lock_are_deterministic(self) -> None:
        standby = self._repository(self.second_connection, "validator-b")
        with self.assertRaises(SchedulerLockUnavailable):
            standby.acquire_lock()

        observed = []
        sampling_identities = []
        for _ in range(3):
            claim = self.repository.claim_next(now=NOW, policy=policy())
            self.assertIsNotNone(claim)
            observed.append(claim.upload_id)
            sampling_identities.append(
                (
                    claim.request["miner"]["hotkey"],
                    claim.request["sampling"]["block_hash"],
                )
            )
            self.repository.fail_attempt(
                claim.evaluation_id,
                now=NOW,
                failure_class="deterministic_submission",
                public_error_code="fixture_invalid",
                retry=False,
            )
        self.assertEqual(
            observed, [str(self.uploads[2]), str(self.uploads[1]), str(self.uploads[0])]
        )
        self.assertEqual(
            sampling_identities,
            [
                ("hotkey-3", f"0x{101:064x}"),
                ("hotkey-2", f"0x{101:064x}"),
                ("hotkey-1", f"0x{103:064x}"),
            ],
        )

    def test_dedicated_validator_role_can_claim_and_commit_its_owned_state(self) -> None:
        self.repository.release_lock()
        self.second_connection.execute("SET ROLE teutonic_validator")
        restricted = self._repository(self.second_connection, "validator-restricted")
        restricted.acquire_lock()
        try:
            claim = restricted.claim_next(now=NOW, policy=policy())
            self.assertIsNotNone(claim)
            restricted.fail_attempt(
                claim.evaluation_id,
                now=NOW,
                failure_class="deterministic_submission",
                public_error_code="fixture_invalid",
                retry=False,
            )
            self.assertEqual(
                self.connection.execute(
                    "SELECT state FROM control_plane.uploads WHERE upload_id = %s",
                    (claim.upload_id,),
                ).fetchone()[0],
                "invalid_evaluation_input",
            )
        finally:
            restricted.release_lock()
            self.second_connection.execute("RESET ROLE")
            self.repository.acquire_lock()

    def test_expired_lease_is_adopted_and_retry_creates_append_only_attempt(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            claim.evaluation_id,
            evaluator_job_id=claim.eval_id,
            now=NOW,
            lease=timedelta(seconds=1),
        )
        self.repository.release_lock()
        standby = self._repository(self.second_connection, "validator-b")
        standby.acquire_lock()
        try:
            candidates = standby.recovery_candidates(now=NOW + timedelta(seconds=2))
            self.assertEqual([item.evaluation_id for item in candidates], [claim.evaluation_id])
            standby.adopt(claim.evaluation_id, now=NOW + timedelta(seconds=2), lease=policy().lease)
            standby.fail_attempt(
                claim.evaluation_id,
                now=NOW + timedelta(seconds=2),
                failure_class="transient_infrastructure",
                public_error_code="worker_lost",
                retry=True,
                retry_delay=timedelta(seconds=5),
            )
            self.assertIsNone(standby.claim_next(now=NOW + timedelta(seconds=6), policy=policy()))
            retried = standby.claim_next(now=NOW + timedelta(seconds=7), policy=policy())
            self.assertEqual(retried.upload_id, claim.upload_id)
            self.assertEqual(retried.attempt_number, 2)
            self.assertEqual(retried.request["miner"]["hotkey"], claim.request["miner"]["hotkey"])
            self.assertEqual(
                retried.request["sampling"]["block_hash"],
                claim.request["sampling"]["block_hash"],
            )
            attempts = self.connection.execute(
                """
                SELECT attempt_number, state
                  FROM control_plane.evaluations
                 WHERE upload_id = %s
                 ORDER BY attempt_number
                """,
                (claim.upload_id,),
            ).fetchall()
            self.assertEqual(attempts, [(1, "retryable_failure"), (2, "claimed")])
        finally:
            standby.release_lock()
            self.repository.acquire_lock()

    def test_restart_recovers_terminal_evaluator_result_before_retrying(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            claim.evaluation_id,
            evaluator_job_id=claim.eval_id,
            now=NOW,
            lease=timedelta(seconds=1),
        )
        self.repository.release_lock()
        restarted = self._repository(self.second_connection, "validator-after-restart")
        restarted.acquire_lock()
        try:
            scheduler = ValidatorScheduler(
                restarted,
                RecoveryEvaluator(claim.request),
                policy=policy(),
                preflight=lambda _request: None,
                clock=lambda: NOW + timedelta(seconds=2),
            )
            self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
            row = self.connection.execute(
                "SELECT state, verdict FROM control_plane.evaluations WHERE evaluation_id = %s",
                (claim.evaluation_id,),
            ).fetchone()
            self.assertEqual(row, ("completed", "rejected"))
            self.assertEqual(
                self.connection.execute(
                    "SELECT count(*) FROM control_plane.evaluations WHERE upload_id = %s",
                    (claim.upload_id,),
                ).fetchone()[0],
                1,
            )
        finally:
            restarted.release_lock()
            self.repository.acquire_lock()

    def test_restart_retries_only_after_matching_evaluator_job_is_lost(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            claim.evaluation_id,
            evaluator_job_id=claim.eval_id,
            now=NOW,
            lease=timedelta(seconds=1),
        )
        self.repository.release_lock()
        restarted = self._repository(self.second_connection, "validator-after-restart")
        restarted.acquire_lock()
        try:
            scheduler = ValidatorScheduler(
                restarted,
                RecoveryEvaluator(claim.request, lost=True),
                policy=policy(),
                preflight=lambda _request: None,
                clock=lambda: NOW + timedelta(seconds=2),
            )
            self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
            row = self.connection.execute(
                """
                SELECT state, failure_class, public_error_code
                  FROM control_plane.evaluations
                 WHERE evaluation_id = %s
                """,
                (claim.evaluation_id,),
            ).fetchone()
            self.assertEqual(
                row, ("retryable_failure", "transient_infrastructure", "evaluator_job_lost")
            )
        finally:
            restarted.release_lock()
            self.repository.acquire_lock()

    def test_unavailable_evaluator_does_not_claim_queued_upload(self) -> None:
        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(
            self.repository,
            UnavailableEvaluator(),
            policy=policy(),
            preflight=preflight,
            clock=lambda: NOW,
        )
        self.assertFalse(asyncio.run(scheduler.run_once()))
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.evaluations"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.uploads WHERE state = 'ready_for_evaluation'"
            ).fetchone()[0],
            3,
        )

    def test_reuse_limit_failure_persists_stable_public_reason(self) -> None:
        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(
            self.repository,
            ReuseLimitEvaluator(lambda request: terminal_result(request, accepted=False)),
            policy=policy(),
            preflight=preflight,
            clock=lambda: NOW,
        )
        self.assertTrue(asyncio.run(scheduler.run_once()))
        row = self.connection.execute(
            """
            SELECT e.evaluation_id, e.state, e.failure_class, e.public_error_code,
                   e.private_diagnostic_reference, u.state, u.failure_code
              FROM control_plane.evaluations e
              JOIN control_plane.uploads u USING (upload_id)
             WHERE e.attempt_number = 1
             ORDER BY e.created_at
             LIMIT 1
            """
        ).fetchone()
        self.assertEqual(row[1:4], ("terminal_failure", "policy", "safetensors_reuse_limit"))
        self.assertEqual(row[4], f"diagnostic:{row[0]}:RuntimeError")
        self.assertEqual(row[5:], ("evaluation_failed", "safetensors_reuse_limit"))
        self.assertNotIn("private-digest", str(row))

    def test_legacy_duplicate_failure_persists_model_copy(self) -> None:
        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(
            self.repository,
            LegacyDuplicateEvaluator(lambda request: terminal_result(request, accepted=False)),
            policy=policy(),
            preflight=preflight,
            clock=lambda: NOW,
        )
        self.assertTrue(asyncio.run(scheduler.run_once()))
        row = self.connection.execute(
            """
            SELECT e.state, e.failure_class, e.public_error_code,
                   e.verdict_summary, u.state, u.failure_code
              FROM control_plane.evaluations e
              JOIN control_plane.uploads u USING (upload_id)
             WHERE e.attempt_number = 1
             ORDER BY e.created_at
             LIMIT 1
            """
        ).fetchone()
        self.assertEqual(row[:3], ("terminal_failure", "policy", "model_copy"))
        self.assertEqual(row[3], {"error_code": "model_copy"})
        self.assertEqual(row[4:], ("evaluation_failed", "model_copy"))

    def test_dispatch_outage_reuses_attempt_without_spending_retry_budget(self) -> None:
        current = [NOW]
        evaluator = DispatchOutageEvaluator(
            lambda request: terminal_result(request, accepted=False)
        )

        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(
            self.repository,
            evaluator,
            policy=policy(max_attempts=1),
            preflight=preflight,
            clock=lambda: current[0],
        )
        self.assertTrue(asyncio.run(scheduler.run_once()))
        deferred = self.connection.execute(
            """
            SELECT evaluation_id, attempt_number, state, started_at
              FROM control_plane.evaluations
            """
        ).fetchone()
        self.assertEqual(deferred[1:], (1, "retryable_failure", None))

        current[0] += timedelta(seconds=6)
        self.assertTrue(asyncio.run(scheduler.run_once()))
        completed = self.connection.execute(
            """
            SELECT evaluation_id, attempt_number, state, started_at
              FROM control_plane.evaluations
            """
        ).fetchall()
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0][0], deferred[0])
        self.assertEqual(completed[0][1:3], (1, "completed"))
        self.assertIsNotNone(completed[0][3])
        self.assertEqual(
            (
                evaluator.dispatches[0]["evaluation_id"],
                evaluator.dispatches[0]["attempt_number"],
            ),
            (
                evaluator.dispatches[1]["evaluation_id"],
                evaluator.dispatches[1]["attempt_number"],
            ),
        )

    def test_restart_redispatches_unaccepted_claim_with_same_attempt(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy(max_attempts=1))
        self.repository.release_lock()
        restarted = self._repository(self.second_connection, "validator-after-dispatch-crash")
        restarted.acquire_lock()
        try:
            evaluator = FakeEvaluator(
                lambda request: terminal_result(request, accepted=False)
            )

            async def preflight(_request):
                return None

            scheduler = ValidatorScheduler(
                restarted,
                evaluator,
                policy=policy(max_attempts=1),
                preflight=preflight,
                clock=lambda: NOW + timedelta(minutes=3),
            )
            self.assertEqual(asyncio.run(scheduler.reconcile()), 1)
            attempts = self.connection.execute(
                """
                SELECT evaluation_id::text, attempt_number, state
                  FROM control_plane.evaluations
                 WHERE upload_id = %s
                """,
                (claim.upload_id,),
            ).fetchall()
            self.assertEqual(attempts, [(claim.evaluation_id, 1, "completed")])
            self.assertEqual(
                (
                    evaluator.started[0]["evaluation_id"],
                    evaluator.started[0]["attempt_number"],
                ),
                (claim.evaluation_id, claim.attempt_number),
            )
        finally:
            restarted.release_lock()
            self.repository.acquire_lock()

    def test_restart_waits_for_unavailable_gpu_without_consuming_accepted_attempt(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            claim.evaluation_id,
            evaluator_job_id=claim.eval_id,
            now=NOW,
            lease=timedelta(seconds=1),
        )
        self.repository.release_lock()
        restarted = self._repository(self.second_connection, "validator-with-gpu-outage")
        restarted.acquire_lock()
        try:
            async def preflight(_request):
                return None

            scheduler = ValidatorScheduler(
                restarted,
                UnavailableEvaluator(),
                policy=policy(),
                preflight=preflight,
                clock=lambda: NOW + timedelta(seconds=2),
            )
            self.assertEqual(asyncio.run(scheduler.reconcile()), 0)
            attempts = self.connection.execute(
                """
                SELECT attempt_number, state, public_error_code
                  FROM control_plane.evaluations
                 WHERE upload_id = %s
                """,
                (claim.upload_id,),
            ).fetchall()
            self.assertEqual(attempts, [(1, "evaluating", None)])
        finally:
            restarted.release_lock()
            self.repository.acquire_lock()

    def test_active_reference_policy_persists_all_samples_and_filtered_counts(self) -> None:
        from teutonic.evaluation.reference_policy import reference_verdict
        from teutonic.evaluation.category_scores import category_scores_from_samples
        from teutonic.dashboard.projection import _source_scores

        samples = {
            "format": "packed-document-losses", "scoring_policy": "horizon-deficit-active-bpb",
            "sample_filter": "exclude-both-zero-deficits",
            "documents": [{"doc_id": str(i), "dataset": "test", "category": "text", "byte_length": 10}
                          for i in range(32)],
            "king_nll": [3.] * 20 + [1.] * 12,
            "challenger_nll": [4.] * 20 + [2.] * 12,
            "reference_nll": [2.] * 32,
            "scoring_included": [True] * 20 + [False] * 12,
            "scored_tokens": [2] * 32, "reference_scored_tokens": [4] * 32,
        }

        def result(request):
            value = terminal_result(request, accepted=False)
            value.update(reference_verdict(
                samples['king_nll'], samples['challenger_nll'], samples['reference_nll'], [10] * 32,
                bootstrap_seed=request['sampling']['bootstrap_seed'],
                **{key: request['limits'][key] for key in ('n_bootstrap', 'alpha', 'delta_threshold')},
            ))
            value['sample_results'] = samples
            return value

        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(self.repository, FakeEvaluator(result), policy=policy(),
                                       preflight=preflight, clock=lambda: NOW)
        self.assertTrue(asyncio.run(scheduler.run_once()))
        state, stored = self.connection.execute(
            "SELECT state,verdict_summary FROM control_plane.evaluations"
        ).fetchone()
        self.assertEqual(state, 'completed')
        self.assertEqual(stored['sample_results'], samples)
        self.assertEqual(stored['n_sequences'], 32)
        self.assertEqual(stored['n_scoring_sequences'], 20)
        self.assertEqual(stored['n_skipped_sequences'], 12)
        scores = _source_scores(category_scores_from_samples(stored['sample_results'], {}))
        self.assertEqual(scores[0]['n_scoring_sequences'], 20)
        self.assertEqual(scores[0]['scoring_bytes'], 200)
        self.assertEqual(scores[0]['mu_hat'], round(stored['mu_hat'], 6))

    def test_v3_dispatch_persists_bounded_progress_and_one_accepted_verdict(self) -> None:
        evaluator = FakeEvaluator(lambda request: terminal_result(request, accepted=True))

        async def preflight(_request):
            return None

        scheduler = ValidatorScheduler(
            self.repository, evaluator, policy=policy(), preflight=preflight, clock=lambda: NOW
        )
        self.assertTrue(asyncio.run(scheduler.run_once()))
        row = self.connection.execute(
            """
            SELECT e.state, e.verdict, e.progress_summary, u.state,
                   e.verdict_summary ->> 'delta'
              FROM control_plane.evaluations e
              JOIN control_plane.uploads u ON u.upload_id = e.upload_id
            """
        ).fetchone()
        self.assertEqual(row[0:2], ("completed", "accepted"))
        self.assertNotIn("private_worker_hostname", row[2])
        self.assertEqual(
            row[2],
            {
                "phase": "scoring",
                "completed_sequences": 16,
                "requested_sequences": 32,
                "percent": 50.0,
                "provisional_mu_hat": 0.003,
                "provisional_lcb": 0.002,
                "provisional_n_sequences": 16,
                "provisional_n_bootstrap": 128,
            },
        )
        self.assertEqual(row[3], "accepted_pending_promotion")
        self.assertEqual(row[4], "0.0015")
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.model_promotions"
            ).fetchone()[0],
            1,
        )

    def test_seeded_queue_runs_across_logical_days_without_mutable_r2_state(self) -> None:
        current = NOW
        evaluator = FakeEvaluator(lambda request: terminal_result(request, accepted=False))

        async def preflight(request):
            self.assertEqual(request["challenger"]["kind"], "r2-prefix")
            self.assertIn("models/registrations/", request["challenger"]["prefix"])
            self.assertNotIn("/sha256/", request["challenger"]["prefix"])
            return None

        for _ in range(3):
            scheduler = ValidatorScheduler(
                self.repository,
                evaluator,
                policy=policy(),
                preflight=preflight,
                clock=lambda current=current: current,
            )
            self.assertTrue(asyncio.run(scheduler.run_once()))
            current += timedelta(days=1)
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.uploads WHERE state = 'rejected'"
            ).fetchone()[0],
            3,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.uploads WHERE state = 'ready_for_evaluation'"
            ).fetchone()[0],
            0,
        )

    def test_mix_crown_persists_replacement_once_and_stale_preview_rolls_back(self):
        from psycopg.types.json import Jsonb

        from teutonic.validator.repository import SchedulerInvariantError
        self._stale_fixture("mix02")
        state = {"version": "mix-replacement-v1",
                 "main": {"id": "main", "hotkey": "genesis-hotkey", "weight": .6},
                 "legacy": [{"id": "old", "hotkey": "old-winner", "weight": .4}],
                 "mixes": {}, "evictions": []}
        self.connection.execute("UPDATE control_plane.competitions SET reward_transition=%s WHERE competition_id=%s", (Jsonb(state), self.competition_id))
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(claim.claimed_king_reign_id, str(self.genesis_reign_id))
        promotion = self._accept_and_promote(claim)
        hotkeys, weights = self.repository.promotion_weight_policy(str(promotion))
        self.assertEqual(set(hotkeys), {"genesis-hotkey", "hotkey-3"})
        self.assertAlmostEqual(dict(zip(hotkeys, weights))["genesis-hotkey"], .875)
        self.assertAlmostEqual(dict(zip(hotkeys, weights))["hotkey-3"], .125)

        def crown(values):
            return self.repository.crown_promoted_winner(
                str(promotion), now=NOW, crowned_finalized_block=110,
                policy_hotkeys=hotkeys, policy_weights=values,
                target_hotkeys=hotkeys, target_uids=[0, 3], normalized_weights=weights)

        with self.assertRaises(SchedulerInvariantError):
            crown([.5, .5])
        self.assertEqual(self.connection.execute("SELECT reward_transition FROM control_plane.competitions WHERE competition_id=%s", (self.competition_id,)).fetchone()[0], state)
        reign = crown(weights)
        self.assertEqual(crown(weights), reign)
        stored = self.connection.execute("SELECT reward_transition FROM control_plane.competitions WHERE competition_id=%s", (self.competition_id,)).fetchone()[0]
        self.assertEqual(stored["legacy"], [])
        self.assertEqual(len(stored["evictions"]), 1)
        self.assertEqual(stored["mixes"], {"mix02": "hotkey-3"})
        self.assertEqual(self.connection.execute("SELECT policy_weights FROM control_plane.weight_publications").fetchone()[0], list(weights))

    def test_latest_king_bonus_moves_atomically_with_crown_and_is_not_repeated(self):
        from psycopg.types.json import Jsonb

        from teutonic.validator.repository import SchedulerInvariantError
        from teutonic.weights.policy import LATEST_KING_POLICY

        mix06 = self._stale_fixture("mix06")
        self._replace_test_king(mix06, "c" * 64)
        self._replace_test_king(self._create_specialist("mix01"), "d" * 64)
        latest = self._replace_test_king(self._create_specialist("mix07"), "e" * 64)
        state = {"version": LATEST_KING_POLICY,
                 "main": {"id": "main", "hotkey": "genesis-hotkey", "weight": .4},
                 "legacy": [], "mixes": {k: "replacement" for k in ("mix01", "mix06", "mix07")},
                 "latest_competition": "mix07"}
        self.connection.execute(
            "UPDATE control_plane.competitions SET reward_transition=%s,reward_reign_id=%s WHERE competition_id=%s",
            (Jsonb(state), latest, self.competition_id),
        )
        claim = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(claim)
        hotkeys, weights = self.repository.promotion_weight_policy(str(promotion))
        self.assertEqual(dict(zip(hotkeys, weights)),
                         {"genesis-hotkey": .2, "replacement": .4, "hotkey-3": .4})

        def crown(shares):
            return self.repository.crown_promoted_winner(
                str(promotion), now=NOW, crowned_finalized_block=111,
                policy_hotkeys=hotkeys, policy_weights=shares,
                target_hotkeys=hotkeys, target_uids=[0, 99, 3], normalized_weights=weights)

        with self.assertRaises(SchedulerInvariantError):
            crown([.4, .4, .2])
        self.assertEqual(self.connection.execute(
            "SELECT reward_transition FROM control_plane.competitions WHERE competition_id=%s",
            (self.competition_id,),
        ).fetchone()[0], state)
        reign = crown(weights)
        self.assertEqual(crown(weights), reign)
        stored, reward_reign = self.connection.execute(
            "SELECT reward_transition,reward_reign_id FROM control_plane.competitions WHERE competition_id=%s",
            (self.competition_id,),
        ).fetchone()
        self.assertEqual(stored["latest_competition"], "mix06")
        self.assertEqual(stored["mixes"]["mix06"], "hotkey-3")
        self.assertEqual(str(reward_reign), reign)
        self.assertEqual(self.connection.execute(
            "SELECT policy_weights FROM control_plane.weight_publications WHERE source_reign_id=%s", (reign,),
        ).fetchone()[0], list(weights))

    def test_mini_cutover_routes_all_channels_and_waits_for_public_crowns(self):
        import json
        from psycopg.rows import dict_row
        from psycopg.types.json import Jsonb
        from scripts.activate_channel_rewards import cutover
        from scripts.prepare_mini_shared import BUNDLE, stage_db
        from teutonic.bootstrap import GenesisIdentity, SeedArtifact
        from teutonic.evaluation.mini_channels import CHANNELS, POLICIES, SEEDS
        from teutonic.evaluation.protocol_v3 import ProtocolValidationError, validate_result_v3
        from teutonic.evaluator.mini_policy import HORIZON_REPO, HORIZON_REVISION, mini_verdict

        mix = json.loads((BUNDLE / "manifest.json").read_bytes())
        pin = json.loads((BUNDLE / "pin.json").read_bytes())
        previous = {"version": "main4-v8", "kings": {"main4": "main-earner", "mix08": "eight", "mix10": "ten"},
                    "previous": {"version": "stack-edu-main3-v7", "kings": {"main3": "old", "mix07": "seven"},
                                 "legacy": [{"id": k, "hotkey": k, "reign_id": k, "crowned_block": i}
                                            for i, k in enumerate(("mix01", "mix06"), 1)], "evictions": []}}
        self.repository.release_lock()
        self.connection.execute("UPDATE control_plane.uploads SET state='rejected'")
        self.connection.execute("UPDATE control_plane.competitions SET active=false,reward_transition=%s",
                                (Jsonb(previous),))
        with psycopg.connect(DATABASE_URL, row_factory=dict_row) as db:
            scope = (306, "test")
            for key in ("main4", "mix08", "mix10"):
                db.execute("""INSERT INTO control_plane.competitions
                    (name,competition_key,netuid,chain_generation,main_competition_id)
                    VALUES (%s,%s,306,'test',%s)""", (key, key, self.competition_id))
            cfg = db.execute("""INSERT INTO control_plane.evaluation_configs
                (competition_id,config_version,dataset_label,eval_n,delta_threshold,shards_per_dataset,active)
                SELECT competition_id,%s,'main4',1,.0005,1,true FROM control_plane.competitions
                WHERE competition_key='main4' RETURNING evaluation_config_id""", ("c"*64,)).fetchone()
            parent = mix["parent_mix"]
            db.execute("""INSERT INTO control_plane.dataset_manifests
                (evaluation_config_id,position,name,manifest_url,manifest_sha256,manifest_json,sample_proportion)
                VALUES (%s,0,'main4',%s,%s,%s,1)""", (cfg["evaluation_config_id"],
                "s3://dataset/" + parent["key"], parent["sha256"],
                Jsonb({k: mix[k] for k in ("dataset", "sampling")})))
            stage_db(db, mix, pin, *scope)
            artifacts = {k: SeedArtifact(s["repo"], s["revision"], str(i)*64, (), b"{}")
                         for i, (k, s) in enumerate(SEEDS.items(), 1)}
            seeds = ("public-models", GenesisIdentity("genesis-hotkey", 0, 100), artifacts)
            preview = cutover(db, scope)
            self.assertEqual(preview["cutover_rewards"], {"main-earner": .5, "eight": .2, "ten": .3})
            self.assertEqual(preview, cutover(db, scope, seeds=seeds))
            self.assertTrue(cutover(db, scope, seeds=seeds)["already_active"])
        self.repository.acquire_lock()
        self.uploads.append(self._seed_upload(uid=4, block=103, extrinsic=1, event=1))
        for upload, key in zip(self.uploads, SEEDS, strict=True):
            self.connection.execute("UPDATE control_plane.uploads SET competition_key=%s,state='ready_for_evaluation' WHERE upload_id=%s",
                                    (key, upload))
        winners = set()
        for _ in SEEDS:
            claim = self.repository.claim_next(now=NOW, policy=policy())
            request = EvaluationRequestV3.from_mapping(claim.request)
            channel_id = next(i for i, version in POLICIES.items() if version == request.versions["evaluation_policy"])
            self.assertEqual(request.request_payload["channel_id"], channel_id)
            self.assertEqual(request.king.expected_digest, str(channel_id)*64)
            self.assertEqual(request.dataset, mix)
            self.assertEqual(request.limits["delta_threshold"], .01)
            result = result_provenance(request, started_at=NOW.isoformat(), completed_at=NOW.isoformat(),
                                       requested_sequences=2, completed_sequences=2, early_stopped=False, hardware={})
            samples = {"documents": [{"byte_length": 100}, {"byte_length": 100}], "king_nll": [20, 20],
                       "challenger_nll": [10, 10], "scored_tokens": [10, 10]}
            totals = {"king": 20, "challenger": 20}
            if channel_id in (1, 4):
                samples.update(reference_nll=[1, 1], reference_scored_tokens=[10, 10],
                               reference_model={"repository": HORIZON_REPO, "revision": HORIZON_REVISION})
                totals["horizon"] = 20
            result.update(mini_verdict(channel_id, samples["king_nll"], samples["challenger_nll"], [100, 100],
                          reference_nll=samples.get("reference_nll"), bootstrap_seed=request.sampling["bootstrap_seed"],
                          n_bootstrap=request.limits["n_bootstrap"], alpha=request.limits["alpha"]))
            result.update(dataset={"n_documents": 2, "scored_targets": totals}, sample_results=samples,
                          sample_receipt={"metadata": {"documents": 2}}, wall_time_s=1, result_artifact_sha256="f"*64)
            with self.assertRaises(ProtocolValidationError):
                validate_result_v3({**result, "accepted": False}, request)
            validate_result_v3(result, request)
            self.repository.complete_verdict(claim.evaluation_id, result=result, now=NOW, publish_non_winning=False)
            self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))
            promotion = self.connection.execute("""UPDATE control_plane.model_promotions SET state='promoted',
                public_verified_at=%s, private_deleted_at=%s, promoted_at=%s WHERE evaluation_id=%s
                RETURNING promotion_id""", (NOW, NOW, NOW, claim.evaluation_id)).fetchone()[0]
            hotkeys, shares = self.repository.promotion_weight_policy(str(promotion))
            self.assertAlmostEqual(dict(zip(hotkeys, shares))[request.miner["hotkey"]], .125)
            crown = self.repository.crown_promoted_winner(
                str(promotion), now=NOW, crowned_finalized_block=111, policy_hotkeys=hotkeys,
                policy_weights=shares, target_hotkeys=hotkeys, target_uids=list(range(len(hotkeys))),
                normalized_weights=shares)
            self.assertIsNotNone(crown)
            winners.add(channel_id)
        self.assertEqual(winners, set(CHANNELS.values()))

    def test_refinecode_competitions_claim_and_crown_with_retired_main_parent(self):
        from psycopg.types.json import Jsonb
        from teutonic.weights.policy import REFINECODE_POLICY

        for key in ("main2", "mix08", "mix09"):
            with self.subTest(key=key):
                competition = self._stale_fixture(key)
                state = {"version": REFINECODE_POLICY,
                         "kings": {k: "genesis-hotkey" for k in ("main2", "mix07", "mix08", "mix09")}}
                self.connection.execute(
                    "UPDATE control_plane.competitions SET active=false,reward_transition=%s WHERE competition_id=%s",
                    (Jsonb(state), self.competition_id))
                # A retired MAIN crown changing cannot move the pinned opponent.
                self._replace_test_king(self.competition_id)
                claim = self.repository.claim_next(now=NOW, policy=policy())
                self.assertEqual(claim.claimed_king_reign_id, str(self.genesis_reign_id))
                self.assertEqual(self.repository.dispatch_baseline(claim.evaluation_id), "current")
                promotion = self._accept_and_promote(claim)
                hotkeys, weights = self.repository.promotion_weight_policy(str(promotion))
                self.assertAlmostEqual(dict(zip(hotkeys, weights))["hotkey-3"], .4 if key == "main2" else .2)
                reign = self.repository.crown_promoted_winner(
                    str(promotion), now=NOW, crowned_finalized_block=111,
                    policy_hotkeys=hotkeys, policy_weights=weights,
                    target_hotkeys=hotkeys, target_uids=[3 if h == "hotkey-3" else 0 for h in hotkeys],
                    normalized_weights=weights)
                self.assertIsNotNone(reign)
                stored = self.connection.execute(
                    "SELECT reward_transition FROM control_plane.competitions WHERE competition_id=%s",
                    (self.competition_id,)).fetchone()[0]
                self.assertNotIn("latest_competition", stored)
                self.assertEqual(stored["kings"][key], "hotkey-3")
                self.assertEqual(self.connection.execute(
                    "SELECT starting_reign_id FROM control_plane.competitions WHERE competition_id=%s",
                    (competition,)).fetchone()[0], self.genesis_reign_id)

    def test_refinecode_first_win_replaces_oldest_retired_reward_in_crowning_transaction(self):
        from psycopg.types.json import Jsonb
        from teutonic.weights.policy import REFINECODE_REPLACEMENT_POLICY

        for key in ("main2", "mix07", "mix08", "mix09"):
            with self.subTest(key=key):
                self._stale_fixture(key)
                legacy = [{"id": k, "hotkey": k + "-hotkey", "reign_id": k,
                           "crowned_block": n} for k, n in (("mix01", 80), ("mix06", 90))]
                state = {"version": REFINECODE_REPLACEMENT_POLICY,
                         "kings": {"main2": "genesis-hotkey", "mix07": "genesis-hotkey"},
                         "legacy": legacy, "evictions": []}
                self.connection.execute(
                    "UPDATE control_plane.competitions SET active=false,reward_transition=%s WHERE competition_id=%s",
                    (Jsonb(state), self.competition_id))
                claim = self.repository.claim_next(now=NOW, policy=policy())
                self.assertIsNotNone(claim)
                promotion = self._accept_and_promote(claim)
                hotkeys, weights = self.repository.promotion_weight_policy(str(promotion))
                self.assertAlmostEqual(dict(zip(hotkeys, weights))["hotkey-3"], .4 if key == "main2" else .2)
                uids = {"genesis-hotkey": 0, "hotkey-3": 3, "mix01-hotkey": 4, "mix06-hotkey": 5}
                reign = self.repository.crown_promoted_winner(
                    str(promotion), now=NOW, crowned_finalized_block=111,
                    policy_hotkeys=hotkeys, policy_weights=weights,
                    target_hotkeys=hotkeys, target_uids=[uids[h] for h in hotkeys], normalized_weights=weights)
                self.assertIsNotNone(reign)
                stored = self.connection.execute(
                    "SELECT reward_transition FROM control_plane.competitions WHERE competition_id=%s",
                    (self.competition_id,)).fetchone()[0]
                self.assertEqual(stored["kings"][key], "hotkey-3")
                self.assertEqual([e["id"] for e in stored["legacy"]],
                                 ["mix06"] if key in ("mix08", "mix09") else ["mix01", "mix06"])
                self.assertEqual(self.connection.execute(
                    "SELECT policy_weights FROM control_plane.weight_publications WHERE source_reign_id=%s", (reign,)
                ).fetchone()[0], list(weights))

    def test_refinecode_cutover_is_atomic_and_preserves_existing_reigns(self):
        from copy import deepcopy
        from psycopg.rows import dict_row
        from scripts.activate_refinecode_competitions import apply_cutover
        from teutonic.weights.contracts import weight_payload_digest
        from teutonic.weights.policy import REFINECODE_POLICY

        old_ids = {k: self._create_specialist(k) for k in ("mix01", "mix06", "mix07")}
        configs = {}
        for key in ("main2", "mix08", "mix09"):
            p = policy(competition=key)
            configs[key] = dict(dataset_label=key, n=0, delta_threshold=.0005,
                                manifests=p.dataset_manifests, shards_per_dataset=1, long_documents=p.long_documents)
        before = self.connection.execute("SELECT * FROM control_plane.king_reigns ORDER BY reign_id").fetchall()
        root = {"competition_id": self.competition_id, "netuid": 306, "chain_generation": "test"}
        uids, weights = [0], [1.0]
        publication = self.connection.execute(
            """INSERT INTO control_plane.weight_publications
               (competition_id,source_reign_id,policy_version,policy_hotkeys,policy_weights,
                target_hotkeys,target_uids,normalized_weights,payload_sha256,mapping_finalized_block,idempotency_key,state)
               VALUES (%s,%s,'fixture',ARRAY['genesis-hotkey'],%s,ARRAY['genesis-hotkey'],%s,%s,%s,100,'cutover-fixture','requested')
               RETURNING weight_publication_id""",
            (self.competition_id, self.genesis_reign_id, weights, uids, weights, weight_payload_digest(uids, weights))).fetchone()[0]
        plan = {"changed": True, "transition": {"version": REFINECODE_POLICY,
                "kings": {k: "genesis-hotkey" for k in ("main2", "mix07", "mix08", "mix09")}},
                "starting_reigns": {k: self.genesis_reign_id for k in configs},
                "retired_ids": [self.competition_id, old_ids["mix01"], old_ids["mix06"]],
                "policy_hotkeys": ["genesis-hotkey"], "policy_weights": weights,
                "target_hotkeys": ["genesis-hotkey"], "target_uids": uids,
                "normalized_weights": weights, "payload_sha256": weight_payload_digest(uids, weights)}
        original_factory = self.connection.row_factory
        self.connection.row_factory = dict_row
        try:
            bad = deepcopy(configs)
            bad["mix09"]["n"] = -1
            with self.assertRaises(ValueError), self.connection.transaction():
                apply_cutover(self.connection, root, {"weight_publication_id": publication}, plan, bad)
            self.assertEqual(self.connection.execute(
                "SELECT count(*) AS n FROM control_plane.competitions WHERE competition_key IN ('main2','mix08','mix09')").fetchone()["n"], 0)
            with self.connection.transaction():
                apply_cutover(self.connection, root, {"weight_publication_id": publication}, plan, configs)
            active = self.connection.execute("SELECT competition_key FROM control_plane.competitions WHERE active ORDER BY competition_key").fetchall()
            self.assertEqual([r["competition_key"] for r in active], ["main2", "mix07", "mix08", "mix09"])
            self.assertEqual(self.connection.execute(
                "SELECT count(*) AS n FROM control_plane.evaluation_configs WHERE active AND competition_id IN (SELECT competition_id FROM control_plane.competitions WHERE competition_key IN ('main2','mix08','mix09'))").fetchone()["n"], 3)
        finally:
            self.connection.row_factory = original_factory
        self.assertEqual(self.connection.execute("SELECT * FROM control_plane.king_reigns ORDER BY reign_id").fetchall(), before)

    def test_kingless_mix_keeps_starting_main_when_main_changes(self):
        for phase in ("before_claim", "before_dispatch", "before_crown"):
            with self.subTest(phase=phase):
                competition = self._stale_fixture("mix06")
                if phase == "before_claim":
                    self._replace_test_king(self.competition_id)
                first = self.repository.claim_next(now=NOW, policy=policy())
                self.assertEqual(first.claimed_king_reign_id, str(self.genesis_reign_id))
                if phase == "before_dispatch":
                    self._replace_test_king(self.competition_id)
                self.assertEqual(self.repository.dispatch_baseline(first.evaluation_id), "current")
                promotion = self._accept_and_promote(first)
                if phase == "before_crown":
                    self._replace_test_king(self.competition_id)
                crown = self._crown_test_promotion(promotion)
                self.assertIsNotNone(crown)
                row = self.connection.execute(
                    "SELECT current_reign_id, starting_reign_id FROM control_plane.competitions WHERE competition_id=%s",
                    (competition,),
                ).fetchone()
                self.assertEqual(str(row[0]), str(crown))
                self.assertEqual(row[1], self.genesis_reign_id)
                self.assertEqual(self.repository.retry_attempt_number(first.evaluation_id), 1)

    def test_kingless_mix_retry_keeps_starting_main_after_main_promotion(self):
        self._stale_fixture("mix04")
        first = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.start_evaluating(
            first.evaluation_id, evaluator_job_id=first.eval_id, now=NOW,
            lease=timedelta(minutes=1),
        )
        self._replace_test_king(self.competition_id)
        self.repository.fail_attempt(
            first.evaluation_id, now=NOW, failure_class="transient_infrastructure",
            public_error_code="worker_lost", retry=True, retry_delay=timedelta(0),
        )
        retry = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(retry.claimed_king_reign_id, first.claimed_king_reign_id)
        self.assertEqual(retry.request["king"], first.request["king"])
        self.assertEqual(self.repository.retry_attempt_number(retry.evaluation_id), 2)

    def test_starting_king_migration_pins_current_main_once(self):
        from pathlib import Path

        competition = self._stale_fixture("mix01")
        self.connection.execute(
            "UPDATE control_plane.competitions SET starting_reign_id=NULL WHERE competition_id=%s",
            (competition,),
        )
        already_crowned = self._create_specialist("mix05")
        own_king = self._replace_test_king(already_crowned, "d" * 64)
        before = self.connection.execute(
            "SELECT current_reign_id, starting_reign_id FROM control_plane.competitions WHERE competition_id=%s",
            (already_crowned,),
        ).fetchone()
        pinned = self._replace_test_king(self.competition_id)
        self.connection.execute(
            "UPDATE control_plane.king_reigns SET hotkey='hotkey-3', uid=3 WHERE reign_id=%s", (pinned,)
        )
        script = (Path(__file__).parents[2] / "scripts/db/pin_mix_starting_kings.sql").read_text()
        script = "\n".join(line for line in script.splitlines() if not line.startswith("\\"))
        self.connection.execute(script)
        self._replace_test_king(self.competition_id, "f" * 64)
        self.connection.execute(script)
        row = self.connection.execute(
            "SELECT starting_reign_id::text,current_reign_id FROM control_plane.competitions WHERE competition_id=%s",
            (competition,),
        ).fetchone()
        self.assertEqual(row, (pinned, None))
        after = self.connection.execute(
            "SELECT current_reign_id, starting_reign_id FROM control_plane.competitions WHERE competition_id=%s",
            (already_crowned,),
        ).fetchone()
        self.assertEqual(after, before)
        self.assertEqual(str(after[0]), own_king)
        public = self.connection.execute(
            "SELECT has_king, starting_king FROM control_plane.dashboard_competitions WHERE competition='mix01'",
        ).fetchone()
        self.assertFalse(public[0])
        self.assertEqual(public[1]["reign_id"], pinned)
        self.assertEqual(public[1]["model_digest"], "e" * 64)
        self.assertEqual(public[1]["coldkey"], "coldkey-3")

    def test_retired_competition_is_not_claimed(self):
        competition = self._stale_fixture("code")
        self.connection.execute("UPDATE control_plane.competitions SET active=false WHERE competition_id=%s", (competition,))
        self.assertIsNone(self.repository.claim_next(now=NOW, policy=policy()))

    def test_duplicate_verdict_and_crown_create_one_logical_outcome(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        result = terminal_result(claim.request, accepted=True)
        self.repository.complete_verdict(
            claim.evaluation_id, result=result, now=NOW, publish_non_winning=False
        )
        self.repository.complete_verdict(
            claim.evaluation_id, result=result, now=NOW, publish_non_winning=False
        )
        promotion = self.connection.execute(
            "SELECT promotion_id FROM control_plane.model_promotions"
        ).fetchone()[0]
        self.connection.execute(
            """
            UPDATE control_plane.model_promotions
               SET state = 'promoted', public_verified_at = %s,
                   private_deleted_at = %s, promoted_at = %s
            """,
            (NOW, NOW, NOW),
        )
        first = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=["hotkey-3", "genesis-hotkey"],
            target_hotkeys=["hotkey-3", "genesis-hotkey"],
            target_uids=[1, 2],
            normalized_weights=[0.75, 0.25],
        )
        second = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=["hotkey-3", "genesis-hotkey"],
            target_hotkeys=["hotkey-3", "genesis-hotkey"],
            target_uids=[1, 2],
            normalized_weights=[0.75, 0.25],
        )
        self.assertEqual(second, first)
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.king_reigns"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.weight_publications"
            ).fetchone()[0],
            1,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.notification_outbox"
            ).fetchone()[0],
            1,
        )

    def test_promoted_winner_precedes_recent_kings_in_frozen_weight_policy(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(claim)
        self.assertEqual(
            self.repository.promotion_weight_hotkeys(str(promotion), limit=5),
            (claim.request["miner"]["hotkey"], "genesis-hotkey"),
        )

    def test_promoted_winner_displaces_one_initial_weight_hotkey(self) -> None:
        starter_hotkeys = [f"starter-hotkey-{uid}" for uid in (110, 115, 143, 224, 226)]
        self.connection.execute(
            """
            INSERT INTO control_plane.weight_publications (
                competition_id, source_reign_id, policy_version, policy_hotkeys,
                target_hotkeys, target_uids, normalized_weights, payload_sha256,
                mapping_finalized_block, idempotency_key, state
            ) VALUES (%s, %s, 'genesis-equal-v1', %s, %s,
                      ARRAY[110, 115, 143, 224, 226],
                      ARRAY[0.2, 0.2, 0.2, 0.2, 0.2], %s, 103,
                      'initial-weight-policy-test', 'requested')
            """,
            (
                self.competition_id,
                self.genesis_reign_id,
                starter_hotkeys,
                starter_hotkeys,
                "7" * 64,
            ),
        )
        claim = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(claim)
        self.assertEqual(
            self.repository.promotion_weight_hotkeys(str(promotion), limit=5),
            (claim.request["miner"]["hotkey"], *starter_hotkeys[:4]),
        )

    def test_current_reign_weight_plan_revises_after_winner_uid_remap(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(claim)
        reign = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=[claim.request["miner"]["hotkey"], "genesis-hotkey"],
            target_hotkeys=["burn:uid:0"],
            target_uids=[0],
            normalized_weights=[1.0],
        )
        self.assertIsNotNone(reign)
        current = self.repository.current_weight_policy()
        self.assertEqual(current["payload_revision"], 1)
        self.assertTrue(
            self.repository.refresh_current_weight_plan(
                publication_id=current["publication_id"],
                expected_revision=1,
                mapping_finalized_block=120,
                target_hotkeys=[claim.request["miner"]["hotkey"]],
                target_uids=[17],
                normalized_weights=[1.0],
                now=NOW + timedelta(minutes=2),
            )
        )
        row = self.connection.execute(
            """
            SELECT policy_hotkeys, target_hotkeys, target_uids, payload_revision,
                   mapping_finalized_block, state
              FROM control_plane.weight_publications
            """
        ).fetchone()
        self.assertEqual(
            row,
            (
                [claim.request["miner"]["hotkey"], "genesis-hotkey"],
                [claim.request["miner"]["hotkey"]],
                [17],
                2,
                120,
                "requested",
            ),
        )

    def test_validator_service_heartbeat_is_upserted(self) -> None:
        self.repository.heartbeat_service(
            now=NOW,
            phase="evaluating",
            software_version="release-1",
        )
        self.repository.heartbeat_service(
            now=NOW + timedelta(seconds=30),
            phase="idle",
            software_version="release-1",
        )
        row = self.connection.execute(
            """
            SELECT state, phase, heartbeat_at
              FROM control_plane.service_instances
             WHERE service_name = 'validator' AND instance_id = 'validator-a'
            """
        ).fetchone()
        self.assertEqual(row, ("active", "idle", NOW + timedelta(seconds=30)))

    def test_rejected_verdict_is_terminal_without_publication_by_default(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        self.repository.complete_verdict(
            claim.evaluation_id,
            result=terminal_result(claim.request, accepted=False),
            now=NOW,
            publish_non_winning=False,
        )
        state = self.connection.execute(
            "SELECT state FROM control_plane.uploads WHERE upload_id = %s", (claim.upload_id,)
        ).fetchone()[0]
        self.assertEqual(state, "rejected")
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.model_promotions"
            ).fetchone()[0],
            0,
        )

    def test_stale_king_cannot_be_replaced_by_old_baseline_verdict(self) -> None:
        claim = self.repository.claim_next(now=NOW, policy=policy())
        promotion = self._accept_and_promote(claim)
        self.connection.execute(
            """
            UPDATE control_plane.king_reigns
               SET ended_at = %s, replacement_reason = 'test_interleaving'
             WHERE reign_id = %s
            """,
            (NOW, self.genesis_reign_id),
        )
        replacement = self.connection.execute(
            """
            INSERT INTO control_plane.king_reigns (
                competition_id, reign_number, model_digest, public_bucket, public_prefix,
                hotkey, uid, previous_reign_id, crowned_at, crowned_finalized_block
            ) VALUES (%s, 1, %s, 'public-models', %s, 'other-hotkey', 99, %s, %s, 109)
            RETURNING reign_id
            """,
            (
                self.competition_id,
                "e" * 64,
                f"models/sha256/{'e' * 64}/",
                self.genesis_reign_id,
                NOW,
            ),
        ).fetchone()[0]
        self.connection.execute(
            """
            UPDATE control_plane.competitions
               SET current_reign_id = %s, next_reign_number = 2
             WHERE competition_id = %s
            """,
            (replacement, self.competition_id),
        )
        crowned = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=110,
            policy_hotkeys=["hotkey-3"],
            target_hotkeys=["hotkey-3"],
            target_uids=[1],
            normalized_weights=[1.0],
        )
        self.assertIsNone(crowned)
        upload_state = self.connection.execute(
            "SELECT state, failure_code FROM control_plane.uploads WHERE upload_id = %s",
            (claim.upload_id,),
        ).fetchone()
        self.assertEqual(upload_state, ("retry_pending", "stale_king"))
        self.assertEqual(
            self.connection.execute(
                "SELECT count(*) FROM control_plane.weight_publications"
            ).fetchone()[0],
            0,
        )

        retry = self.repository.claim_next(now=NOW, policy=policy())
        self.assertEqual(retry.upload_id, claim.upload_id)
        self.assertEqual(retry.request["challenger"]["bucket"], "public-models")
        self.assertEqual(
            retry.request["challenger"]["prefix"],
            f"models/sha256/{retry.request['challenger']['expected_digest']}/",
        )
        self.repository.complete_verdict(
            retry.evaluation_id,
            result=terminal_result(retry.request, accepted=True),
            now=NOW,
            publish_non_winning=False,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT state FROM control_plane.uploads WHERE upload_id = %s",
                (claim.upload_id,),
            ).fetchone()[0],
            "promoted",
        )
        recrowned = self.repository.crown_promoted_winner(
            str(promotion),
            now=NOW,
            crowned_finalized_block=111,
            policy_hotkeys=["hotkey-3"],
            target_hotkeys=["hotkey-3"],
            target_uids=[3],
            normalized_weights=[1.0],
        )

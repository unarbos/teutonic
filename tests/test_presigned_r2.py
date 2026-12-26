"""Unit tests and live R2 end-to-end test for Ed25519 pre-signed R2 submissions."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest
import requests
from nacl.signing import SigningKey

from teutonic_m1.chain.finney import (
    FinneyChainLedger,
    MetagraphSnapshot,
    decode_commitment_fields,
    encode_commitment_payload,
)
from teutonic_m1.crypto.presigned import (
    PresignedCryptoError,
    build_presigned_payload,
    decode_ss58_public_key,
    decrypt_presigned_url,
    ed25519_public_to_curve25519,
    encode_ss58_public_key,
    encrypt_presigned_url,
    generate_ed25519_hotkey,
    is_valid_ed25519_ss58,
    load_ed25519_signing_key,
)
from teutonic_m1.storage.r2 import (
    DEFAULT_R2_PUBLIC_URL,
    R2ArtifactStore,
    R2Config,
    R2SubmissionsStore,
    fetch_presigned_envelope,
    fetch_presigned_manifest,
    presigned_hotkey_key,
    presigned_manifest_key,
    publish_epoch_presigned_urls,
    sha256_file,
    submission_object_key,
    upload_adapter_via_presigned_url,
)


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.meta: dict[tuple[str, str], dict[str, Any]] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        self.meta[(Bucket, Key)] = kwargs
        return {"ETag": '"fake"'}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NotFound")
            err.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise err
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NoSuchKey")
            err.response = {"Error": {"Code": "NoSuchKey"}}  # type: ignore[attr-defined]
            raise err
        data = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}

    def delete_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}

    def generate_presigned_url(
        self, ClientMethod: str, Params: dict[str, Any], ExpiresIn: int = 3600
    ) -> str:
        return (
            f"https://private-r2.example/{Params['Bucket']}/{Params['Key']}"
            f"?X-Amz-Expires={ExpiresIn}&method={ClientMethod}"
        )


def test_ss58_roundtrip_and_checksum_validation() -> None:
    sk, ss58 = generate_ed25519_hotkey()
    pk = decode_ss58_public_key(ss58)
    assert pk == bytes(sk.verify_key)
    assert encode_ss58_public_key(pk) == ss58
    assert is_valid_ed25519_ss58(ss58) is True

    # Corrupted last char breaks Blake2b checksum
    bad = ss58[:-1] + ("1" if ss58[-1] != "1" else "2")
    assert is_valid_ed25519_ss58(bad) is False
    with pytest.raises(PresignedCryptoError):
        decode_ss58_public_key(bad)


def test_ed25519_sealed_box_roundtrip_all_key_formats(tmp_path: Path) -> None:
    from substrateinterface import Keypair, KeypairType

    sk, ss58 = generate_ed25519_hotkey()
    seed_bytes = bytes(sk)
    seed_hex = "0x" + seed_bytes.hex()

    payload = build_presigned_payload(
        put_url="https://acct.r2.cloudflarestorage.com/teutonic-mech1-submissions/submissions/epoch_0001/uid_0007.safetensors?sig=abc",
        object_key=submission_object_key(1, 7, ss58),
        epoch=1,
        uid=7,
        hotkey=ss58,
        expires_at="2026-12-20T20:00:00Z",
        max_bytes=512 * 1024 * 1024,
    )

    ct_b64 = encrypt_presigned_url(ss58, payload, as_base64=True)
    ct_raw = encrypt_presigned_url(bytes(sk.verify_key), payload, as_base64=False)
    assert isinstance(ct_b64, str)
    assert isinstance(ct_raw, bytes)

    # 1. PyNaCl SigningKey
    assert decrypt_presigned_url(sk, ct_b64) == payload
    assert decrypt_presigned_url(sk, ct_raw) == payload
    # 2. Raw 32-byte seed & hex seed
    assert decrypt_presigned_url(seed_bytes, ct_b64) == payload
    assert decrypt_presigned_url(seed_hex, ct_b64) == payload
    # 3. Bittensor hotkey JSON file (secretSeed)
    hk_file = tmp_path / "hotkey"
    hk_file.write_text(json.dumps({"secretSeed": seed_hex, "ss58Address": ss58}), encoding="utf-8")
    assert decrypt_presigned_url(hk_file, ct_b64) == payload
    # 4. Substrate Keypair (ED25519)
    kp_ed = Keypair.create_from_seed(seed_hex, crypto_type=KeypairType.ED25519)
    assert kp_ed.ss58_address == ss58
    assert decrypt_presigned_url(kp_ed, ct_b64) == payload
    # 5. Mailbox envelope dict
    assert decrypt_presigned_url(sk, {"ciphertext_b64": ct_b64}) == payload

    # Wrong Ed25519 key must fail
    other_sk, _ = generate_ed25519_hotkey()
    with pytest.raises(PresignedCryptoError):
        decrypt_presigned_url(other_sk, ct_b64)

    # SR25519 Substrate Keypair must be rejected explicitly
    kp_sr = Keypair.create_from_seed(seed_hex, crypto_type=KeypairType.SR25519)
    with pytest.raises(PresignedCryptoError, match="Ed25519"):
        load_ed25519_signing_key(kp_sr)


def test_presigned_payload_validation_and_curve_conversion() -> None:
    sk, ss58 = generate_ed25519_hotkey()
    pk_curve = ed25519_public_to_curve25519(ss58)
    assert len(bytes(pk_curve)) == 32

    with pytest.raises(PresignedCryptoError, match="missing required fields"):
        encrypt_presigned_url(ss58, {"put_url": "https://example.com"})


def test_publish_epoch_presigned_urls_and_skip_invalid_hotkeys() -> None:
    pub_s3 = _FakeS3()
    sub_s3 = _FakeS3()
    pub_store = R2ArtifactStore(
        R2Config(bucket="teutonic-mech1", public_base_url="https://pub.example"),
        s3_client=pub_s3,
    )
    sub_store = R2SubmissionsStore(
        R2Config(bucket="teutonic-mech1-submissions", public_base_url=""),
        s3_client=sub_s3,
    )

    sk1, hk1 = generate_ed25519_hotkey()
    sk2, hk2 = generate_ed25519_hotkey()
    manifest = publish_epoch_presigned_urls(
        pub_store,
        sub_store,
        epoch=3,
        hotkeys_by_uid={1: hk1, 2: hk2, 99: "not-a-valid-ss58"},
        expires_in=1800,
        cutoff_utc="2026-12-20T21:00:00Z",
    )

    assert manifest["epoch"] == 3
    assert manifest["available_count"] == 2
    assert manifest["skipped_count"] == 1
    assert manifest["skipped_hotkeys"][0]["uid"] == 99
    assert ("teutonic-mech1", presigned_manifest_key(3)) in pub_s3.objects

    # Verify both miners can decrypt their own mailbox and NOT each other's
    env1 = json.loads(pub_s3.objects[("teutonic-mech1", presigned_hotkey_key(3, hk1))].decode())
    env2 = json.loads(pub_s3.objects[("teutonic-mech1", presigned_hotkey_key(3, hk2))].decode())
    p1 = decrypt_presigned_url(sk1, env1)
    p2 = decrypt_presigned_url(sk2, env2)
    assert p1["uid"] == 1 and p1["object_key"] == submission_object_key(3, 1, hk1)
    assert p2["uid"] == 2 and p2["object_key"] == submission_object_key(3, 2, hk2)
    with pytest.raises(PresignedCryptoError):
        decrypt_presigned_url(sk1, env2)


def test_finney_close_and_publish_verifies_sha256_and_rejects_spoofing(tmp_path: Path) -> None:
    sub_s3 = _FakeS3()
    sub_store = R2SubmissionsStore(
        R2Config(bucket="teutonic-mech1-submissions", public_base_url=""),
        s3_client=sub_s3,
    )

    _, hk1 = generate_ed25519_hotkey()
    _, hk2 = generate_ed25519_hotkey()
    _, hk3 = generate_ed25519_hotkey()

    key1 = submission_object_key(1, 1, hk1)
    key2 = submission_object_key(1, 2, hk2)
    body1 = b"valid-unencrypted-safetensors-uid1"
    body2 = b"tampered-unencrypted-safetensors-uid2"
    sha1 = hashlib.sha256(body1).hexdigest()
    wrong_sha2 = "0" * 64

    sub_s3.put_object("teutonic-mech1-submissions", key1, body1)
    sub_s3.put_object("teutonic-mech1-submissions", key2, body2)

    # Fake substrate returning commitments for uid 1 (valid), uid 2 (bad sha), uid 3 (spoofed key1!)
    class _Val:
        def __init__(self, v: Any) -> None:
            self.value = v

    class _FakeSub:
        def get_block_number(self, _: Any) -> int:
            return 1050

        def query(self, module: str, storage: str, params: list[Any]) -> _Val:
            if (module, storage) == ("Commitments", "ChannelCommitmentOf"):
                _netuid, hk, _ch = params
                if hk == hk1:
                    return _Val({"block": 1001, "info": encode_commitment_payload(1, sha1, key1)})
                if hk == hk2:
                    return _Val({"block": 1002, "info": encode_commitment_payload(1, wrong_sha2, key2)})
                if hk == hk3:
                    # UID 3 tries to point at UID 1's private object key!
                    return _Val({"block": 1003, "info": encode_commitment_payload(1, sha1, key1)})
            return _Val(None)

    mg = MetagraphSnapshot(
        netuid=3,
        block=1050,
        n=3,
        uids=[1, 2, 3],
        hotkeys={1: hk1, 2: hk2, 3: hk3},
        hotkey_to_uid={hk1: 1, hk2: 2, hk3: 3},
    )
    ledger = FinneyChainLedger(
        k=3,
        max_wait_blocks=100,
        download_dir=tmp_path / "dl",
        public_dir=tmp_path / "pub",
        substrate=_FakeSub(),
    )
    ledger.open_epoch(1, start_block=1000)
    commits = ledger.poll_commitments(1, metagraph=mg)
    assert len(commits) == 3
    assert ledger.is_closed(1) is True

    rejected: dict[int, str] = {}
    refs = ledger.close_and_publish(1, submissions_store=sub_store, rejected=rejected)
    assert [r.uid for r in refs] == [1]
    assert refs[0].sha256 == sha1
    assert (Path(refs[0].path) / "adapter_model.safetensors").read_bytes() == body1
    assert "commitment_mismatch" in rejected[2]
    assert "invalid_object_key" in rejected[3]


def test_commitment_payload_full_64_char_sha256_roundtrip() -> None:
    _, hk = generate_ed25519_hotkey()
    key = submission_object_key(42, 12, hk)
    full_sha = hashlib.sha256(b"adapter-weights").hexdigest()
    encoded = encode_commitment_payload(42, full_sha, key)
    decoded = decode_commitment_fields(encoded["fields"])
    assert decoded is not None
    assert decoded.epoch == 42
    assert decoded.sha256_prefix == full_sha
    assert decoded.object_key == key


@pytest.mark.skipif(
    not (
        Path("/home/box/.secrets/r2-teutonic-mech1.env").is_file()
        and Path("/home/box/.secrets/r2-teutonic-mech1-submissions.env").is_file()
    ),
    reason="Live R2 credentials not present on this machine",
)
def test_live_r2_presigned_end_to_end_roundtrip(tmp_path: Path) -> None:
    """Live E2E against real Cloudflare R2 buckets:
    1. Generate real Ed25519 hotkey
    2. Validator publishes encrypted pre-signed PUT URL to public teutonic-mech1
    3. Miner fetches mailbox via public HTTPS & decrypts with Ed25519 hotkey
    4. Miner HTTP PUTs unencrypted test .safetensors to private teutonic-mech1-submissions
    5. Verify public fetch of submission is blocked (401/403/404)
    6. Validator downloads via master R2 S3 creds & verifies SHA-256
    7. Clean up all test objects from both buckets
    """
    public_store = R2ArtifactStore(R2Config.from_env("/home/box/.secrets/r2-teutonic-mech1.env"))
    submissions_store = R2SubmissionsStore(
        R2Config.from_submissions_env("/home/box/.secrets/r2-teutonic-mech1-submissions.env")
    )

    test_epoch = 9998
    test_uid = 77
    sk, hotkey = generate_ed25519_hotkey()
    obj_key = submission_object_key(test_epoch, test_uid, hotkey)
    mailbox_key = presigned_hotkey_key(test_epoch, hotkey)
    manifest_key = presigned_manifest_key(test_epoch)

    adapter_file = tmp_path / "adapter_model.safetensors"
    adapter_bytes = b"TEUTONIC_M1_LIVE_E2E_TEST_PAYLOAD_" + bytes(range(256)) * 64
    adapter_file.write_bytes(adapter_bytes)
    expected_sha = sha256_file(adapter_file)

    try:
        # 1. Validator publishes encrypted pre-signed PUT URL + manifest to public R2
        manifest = publish_epoch_presigned_urls(
            public_store,
            submissions_store,
            epoch=test_epoch,
            hotkeys_by_uid={test_uid: hotkey},
            expires_in=600,
        )
        assert manifest["available_count"] == 1

        # 2. Miner fetches manifest & encrypted mailbox over public HTTPS
        pub_manifest = fetch_presigned_manifest(DEFAULT_R2_PUBLIC_URL, test_epoch)
        assert pub_manifest["epoch"] == test_epoch
        envelope = fetch_presigned_envelope(DEFAULT_R2_PUBLIC_URL, test_epoch, hotkey)
        assert envelope["hotkey"] == hotkey

        # 3. Miner decrypts pre-signed PUT URL using Ed25519 hotkey
        payload = decrypt_presigned_url(sk, envelope)
        assert payload["object_key"] == obj_key
        assert payload["uid"] == test_uid
        assert payload["epoch"] == test_epoch

        # 4. Miner uploads unencrypted test file via pre-signed HTTP PUT
        uploaded_sha = upload_adapter_via_presigned_url(
            payload["put_url"],
            adapter_file,
            content_type=payload["content_type"],
            max_bytes=payload["max_bytes"],
        )
        assert uploaded_sha == expected_sha

        # 5. Verify public fetch of private submission is BLOCKED (both r2.dev and unauth S3)
        r_r2dev = requests.get(
            f"https://pub-4047af94c756432597f8142678e8aeb8.r2.dev/{obj_key}", timeout=15
        )
        assert r_r2dev.status_code in (401, 403, 404), f"Expected blocked r2.dev, got {r_r2dev.status_code}"
        r_unauth_s3 = requests.get(
            f"{submissions_store.config.endpoint_url}/{submissions_store.config.bucket}/{obj_key}",
            timeout=15,
        )
        assert r_unauth_s3.status_code in (400, 401, 403, 404), (
            f"Expected blocked unauth S3, got {r_unauth_s3.status_code}"
        )

        # 6. Validator reads via master R2 S3 credentials & verifies SHA-256
        dl_path = tmp_path / "validator_downloaded.safetensors"
        submissions_store.download_submission(
            obj_key,
            dl_path,
            expected_sha256=expected_sha,
        )
        assert dl_path.read_bytes() == adapter_bytes
        assert sha256_file(dl_path) == expected_sha
    finally:
        # 7. Clean up all test objects from both buckets
        for fn in (
            lambda: submissions_store.delete_submission(obj_key),
            lambda: public_store.delete_object(mailbox_key),
            lambda: public_store.delete_object(manifest_key),
        ):
            try:
                fn()
            except Exception:
                pass


def test_cli_validator_publish_presigned_and_miner_upload_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from teutonic_m1 import cli as cli_mod

    pub_s3 = _FakeS3()
    sub_s3 = _FakeS3()
    pub_store = R2ArtifactStore(
        R2Config(bucket="teutonic-mech1", public_base_url="https://pub.example"),
        s3_client=pub_s3,
    )
    sub_store = R2SubmissionsStore(
        R2Config(bucket="teutonic-mech1-submissions", public_base_url=""),
        s3_client=sub_s3,
    )

    sk, hk = generate_ed25519_hotkey()
    hotkeys_file = tmp_path / "hotkeys.json"
    hotkeys_file.write_text(json.dumps({"5": hk}), encoding="utf-8")

    monkeypatch.setattr(cli_mod, "R2ArtifactStore", lambda cfg: pub_store)
    monkeypatch.setattr(cli_mod, "R2SubmissionsStore", lambda cfg: sub_store)

    rc = cli_mod.validator_main(
        [
            "publish-presigned",
            "--epoch", "4",
            "--hotkeys-json", str(hotkeys_file),
            "--expires-in", "900",
        ]
    )
    assert rc == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["epoch"] == 4
    assert val_out["available_count"] == 1

    # Mock public HTTP fetch + presigned PUT for miner CLI
    mailbox_bytes = pub_s3.objects[("teutonic-mech1", presigned_hotkey_key(4, hk))]
    monkeypatch.setattr(
        cli_mod,
        "fetch_presigned_envelope",
        lambda base_url, epoch, hotkey: json.loads(mailbox_bytes.decode("utf-8")),
    )

    uploaded_records: list[tuple[str, bytes]] = []

    def _fake_upload(put_url: str, adapter_path: Path, **kwargs: Any) -> str:
        data = Path(adapter_path).read_bytes()
        uploaded_records.append((put_url, data))
        return hashlib.sha256(data).hexdigest()

    monkeypatch.setattr(cli_mod, "upload_adapter_via_presigned_url", _fake_upload)

    hk_file = tmp_path / "miner_ed25519.json"
    hk_file.write_text(json.dumps({"secretSeed": "0x" + bytes(sk).hex()}), encoding="utf-8")
    adapter_file = tmp_path / "adapter_model.safetensors"
    adapter_file.write_bytes(b"cli-test-adapter-bytes")

    rc2 = cli_mod.miner_main(
        [
            "upload",
            "--epoch", "4",
            "--adapter", str(adapter_file),
            "--keyfile", str(hk_file),
            "--skip-commit",
        ]
    )
    assert rc2 == 0
    m_out = json.loads(capsys.readouterr().out)
    assert m_out["uploaded"] is True
    assert m_out["uid"] == 5
    assert m_out["hotkey"] == hk
    assert m_out["object_key"] == submission_object_key(4, 5, hk)
    assert m_out["adapter_sha256"] == hashlib.sha256(b"cli-test-adapter-bytes").hexdigest()
    assert len(uploaded_records) == 1

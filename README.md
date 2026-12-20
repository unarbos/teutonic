# teutonic-mech1

Teutonic Mechanism 1 (Bittensor SN3) — collaborative epochal training of `teutonic-looped-qwen-35b` using **Ed25519-sealed pre-signed private R2 uploads**, **on-chain SHA-256 commitments**, and **Pure LOO+LCB scoring**.

See [docs/llms.txt](docs/llms.txt) for the complete miner/validator operational guide and [SPEC.md](SPEC.md) for the shared interface contract.

## Submission Flow (Ed25519 Pre-Signed Private R2)

1. **Ed25519 Hotkey Registration:** Miners register on SN3 (`netuid=3`) using an **Ed25519** hotkey (canonical SS58 network 42).
2. **Per-Epoch Pre-Signed PUT URLs:** At the start of each epoch (and continuously as new UIDs register or URLs near expiry), the validator generates time-bounded S3/R2 pre-signed `PUT` URLs targeting the private `teutonic-mech1-submissions` bucket (`submissions/epoch_{epoch:04d}/uid_{uid:04d}_{hotkey}.safetensors`), seals each URL payload to that miner's Ed25519 public key via PyNaCl `Ed25519 -> Curve25519` `SealedBox`, and publishes `presigned/epoch_{epoch:04d}/{hotkey}.json` + `manifest.json` to the public `teutonic-mech1` R2 bucket.
3. **Unencrypted Adapter Upload:** Miners fetch their mailbox, decrypt their pre-signed `PUT` URL with their Ed25519 hotkey, and HTTP `PUT` their **unencrypted** `.safetensors` adapter directly into `teutonic-mech1-submissions` (public access disabled; only the validator can read `submissions/`).
4. **On-Chain SHA-256 Commitment:** Miners submit `Commitments.set_commitment_to` on finney SN3 (`netuid=3, mecid=0, channel=1`) with `m1:<epoch>:<sha256_64>:<object_key>` to preserve commitment-rate mechanics.
5. **Validator Ingestion & Verification:** After epoch cutoff, the validator reads on-chain commitments, pulls each committed adapter directly from `teutonic-mech1-submissions` via master R2 S3 credentials, verifies `object_key` ownership and exact SHA-256 match, and runs Pure LOO+LCB scoring.

## Quickstart

```bash
pip install -e ".[live]"

# Miner: inspect & upload + commit
teutonic-miner status
teutonic-miner download --dest ./checkpoints/epoch_0000
teutonic-miner upload --epoch 0 --adapter ./adapter_model.safetensors --keyfile <ed25519_hotkey> --dry-run

# Validator: publish & refresh per-epoch pre-signed PUT URLs
teutonic-validator \
  --r2-env /home/box/.secrets/r2-teutonic-mech1.env \
  --submissions-r2-env /home/box/.secrets/r2-teutonic-mech1-submissions.env \
  publish-presigned --epoch 0 --expires-in 3600 --refresh-interval 300
```

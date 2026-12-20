"""Ed25519 -> X25519 SealedBox encryption for per-epoch R2 pre-signed PUT URLs.

Matches Bittensor Ed25519 hotkeys (SS58 network 42) and prior Teutonic's
PyNaCl Ed25519-to-Curve25519 SealedBox convention.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from nacl.exceptions import CryptoError as NaClCryptoError
from nacl.public import PublicKey, SealedBox
from nacl.signing import SigningKey, VerifyKey

_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58_INDEX = {char: index for index, char in enumerate(_BASE58_ALPHABET)}
_SS58_PREFIX = b"SS58PRE"

REQUIRED_PRESIGNED_FIELDS = frozenset(
    {
        "put_url",
        "object_key",
        "epoch",
        "uid",
        "hotkey",
        "expires_at",
        "max_bytes",
    }
)


class PresignedCryptoError(Exception):
    """Raised when Ed25519 key decoding, sealing, unsealing, or payload validation fails."""


def _base58_encode(value: bytes) -> str:
    number = int.from_bytes(value, "big")
    encoded = ""
    while number:
        number, remainder = divmod(number, 58)
        encoded = _BASE58_ALPHABET[remainder] + encoded
    zeros = len(value) - len(value.lstrip(b"\0"))
    return "1" * zeros + encoded


def _base58_decode(value: str) -> bytes:
    number = 0
    for char in value:
        try:
            digit = _BASE58_INDEX[char]
        except KeyError as exc:
            raise PresignedCryptoError("Invalid base58 character in SS58 address") from exc
        number = number * 58 + digit
    decoded = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    zeros = len(value) - len(value.lstrip("1"))
    return b"\0" * zeros + decoded


def encode_ss58_public_key(public_key: bytes, *, network: int = 42) -> str:
    """Encode a 32-byte Ed25519 public key into a canonical SS58 address (default network 42)."""
    if len(public_key) != 32:
        raise PresignedCryptoError("Ed25519 public key must contain 32 bytes")
    if not 0 <= network < 64:
        raise PresignedCryptoError("Only one-byte SS58 network prefixes (0..63) are supported")
    payload = bytes([network]) + public_key
    checksum = hashlib.blake2b(_SS58_PREFIX + payload, digest_size=64).digest()[:2]
    return _base58_encode(payload + checksum)


def decode_ss58_public_key(address: str, *, expected_network: int = 42) -> bytes:
    """Decode and checksum-verify a canonical SS58 address into its 32-byte public key."""
    if not isinstance(address, str) or not address.strip():
        raise PresignedCryptoError("SS58 address must be a non-empty string")
    decoded = _base58_decode(address.strip())
    if len(decoded) != 35:
        raise PresignedCryptoError(f"SS58 address must decode to 35 bytes, got {len(decoded)}")
    payload, checksum = decoded[:-2], decoded[-2:]
    if payload[0] != expected_network:
        raise PresignedCryptoError(
            f"SS58 address uses unexpected network prefix {payload[0]} != {expected_network}"
        )
    expected = hashlib.blake2b(_SS58_PREFIX + payload, digest_size=64).digest()[:2]
    if checksum != expected:
        raise PresignedCryptoError("SS58 checksum is invalid")
    return payload[1:]


def _resolve_ed25519_pubkey_bytes(
    ed25519_pubkey_or_ss58: Union[str, bytes, bytearray, VerifyKey],
    *,
    expected_network: int = 42,
) -> bytes:
    if isinstance(ed25519_pubkey_or_ss58, VerifyKey):
        return bytes(ed25519_pubkey_or_ss58)
    if isinstance(ed25519_pubkey_or_ss58, (bytes, bytearray)):
        raw = bytes(ed25519_pubkey_or_ss58)
        if len(raw) != 32:
            raise PresignedCryptoError(f"Ed25519 public key must be 32 bytes, got {len(raw)}")
        return raw
    if isinstance(ed25519_pubkey_or_ss58, str):
        text = ed25519_pubkey_or_ss58.strip()
        hex_candidate = text[2:] if text.startswith(("0x", "0X")) else text
        if len(hex_candidate) == 64:
            try:
                return bytes.fromhex(hex_candidate)
            except ValueError:
                pass
        return decode_ss58_public_key(text, expected_network=expected_network)
    raise PresignedCryptoError(
        f"Unsupported Ed25519 public key type: {type(ed25519_pubkey_or_ss58).__name__}"
    )


def ed25519_public_to_curve25519(
    ed25519_pubkey_or_ss58: Union[str, bytes, bytearray, VerifyKey],
    *,
    expected_network: int = 42,
) -> PublicKey:
    """Convert an Ed25519 public key (SS58, 32-byte raw, hex, or VerifyKey) to X25519 PublicKey."""
    raw = _resolve_ed25519_pubkey_bytes(ed25519_pubkey_or_ss58, expected_network=expected_network)
    try:
        return VerifyKey(raw).to_curve25519_public_key()
    except (NaClCryptoError, ValueError, TypeError) as exc:
        raise PresignedCryptoError(
            f"Public key is not a valid Ed25519 point for Curve25519 conversion: {exc}"
        ) from exc


def is_valid_ed25519_ss58(address: str, *, expected_network: int = 42) -> bool:
    """Return True if address is a valid SS58 Ed25519 public key convertible to Curve25519."""
    try:
        ed25519_public_to_curve25519(address, expected_network=expected_network)
        return True
    except PresignedCryptoError:
        return False


def generate_ed25519_hotkey(*, network: int = 42) -> tuple[SigningKey, str]:
    """Generate a fresh Ed25519 SigningKey and its SS58 hotkey address."""
    sk = SigningKey.generate()
    return sk, encode_ss58_public_key(bytes(sk.verify_key), network=network)


def _signing_key_from_dict(data: Mapping[str, Any]) -> SigningKey:
    if "secretSeed" in data and data["secretSeed"]:
        seed_hex = str(data["secretSeed"]).strip().removeprefix("0x").removeprefix("0X")
        try:
            seed = bytes.fromhex(seed_hex)
        except ValueError as exc:
            raise PresignedCryptoError("Hotkey JSON secretSeed is not valid hex") from exc
        if len(seed) != 32:
            raise PresignedCryptoError(f"Ed25519 secretSeed must be 32 bytes, got {len(seed)}")
        return SigningKey(seed)
    if "privateKey" in data and data["privateKey"]:
        pk_hex = str(data["privateKey"]).strip().removeprefix("0x").removeprefix("0X")
        try:
            pk = bytes.fromhex(pk_hex)
        except ValueError as exc:
            raise PresignedCryptoError("Hotkey JSON privateKey is not valid hex") from exc
        if len(pk) in (32, 64):
            return SigningKey(pk[:32])
        raise PresignedCryptoError(f"Ed25519 privateKey must be 32 or 64 bytes, got {len(pk)}")
    if "secretPhrase" in data and data["secretPhrase"]:
        from substrateinterface import Keypair, KeypairType

        kp = Keypair.create_from_mnemonic(
            str(data["secretPhrase"]).strip(),
            crypto_type=KeypairType.ED25519,
        )
        return load_ed25519_signing_key(kp)
    raise PresignedCryptoError(
        "Hotkey JSON must contain 'secretSeed', 'privateKey', or 'secretPhrase'"
    )


def load_ed25519_signing_key(ed25519_seed_or_keypair: Any) -> SigningKey:
    """Normalize a SigningKey, 32-byte seed, hex seed, Bittensor wallet/keyfile, or Substrate Keypair."""
    if isinstance(ed25519_seed_or_keypair, SigningKey):
        return ed25519_seed_or_keypair

    if isinstance(ed25519_seed_or_keypair, (bytes, bytearray)):
        raw = bytes(ed25519_seed_or_keypair)
        if len(raw) == 32:
            return SigningKey(raw)
        if len(raw) == 64:
            return SigningKey(raw[:32])
        raise PresignedCryptoError(f"Ed25519 seed must be 32 bytes, got {len(raw)}")

    if isinstance(ed25519_seed_or_keypair, Path):
        if not ed25519_seed_or_keypair.is_file():
            raise PresignedCryptoError(f"Hotkey file not found: {ed25519_seed_or_keypair}")
        raw_text = ed25519_seed_or_keypair.read_text(encoding="utf-8").strip()
        return load_ed25519_signing_key(raw_text)

    if isinstance(ed25519_seed_or_keypair, Mapping):
        return _signing_key_from_dict(ed25519_seed_or_keypair)

    if isinstance(ed25519_seed_or_keypair, str):
        text = ed25519_seed_or_keypair.strip()
        if not text:
            raise PresignedCryptoError("Empty Ed25519 key input")
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise PresignedCryptoError(f"Invalid hotkey JSON: {exc}") from exc
            return _signing_key_from_dict(parsed)
        maybe_path = Path(text)
        if maybe_path.is_file():
            return load_ed25519_signing_key(maybe_path)
        hex_candidate = text[2:] if text.startswith(("0x", "0X")) else text
        if len(hex_candidate) in (64, 128):
            try:
                raw = bytes.fromhex(hex_candidate)
                return SigningKey(raw[:32])
            except ValueError:
                pass
        if text.startswith("//"):
            from substrateinterface import Keypair, KeypairType

            kp = Keypair.create_from_uri(text, crypto_type=KeypairType.ED25519)
            return load_ed25519_signing_key(kp)
        if len(text.split()) >= 12:
            from substrateinterface import Keypair, KeypairType

            kp = Keypair.create_from_mnemonic(text, crypto_type=KeypairType.ED25519)
            return load_ed25519_signing_key(kp)
        raise PresignedCryptoError("Unrecognized Ed25519 key string format")

    # Bittensor Wallet object (has hotkey_file.data)
    if hasattr(ed25519_seed_or_keypair, "hotkey_file") and hasattr(
        ed25519_seed_or_keypair.hotkey_file, "data"
    ):
        try:
            payload = json.loads(bytes(ed25519_seed_or_keypair.hotkey_file.data))
        except Exception as exc:
            raise PresignedCryptoError(
                "Could not unlock Ed25519 hotkey seed from Bittensor wallet"
            ) from exc
        return _signing_key_from_dict(payload)

    # substrateinterface.Keypair (check crypto_type == ED25519 = 0)
    if hasattr(ed25519_seed_or_keypair, "crypto_type"):
        crypto_type = getattr(ed25519_seed_or_keypair, "crypto_type")
        if int(crypto_type) != 0:
            raise PresignedCryptoError(
                f"Expected Ed25519 Keypair (crypto_type=0), got crypto_type={crypto_type}. "
                "Register your SN3 miner hotkey using Ed25519."
            )
        seed_hex = getattr(ed25519_seed_or_keypair, "seed_hex", None)
        if seed_hex:
            if isinstance(seed_hex, (bytes, bytearray)):
                if len(seed_hex) == 32:
                    return SigningKey(bytes(seed_hex))
                seed_str = seed_hex.decode("ascii")
            else:
                seed_str = str(seed_hex)
            clean = seed_str.strip().removeprefix("0x").removeprefix("0X")
            raw = bytes.fromhex(clean)
            if len(raw) == 32:
                return SigningKey(raw)
        priv = getattr(ed25519_seed_or_keypair, "private_key", None)
        if isinstance(priv, (bytes, bytearray)) and len(priv) >= 32:
            return SigningKey(bytes(priv[:32]))
        raise PresignedCryptoError("Substrate Ed25519 Keypair does not expose a 32-byte seed")

    raise PresignedCryptoError(
        f"Unsupported Ed25519 keypair type: {type(ed25519_seed_or_keypair).__name__}"
    )


def _validate_presigned_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise PresignedCryptoError("Presigned payload must be a JSON object")
    missing = sorted(REQUIRED_PRESIGNED_FIELDS - set(payload.keys()))
    if missing:
        raise PresignedCryptoError(f"Presigned payload missing required fields: {missing}")
    if not isinstance(payload["put_url"], str) or not payload["put_url"].startswith(
        ("https://", "http://")
    ):
        raise PresignedCryptoError("Presigned payload 'put_url' must be an HTTP(S) URL")
    if not isinstance(payload["object_key"], str) or not payload["object_key"].strip():
        raise PresignedCryptoError("Presigned payload 'object_key' must be a non-empty string")
    if not isinstance(payload["epoch"], int) or payload["epoch"] < 0:
        raise PresignedCryptoError("Presigned payload 'epoch' must be a non-negative integer")
    if not isinstance(payload["uid"], int) or payload["uid"] < 0:
        raise PresignedCryptoError("Presigned payload 'uid' must be a non-negative integer")
    if not isinstance(payload["hotkey"], str) or not payload["hotkey"].strip():
        raise PresignedCryptoError("Presigned payload 'hotkey' must be a non-empty string")
    if not isinstance(payload["expires_at"], str) or not payload["expires_at"].strip():
        raise PresignedCryptoError("Presigned payload 'expires_at' must be an ISO-8601 string")
    if not isinstance(payload["max_bytes"], int) or payload["max_bytes"] <= 0:
        raise PresignedCryptoError("Presigned payload 'max_bytes' must be a positive integer")
    return dict(payload)


def build_presigned_payload(
    *,
    put_url: str,
    object_key: str,
    epoch: int,
    uid: int,
    hotkey: str,
    expires_at: Union[str, _dt.datetime],
    max_bytes: int,
    content_type: str = "application/octet-stream",
    bucket: Optional[str] = None,
) -> dict[str, Any]:
    """Build and validate a pre-signed PUT URL payload dict for SealedBox encryption."""
    if isinstance(expires_at, _dt.datetime):
        if expires_at.tzinfo is None:
            raise PresignedCryptoError("expires_at datetime must be timezone-aware")
        expires_str = (
            expires_at.astimezone(_dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
    else:
        expires_str = str(expires_at)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "put_url": put_url,
        "object_key": object_key,
        "epoch": int(epoch),
        "uid": int(uid),
        "hotkey": hotkey,
        "expires_at": expires_str,
        "max_bytes": int(max_bytes),
        "content_type": content_type,
    }
    if bucket:
        payload["bucket"] = bucket
    return _validate_presigned_payload(payload)


def encrypt_presigned_url(
    ed25519_pubkey_or_ss58: Union[str, bytes, bytearray, VerifyKey],
    payload_dict: Mapping[str, Any],
    *,
    as_base64: bool = True,
    expected_network: int = 42,
) -> Union[str, bytes]:
    """Seal a pre-signed PUT URL payload to a miner's Ed25519 hotkey (via Curve25519 SealedBox)."""
    validated = _validate_presigned_payload(payload_dict)
    curve_pk = ed25519_public_to_curve25519(
        ed25519_pubkey_or_ss58, expected_network=expected_network
    )
    plaintext = json.dumps(validated, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ciphertext = bytes(SealedBox(curve_pk).encrypt(plaintext))
    if as_base64:
        return base64.b64encode(ciphertext).decode("ascii")
    return ciphertext


def decrypt_presigned_url(
    ed25519_seed_or_keypair: Any,
    ciphertext: Union[bytes, bytearray, str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Unseal a pre-signed PUT URL payload using the miner's Ed25519 hotkey."""
    signing_key = load_ed25519_signing_key(ed25519_seed_or_keypair)
    curve_sk = signing_key.to_curve25519_private_key()

    if isinstance(ciphertext, Mapping):
        if "ciphertext_b64" not in ciphertext:
            raise PresignedCryptoError("Mailbox envelope dict missing 'ciphertext_b64'")
        ct_input: Union[bytes, bytearray, str] = str(ciphertext["ciphertext_b64"])
    else:
        ct_input = ciphertext

    if isinstance(ct_input, str):
        try:
            raw_ct = base64.b64decode(ct_input.strip(), validate=True)
        except Exception as exc:
            raise PresignedCryptoError(f"Invalid base64 ciphertext: {exc}") from exc
    elif isinstance(ct_input, (bytes, bytearray)):
        raw_ct = bytes(ct_input)
    else:
        raise PresignedCryptoError(f"Unsupported ciphertext type: {type(ciphertext).__name__}")

    try:
        plaintext = SealedBox(curve_sk).decrypt(raw_ct)
    except NaClCryptoError as exc:
        raise PresignedCryptoError(
            "SealedBox decryption failed (wrong Ed25519 hotkey or corrupted ciphertext)"
        ) from exc

    try:
        decoded = json.loads(plaintext.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PresignedCryptoError(f"Decrypted presigned payload is not valid JSON: {exc}") from exc

    return _validate_presigned_payload(decoded)

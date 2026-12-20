"""Cryptographic primitives for Mechanism 1 LoRA submission privacy.

Uses X25519 ephemeral-static Diffie-Hellman + HKDF-SHA256 + AES-256-GCM
to encrypt deterministic tar archives of PEFT LoRA adapter directories.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from pathlib import Path
from typing import Union

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from teutonic_m1 import config

MAGIC = b"TM1LORA1"
HKDF_INFO = b"teutonic-m1-lora-encryption-v1"
KEY_LEN = 32
NONCE_LEN = 12
HEADER_LEN = len(MAGIC) + KEY_LEN + NONCE_LEN


class CryptoError(ValueError):
    """Raised when encryption, decryption, or authentication fails."""


def generate_keypair() -> tuple[str, str]:
    """Generate an X25519 validator keypair.

    Returns:
        (public_hex, private_hex) as 64-character lowercase hex strings.
    """
    private_key = X25519PrivateKey.generate()
    public_key = private_key.public_key()
    priv_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return pub_bytes.hex(), priv_bytes.hex()


def _parse_hex_key(hex_str: str, label: str) -> bytes:
    try:
        raw = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise CryptoError(f"Invalid hex for {label}") from exc
    if len(raw) != KEY_LEN:
        raise CryptoError(f"Invalid length for {label}: expected {KEY_LEN} bytes, got {len(raw)}")
    return raw


def _derive_aes_key(shared_secret: bytes, ephemeral_pub: bytes, recipient_pub: bytes) -> bytes:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=ephemeral_pub + recipient_pub,
        info=HKDF_INFO,
    )
    return hkdf.derive(shared_secret)


def pack_dir_deterministic(adapter_dir: Union[str, Path]) -> bytes:
    """Pack a directory into a deterministic uncompressed tar byte stream."""
    root = Path(adapter_dir).resolve()
    if not root.is_dir():
        raise CryptoError(f"Adapter directory does not exist: {adapter_dir}")

    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for fname in filenames:
            fpath = cur / fname
            if fpath.is_symlink():
                raise CryptoError(f"Symlinks are not allowed in adapter directory: {fpath}")
            rel = fpath.relative_to(root).as_posix()
            entries.append((rel, fpath))

    entries.sort(key=lambda item: item[0])

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:", format=tarfile.USTAR_FORMAT) as tf:
        for rel, fpath in entries:
            data = fpath.read_bytes()
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def unpack_tar_safe(tar_bytes: bytes, out_dir: Union[str, Path]) -> Path:
    """Safely extract a tar archive into out_dir, preventing path traversal."""
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO(tar_bytes)
    try:
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            members = tf.getmembers()
            for member in members:
                if member.issym() or member.islnk() or member.isdev():
                    raise CryptoError(f"Disallowed tar member type: {member.name}")
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise CryptoError(f"Unsafe tar member path: {member.name}")
                target = (dest / member.name).resolve()
                try:
                    target.relative_to(dest)
                except ValueError as exc:
                    raise CryptoError(f"Tar member escapes output directory: {member.name}") from exc

                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise CryptoError(f"Failed to read tar member: {member.name}")
                    target.write_bytes(extracted.read())
                else:
                    raise CryptoError(f"Unsupported tar member type: {member.name}")
    except tarfile.TarError as exc:
        raise CryptoError(f"Corrupt tar payload: {exc}") from exc

    return dest


def commitment_hash(enc_path: Union[str, Path]) -> str:
    """Return the SHA-256 hex digest of an encrypted submission file."""
    h = hashlib.sha256()
    with open(enc_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def lora_weights_sha256(adapter_dir: Union[str, Path]) -> str:
    """Return the SHA-256 hex digest of adapter_model.safetensors in adapter_dir."""
    weights_path = Path(adapter_dir) / config.ADAPTER_WEIGHTS_FILE
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {config.ADAPTER_WEIGHTS_FILE} in {adapter_dir}")
    return commitment_hash(weights_path)


def encrypt_lora(
    adapter_dir: Union[str, Path],
    recipient_public_hex: str,
    out_path: Union[str, Path],
) -> str:
    """Encrypt a LoRA adapter directory to a validator's X25519 public key.

    Args:
        adapter_dir: Path to PEFT adapter directory.
        recipient_public_hex: Validator X25519 public key (64-char hex).
        out_path: Destination file path for the encrypted blob.

    Returns:
        SHA-256 hex commitment hash of the written ciphertext file.
    """
    recipient_pub_bytes = _parse_hex_key(recipient_public_hex, "recipient_public_hex")
    recipient_pub = X25519PublicKey.from_public_bytes(recipient_pub_bytes)

    plaintext = pack_dir_deterministic(adapter_dir)

    ephemeral_priv = X25519PrivateKey.generate()
    ephemeral_pub_bytes = ephemeral_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    shared_secret = ephemeral_priv.exchange(recipient_pub)
    aes_key = _derive_aes_key(shared_secret, ephemeral_pub_bytes, recipient_pub_bytes)
    nonce = os.urandom(NONCE_LEN)
    aad = MAGIC + ephemeral_pub_bytes + recipient_pub_bytes
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext, aad)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    blob = MAGIC + ephemeral_pub_bytes + nonce + ciphertext
    out_file.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def decrypt_lora(
    enc_path: Union[str, Path],
    private_hex: str,
    out_dir: Union[str, Path],
) -> str:
    """Decrypt an encrypted LoRA submission and extract it into out_dir.

    Args:
        enc_path: Path to the encrypted blob.
        private_hex: Validator X25519 private key (64-char hex).
        out_dir: Directory where the adapter files will be extracted.

    Returns:
        String path to the extracted adapter directory.

    Raises:
        CryptoError: If the file is malformed, tampered with, or key is wrong.
    """
    priv_bytes = _parse_hex_key(private_hex, "private_hex")
    private_key = X25519PrivateKey.from_private_bytes(priv_bytes)
    recipient_pub_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    blob = Path(enc_path).read_bytes()
    if len(blob) < HEADER_LEN + 16:
        raise CryptoError("Encrypted file is truncated or too short")
    if blob[: len(MAGIC)] != MAGIC:
        raise CryptoError("Invalid encrypted LoRA magic header")

    offset = len(MAGIC)
    ephemeral_pub_bytes = blob[offset : offset + KEY_LEN]
    offset += KEY_LEN
    nonce = blob[offset : offset + NONCE_LEN]
    offset += NONCE_LEN
    ciphertext = blob[offset:]

    try:
        ephemeral_pub = X25519PublicKey.from_public_bytes(ephemeral_pub_bytes)
        shared_secret = private_key.exchange(ephemeral_pub)
        aes_key = _derive_aes_key(shared_secret, ephemeral_pub_bytes, recipient_pub_bytes)
        aad = MAGIC + ephemeral_pub_bytes + recipient_pub_bytes
        plaintext = AESGCM(aes_key).decrypt(nonce, ciphertext, aad)
    except (InvalidTag, ValueError) as exc:
        raise CryptoError("Authentication failed: ciphertext tampered or wrong key") from exc

    extracted = unpack_tar_safe(plaintext, out_dir)
    return str(extracted)

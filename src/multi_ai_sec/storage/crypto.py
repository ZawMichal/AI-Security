"""AES-256-GCM encryption for biometric face embeddings at rest."""

from __future__ import annotations

import base64
import binascii
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from multi_ai_sec.storage.permissions import restrict_file_permissions

_FORMAT_VERSION = 1
_NONCE_LEN = 12
_HEADER_LEN = 1 + _NONCE_LEN
_KEY_LEN = 32


class EmbeddingCryptoError(Exception):
    """Raised when embedding key loading, encryption, or decryption fails."""


def generate_embedding_key() -> str:
    """Generate a URL-safe base64-encoded 256-bit AES key."""
    return base64.urlsafe_b64encode(os.urandom(_KEY_LEN)).decode("ascii")


class EmbeddingEncryptor:
    """Encrypt and decrypt float32 embedding vectors using AES-256-GCM."""

    def __init__(self, key_b64: str) -> None:
        if not key_b64 or not key_b64.strip():
            raise EmbeddingCryptoError("Embedding key must not be empty")
        try:
            raw_key = base64.urlsafe_b64decode(key_b64.strip().encode("ascii"))
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise EmbeddingCryptoError("Embedding key is not valid base64url ASCII") from exc

        if len(raw_key) != _KEY_LEN:
            raise EmbeddingCryptoError(
                f"Expected {_KEY_LEN}-byte AES-256 key after decoding, got {len(raw_key)} bytes"
            )
        self._aesgcm = AESGCM(raw_key)

    @classmethod
    def from_env(
        cls,
        env_var: str = "AI_SEC_EMBEDDING_KEY",
        env: Mapping[str, str] | None = None,
    ) -> EmbeddingEncryptor:
        """Load embedding key from environment and fail closed if missing."""
        env_map = os.environ if env is None else env
        key_b64 = env_map.get(env_var, "").strip()
        if not key_b64:
            raise EmbeddingCryptoError(
                f"Missing required embedding encryption key in environment variable '{env_var}'"
            )
        return cls(key_b64)

    def encrypt_vector(self, vector: np.ndarray, aad: bytes = b"") -> bytes:
        """Serialize a 1D float32 vector and encrypt it with AES-256-GCM."""
        arr = np.ascontiguousarray(vector, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise EmbeddingCryptoError(
                f"Expected non-empty 1D embedding vector, got shape {arr.shape}"
            )
        nonce = os.urandom(_NONCE_LEN)
        ciphertext = self._aesgcm.encrypt(nonce, arr.tobytes(order="C"), aad)
        return bytes([_FORMAT_VERSION]) + nonce + ciphertext

    def decrypt_vector(
        self,
        blob: bytes,
        expected_dim: int | None = None,
        aad: bytes = b"",
    ) -> np.ndarray:
        """Decrypt an AES-256-GCM blob back into a 1D float32 numpy vector."""
        if len(blob) <= _HEADER_LEN:
            raise EmbeddingCryptoError("Encrypted embedding blob is truncated")
        version = blob[0]
        if version != _FORMAT_VERSION:
            raise EmbeddingCryptoError(f"Unsupported embedding blob version: {version}")

        nonce = blob[1:_HEADER_LEN]
        ciphertext = blob[_HEADER_LEN:]
        try:
            plaintext = self._aesgcm.decrypt(nonce, ciphertext, aad)
        except InvalidTag as exc:
            raise EmbeddingCryptoError(
                "Embedding decryption failed: invalid key, AAD, or tampered ciphertext"
            ) from exc

        if len(plaintext) == 0 or len(plaintext) % 4 != 0:
            raise EmbeddingCryptoError("Decrypted payload length is not valid float32 byte data")

        arr = np.frombuffer(plaintext, dtype=np.float32).copy()
        if expected_dim is not None and arr.size != expected_dim:
            raise EmbeddingCryptoError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {arr.size}"
            )
        return arr


def load_or_create_local_encryptor(
    key_file: Path | str = "data/.embedding_key",
    env_var: str = "AI_SEC_EMBEDDING_KEY",
    env: Mapping[str, str] | None = None,
) -> EmbeddingEncryptor:
    """Load embedding key from env_var, or fall back to a local restricted key file."""
    env_map = os.environ if env is None else env
    env_val = env_map.get(env_var, "").strip()
    if env_val:
        return EmbeddingEncryptor(env_val)

    path = Path(key_file)
    if path.is_file():
        return EmbeddingEncryptor(path.read_text(encoding="utf-8").strip())

    path.parent.mkdir(parents=True, exist_ok=True)
    key = generate_embedding_key()
    path.write_text(key + "\n", encoding="utf-8")
    restrict_file_permissions(path)
    return EmbeddingEncryptor(key)

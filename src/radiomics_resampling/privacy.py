"""Defensive HMAC-key metadata and accidental-secret serialization guards."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable


class SecretSerializationError(RuntimeError):
    """Raised if raw or reversibly encoded secret material reaches an output."""


def key_metadata(key_id: str, key: bytes) -> Dict[str, str]:
    """Return only the approved identifier and one-way fingerprint."""
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("La clave HMAC debe tener al menos 32 bytes.")
    if not isinstance(key_id, str) or not key_id.strip() or key_id.upper() == "PENDING":
        raise ValueError("key_id debe estar definido.")
    return {"key_id": key_id, "key_sha256": hashlib.sha256(key).hexdigest()}


def _secret_tokens(secret: bytes) -> Iterable[str]:
    yield base64.b64encode(secret).decode("ascii")
    yield secret.hex()
    try:
        decoded = secret.decode("utf-8")
    except UnicodeDecodeError:
        return
    if decoded:
        yield decoded


def assert_secret_not_serialized(payload: Any, secret: bytes) -> None:
    """Reject raw, base64, or hexadecimal key material in a JSON-compatible payload."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    for token in _secret_tokens(secret):
        if token and token in serialized:
            raise SecretSerializationError("Se detectó material de clave serializable en una salida.")


def assert_secret_absent_from_files(paths: Iterable[Path], secret: bytes) -> None:
    """Scan text outputs for reversible representations of the runtime secret."""
    tokens = [token.encode("utf-8") for token in _secret_tokens(secret) if token]
    for path in paths:
        if not path.is_file():
            continue
        content = path.read_bytes()
        if any(token in content for token in tokens):
            raise SecretSerializationError(f"Se detectó material de clave en {path}.")

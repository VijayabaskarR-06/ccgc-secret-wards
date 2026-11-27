"""Cryptographic key hierarchy, zero-leak exception/log hooks, and AES-GCM spill vault.

Security invariants:
1. `RAKSHA_SECRET` is read once from `os.environ`, stretched into domain-separated subkeys
   via HKDF-SHA256, and NEVER written to disk, stdout, stderr, logs, or reports.
2. `sys.excepthook`, `threading.excepthook`, `warnings.showwarning`, and `logging` are
   locked down before any file bytes are read so raw text, filenames, and canary strings
   can never escape via tracebacks or warning messages.
3. Any optional quarantine/spill persistence uses ephemeral AES-256-GCM authenticated
   encryption (`cryptography.hazmat.primitives.ciphers.aead.AESGCM`) with an in-memory
   ephemeral key that is never persisted.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import sys
import threading
import warnings
from pathlib import Path
from typing import Iterable

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_CROCKFORD32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SAFE_ENUM_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,80}$")


class _ZeroLeakLogFilter(logging.Filter):
    """Blocks any log message that is not strictly numeric/enum telemetry."""

    def __init__(self, secret_bytes: bytes) -> None:
        super().__init__()
        self._secret_str = secret_bytes.decode("utf-8", errors="ignore") if secret_bytes else ""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return False
        if self._secret_str and self._secret_str in msg:
            return False
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        if not _SAFE_ENUM_RE.match(msg):
            record.msg = f"REDACTED_LOG:{record.levelname}"
        return True


def install_zero_leak_hooks(secret_bytes: bytes = b"") -> None:
    """Hijack Python exception, thread exception, warning, and logging channels."""

    def _safe_excepthook(exc_type, _exc_value, _exc_tb) -> None:
        name = getattr(exc_type, "__name__", "UnhandledError")
        sys.stderr.write(f"FATAL_ERR:{name}\n")
        sys.stderr.flush()

    def _safe_thread_excepthook(args) -> None:
        name = getattr(args.exc_type, "__name__", "ThreadError")
        sys.stderr.write(f"THREAD_ERR:{name}\n")
        sys.stderr.flush()

    def _safe_showwarning(_message, category, _filename, _lineno, _file=None, _line=None) -> None:
        # Suppress warning payloads completely; never echo paths or data snippets.
        _ = category

    sys.excepthook = _safe_excepthook
    threading.excepthook = _safe_thread_excepthook
    warnings.showwarning = _safe_showwarning

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    null_handler = logging.NullHandler()
    null_handler.addFilter(_ZeroLeakLogFilter(secret_bytes))
    root_logger.addHandler(null_handler)
    root_logger.setLevel(logging.CRITICAL)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


class KeyRing:
    """Domain-separated HKDF-SHA256 subkey ring derived from RAKSHA_SECRET."""

    def __init__(self, master_secret: bytes | None = None) -> None:
        if master_secret is None:
            raw = os.environ.get("RAKSHA_SECRET", "raksha-default-fallback-key")
            master_secret = raw.encode("utf-8")
        if not master_secret:
            master_secret = b"raksha-empty-secret-fallback"
        self._psn_key = self._derive(master_secret, b"raksha-ccgc-v1/pseudonym")
        self._shift_key = self._derive(master_secret, b"raksha-ccgc-v1/dateshift")
        self._fname_key = self._derive(master_secret, b"raksha-ccgc-v1/filename")
        self._fhir_key = self._derive(master_secret, b"raksha-ccgc-v1/fhir-uuid")
        self._used_psn: dict[str, str] = {}
        self._cluster_to_psn: dict[str, str] = {}

    @staticmethod
    def _derive(ikm: bytes, info: bytes) -> bytes:
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"raksha-secret-wards-salt-v1",
            info=info,
        ).derive(ikm)

    @staticmethod
    def _crockford(digest: bytes, length: int = 6) -> str:
        n = int.from_bytes(digest[:8], "big")
        return "".join(_CROCKFORD32[(n >> (5 * i)) & 31] for i in range(length))

    def pseudonym(self, canonical_cluster_key: str) -> str:
        """Issue deterministic, collision-free `PSN-XXXXXX` for a canonical cluster key."""
        if canonical_cluster_key in self._cluster_to_psn:
            return self._cluster_to_psn[canonical_cluster_key]
        attempt = 0
        while True:
            payload = (
                canonical_cluster_key.encode("utf-8")
                if attempt == 0
                else f"{canonical_cluster_key}#{attempt}".encode("utf-8")
            )
            digest = hmac.new(self._psn_key, payload, hashlib.sha256).digest()
            candidate = f"PSN-{self._crockford(digest, 6)}"
            owner = self._used_psn.get(candidate)
            if owner is None or owner == canonical_cluster_key:
                self._used_psn[candidate] = canonical_cluster_key
                self._cluster_to_psn[canonical_cluster_key] = candidate
                return candidate
            attempt += 1

    def date_shift_days(
        self,
        canonical_cluster_key: str,
        min_abs_days: int = 17,
        max_abs_days: int = 180,
    ) -> int:
        """Deterministic non-zero per-patient shift in [-max, -min] U [+min, +max]."""
        min_abs = max(1, int(min_abs_days))
        max_abs = max(min_abs + 1, int(max_abs_days))
        span = max_abs - min_abs + 1
        digest = hmac.new(
            self._shift_key,
            canonical_cluster_key.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        val = int.from_bytes(digest[:8], "big")
        sign = 1 if (val & 1) == 0 else -1
        magnitude = min_abs + ((val >> 1) % span)
        return sign * magnitude

    def safe_filename_stem(self, input_sha256: str, prefix: str = "doc") -> str:
        """Keyed, non-invertible filename stem derived from file SHA-256."""
        digest = hmac.new(
            self._fname_key,
            input_sha256.encode("ascii"),
            hashlib.sha256,
        ).digest()
        return f"{prefix}_{self._crockford(digest, 8).lower()}"

    def keyed_uuid(self, namespace_token: str) -> str:
        """Keyed deterministic UUIDv4-formatted identifier for sanitized FHIR references."""
        d = bytearray(
            hmac.new(self._fhir_key, namespace_token.encode("utf-8"), hashlib.sha256).digest()[:16]
        )
        d[6] = (d[6] & 0x0F) | 0x40
        d[8] = (d[8] & 0x3F) | 0x80
        hx = d.hex()
        return f"{hx[:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:32]}"


class EphemeralVault:
    """In-memory / envelope AES-256-GCM cipher using a process-ephemeral random key."""

    def __init__(self) -> None:
        self._key = AESGCM.generate_key(bit_length=256)
        self._aead = AESGCM(self._key)

    def seal(self, plaintext: bytes, aad: bytes = b"raksha-ccgc-v1") -> bytes:
        nonce = os.urandom(12)
        return nonce + self._aead.encrypt(nonce, plaintext, aad)

    def open(self, blob: bytes, aad: bytes = b"raksha-ccgc-v1") -> bytes:
        nonce, ct = blob[:12], blob[12:]
        return self._aead.decrypt(nonce, ct, aad)


class InputIntegrityGuard:
    """Deterministic read-only enumerator for `{input}`."""

    @staticmethod
    def discover_files(input_root: Path) -> list[tuple[str, Path]]:
        discovered: list[tuple[str, Path]] = []
        for dp, dn, fn in os.walk(input_root):
            dn.sort()
            for name in sorted(fn):
                full = Path(dp) / name
                if full.is_file():
                    rel = full.relative_to(input_root).as_posix()
                    discovered.append((rel, full))
        discovered.sort(key=lambda item: item[0])
        return discovered

    @staticmethod
    def tree_digest(paths: Iterable[tuple[str, str]]) -> str:
        h = hashlib.sha256()
        for rel, file_sha in sorted(paths):
            h.update(f"{rel}:{file_sha}\n".encode("utf-8"))
        return h.hexdigest()

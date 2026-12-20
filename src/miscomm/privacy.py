"""Pseudonymisation, secret redaction and verbatim-leak fingerprints."""
from __future__ import annotations

import hmac
import re
import secrets
from functools import lru_cache
from hashlib import sha256
from typing import Iterable

from . import config

_WORD = re.compile(r"\w+", re.UNICODE)
SHINGLE = 10


@lru_cache(maxsize=1)
def _salt() -> bytes:
    """Per-study secret salt, created once and stored in the private dir."""
    path = config.SECRETS_DIR / "hmac_salt.hex"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
        path.chmod(0o600)
    return bytes.fromhex(path.read_text().strip())


def pseudo_id(*parts: object, length: int = 16) -> str:
    """Keyed hash: stable within the study, not reversible by dictionary attack."""
    msg = "\x1f".join("" if p is None else str(p) for p in parts).encode("utf-8")
    return hmac.new(_salt(), msg, sha256).hexdigest()[:length]


# --- secret redaction (applied before any text leaves the machine) ----------------
_REDACTIONS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"), "<API_KEY>"),
    (re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"), "<API_KEY>"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "<API_KEY>"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "<API_KEY>"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "<API_KEY>"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "<JWT>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "<PRIVATE_KEY>"),
    (re.compile(r"(?i)\b(password|passwd|şifre|parola|secret|token|api[_-]?key)\s*[:=]\s*\S+"), r"\1=<REDACTED>"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
    (re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b"), "<IBAN>"),
    (re.compile(r"(?<!\d)(?:\+?90\s?)?0?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)"), "<PHONE>"),
    (re.compile(r"/Users/[^/\s]+/"), "~/"),
]


def redact(text: str | None) -> str | None:
    if not text:
        return text
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    return text


# --- verbatim-leak fingerprints (shared algorithm with scripts/privacy_guard.py) ----
def shingle_hashes(text: str, k: int = SHINGLE) -> set[str]:
    toks = _WORD.findall(text.lower())
    out = set()
    for i in range(len(toks) - k + 1):
        window = toks[i : i + k]
        if sum(t.isalpha() for t in window) < k * 0.6:
            continue
        out.add(sha256(" ".join(window).encode("utf-8")).hexdigest()[:16])
    return out


def write_fingerprints(texts: Iterable[str]) -> int:
    hashes: set[str] = set()
    for t in texts:
        if t:
            hashes |= shingle_hashes(t)
    config.FINGERPRINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.FINGERPRINT_FILE.write_text("\n".join(sorted(hashes)))
    config.FINGERPRINT_FILE.chmod(0o600)
    return len(hashes)

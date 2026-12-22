#!/usr/bin/env python3
"""Pre-commit privacy guard for the miscomm project.

Blocks a commit when any staged file
  1. lives on a forbidden path or has a raw-data extension,
  2. is suspiciously large,
  3. contains secrets, e-mail addresses or absolute home-directory paths,
  4. contains a notebook with stored outputs, or
  5. quotes real conversation text: 10-word shingles of the staged file are
     compared against a hashed fingerprint index of the author's own prompts.
     The index lives outside the repo (~/dsa210-private/fingerprints/) and holds
     only truncated SHA-256 digests, never text. If the index is missing or empty
     the commit is blocked, because this check cannot run.

Phrases the author deliberately publishes (e.g. the project title) are listed in
`.privacy-allowlist` at the repo root; their shingles are exempt from check 5.

Standard library only, so it runs under any system Python (>=3.8).
Override for a reviewed false positive: PRIVACY_GUARD_ALLOW=1 git commit ...
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

PRIVATE_DIR = Path(os.environ.get("DSA210_PRIVATE_DIR", Path.home() / "dsa210-private"))
FINGERPRINTS = PRIVATE_DIR / "fingerprints" / "prompt_shingles.txt"
ALLOWLIST_NAME = ".privacy-allowlist"
SHINGLE = 10
MAX_BYTES = 3_000_000

FORBIDDEN_PATH = re.compile(
    r"(^|/)(data|private|dsa210-private)/|\.(parquet|sqlite|db|vscdb|zst|pkl)$|(^|/)\.env",
    re.IGNORECASE,
)
RAW_EXPORT_NAME = re.compile(r"(^|/)(conversations(-\d+)?\.json|Etkinliğim\.json|MyActivity\.json)$")
FIXTURE_PREFIX = "tests/fixtures/"

SECRET_PATTERNS = {
    "Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "OpenAI key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9]{20,}"),
    "Google key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "AWS key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "Private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
EMAIL_ALLOW = re.compile(r"@(example\.(com|org)|users\.noreply\.github\.com)$|^noreply@", re.IGNORECASE)
HOME_PATH = re.compile(r"/Users/[A-Za-z0-9._\-]+/|/home/[A-Za-z0-9._\-]+/")
WORD = re.compile(r"\w+", re.UNICODE)


def shingle_hashes(text: str, k: int = SHINGLE) -> set[str]:
    """Must stay identical to miscomm.privacy.shingle_hashes."""
    toks = WORD.findall(text.lower())
    out = set()
    for i in range(len(toks) - k + 1):
        window = toks[i : i + k]
        if sum(t.isalpha() for t in window) < k * 0.6:  # skip code-like / numeric windows
            continue
        out.add(sha256(" ".join(window).encode("utf-8")).hexdigest()[:16])
    return out


def staged_files() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        capture_output=True, check=True,
    ).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def staged_blob(path: str) -> bytes:
    return subprocess.run(["git", "show", f":{path}"], capture_output=True, check=True).stdout


def check(path: str, blob: bytes, fingerprints: set[str] | None) -> list[str]:
    problems = []
    is_fixture = path.startswith(FIXTURE_PREFIX)
    if FORBIDDEN_PATH.search(path):
        problems.append("forbidden path or raw-data file type")
    if RAW_EXPORT_NAME.search(path) and not is_fixture:
        problems.append("looks like a raw platform export")
    if path.endswith(".jsonl") and not is_fixture:
        problems.append("JSONL outside tests/fixtures (raw logs?)")
    if len(blob) > MAX_BYTES:
        problems.append(f"file is {len(blob)/1e6:.1f} MB (> {MAX_BYTES/1e6:.0f} MB)")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return problems  # binary (e.g. PNG): path/size checks only
    for name, pat in SECRET_PATTERNS.items():
        if pat.search(text):
            problems.append(f"possible {name}")
    emails = [m.group(0) for m in EMAIL.finditer(text) if not EMAIL_ALLOW.search(m.group(0))]
    if emails:
        problems.append(f"{len(emails)} e-mail address(es)")
    if HOME_PATH.search(text) and path != "scripts/privacy_guard.py":
        problems.append("absolute home-directory path (use ~ or a relative path)")
    if path.endswith(".ipynb"):
        try:
            nb = json.loads(text)
            if any(c.get("outputs") for c in nb.get("cells", [])):
                problems.append("notebook has stored outputs (clear them before committing)")
        except json.JSONDecodeError:
            pass
    if fingerprints:
        hits = shingle_hashes(text) & fingerprints
        if hits:
            problems.append(f"{len(hits)} 10-word passage(s) match your real conversation prompts")
    return problems


def allowlisted_hashes(path: Path) -> set[str]:
    """Shingles of phrases approved for publication (one phrase per line, # comments)."""
    if not path.exists():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            out |= shingle_hashes(line)
    return out


def main() -> int:
    files = staged_files()
    if not files:
        return 0
    failed = False
    index = set(FINGERPRINTS.read_text().split()) if FINGERPRINTS.exists() else set()
    fingerprints = None
    if index:
        root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip())
        fingerprints = index - allowlisted_hashes(root / ALLOWLIST_NAME)
    else:
        failed = True
        print(f"[privacy-guard] BLOCKED: no fingerprint index at {FINGERPRINTS}, so the verbatim-leak "
              "check cannot run. Set DSA210_PRIVATE_DIR or rebuild it with `make ingest`.")
    for path in files:
        problems = check(path, staged_blob(path), fingerprints)
        if problems:
            failed = True
            print(f"[privacy-guard] BLOCKED {path}: " + "; ".join(problems))
    if failed:
        if os.environ.get("PRIVACY_GUARD_ALLOW") == "1":
            print("[privacy-guard] PRIVACY_GUARD_ALLOW=1 set: allowing after manual review.")
            return 0
        print("[privacy-guard] Commit aborted. Fix the files, or re-run with PRIVACY_GUARD_ALLOW=1 after review.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

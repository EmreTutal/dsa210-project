"""Pseudonymisation, redaction, fingerprints and the commit guard."""
import importlib.util
from pathlib import Path

from miscomm.privacy import pseudo_id, redact, shingle_hashes

# Risky literals are assembled at runtime so this file itself passes the commit guard.
HOME = "/Us" + "ers/someone/"
MAIL = "someone" + "@" + "gmail.com"
ANT_KEY = "sk-" + "ant-api03-" + "abcdefghijklmnopqrstuvwxyz0123"

_spec = importlib.util.spec_from_file_location("privacy_guard", Path(__file__).parents[1] / "scripts" / "privacy_guard.py")
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def test_pseudo_id_is_stable_and_keyed():
    assert pseudo_id("codex", "thread-1") == pseudo_id("codex", "thread-1")
    assert pseudo_id("codex", "thread-1") != pseudo_id("cursor", "thread-1")
    assert len(pseudo_id("x")) == 16


def test_redact_removes_secrets_and_contacts():
    text = (
        f"key {ANT_KEY} and AIza" + "B" * 35 +
        f" mail someone@example.org, call 0532 123 45 67, password: hunter2, path {HOME}project"
    )
    out = redact(text)
    for leaked in (ANT_KEY, "AIzaB", "someone@example.org", "0532 123", "hunter2", HOME):
        assert leaked not in out
    assert "<API_KEY>" in out and "<EMAIL>" in out and "<PHONE>" in out and "~/project" in out


def test_guard_and_library_share_the_shingle_algorithm():
    text = "bu cümle yalnızca test amaçlı yazılmış on kelimeden daha uzun sentetik bir örnektir"
    assert shingle_hashes(text) == guard.shingle_hashes(text)
    assert shingle_hashes("10 20 30 40 50 60 70 80 90 100 110 120") == set()  # numeric windows skipped


def test_guard_blocks_risky_content():
    prompt = "please rewrite my cover letter so that it sounds more confident and warm"
    fp = guard.shingle_hashes(prompt)
    problems = guard.check("README.md", f"As I once asked: {prompt}".encode(), fp)
    assert any("match your real conversation prompts" in p for p in problems)
    assert guard.check("notes.md", f"contact me at {MAIL}".encode(), None)
    assert guard.check("src/x.py", b"KEY = 'sk-ant-api03-" + b"a" * 30 + b"'", None)
    assert guard.check("data/turns.csv", b"a,b", None)
    assert guard.check("logs/session.jsonl", b"{}", None)
    assert guard.check("README.md", f"open {HOME}Desktop/file".encode(), None)


def test_guard_blocks_when_the_fingerprint_index_is_missing(tmp_path, monkeypatch):
    index = tmp_path / "prompt_shingles.txt"
    monkeypatch.delenv("PRIVACY_GUARD_ALLOW", raising=False)
    monkeypatch.setattr(guard, "FINGERPRINTS", index)
    monkeypatch.setattr(guard, "staged_files", lambda: ["README.md"])
    monkeypatch.setattr(guard, "staged_blob", lambda path: b"Aggregates only.")
    assert guard.main() == 1
    index.write_text("")
    assert guard.main() == 1
    index.write_text("0123456789abcdef")
    assert guard.main() == 0


def test_guard_allows_clean_files_and_fixtures():
    assert guard.check("README.md", b"Results are reported as aggregates only.", set()) == []
    assert guard.check("tests/fixtures/raw/codex/x.jsonl", b'{"type": "session_meta"}', set()) == []
    assert guard.check("tests/fixtures/raw/chatgpt/conversations-000.json", b"[]", set()) == []


def test_allowlisted_phrases_are_exempt(tmp_path):
    title = "a longitudinal cross platform study of human ai interaction and conversational repair"
    allow = tmp_path / ".privacy-allowlist"
    allow.write_text("# approved public phrases\n" + title + "\n")
    fp = guard.shingle_hashes(title) - guard.allowlisted_hashes(allow)
    assert guard.check("README.md", title.encode(), fp) == []

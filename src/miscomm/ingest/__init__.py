"""Platform adapters. Each exposes `load(raw_dir) -> list[Turn]`."""
from . import chatgpt, claude_ai, claude_code, codex, cursor, gemini

ADAPTERS = {
    "chatgpt": chatgpt.load,
    "claude_ai": claude_ai.load,
    "gemini": gemini.load,
    "codex": codex.load,
    "claude_code": claude_code.load,
    "cursor": cursor.load,
}

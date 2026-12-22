"""Project-wide settings. Every path to personal data resolves outside the repository."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]

# Private workspace (never inside the repo). Override with DSA210_PRIVATE_DIR.
PRIVATE_DIR = Path(os.environ.get("DSA210_PRIVATE_DIR", Path.home() / "dsa210-private"))
RAW_SNAPSHOT = Path(os.environ.get("DSA210_RAW_SNAPSHOT", PRIVATE_DIR / "raw" / "2026-12-20"))
PROCESSED_DIR = PRIVATE_DIR / "processed"
SECRETS_DIR = PRIVATE_DIR / "secrets"
LABELS_DIR = PRIVATE_DIR / "labels"
FINGERPRINT_FILE = PRIVATE_DIR / "fingerprints" / "prompt_shingles.txt"

# Public, aggregate-only outputs (override for demo runs on synthetic data).
REPORTS_DIR = Path(os.environ.get("DSA210_REPORTS_DIR", REPO_ROOT / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Analysis window (pre-registered). The study was conceived on 2026-12-19 (Istanbul);
# everything from that day on is excluded to avoid reactivity.
LOCAL_TZ = ZoneInfo("Europe/Istanbul")
DATA_CUTOFF_UTC = datetime(2026, 12, 19, 0, 0, tzinfo=LOCAL_TZ).astimezone(timezone.utc)

# Sessions run inside this project are part of the study itself, not data.
STUDY_PROJECT_MARKERS = ("dsa210-project", "dsa210_project")

PLATFORM_FAMILY = {
    "chatgpt": "conversational",
    "claude_ai": "conversational",
    "gemini": "conversational",
    "codex": "agentic",
    "claude_code": "agentic",
    "cursor": "agentic",
}

# Gemini Takeout entries without a conversation URL are grouped by inactivity gap.
GEMINI_SESSION_GAP_MIN = 30

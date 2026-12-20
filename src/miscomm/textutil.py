"""Small parsing helpers shared by adapters."""
from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterator

import zstandard

from . import config


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Read .jsonl or .jsonl.zst, skipping malformed lines."""
    if path.suffix == ".zst":
        with open(path, "rb") as fh:
            reader = zstandard.ZstdDecompressor().stream_reader(fh)
            stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            lines = stream.read().splitlines()
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def from_epoch(x: float | int | None, ms: bool = False) -> datetime | None:
    if x is None:
        return None
    return datetime.fromtimestamp(x / 1000 if ms else x, tz=timezone.utc)


def is_study_path(path: str | None) -> bool:
    return bool(path) and any(m in path for m in config.STUDY_PROJECT_MARKERS)


class _TextExtractor(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "ul", "ol", "pre", "h1", "h2", "h3", "h4", "tr", "table"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str | None) -> str:
    if not html:
        return ""
    p = _TextExtractor()
    p.feed(html)
    return re.sub(r"\n{3,}", "\n\n", "".join(p.parts)).strip()


def project_slug(path: str | None) -> str | None:
    """Platform-independent project identity: Cursor and Claude Code encode the
    working directory as 'Users-me-Documents-GitHub-repo'; Codex stores the absolute path.
    All map to the same lowercase slug (which is then pseudonymised, never published)."""
    if not path:
        return None
    return re.sub(r"[^A-Za-z0-9]+", "-", path).strip("-").lower()

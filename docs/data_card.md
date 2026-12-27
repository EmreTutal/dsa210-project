# Data card

**What it is.** Every message the author typed into six AI tools between February 2025 and
18 December 2026, linked to the AI's response and to the author's next message.
**Who it describes.** One person: the author, a Turkish-speaking computer-science student.
**Availability.** Private. Raw exports and processed tables never leave the author's machine
(`~/dsa210-private/`, outside this repository). The repository publishes only code,
aggregate tables, figures and synthetic fixtures that reproduce each raw format.

## Sources

| platform | family | how obtained | raw format | conversation structure |
|---|---|---|---|---|
| ChatGPT | conversational | account data export | `conversations-NNN.json`, message tree with parent pointers | tree (edits / regenerations are branches) |
| Claude.ai | conversational | account data export | `conversations.json`, `parent_message_uuid` links | tree |
| Gemini | conversational | Google Takeout, *My Activity → Gemini Apps* (Turkish locale) | one activity per prompt; title `"<prompt> sorgusuna yanıt istendi"`, answer as HTML | conversation URL on 96% of entries; the rest grouped by a 30-min inactivity gap |
| Codex | agentic | local rollout logs (`.jsonl` / `.jsonl.zst`) + thread SQLite DB | event stream per thread | linear; sub-agent threads dropped |
| Claude Code | agentic | local session transcripts + prompt history | event stream per session | linear; transcripts before Nov 2026 were auto-deleted, only prompts survive |
| Cursor | agentic | local agent transcripts + editor state DB | role/content rows, `turn_ended` markers | linear; send time parsed from an injected `<timestamp>` tag |

## Size and coverage (analysis set, after exclusions)

| platform | human turns (all) | analysis turns | conversations | period | median words | with AI response | turn-level timestamp | model known | tokens known |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| ChatGPT | 4,580 | 4,382 | 1,074 | 2025-02 → 2026-12 | 9 | 98% | 100% | 100% | – |
| Claude.ai | 322 | 305 | 86 | 2025-03 → 2026-11 | 15 | 99% | 100% | – | – |
| Gemini | 2,074 | 2,011 | 525 | 2025-07 → 2026-12 | 11 | 99% | 100% | – | – |
| Codex | 2,317 | 2,206 | 621 | 2026-04 → 2026-12 | 11 | 97% | 100% | 100% | 97% |
| Claude Code | 2,137 | 1,204 | 342 | 2026-04 → 2026-12 | 10 | 26%* | 100% | 26% | 26% |
| Cursor | 1,658 | 1,630 | 565 | 2026-04 → 2026-12 | 11 | 98% | 95% | 22% | – |
| **Total** | **13,088** | **11,738** | **3,213** | 2025-02 → 2026-12 | 10 | 91% | 99% | 62% | 21% |

\* 884 Claude Code analysis turns are *prompt-only* (transcript deleted by the tool).
Source: [`reports/tables/dataset_overview.csv`](../reports/tables/dataset_overview.csv),
[`exclusions_by_platform.csv`](../reports/tables/exclusions_by_platform.csv).

**Exclusions** (13,088 → 11,738): 971 non-prompts (mostly Claude Code slash commands),
273 attachment-only prompts, 74 non-interactive runs, 32 turns after the cutoff, 0 in the
study's own repository (all such sessions fall after the cutoff). A further 250 messages that Cursor
wrote itself are not human turns and are dropped at ingest
([deviation 5](deviations.md)).

## Behavioural repair signals available (Layer A)

| signal | ChatGPT | Claude.ai | Gemini | Codex | Claude Code | Cursor |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| prompt edited and resent | ✓ | ✓ | | | | |
| answer regenerated | ✓ | ✓ | | | | |
| agent interrupted | | | | ✓ | ✓ | ✓ |
| user interjected mid-turn | | | | ✓ | ✓ (queued) | ✓ (inferred) |
| tool call rejected by user | | | | | ✓ | |
| platform error | | | | ✓ | ✓ | ✓ |

Because availability differs, cross-platform comparisons use the linguistic label (Layer B),
which is produced identically for every platform (see the pre-registration).

## Processing

`miscomm ingest` → one row per human turn (`src/miscomm/schema.py`). Notable decisions:

* platform-injected context (environment blocks, `AGENTS.md`, skill hints, system reminders,
  task notifications, tool results) is stripped; only human-authored text is kept;
* identifiers (conversations, turns, working directories) are replaced by keyed hashes (HMAC-SHA-256
  with a private salt), so project and repository names never appear in outputs;
* duplicated Cursor transcripts (same conversation under two worktree folders) are kept once;
  replayed history in resumed Codex sessions is de-duplicated;
* negative durations (clock skew, branch re-ordering; 28 rows) are set to missing;
* Claude.ai exports contain 125 completely empty human messages; they are dropped.

## Known limitations

* **Single user**: nothing here generalises beyond the author.
* **Missing data**: Claude Code transcripts before Nov 2026 were deleted by the tool's
  retention policy; deleted conversations on any platform are absent; Gemini answers are the
  rendered HTML shown in Takeout.
* **Measurement differences**: model identity is unknown for Gemini and Claude.ai; Cursor has
  no response timing; token counts exist only for Codex and Claude Code.
* **Language detection** (lingua, Turkish vs English) is unreliable for very short or
  code-heavy prompts; these are marked `und` (7% of the analysis set).

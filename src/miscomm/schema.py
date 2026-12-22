"""Unified record produced by every platform adapter.

Unit of analysis = one *human turn*: a message the user sent, together with an
aggregate of the AI's response up to the next human message. Tree-structured
platforms (ChatGPT, Claude.ai) keep their branches through `parent_turn_key`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime

HUMAN_KINDS = ("prompt", "command", "shell", "agent_answer")


@dataclass
class Turn:
    platform: str
    conv_key: str
    turn_key: str
    ts: datetime | None  # UTC send time of the human message
    text: str  # human text, cleaned of platform-injected context (PRIVATE)
    order: float = 0.0  # tie-breaker for ordering within a conversation
    human_kind: str = "prompt"
    surface: str | None = None  # web, cli, vscode, desktop, ide, cloud ...
    project_key: str | None = None  # pseudonymised working directory (agentic)
    is_study_project: bool = False
    is_interactive: bool = True
    parent_turn_key: str | None = None  # previous human turn on the same branch
    on_main_path: bool = True
    model: str | None = None
    mode: str | None = None
    n_attachments: int = 0
    has_image: bool = False
    has_paste: bool = False
    # --- AI response aggregate -------------------------------------------------------
    has_response: bool = True
    response_text: str | None = None  # every natural-language message, joined (PRIVATE)
    response_final: str | None = None  # last message only; shown to annotators (PRIVATE)
    resp_n_messages: int = 0
    resp_n_tool_calls: int = 0
    resp_start_ts: datetime | None = None
    resp_end_ts: datetime | None = None
    resp_duration_s: float | None = None
    tokens_in: int | None = None
    tokens_cached: int | None = None
    tokens_out: int | None = None
    tokens_reasoning: int | None = None
    # --- behavioural repair signals (labelling layer A) ------------------------------
    sig_interrupted: bool = False  # user stopped the generation / agent turn
    sig_error: bool = False  # response ended in a platform error
    sig_edited: bool = False  # user later edited this prompt and resent it
    sig_regenerated: bool = False  # user asked for another answer to this prompt
    sig_steered: bool = False  # user interjected while the agent was still working
    sig_tool_denied: bool = False  # user rejected an agent tool call
    # --- provenance --------------------------------------------------------------------
    source_quality: str = "full"  # full | prompt_only
    ts_precision: str = "second"  # second | minute | conversation | none

    def to_dict(self) -> dict:
        return asdict(self)


TURN_COLUMNS = [f.name for f in fields(Turn)]
PRIVATE_TEXT_COLUMNS = ("text", "response_text", "response_final", "next_text")

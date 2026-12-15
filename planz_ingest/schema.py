# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Unified ingest schema: ``IngestRecord{session_id, source, title, messages[]}``.

Validation is strict for known fields, forward-compatible for unknown ones (extra top-level keys
are ignored and NOT part of the fingerprint; extra message keys are rejected to keep messages
canonical). All structures are frozen so a validated record is safe to hash and pass around.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

ALLOWED_ROLES = ("user", "assistant")
_TS_TYPES = (str, int, float, type(None))


class SchemaError(ValueError):
    """Raised by ``validate_record``; carries a ``detail`` string for the error report."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class Message:
    role: str
    text: str
    ts: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "text": self.text}
        if self.ts is not None:
            out["ts"] = self.ts
        return out


@dataclass(frozen=True)
class IngestRecord:
    session_id: str
    source: str
    title: str
    messages: tuple[Message, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source": self.source,
            "title": self.title,
            "messages": [m.to_dict() for m in self.messages],
        }


def _require_str(obj: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    if key not in obj:
        raise SchemaError(f"missing required field '{key}'")
    val = obj[key]
    if not isinstance(val, str):
        raise SchemaError(f"field '{key}' must be a string, got {type(val).__name__}")
    if not allow_empty and not val.strip():
        raise SchemaError(f"field '{key}' must be a non-empty string")
    return val


def _validate_message(raw: Any, idx: int) -> Message:
    if not isinstance(raw, dict):
        raise SchemaError(f"messages[{idx}] must be an object, got {type(raw).__name__}")
    extra = set(raw) - {"role", "text", "ts"}
    if extra:
        raise SchemaError(f"messages[{idx}] has unknown field(s): {sorted(extra)}")
    role = _require_str(raw, "role").strip().lower()
    if role not in ALLOWED_ROLES:
        raise SchemaError(f"messages[{idx}].role must be one of {list(ALLOWED_ROLES)}, got {role!r}")
    text = _require_str(raw, "text")
    ts = raw.get("ts")
    if ts is not None and (isinstance(ts, bool) or not isinstance(ts, _TS_TYPES)):
        raise SchemaError(f"messages[{idx}].ts must be str/int/float/null, got {type(ts).__name__}")
    return Message(role=role, text=text, ts=ts)


def validate_record(raw: Any, *, default_source: str = "", default_title: str = "") -> IngestRecord:
    """Validate one raw dict and return a frozen ``IngestRecord`` (raises ``SchemaError``).

    Required: ``session_id`` (non-empty str), ``messages`` (non-empty list of valid messages).
    Optional: ``source`` (str, default ``default_source``), ``title`` (str, default ``default_title``;
    empty title is allowed). Unknown top-level keys are ignored (not part of the fingerprint).
    """
    if not isinstance(raw, dict):
        raise SchemaError(f"record must be an object, got {type(raw).__name__}")
    session_id = _require_str(raw, "session_id").strip()
    if "messages" not in raw:
        raise SchemaError("missing required field 'messages'")
    msgs = raw["messages"]
    if not isinstance(msgs, list):
        raise SchemaError(f"field 'messages' must be a list, got {type(msgs).__name__}")
    if not msgs:
        raise SchemaError("field 'messages' must be a non-empty list")
    parsed = tuple(_validate_message(m, i) for i, m in enumerate(msgs))
    source = raw.get("source", default_source)
    if not isinstance(source, str):
        raise SchemaError(f"field 'source' must be a string, got {type(source).__name__}")
    title = raw.get("title", default_title)
    if not isinstance(title, str):
        raise SchemaError(f"field 'title' must be a string, got {type(title).__name__}")
    return IngestRecord(session_id=session_id, source=source.strip(),
                        title=title, messages=parsed)

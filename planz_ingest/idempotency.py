# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Idempotency: canonical record hash + append-only import index.

* ``canonical_json(record)`` — deterministic serialization (sorted keys, no whitespace, UTF-8).
* ``fingerprint(record)`` — sha256 of that JSON; identical content imported from ANY source/path
  yields the same fingerprint, so re-imports are skipped.
* ``ImportIndex`` — append-only JSONL (``{"fingerprint","session_id","source"}`` per line).
  It never rewrites existing lines; corrupted lines are skipped and reported as ``E_INDEX``
  warnings (they do not abort the import).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from .errors import ErrorCode, IngestError
from .schema import IngestRecord


def canonical_json(record: IngestRecord) -> str:
    """Canonical CONTENT identity of a record.

    ``source`` is provenance metadata and is deliberately EXCLUDED: the same conversation mirrored
    through two routes (file vs http, jsonl vs json) dedupes to one fingerprint. Everything that
    changes the conversation content (session_id, title, ordered messages) is included.
    """
    payload = record.to_dict()
    payload.pop("source", None)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(record: IngestRecord) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IndexEntry:
    fingerprint: str
    session_id: str
    source: str


class ImportIndex:
    """Append-only fingerprint index. Single-writer by design (no locking); see docs/INGEST.md."""

    def __init__(self, path: str):
        self.path = path
        self._entries: dict[str, IndexEntry] = {}
        self._lines_before = 0
        self._warnings: list[IngestError] = []
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        fp = obj["fingerprint"]
                        if not isinstance(fp, str) or len(fp) != 64:
                            raise ValueError("fingerprint must be a 64-char sha256 hex string")
                        self._entries[fp] = IndexEntry(
                            fingerprint=fp,
                            session_id=str(obj.get("session_id", "")),
                            source=str(obj.get("source", "")),
                        )
                        self._lines_before += 1
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                        self._warnings.append(IngestError(
                            ErrorCode.E_INDEX, path, f"skipping corrupt index line: {exc}",
                            line=line_no))
        self._appended = 0

    # -- read ---------------------------------------------------------------
    def __contains__(self, fp: str) -> bool:
        return fp in self._entries

    def get(self, fp: str) -> Optional[IndexEntry]:
        return self._entries.get(fp)

    @property
    def entries(self) -> dict[str, IndexEntry]:
        return dict(self._entries)

    @property
    def lines_before(self) -> int:
        return self._lines_before

    @property
    def lines_appended(self) -> int:
        return self._appended

    @property
    def warnings(self) -> tuple[IngestError, ...]:
        return tuple(self._warnings)

    # -- write (append only) -------------------------------------------------
    def add(self, record: IngestRecord, fp: Optional[str] = None) -> str:
        fp = fp or fingerprint(record)
        if fp in self._entries:
            return fp  # already indexed; never rewrite
        line = json.dumps({"fingerprint": fp, "session_id": record.session_id,
                           "source": record.source}, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._entries[fp] = IndexEntry(fp, record.session_id, record.source)
        self._appended += 1
        return fp

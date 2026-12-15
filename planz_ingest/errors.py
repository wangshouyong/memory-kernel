# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Error model for planz_ingest.

Error codes are stable strings (documented in docs/INGEST.md). One bad item never aborts a batch:
the pipeline collects ``IngestError`` objects and continues.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class ErrorCode(str, Enum):
    E_SOURCE = "E_SOURCE"        # source unreadable / unknown kind
    E_ENCODING = "E_ENCODING"    # bytes are not valid UTF-8
    E_JSON = "E_JSON"            # malformed JSON (line or whole document)
    E_SCHEMA = "E_SCHEMA"        # JSON valid but does not match IngestRecord schema
    E_EMPTY = "E_EMPTY"          # source/file produced zero records
    E_FETCH = "E_FETCH"          # HTTP fetching failed or no fetcher injected
    E_APPEND = "E_APPEND"        # injected append_fn raised (write NOT recorded as imported)
    E_INDEX = "E_INDEX"          # corrupted line in the import index (skipped, reported)


@dataclass(frozen=True)
class IngestError:
    code: ErrorCode
    origin: str                  # file path / url / "<accepted>" for append errors
    detail: str
    item_index: Optional[int] = None    # 0-based index within the source stream (when known)
    line: Optional[int] = None          # 1-based line number for JSONL/text sources

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code.value,
            "origin": self.origin,
            "detail": self.detail,
        }
        if self.item_index is not None:
            out["item_index"] = self.item_index
        if self.line is not None:
            out["line"] = self.line
        return out

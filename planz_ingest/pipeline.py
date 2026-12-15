# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Ingest pipeline: adapters -> schema validation -> idempotency -> injected ledger append.

Guarantees
----------
* per-item error isolation: a malformed/invalid item is reported and the batch continues;
* idempotent replay: same record content (same sha256 fingerprint) is written at most once,
  regardless of which adapter/path delivered it;
* ledger-agnostic: the caller injects ``append_fn(record)``; a raised exception is isolated as
  ``E_APPEND`` and the record is NOT marked as imported (so a later replay can retry);
* deterministic: no wall clock, no randomness; report and index lines depend only on input order
  and content.

The package never imports ``memory_kernel`` (or any private dependency).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .adapters import Fetcher, SourceSpec, iter_source_items
from .errors import ErrorCode, IngestError
from .idempotency import ImportIndex, fingerprint
from .schema import IngestRecord, SchemaError, validate_record

AppendFn = Callable[[IngestRecord], Any]

_DEFAULT_SOURCE = {"jsonl": "jsonl", "json": "json", "txt": "txt", "http": "http", "auto": "file"}


@dataclass(frozen=True)
class IngestReport:
    source: str
    index_path: str
    total: int
    imported: int
    duplicates: int
    rejected: int
    records: tuple[IngestRecord, ...]
    fingerprints: tuple[str, ...]
    errors: tuple[IngestError, ...]
    index_lines_before: int
    index_lines_after: int
    index_warnings: tuple[IngestError, ...]
    append_mode: str                     # "injected" | "return"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "index_path": self.index_path,
            "total": self.total,
            "imported": self.imported,
            "duplicates": self.duplicates,
            "rejected": self.rejected,
            "append_mode": self.append_mode,
            "index_lines_before": self.index_lines_before,
            "index_lines_after": self.index_lines_after,
            "records": [r.to_dict() for r in self.records],
            "fingerprints": list(self.fingerprints),
            "errors": [e.to_dict() for e in self.errors],
            "index_warnings": [e.to_dict() for e in self.index_warnings],
        }


def _default_source_label(spec: SourceSpec) -> str:
    if spec.source:
        return spec.source
    if spec.kind == "http":
        return "http"
    if spec.path:
        return os.path.basename(spec.path) or _DEFAULT_SOURCE.get(spec.kind, "file")
    return _DEFAULT_SOURCE.get(spec.kind, "file")


def ingest(spec: SourceSpec, index_path: str, *, append_fn: Optional[AppendFn] = None,
           fetcher: Optional[Fetcher] = None) -> IngestReport:
    """Import one source into the append-only index.

    ``append_fn`` is the injected sink (usually a thin adapter over the caller's ledger). When it is
    ``None`` the validated records are returned in ``report.records`` for the caller to write.
    The record is written to the index only after ``append_fn`` returned successfully.
    """
    index = ImportIndex(index_path)
    default_source = _default_source_label(spec)
    records: list[IngestRecord] = []
    fingerprints: list[str] = []
    errors: list[IngestError] = []
    total = imported = duplicates = rejected = 0

    for item in iter_source_items(spec, fetcher):
        total += 1
        if item.error is not None:
            errors.append(item.error)
            rejected += 1
            continue
        try:
            record = validate_record(item.raw, default_source=default_source,
                                     default_title=spec.title)
        except SchemaError as exc:
            errors.append(IngestError(ErrorCode.E_SCHEMA, item.origin, exc.detail,
                                      item_index=item.item_index, line=item.line))
            rejected += 1
            continue
        fp = fingerprint(record)
        if fp in index:
            duplicates += 1
            continue
        if append_fn is not None:
            try:
                append_fn(record)
            except Exception as exc:  # noqa: BLE001 - user sink; isolate and allow retry
                errors.append(IngestError(ErrorCode.E_APPEND, item.origin,
                                          f"append_fn raised {type(exc).__name__}: {exc}",
                                          item_index=item.item_index, line=item.line))
                rejected += 1
                continue
        index.add(record, fp)
        imported += 1
        records.append(record)
        fingerprints.append(fp)

    if total == 0:
        errors.append(IngestError(ErrorCode.E_EMPTY, spec.path or spec.url or "",
                                  "source produced no records"))
    mode = "injected" if append_fn is not None else "return"
    return IngestReport(
        source=default_source,
        index_path=index_path,
        total=total,
        imported=imported,
        duplicates=duplicates,
        rejected=rejected,
        records=tuple(records),
        fingerprints=tuple(fingerprints),
        errors=tuple(errors),
        index_lines_before=index.lines_before,
        index_lines_after=index.lines_before + index.lines_appended,
        index_warnings=index.warnings,
        append_mode=mode,
    )

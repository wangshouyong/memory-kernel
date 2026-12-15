# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Source adapters: JSONL file / single JSON-or-TXT file / HTTP (injected fetcher).

Every adapter yields ``SourceItem`` objects. A parse problem becomes a ``SourceItem`` carrying an
``IngestError`` instead of raising, so the pipeline can isolate per-item failures. No network code
lives here: HTTP sources require an injected ``fetcher(url) -> bytes|str`` (tests pass a fake).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from .errors import ErrorCode, IngestError

Fetcher = Callable[[str], "bytes | str"]


@dataclass(frozen=True)
class SourceSpec:
    kind: str                       # "jsonl" | "json" | "txt" | "http" | "auto"
    path: Optional[str] = None
    url: Optional[str] = None
    source: str = ""                # source label override
    title: str = ""                 # default title for formats without one (txt)

    @staticmethod
    def jsonl(path: str, source: str = "", title: str = "") -> "SourceSpec":
        return SourceSpec(kind="jsonl", path=path, source=source, title=title)

    @staticmethod
    def json_file(path: str, source: str = "", title: str = "") -> "SourceSpec":
        return SourceSpec(kind="json", path=path, source=source, title=title)

    @staticmethod
    def text_file(path: str, source: str = "", title: str = "") -> "SourceSpec":
        return SourceSpec(kind="txt", path=path, source=source, title=title)

    @staticmethod
    def http(url: str, source: str = "", title: str = "") -> "SourceSpec":
        return SourceSpec(kind="http", url=url, source=source, title=title)


@dataclass(frozen=True)
class SourceItem:
    origin: str
    item_index: Optional[int] = None
    line: Optional[int] = None
    raw: Any = None
    error: Optional[IngestError] = None


def _decode(data: "bytes | str", origin: str) -> tuple[Optional[str], Optional[IngestError]]:
    if isinstance(data, str):
        return data, None
    try:
        return data.decode("utf-8-sig"), None
    except UnicodeDecodeError as exc:
        return None, IngestError(ErrorCode.E_ENCODING, origin,
                                 f"source is not valid UTF-8: {exc}")


def _looks_like_record(obj: Any) -> bool:
    return isinstance(obj, dict) and "session_id" in obj and "messages" in obj


def parse_jsonl(data: "bytes | str", origin: str) -> list[SourceItem]:
    """One JSON object per line; blank lines skipped; malformed lines are isolated errors."""
    text, err = _decode(data, origin)
    if err is not None:
        return [SourceItem(origin=origin, error=err)]
    items: list[SourceItem] = []
    idx = 0
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            items.append(SourceItem(origin=origin, line=line_no, item_index=idx,
                                    error=IngestError(ErrorCode.E_JSON, origin,
                                                      f"invalid JSON: {exc.msg} (col {exc.colno})",
                                                      item_index=idx, line=line_no)))
            idx += 1
            continue
        items.append(SourceItem(origin=origin, line=line_no, item_index=idx, raw=raw))
        idx += 1
    return items


def parse_json_document(data: "bytes | str", origin: str) -> list[SourceItem]:
    """Single JSON document: a record object, a list of records, or {"sessions"|"records": [...]}."""
    text, err = _decode(data, origin)
    if err is not None:
        return [SourceItem(origin=origin, error=err)]
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        return [SourceItem(origin=origin, error=IngestError(
            ErrorCode.E_JSON, origin, f"invalid JSON document: {exc.msg} (col {exc.colno})"))]
    if isinstance(doc, dict) and isinstance(doc.get("sessions"), list):
        rows: Any = doc["sessions"]
    elif isinstance(doc, dict) and isinstance(doc.get("records"), list):
        rows = doc["records"]
    elif isinstance(doc, list):
        rows = doc
    elif _looks_like_record(doc):
        rows = [doc]
    else:
        return [SourceItem(origin=origin, raw=doc)]  # schema validation will reject it
    return [SourceItem(origin=origin, item_index=i, raw=r) for i, r in enumerate(rows)]


def _text_record(text: str, origin: str, title: str, source: str) -> dict[str, Any]:
    import hashlib
    digest = hashlib.sha256(f"{origin}\n{text}".encode("utf-8")).hexdigest()[:16]
    return {
        "session_id": f"txt-{digest}",
        "source": source or "txt",
        "title": title or os.path.splitext(os.path.basename(origin))[0],
        "messages": [{"role": "user", "text": text}],
    }


def parse_text(data: "bytes | str", origin: str, *, title: str = "", source: str = "") -> list[SourceItem]:
    """A plain-text file becomes ONE session with one user message; empty file -> E_EMPTY."""
    text, err = _decode(data, origin)
    if err is not None:
        return [SourceItem(origin=origin, error=err)]
    content = text.strip()
    if not content:
        return [SourceItem(origin=origin, error=IngestError(
            ErrorCode.E_EMPTY, origin, "text source is empty"))]
    return [SourceItem(origin=origin, item_index=0,
                       raw=_text_record(content, origin, title, source))]


def _sniff_kind(data: "bytes | str", url: str) -> str:
    suffix = os.path.splitext(url.split("?")[0])[1].lower()
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix in (".txt", ".md"):
        return "txt"
    text, _ = _decode(data, url)
    if text is None:
        return "txt"
    stripped = text.strip()
    if stripped.startswith("["):
        return "json"
    if stripped.startswith("{"):
        try:
            json.loads(stripped)
            return "json"
        except json.JSONDecodeError:
            return "jsonl"
    return "txt"


def fetch_source(url: str, fetcher: Optional[Fetcher], *, kind: str = "auto",
                 source: str = "", title: str = "") -> list[SourceItem]:
    """HTTP source: fetching is delegated to the injected ``fetcher``; no network import here."""
    if fetcher is None:
        return [SourceItem(origin=url, error=IngestError(
            ErrorCode.E_FETCH, url, "no fetcher injected for an http source"))]
    try:
        payload = fetcher(url)
    except Exception as exc:  # noqa: BLE001 - fetcher is user code; isolate its failure
        return [SourceItem(origin=url, error=IngestError(
            ErrorCode.E_FETCH, url, f"fetcher failed: {type(exc).__name__}: {exc}"))]
    if not isinstance(payload, (bytes, str)):
        return [SourceItem(origin=url, error=IngestError(
            ErrorCode.E_FETCH, url, f"fetcher must return bytes or str, got {type(payload).__name__}"))]
    resolved = _sniff_kind(payload, url) if kind in ("auto", "http") else kind
    if resolved == "jsonl":
        return parse_jsonl(payload, url)
    if resolved == "json":
        return parse_json_document(payload, url)
    return parse_text(payload, url, title=title, source=source or "http")


def _read_file(path: str) -> tuple[Optional[bytes], Optional[IngestError]]:
    try:
        with open(path, "rb") as fh:
            return fh.read(), None
    except OSError as exc:
        return None, IngestError(ErrorCode.E_SOURCE, path, f"cannot read source: {exc}")


def iter_source_items(spec: SourceSpec, fetcher: Optional[Fetcher] = None) -> Iterator[SourceItem]:
    """Yield ``SourceItem`` objects for a ``SourceSpec`` (never raises for item-level problems)."""
    kind = spec.kind
    if kind == "http":
        yield from fetch_source(spec.url or "", fetcher, kind="auto",
                                source=spec.source, title=spec.title)
        return
    if not spec.path:
        yield SourceItem(origin="", error=IngestError(ErrorCode.E_SOURCE, "", "path is required"))
        return
    path = spec.path
    if kind == "auto":
        suffix = os.path.splitext(path)[1].lower()
        kind = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "json",
                ".txt": "txt", ".md": "txt"}.get(suffix, "")
        if not kind:
            yield SourceItem(origin=path, error=IngestError(
                ErrorCode.E_SOURCE, path, f"cannot infer source kind from suffix {suffix!r}"))
            return
    data, err = _read_file(path)
    if err is not None:
        yield SourceItem(origin=path, error=err)
        return
    assert data is not None
    if kind == "jsonl":
        yield from parse_jsonl(data, path)
    elif kind == "json":
        yield from parse_json_document(data, path)
    elif kind == "txt":
        yield from parse_text(data, path, title=spec.title, source=spec.source)
    else:
        yield SourceItem(origin=path, error=IngestError(
            ErrorCode.E_SOURCE, path, f"unknown source kind {kind!r}"))

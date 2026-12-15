# SPDX-License-Identifier: Apache-2.0
"""planz_ingest — multi-source adapters + idempotent import (no core dependency).

The package is deliberately dependency-free and injectable:

* source parsing is pure functions over bytes/str (no network here: HTTP uses an injected
  ``fetcher`` callable, tests pass a fake);
* the ledger is NOT imported. Upper layers inject ``append_fn(record)`` and own the write;
* the import index is an append-only JSONL keyed by a sha256 fingerprint of the canonical record.

Public API: ``ingest``, ``IngestRecord``, ``Message``, ``IngestReport``, ``IngestError``,
``import_index``, ``fingerprint``, ``parse_jsonl``, ``parse_json_document``, ``parse_text``,
``fetch_source``; plus the corpus version registry (``CorpusRegistry``/``CorpusEntry``/
``describe_idf_source``, see ``docs/CORPUS-REGISTRY.md``).
"""

from __future__ import annotations

from .errors import ErrorCode, IngestError
from .schema import ALLOWED_ROLES, IngestRecord, Message, SchemaError, validate_record
from .adapters import (SourceSpec, iter_source_items, parse_json_document, parse_jsonl,
                       parse_text, fetch_source)
from .idempotency import ImportIndex, canonical_json, fingerprint
from .pipeline import IngestReport, ingest
# SPEC §8 / §13 语料版本注册表（internal-task，`docs/CORPUS-REGISTRY.md`）：append-only、owner 落名、
# sha256 原始字节口径、idf_version 只认显式关联（不做前缀猜测）。
from .corpus_registry import (
    CorpusEntry,
    CorpusRegistry,
    IdfSourceFacts,
    IdfSourceLink,
    describe_idf_source,
)

__all__ = [
    "ALLOWED_ROLES", "CorpusEntry", "CorpusRegistry", "ErrorCode", "IdfSourceFacts",
    "IdfSourceLink", "ImportIndex", "IngestError", "IngestRecord", "IngestReport",
    "Message", "SchemaError", "SourceSpec", "canonical_json", "describe_idf_source",
    "fetch_source", "fingerprint", "ingest", "iter_source_items", "parse_json_document",
    "parse_jsonl", "parse_text", "validate_record",
]

__version__ = "0.1.0"

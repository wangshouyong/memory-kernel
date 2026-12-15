# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""Corpus version registry (WP15 / internal-task) — append-only facts, no I/O, no clock.

SPEC §8 asks the five corpora to have an owner and a size; §13 D-IDF-1 requires every IDF to
answer "built from which corpus version, generated when". This module is the **data** layer:

* ``CorpusEntry`` — one immutable fact: a corpus version, the sha256 of its bytes, its size, a
  **named** owner, a purpose, and a *caller-supplied* logical timestamp;
* ``CorpusRegistry`` — append-only registry; JSONL in / JSONL out as **strings**. A new version
  for the same ``corpus_id`` must be strictly greater; history lines are never rewritten;
* ``describe_idf_source(idf_version, registry)`` — resolves ``idf-<yyyymmddHHMM>-<sha8>`` to the
  corpus entry that produced it, or reports ``unmeasured`` instead of guessing.
* ``link_idf_snapshot(registry, snapshot, *, created_at)`` — the **bridge** from a kernel IDF
  snapshot to a corpus version: reads ``snapshot.version``/``snapshot.corpus_ref`` (duck-typed, no
  kernel import), writes one explicit ``IdfSourceLink``, and returns the resulting
  ``IdfSourceFacts``. A snapshot with no ``corpus_ref`` yields ``unmeasured:no_corpus_ref`` — the
  bridge never fabricates an association (contract: ``docs/CORPUS-REGISTRY.md`` §8).

Hard boundaries (contract: ``docs/CORPUS-REGISTRY.md``):

* **no clock** — ``created_at`` is given by the caller; nothing here reads the wall clock;
* **no I/O** — serialization is ``to_jsonl() -> str`` / ``from_jsonl(text)``; the CLI does files;
* **no guessing** — the IDF ``sha8`` is a digest over df/n_docs/tokenizer params, NOT the corpus
  file sha256, so it cannot be reverse-mapped; association is an explicit ``IdfSourceLink``;
* **no legality claim** — the registry proves "which corpus version this was", never "the data is
  lawful / authorised / de-identified" (see §6 of the doc).
* **dependency direction** — this package never imports ``memory_kernel``; the bridge is
  duck-typed, so the kernel stays free of ``planz_ingest`` imports (AST-asserted by tests).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

__all__ = [
    "ALLOWED_PURPOSES",
    "CORPUS_ID_RE",
    "CREATED_AT_RE",
    "CorpusEntry",
    "CorpusRegistry",
    "CorpusRegistryError",
    "E_SNAPSHOT",
    "E_SNAPSHOT_CORPUS_MISMATCH",
    "IDF_VERSION_RE",
    "IdfSourceFacts",
    "IdfSourceLink",
    "KIND_CORPUS",
    "KIND_IDF_SOURCE",
    "SHA256_HEX_RE",
    "UNMEASURED_CORPUS_MISSING",
    "UNMEASURED_NO_CORPUS_REF",
    "UNMEASURED_NO_IDF_LINK",
    "describe_idf_source",
    "is_idf_version",
    "is_sha256_hex",
    "link_idf_snapshot",
]

# --------------------------------------------------------------------------- #
# constants / error model
# --------------------------------------------------------------------------- #

KIND_CORPUS = "corpus"
KIND_IDF_SOURCE = "idf_source"

ALLOWED_PURPOSES = frozenset({
    "adversarial",   # 对抗集（P1 单侧性）
    "gold",          # 标准答案 / 按谓词分桶
    "probe",         # 探针集
    "replay",        # 回放集（P2 可复现）
    "sampling",      # 生产采样对照组
    "training",      # 训练/合成集
    "calibration",   # judge 校准集
})

CORPUS_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
# ISO-8601 logical timestamp. Shape + field ranges only: this module never reads a clock.
CREATED_AT_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?$"
)
# Must stay in sync with memory_kernel/idf_dynamic.py:IDF_VERSION_RE (asserted by the test suite;
# planz_ingest does not import the kernel, by package contract).
IDF_VERSION_RE = re.compile(r"^idf-\d{12}-[0-9a-f]{8}$")

UNMEASURED_NO_IDF_LINK = "unmeasured:no_idf_link"
UNMEASURED_CORPUS_MISSING = "unmeasured:corpus_missing"
# The snapshot itself carries no corpus_ref: there is nothing to link. Distinct from
# "no link registered" — the obligation was never discharged because the identity was never bound.
UNMEASURED_NO_CORPUS_REF = "unmeasured:no_corpus_ref"
UNMEASURED_REASONS = frozenset({UNMEASURED_NO_IDF_LINK, UNMEASURED_CORPUS_MISSING,
                                UNMEASURED_NO_CORPUS_REF})

# stable error codes (documented in docs/CORPUS-REGISTRY.md §2.7)
E_CORPUS_ID = "E_CORPUS_ID"
E_VERSION = "E_VERSION"
E_SHA256 = "E_SHA256"
E_BYTES = "E_BYTES"
E_RECORDS = "E_RECORDS"
E_OWNER = "E_OWNER"
E_PURPOSE = "E_PURPOSE"
E_CREATED_AT = "E_CREATED_AT"
E_DUPLICATE_VERSION = "E_DUPLICATE_VERSION"
E_VERSION_ORDER = "E_VERSION_ORDER"
E_UNKNOWN_CORPUS = "E_UNKNOWN_CORPUS"
E_UNKNOWN_VERSION = "E_UNKNOWN_VERSION"
E_RECORD_KIND = "E_RECORD_KIND"
E_FIELD_MISSING = "E_FIELD_MISSING"
E_FIELD_UNKNOWN = "E_FIELD_UNKNOWN"
E_JSON = "E_JSON"
E_TYPE = "E_TYPE"
E_IDF_VERSION = "E_IDF_VERSION"
E_IDF_LINK_CONFLICT = "E_IDF_LINK_CONFLICT"
E_FACTS = "E_FACTS"
# bridge (docs §8): the object handed in is not a usable snapshot / its corpus_ref is not a
# structured reference; and the snapshot's corpus_ref.sha256 disagrees with the registered entry.
E_SNAPSHOT = "E_SNAPSHOT"
E_SNAPSHOT_CORPUS_MISMATCH = "E_SNAPSHOT_CORPUS_MISMATCH"

# A role code alone is NOT a name: PRODUCT-BOUNDARY-AND-BUDGET §1.2 says owners are currently
# "role names only, implicitly held by Lead". Registering "O1" would repeat that mistake.
PLACEHOLDER_OWNERS = frozenset({
    "", "-", "?", "tbd", "todo", "none", "null", "n/a", "na", "unknown", "unassigned",
    "placeholder", "owner", "team", "lead", "someone", "anyone", "x", "xx",
    "待定", "未定", "待指定", "待分配", "占位", "未知",
})
_ROLE_ONLY_RE = re.compile(r"^\(?\s*o\s*[1-7]\s*\)?$", re.IGNORECASE)
_HAS_NAME_CHAR_RE = re.compile(r"[0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff]")


class CorpusRegistryError(ValueError):
    """Registry contract violation. ``code`` is a stable string (docs §2.7)."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


# --------------------------------------------------------------------------- #
# field validators (pure)
# --------------------------------------------------------------------------- #

def is_sha256_hex(value: object) -> bool:
    # fullmatch: a pattern ending in `$` would otherwise accept "…<64 hex>\n".
    return isinstance(value, str) and bool(SHA256_HEX_RE.fullmatch(value))


def is_idf_version(value: object) -> bool:
    return isinstance(value, str) and bool(IDF_VERSION_RE.fullmatch(value))


def _check_corpus_id(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRegistryError(E_CORPUS_ID, f"corpus_id must be a str, got {type(value).__name__}")
    if not CORPUS_ID_RE.fullmatch(value):
        raise CorpusRegistryError(
            E_CORPUS_ID,
            f"corpus_id must match {CORPUS_ID_RE.pattern} (lowercase, 1-64 chars), got {value!r}",
        )
    return value


def _check_version(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CorpusRegistryError(E_VERSION, f"version must be an int >= 1, got {value!r}")
    return value


def _check_sha256(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRegistryError(E_SHA256, f"sha256 must be a str, got {type(value).__name__}")
    if not SHA256_HEX_RE.fullmatch(value):
        raise CorpusRegistryError(
            E_SHA256, f"sha256 must be 64 lowercase hex chars, got {value!r}")
    return value


def _check_size(value: object, code: str, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CorpusRegistryError(code, f"{what} must be an int >= 0, got {value!r}")
    return value


def _check_owner(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRegistryError(E_OWNER, f"owner must be a str, got {type(value).__name__}")
    owner = value.strip()
    if len(owner) < 2:
        raise CorpusRegistryError(E_OWNER, f"owner must be a name with at least 2 chars, got {value!r}")
    if owner.lower() in PLACEHOLDER_OWNERS:
        raise CorpusRegistryError(
            E_OWNER, f"owner must be a real name, not a placeholder; got {value!r}")
    if _ROLE_ONLY_RE.match(owner):
        raise CorpusRegistryError(
            E_OWNER, f"owner must be a name, not a bare role code ({value!r}); use 'O1:<name>'")
    if not _HAS_NAME_CHAR_RE.search(owner):
        raise CorpusRegistryError(E_OWNER, f"owner must contain letters/digits, got {value!r}")
    return owner


def _check_purpose(value: object) -> str:
    if not isinstance(value, str) or value not in ALLOWED_PURPOSES:
        raise CorpusRegistryError(
            E_PURPOSE, f"purpose must be one of {sorted(ALLOWED_PURPOSES)}, got {value!r}")
    return value


def _check_created_at(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRegistryError(
            E_CREATED_AT, f"created_at must be a str (logical timestamp), got {type(value).__name__}")
    match = CREATED_AT_RE.fullmatch(value)
    if not match:
        raise CorpusRegistryError(
            E_CREATED_AT, f"created_at must look like YYYY-MM-DDTHH:MM:SS[Z|+HH:MM], got {value!r}")
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    if not (1970 <= year <= 9999 and 1 <= month <= 12 and 1 <= day <= 31
            and hour <= 23 and minute <= 59 and second <= 59):
        raise CorpusRegistryError(E_CREATED_AT, f"created_at field out of range: {value!r}")
    return value


def _check_notes(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRegistryError(E_TYPE, f"notes must be a str, got {type(value).__name__}")
    return value


def _check_idf_version(value: object) -> str:
    if not is_idf_version(value):
        raise CorpusRegistryError(
            E_IDF_VERSION, f"idf_version must match {IDF_VERSION_RE.pattern}, got {value!r}")
    return value


def _require_fields(obj: dict, required: tuple, where: str) -> None:
    missing = [key for key in required if key not in obj]
    if missing:
        raise CorpusRegistryError(E_FIELD_MISSING, f"{where}: missing field(s) {missing}")
    unknown = sorted(set(obj) - set(required))
    if unknown:
        raise CorpusRegistryError(
            E_FIELD_UNKNOWN,
            f"{where}: unknown field(s) {unknown}; refusing to drop them silently",
        )


def _canonical_line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CorpusEntry:
    """One corpus-version fact. Immutable by construction (append-only registry)."""

    corpus_id: str
    version: int
    sha256: str
    bytes: int
    records: int
    owner: str
    purpose: str
    created_at: str
    notes: str = ""

    def __post_init__(self) -> None:
        _check_corpus_id(self.corpus_id)
        _check_version(self.version)
        _check_sha256(self.sha256)
        _check_size(self.bytes, E_BYTES, "bytes")
        _check_size(self.records, E_RECORDS, "records")
        object.__setattr__(self, "owner", _check_owner(self.owner))  # stored stripped
        _check_purpose(self.purpose)
        _check_created_at(self.created_at)
        _check_notes(self.notes)

    def to_dict(self) -> dict:
        """Field payload WITHOUT the JSONL discriminator (see ``to_jsonl_line``)."""
        return {
            "corpus_id": self.corpus_id,
            "version": self.version,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "records": self.records,
            "owner": self.owner,
            "purpose": self.purpose,
            "created_at": self.created_at,
            "notes": self.notes,
        }

    def to_jsonl_line(self) -> str:
        return _canonical_line({"kind": KIND_CORPUS, **self.to_dict()})

    @classmethod
    def from_dict(cls, obj: dict) -> "CorpusEntry":
        _require_fields(obj, ("kind", "corpus_id", "version", "sha256", "bytes", "records", "owner",
                              "purpose", "created_at", "notes"), "corpus record")
        if obj["kind"] != KIND_CORPUS:
            raise CorpusRegistryError(
                E_RECORD_KIND, f"expected kind={KIND_CORPUS!r}, got {obj['kind']!r}")
        return cls(corpus_id=obj["corpus_id"], version=obj["version"], sha256=obj["sha256"],
                   bytes=obj["bytes"], records=obj["records"], owner=obj["owner"],
                   purpose=obj["purpose"], created_at=obj["created_at"], notes=obj["notes"])


@dataclass(frozen=True)
class IdfSourceLink:
    """``idf_version -> (corpus_id, version)`` fact. One idf_version has at most one target."""

    idf_version: str
    corpus_id: str
    version: int
    created_at: str
    notes: str = ""

    def __post_init__(self) -> None:
        _check_idf_version(self.idf_version)
        _check_corpus_id(self.corpus_id)
        _check_version(self.version)
        _check_created_at(self.created_at)
        _check_notes(self.notes)

    def to_dict(self) -> dict:
        return {
            "idf_version": self.idf_version,
            "corpus_id": self.corpus_id,
            "version": self.version,
            "created_at": self.created_at,
            "notes": self.notes,
        }

    def to_jsonl_line(self) -> str:
        return _canonical_line({"kind": KIND_IDF_SOURCE, **self.to_dict()})

    @classmethod
    def from_dict(cls, obj: dict) -> "IdfSourceLink":
        _require_fields(obj, ("kind", "idf_version", "corpus_id", "version", "created_at", "notes"),
                        "idf_source record")
        if obj["kind"] != KIND_IDF_SOURCE:
            raise CorpusRegistryError(
                E_RECORD_KIND, f"expected kind={KIND_IDF_SOURCE!r}, got {obj['kind']!r}")
        return cls(idf_version=obj["idf_version"], corpus_id=obj["corpus_id"],
                   version=obj["version"], created_at=obj["created_at"], notes=obj["notes"])


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

class CorpusRegistry:
    """Append-only corpus registry. Single-writer by design (no locking); see docs §7."""

    __slots__ = ("_entries", "_links", "_records")

    def __init__(self) -> None:
        self._entries: dict = {}   # corpus_id -> [CorpusEntry] ascending version
        self._links: dict = {}     # idf_version -> IdfSourceLink
        self._records: list = []   # registration order (JSONL order)

    # -- write (append only) -------------------------------------------------
    def register(self, entry: CorpusEntry) -> CorpusEntry:
        if not isinstance(entry, CorpusEntry):
            raise CorpusRegistryError(
                E_TYPE, f"register() expects CorpusEntry, got {type(entry).__name__}")
        versions = self._entries.get(entry.corpus_id)
        if versions:
            if any(old.version == entry.version for old in versions):
                raise CorpusRegistryError(
                    E_DUPLICATE_VERSION,
                    f"corpus {entry.corpus_id!r} version {entry.version} is already registered"
                    " (append-only: register a NEW version, never overwrite)",
                )
            latest = versions[-1]
            if entry.version < latest.version:
                raise CorpusRegistryError(
                    E_VERSION_ORDER,
                    f"corpus {entry.corpus_id!r} new version {entry.version} must be > latest"
                    f" {latest.version}",
                )
        self._entries.setdefault(entry.corpus_id, []).append(entry)
        self._records.append(entry)
        return entry

    def register_idf_source(self, idf_version: str, corpus_id: str,
                            version: Optional[int] = None, *,
                            created_at: str, notes: str = "") -> IdfSourceLink:
        """Link an ``idf_version`` to a corpus version (``version=None`` = latest).

        Idempotent for an identical target (no new line); a different target for the same
        ``idf_version`` is a conflict — history is never rewritten.
        """
        _check_idf_version(idf_version)
        target = self.lookup(corpus_id, version)
        existing = self._links.get(idf_version)
        if existing is not None:
            if (existing.corpus_id, existing.version) == (target.corpus_id, target.version):
                return existing
            raise CorpusRegistryError(
                E_IDF_LINK_CONFLICT,
                f"{idf_version} already points at {existing.corpus_id}@v{existing.version};"
                f" refusing to retarget to {target.corpus_id}@v{target.version}",
            )
        link = IdfSourceLink(idf_version=idf_version, corpus_id=target.corpus_id,
                             version=target.version, created_at=created_at, notes=notes)
        self._links[idf_version] = link
        self._records.append(link)
        return link

    # -- read ---------------------------------------------------------------
    def lookup(self, corpus_id: str, version: Optional[int] = None) -> CorpusEntry:
        """One entry; ``version=None`` returns the latest registered version."""
        _check_corpus_id(corpus_id)
        versions = self._entries.get(corpus_id)
        if not versions:
            raise CorpusRegistryError(E_UNKNOWN_CORPUS, f"unknown corpus_id {corpus_id!r}")
        if version is None:
            return versions[-1]
        _check_version(version)
        for entry in versions:
            if entry.version == version:
                return entry
        raise CorpusRegistryError(
            E_UNKNOWN_VERSION, f"corpus {corpus_id!r} has no version {version}")

    def history(self, corpus_id: str) -> tuple:
        """All registered versions, oldest -> newest (immutable tuple)."""
        _check_corpus_id(corpus_id)
        versions = self._entries.get(corpus_id)
        if not versions:
            raise CorpusRegistryError(E_UNKNOWN_CORPUS, f"unknown corpus_id {corpus_id!r}")
        return tuple(versions)

    def corpus_ids(self) -> tuple:
        return tuple(sorted(self._entries))

    def corpus_entries(self) -> tuple:
        """Every corpus entry in registration order (immutable tuple)."""
        return tuple(record for record in self._records if isinstance(record, CorpusEntry))

    def idf_link(self, idf_version: str) -> Optional[IdfSourceLink]:
        _check_idf_version(idf_version)
        return self._links.get(idf_version)

    def idf_links(self) -> tuple:
        return tuple(self._links.values())

    # -- serialization (strings only: no I/O here) ---------------------------
    def to_jsonl(self) -> str:
        return "".join(record.to_jsonl_line() + "\n" for record in self._records)

    @classmethod
    def from_jsonl(cls, text: str, *, origin: str = "<jsonl>") -> "CorpusRegistry":
        """Strict parse. Any bad/duplicate/dangling record rejects the WHOLE file (no partial load)."""
        if not isinstance(text, str):
            raise CorpusRegistryError(
                E_TYPE, f"from_jsonl() expects str, got {type(text).__name__}")
        registry = cls()
        for lineno, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            where = f"{origin}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusRegistryError(E_JSON, f"{where}: invalid JSON: {exc}") from None
            if not isinstance(obj, dict):
                raise CorpusRegistryError(E_JSON, f"{where}: record must be a JSON object")
            kind = obj.get("kind")
            try:
                if kind == KIND_CORPUS:
                    registry.register(CorpusEntry.from_dict(obj))
                elif kind == KIND_IDF_SOURCE:
                    link = IdfSourceLink.from_dict(obj)
                    registry.register_idf_source(link.idf_version, link.corpus_id, link.version,
                                                 created_at=link.created_at, notes=link.notes)
                else:
                    raise CorpusRegistryError(
                        E_RECORD_KIND,
                        f"kind must be {KIND_CORPUS!r} or {KIND_IDF_SOURCE!r}, got {kind!r}")
            except CorpusRegistryError as exc:
                raise CorpusRegistryError(exc.code, f"{where}: {exc.detail}") from None
        return registry


# --------------------------------------------------------------------------- #
# IDF source resolution
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class IdfSourceFacts:
    """What we can say about an ``idf_version``: corpus facts, or ``unmeasured`` (never a guess)."""

    idf_version: str
    measured: bool
    unmeasured_reason: Optional[str] = None
    corpus_id: Optional[str] = None
    version: Optional[int] = None
    sha256: Optional[str] = None
    bytes: Optional[int] = None
    records: Optional[int] = None
    owner: Optional[str] = None
    purpose: Optional[str] = None
    created_at: Optional[str] = None

    def __post_init__(self) -> None:
        _check_idf_version(self.idf_version)
        facts = (self.corpus_id, self.version, self.sha256, self.bytes, self.records, self.owner,
                 self.purpose, self.created_at)
        if self.measured:
            if self.unmeasured_reason is not None:
                raise CorpusRegistryError(
                    E_FACTS, "measured facts must not carry an unmeasured_reason")
            if any(value is None for value in facts):
                raise CorpusRegistryError(
                    E_FACTS, "measured facts must carry the full corpus fact set")
        else:
            if self.unmeasured_reason not in UNMEASURED_REASONS:
                raise CorpusRegistryError(
                    E_FACTS, f"unmeasured_reason must be one of {sorted(UNMEASURED_REASONS)},"
                    f" got {self.unmeasured_reason!r}")
            if any(value is not None for value in facts):
                raise CorpusRegistryError(
                    E_FACTS, "unmeasured facts must not carry any corpus fact (no pretending)")

    def to_dict(self) -> dict:
        return {
            "idf_version": self.idf_version,
            "measured": self.measured,
            "unmeasured_reason": self.unmeasured_reason,
            "corpus_id": self.corpus_id,
            "version": self.version,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "records": self.records,
            "owner": self.owner,
            "purpose": self.purpose,
            "created_at": self.created_at,
        }


def describe_idf_source(idf_version: str, registry: CorpusRegistry) -> IdfSourceFacts:
    """Resolve ``idf_version`` to the corpus entry that produced it, or say ``unmeasured``.

    The IDF ``sha8`` is derived from df/n_docs/tokenizer params, not from the corpus file bytes,
    so there is NO mechanical derivation: only an explicit ``IdfSourceLink`` counts. A missing
    link is reported as ``unmeasured:no_idf_link`` — never inferred from the version string.
    """
    _check_idf_version(idf_version)
    if not (hasattr(registry, "idf_link") and hasattr(registry, "lookup")):
        raise CorpusRegistryError(
            E_TYPE, "describe_idf_source() expects a registry with idf_link()/lookup()")
    link = registry.idf_link(idf_version)
    if link is None:
        return IdfSourceFacts(idf_version=idf_version, measured=False,
                              unmeasured_reason=UNMEASURED_NO_IDF_LINK)
    try:
        entry = registry.lookup(link.corpus_id, link.version)
    except CorpusRegistryError:
        # Defensive: the registry rejects dangling links on write/load, so this only happens if an
        # inconsistent snapshot is handed in. Report it, do not guess.
        return IdfSourceFacts(idf_version=idf_version, measured=False,
                              unmeasured_reason=UNMEASURED_CORPUS_MISSING)
    return IdfSourceFacts(
        idf_version=idf_version, measured=True, corpus_id=entry.corpus_id, version=entry.version,
        sha256=entry.sha256, bytes=entry.bytes, records=entry.records, owner=entry.owner,
        purpose=entry.purpose, created_at=entry.created_at,
    )


# --------------------------------------------------------------------------- #
# Bridge: kernel IDF snapshot -> explicit corpus link (docs §8)
# --------------------------------------------------------------------------- #

def _snapshot_identity(snapshot: Any) -> tuple:
    """Read ``(idf_version, corpus_ref_or_None)`` off a kernel snapshot, duck-typed.

    No ``memory_kernel`` import (dependency direction): only ``snapshot.version`` and
    ``snapshot.corpus_ref`` are read. A free-form mapping in ``corpus_ref`` is rejected — the
    bridge must not turn loose dicts into registry facts.
    """
    if snapshot is None:
        raise CorpusRegistryError(E_TYPE, "link_idf_snapshot() expects an IDF snapshot, got None")
    idf_version = getattr(snapshot, "version", None)
    _check_idf_version(idf_version)   # E_IDF_VERSION on a missing/ill-shaped version
    ref = getattr(snapshot, "corpus_ref", None)
    if ref is None:
        return idf_version, None
    if isinstance(ref, dict):
        raise CorpusRegistryError(
            E_SNAPSHOT,
            "snapshot.corpus_ref must be a structured CorpusRef, not a dict"
            " (refusing to invent a corpus link from free-form fields)",
        )
    for field in ("corpus_id", "version", "sha256"):
        if getattr(ref, field, None) is None:
            raise CorpusRegistryError(
                E_SNAPSHOT, f"snapshot.corpus_ref is missing {field!r}; refusing to link")
    return idf_version, ref


def link_idf_snapshot(registry: CorpusRegistry, snapshot: Any, *, created_at: str,
                      notes: str = "") -> IdfSourceFacts:
    """Register ``snapshot.version -> (corpus_id, version)`` and return what can now be said.

    Success → the link is appended and the resolved ``IdfSourceFacts`` (``measured=True``, with
    ``sha256/bytes/records/owner/purpose/created_at`` of the corpus version) is returned.
    ``snapshot.corpus_ref is None`` → **nothing is written** and ``measured=False`` with
    ``unmeasured:no_corpus_ref`` is returned (the bridge never fabricates an association).

    Failure semantics (all raise ``CorpusRegistryError`` before any write):

    * ``E_IDF_VERSION`` — ``snapshot.version`` is missing / not ``idf-<12>-<8hex>``;
    * ``E_SNAPSHOT`` — ``corpus_ref`` is a dict or lacks ``corpus_id/version/sha256``;
    * ``E_CREATED_AT`` — a bad ``created_at`` (the link record would carry a malformed timestamp);
    * ``E_UNKNOWN_CORPUS`` / ``E_UNKNOWN_VERSION`` — the referenced corpus version is not
      registered (no dangling links);
    * ``E_SNAPSHOT_CORPUS_MISMATCH`` — ``corpus_ref.sha256`` disagrees with the registered entry:
      the snapshot claims bytes the registry does not hold, so linking would be a lie;
    * ``E_IDF_LINK_CONFLICT`` — this ``idf_version`` is already linked to a different corpus
      version (append-only: re-link the same target is idempotent, retargeting is refused).

    ``created_at`` is required (this module never reads a clock) and is validated only on the
    write path: an unbound snapshot is a pure read, so it returns the unmeasured facts even when
    ``created_at`` is empty/malformed (nothing is written, so no timestamp enters history).
    """
    if not (hasattr(registry, "register_idf_source") and hasattr(registry, "lookup")
            and hasattr(registry, "idf_link")):
        raise CorpusRegistryError(
            E_TYPE, "link_idf_snapshot() expects a registry with"
            " register_idf_source()/lookup()/idf_link()")
    idf_version, ref = _snapshot_identity(snapshot)
    if ref is None:
        return IdfSourceFacts(idf_version=idf_version, measured=False,
                              unmeasured_reason=UNMEASURED_NO_CORPUS_REF)
    _check_created_at(created_at)
    entry = registry.lookup(ref.corpus_id, ref.version)
    if entry.sha256 != ref.sha256:
        raise CorpusRegistryError(
            E_SNAPSHOT_CORPUS_MISMATCH,
            f"{idf_version} claims corpus {ref.corpus_id}@v{ref.version} sha256 {ref.sha256},"
            f" but the registry holds {entry.sha256}; refusing to link mismatched bytes",
        )
    registry.register_idf_source(idf_version, ref.corpus_id, ref.version,
                                 created_at=created_at, notes=notes)
    return describe_idf_source(idf_version, registry)

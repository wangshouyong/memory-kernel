# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：安全与合规控制（密钥轮换 / 删除可验证 / PII 保留 / 审计导出）。

本模块属于 **`planz_slotstore/` 代理层**（internal-task；D-PZ-14 限 slotstore 层）：

* **密钥管理**：`KeyRing`（双代密钥：active + previous）——解密按密文自带的 `kid`
  选密钥，新写入只用 active；`SlotStore.rotate_key()` 把每槽 DEK 重包装到新密钥，
  并写**轮换审计事件**。
* **删除可验证**：`DeletionScanner` 在 `forget()` 丢弃 DEK 前后扫描 slot store 落盘文件，
  断言被删除槽的明文片段**不残留**；结果写 `DeletionReceipt`（只含哈希/计数）并入审计日志。
* **PII 保留策略**：`RetentionPolicy`（可配置 PII 属性集 + 默认 TTL），提案阶段强制打标；
  到期由 `SlotStore.sweep(now)` 失效 + crypto-shred；导出时 PII 值打码。
* **审计导出**：`export_audit()` 只导出事件头/哈希/版本/时间（**零明文载荷**），
  JSONL + `manifest.json`（sha256/字节数/行数/计数/策略）。

安全边界见 `docs/SECURITY-COMPLIANCE.md`；本模块不 import core，也不改 core。
"""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from . import crypto

__all__ = [
    "DEFAULT_PII_ATTRIBUTES",
    "DeletionReceipt",
    "DeletionScanner",
    "DeletionVerificationError",
    "ENV_PII_ATTRIBUTES",
    "ENV_SLOT_KEY_PREVIOUS",
    "ExportResult",
    "KeyRing",
    "KeyRotationError",
    "RetentionPolicy",
    "SecurityError",
    "SECURITY_AUDIT_FILE",
    "SLOTSTORE_CONTRACT_VERSION",
    "AuditLog",
    "RotationResult",
    "export_audit",
    "export_slots_redacted",
    "parse_key_list",
    "redact_payload",
]

#: 审计日志（只追加；只有事件头/哈希/版本/时间/计数，零明文）
SECURITY_AUDIT_FILE = "security_audit.jsonl"

#: 契约版本（与 `planz_slotstore.__init__` 保持一致；导出 manifest 里使用）
SLOTSTORE_CONTRACT_VERSION = "planz-slotstore-v0.1"

#: 前代密钥列表（逗号/分号/换行分隔；每项 hex/base64/raw，>=16 字节）
ENV_SLOT_KEY_PREVIOUS = "PLANZ_SLOT_KEY_PREVIOUS"

#: PII 属性集合（逗号分隔；与 ontology 的 PII 类标签对齐，可覆盖）
ENV_PII_ATTRIBUTES = "PLANZ_PII_ATTRIBUTES"

#: 默认 PII 属性（对齐 `docs/REAL-CORPUS-LONGTAIL.md` 的 PII 压制类 + 常见凭据类；
#: 均为 **ontology 属性标签**，不是用户数据）
DEFAULT_PII_ATTRIBUTES = frozenset({
    "person_name",
    "residence",
    "birth_info",
    "contact_phone",
    "contact_email",
    "address",
    "financial_status",
    "password",
    "credential",
    "account_credential",
    "bankcard",
    "id_card",
    "phone",
    "email",
})

_AUDIT_ALLOWED_TYPES = (str, int, float, bool, type(None))


class SecurityError(Exception):
    """安全/合规控制的显式失败（fail-closed，不静默降级）。"""


class KeyRotationError(SecurityError):
    """密钥轮换失败（不写入半完成状态）。"""


class DeletionVerificationError(SecurityError):
    """删除后仍扫描到明文残留（数据事故，必须显式失败并留证）。"""

    def __init__(self, receipt: "DeletionReceipt") -> None:
        super().__init__(
            f"deletion verification failed for l0_id={receipt.l0_id!r}: "
            f"{receipt.plaintext_hits} plaintext hit(s) remain in slot store files "
            f"({', '.join(receipt.files_scanned)})"
        )
        self.receipt = receipt


# --------------------------------------------------------------------------- #
# 密钥环（双代）
# --------------------------------------------------------------------------- #
def parse_key_list(text: Optional[str]) -> tuple[bytes, ...]:
    """解析"多项密钥" env 文本：逗号/分号/换行分隔，逐项 `crypto.master_key_from_text`。"""
    if text is None:
        return ()
    if not isinstance(text, str):
        raise SecurityError(f"key list must be str, got {type(text).__name__}")
    parts = [part.strip() for part in text.replace(";", ",").replace("\n", ",").split(",")]
    keys: list[bytes] = []
    for part in parts:
        if not part:
            continue
        keys.append(crypto.master_key_from_text(part))
    return tuple(keys)


@dataclass(frozen=True)
class KeyRing:
    """双代/多代密钥环：`active` 用于新写入，`previous` 仅用于解密旧数据。

    解密时按密文自带的 `kid`（主密钥指纹）选密钥——**不猜、不试错**；
    `kid` 不在环里 → `CryptoError`（fail-closed）。
    """

    active: bytes
    previous: tuple[bytes, ...] = ()

    def __post_init__(self) -> None:
        keys: list[bytes] = []
        for key in (self.active, *self.previous):
            if not isinstance(key, (bytes, bytearray)) or len(key) < 16:
                raise crypto.MissingKeyError(
                    "key ring entries must be bytes with length >= 16"
                )
            keys.append(bytes(key))
        if len({crypto.key_fingerprint(key) for key in keys}) != len(keys):
            raise SecurityError("key ring contains duplicate keys (same kid)")
        object.__setattr__(self, "active", keys[0])
        object.__setattr__(self, "previous", tuple(keys[1:]))

    @property
    def active_kid(self) -> str:
        return crypto.key_fingerprint(self.active)

    def kids(self) -> tuple[str, ...]:
        return tuple(crypto.key_fingerprint(key) for key in (self.active, *self.previous))

    def lookup(self, kid: str) -> Optional[bytes]:
        for key in (self.active, *self.previous):
            if crypto.key_fingerprint(key) == kid:
                return key
        return None

    def require(self, kid: str) -> bytes:
        key = self.lookup(kid)
        if key is None:
            raise crypto.CryptoError(
                f"no key in ring for kid={kid!r}; provide the previous key via "
                f"{ENV_SLOT_KEY_PREVIOUS} (fail-closed, never guess a key)"
            )
        return key

    def with_active(self, new_key: bytes) -> "KeyRing":
        """提升新密钥为 active，旧 active 降为 previous（保留历史解密能力）。"""
        new = bytes(new_key)
        previous = (
            *((key for key in self.previous if crypto.key_fingerprint(key) != crypto.key_fingerprint(new))),
            self.active if crypto.key_fingerprint(self.active) != crypto.key_fingerprint(new) else None,
        )
        return KeyRing(active=new, previous=tuple(key for key in previous if key is not None))

    def describe(self) -> dict:
        """可导出的描述（kid 是主密钥指纹，不是秘密；不含密钥字节）。"""
        return {
            "active_kid": self.active_kid,
            "known_kids": list(self.kids()),
            "previous_key_count": len(self.previous),
        }

    @classmethod
    def from_keys(
        cls, active: bytes, previous: Sequence[bytes] = ()
    ) -> "KeyRing":
        return cls(active=bytes(active), previous=tuple(bytes(key) for key in previous))

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        *,
        active_key: Optional[bytes] = None,
        required: bool = True,
    ) -> "KeyRing":
        """从 env 构建：`PLANZ_SLOT_KEY`（active）+ `PLANZ_SLOT_KEY_PREVIOUS`。"""
        source = os.environ if env is None else env
        active = active_key
        if active is None:
            active = crypto.load_master_key(source, what="plan-z slot store")
        elif not isinstance(active, (bytes, bytearray)) or len(active) < 16:
            raise crypto.MissingKeyError("active key must be bytes with length >= 16")
        previous = parse_key_list(source.get(ENV_SLOT_KEY_PREVIOUS))
        return cls(active=bytes(active), previous=previous)


# --------------------------------------------------------------------------- #
# PII 保留策略
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RetentionPolicy:
    """PII 保留策略：哪些 ontology 属性算 PII + 默认 TTL 天数。

    * `pii_attributes` 命中的提案**强制** `pii=True` 并绑定默认 TTL（除非提案显式给 ttl_days）；
    * TTL 到期由 `SlotStore.sweep(now)` 失效 + crypto-shred（时间由调用方注入）；
    * 属性标签是 ontology 词表，不是用户数据，可安全写进审计/导出。
    """

    pii_attributes: frozenset[str] = field(default_factory=lambda: DEFAULT_PII_ATTRIBUTES)
    pii_ttl_days: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "pii_attributes",
            frozenset(str(item) for item in self.pii_attributes if str(item)),
        )
        if not isinstance(self.pii_ttl_days, (int, float)) or isinstance(self.pii_ttl_days, bool):
            raise SecurityError(f"pii_ttl_days must be a number, got {self.pii_ttl_days!r}")
        if float(self.pii_ttl_days) < 0:
            raise SecurityError(f"pii_ttl_days must be >= 0, got {self.pii_ttl_days!r}")

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        *,
        default_ttl_days: Optional[float] = None,
        attributes: Optional[Iterable[str]] = None,
    ) -> "RetentionPolicy":
        source = os.environ if env is None else env
        if attributes is None:
            raw = source.get(ENV_PII_ATTRIBUTES)
            if raw is None or not str(raw).strip():
                attrs = DEFAULT_PII_ATTRIBUTES
            else:
                attrs = frozenset(
                    item.strip() for item in str(raw).replace(";", ",").split(",") if item.strip()
                )
        else:
            attrs = frozenset(str(item) for item in attributes)
        ttl = 30.0 if default_ttl_days is None else float(default_ttl_days)
        raw_ttl = source.get("PLANZ_SLOT_TTL_DAYS")
        if raw_ttl is not None and str(raw_ttl).strip():
            try:
                ttl = float(str(raw_ttl).strip())
            except ValueError as exc:
                raise SecurityError(
                    f"PLANZ_SLOT_TTL_DAYS must be a number of days, got {raw_ttl!r}"
                ) from exc
        return cls(pii_attributes=attrs, pii_ttl_days=ttl)

    def is_pii(self, attribute: str) -> bool:
        return str(attribute) in self.pii_attributes

    def apply(self, proposal: Mapping[str, Any]) -> dict:
        """把策略应用到提案副本（不修改入参）：命中 PII 属性 → 强制 pii=True + 默认 TTL。"""
        result = dict(proposal)
        if not self.is_pii(str(result.get("attribute", ""))):
            return result
        result["pii"] = True
        if result.get("ttl_days") is None:
            result["ttl_days"] = self.pii_ttl_days
        return result

    def describe(self) -> dict:
        return {
            "pii_attributes": sorted(self.pii_attributes),
            "pii_ttl_days": float(self.pii_ttl_days),
        }


# --------------------------------------------------------------------------- #
# 审计日志
# --------------------------------------------------------------------------- #
class AuditLog:
    """只追加的安全审计日志（JSONL）。

    这里只记**事件头**：事件名 / 时点 / kid / 槽 id / 计数 / 哈希 / 结果码。
    任何明文载荷都不得写入——写之前会做一次"值类型 + 长度"约束检查，
    避免调用方把整段用户文本塞进 `detail`。
    """

    def __init__(self, path: os.PathLike | str) -> None:
        self._path = Path(path)
        self._events: list[dict] = []
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open("rb") as fh:
            for idx, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise SecurityError(f"security audit log line {idx} is corrupt: {exc}") from exc
                if not isinstance(obj, dict) or not obj.get("event"):
                    raise SecurityError(f"security audit log line {idx} is not an audit event")
                self._events.append(obj)

    def events(self) -> tuple[dict, ...]:
        return tuple(self._events)

    def append(self, event: str, *, at: str, detail: Optional[Mapping[str, Any]] = None) -> dict:
        if not isinstance(event, str) or not event:
            raise SecurityError("audit event name must be a non-empty str")
        if not isinstance(at, str) or not at:
            raise SecurityError("audit event needs a timestamp")
        clean = self._sanitise(detail or {})
        entry = {"event": event, "at": at, "detail": clean}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with self._path.open("ab") as fh:
            fh.write(line + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._events.append(entry)
        return entry

    @classmethod
    def _sanitise(cls, detail: Mapping[str, Any]) -> dict:
        """约束：只允许标量/短字符串列表；长字符串（>=512）视为疑似明文，拒绝写入。"""
        out: dict[str, Any] = {}
        for key, value in detail.items():
            name = str(key)
            if isinstance(value, _AUDIT_ALLOWED_TYPES):
                if isinstance(value, str) and len(value) >= 512:
                    raise SecurityError(
                        f"audit detail {name!r} looks like a plaintext payload (len={len(value)}); "
                        "audit events must only carry hashes/counters/ids"
                    )
                out[name] = value
            elif isinstance(value, (list, tuple)):
                items = []
                for item in value:
                    if not isinstance(item, _AUDIT_ALLOWED_TYPES):
                        raise SecurityError(f"audit detail {name!r} contains non-scalar item")
                    if isinstance(item, str) and len(item) >= 512:
                        raise SecurityError(
                            f"audit detail {name!r} contains a long str (suspected plaintext)"
                        )
                    items.append(item)
                out[name] = items
            else:
                raise SecurityError(f"audit detail {name!r} must be scalar or list of scalars")
        return out


# --------------------------------------------------------------------------- #
# 密钥轮换结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RotationResult:
    old_kid: str
    new_kid: str
    slots_rewrapped: int
    slots_unreadable: int
    at: str
    noop: bool = False

    def to_dict(self) -> dict:
        return {
            "old_kid": self.old_kid,
            "new_kid": self.new_kid,
            "slots_rewrapped": self.slots_rewrapped,
            "slots_unreadable": self.slots_unreadable,
            "at": self.at,
            "noop": self.noop,
        }


# --------------------------------------------------------------------------- #
# 删除可验证
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeletionReceipt:
    """删除凭证：**只含 id/哈希/计数/结果**，不含被删内容。"""

    l0_id: str
    at: str
    slot_ids: tuple[str, ...]
    invalidated: tuple[str, ...]
    shredded: tuple[str, ...]
    needle_count: int
    needle_sha256: tuple[str, ...]
    files_scanned: tuple[str, ...]
    plaintext_hits: int
    chain_ok: bool
    chain_head: str

    @property
    def verified(self) -> bool:
        return self.plaintext_hits == 0 and self.chain_ok

    def to_dict(self) -> dict:
        return {
            "l0_id": self.l0_id,
            "at": self.at,
            "slot_ids": list(self.slot_ids),
            "invalidated": list(self.invalidated),
            "shredded": list(self.shredded),
            "needle_count": self.needle_count,
            "needle_sha256": list(self.needle_sha256),
            "files_scanned": list(self.files_scanned),
            "plaintext_hits": self.plaintext_hits,
            "chain_ok": self.chain_ok,
            "chain_head": self.chain_head,
            "verified": self.verified,
        }


def _needle_variants(text: str) -> tuple[bytes, ...]:
    """明文片段 → 落盘字节变体（原样 + NFC + NFD），避免归一化差异造成漏扫。"""
    if not isinstance(text, str) or not text:
        return ()
    variants = {text, unicodedata.normalize("NFC", text), unicodedata.normalize("NFD", text)}
    return tuple(value.encode("utf-8") for value in variants if value)


class DeletionScanner:
    """扫描 slot store 落盘文件，断言被删槽的明文片段不残留。"""

    def __init__(self, root: os.PathLike | str) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def files(self) -> tuple[Path, ...]:
        if not self._root.exists():
            return ()
        out = []
        for path in sorted(self._root.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                out.append(path)
        return tuple(out)

    def scan(self, needles: Iterable[str]) -> tuple[tuple[str, ...], int, tuple[str, ...]]:
        """返回 `(files_scanned, plaintext_hits, needle_sha256)`。hits 只计数/哈希，不回显内容。"""
        needle_list = sorted({str(item) for item in needles if isinstance(item, str) and len(item) >= 2})
        variants: list[bytes] = []
        for needle in needle_list:
            variants.extend(_needle_variants(needle))
        files = self.files()
        hits = 0
        scanned: list[str] = []
        if not variants:
            return (), 0, ()
        for path in files:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            scanned.append(str(path.relative_to(self._root)))
            for variant in variants:
                if variant in data:
                    hits += 1
                    break
        hashes = tuple(
            hashlib.sha256(needle.encode("utf-8")).hexdigest() for needle in needle_list
        )
        return tuple(scanned), hits, hashes


# --------------------------------------------------------------------------- #
# 导出（审计 / 脱敏槽）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExportResult:
    out_dir: str
    files: tuple[dict, ...]
    counts: Mapping[str, int]
    sha256: str

    def to_dict(self) -> dict:
        return {
            "out_dir": self.out_dir,
            "files": [dict(item) for item in self.files],
            "counts": dict(self.counts),
            "sha256": self.sha256,
        }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> tuple[int, int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    lines = 0
    with path.open("wb") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            fh.write(line + b"\n")
            digest.update(line + b"\n")
            lines += 1
        fh.flush()
        os.fsync(fh.fileno())
    return lines, path.stat().st_size, digest.hexdigest()


def _ledger_header(record: Any) -> dict:
    """L0 记录的**头信息 + 哈希**（零明文）。"""
    return {
        "kind": "ledger_record",
        "sequence": int(getattr(record, "seq", 0)),
        "id": str(getattr(record, "id", "")),
        "speaker": getattr(record, "speaker", None),
        "modality": str(getattr(record, "modality", "")),
        "source_id": str(getattr(record, "source_id", "")),
        "episode_id": str(getattr(record, "episode_id", "")),
        "turn_index": int(getattr(record, "turn_index", 0) or 0),
        "content_hash": str(getattr(record, "content_hash", "")),
        "record_hash": str(getattr(record, "record_hash", "")),
        "prev_hash": str(getattr(record, "prev_hash", "")),
        "is_complete": getattr(record, "is_complete", None),
        "finish_reason": getattr(record, "finish_reason", None),
        "delivered_sha256": getattr(record, "delivered_sha256", None),
        "signature": str(getattr(record, "signature", "")),
        "schema": SLOTSTORE_CONTRACT_VERSION,
    }


def export_audit(
    *,
    store,
    ledger,
    out_dir: os.PathLike | str,
    at: str,
) -> ExportResult:
    """导出审计包：`audit.jsonl`（事件头/哈希/版本/时间，零明文）+ `manifest.json`
    （计数/密钥 kid/保留策略）+ `SHA256SUMS`（对导出文件逐一列 sha256）。

    内容：
    * `ledger_record`：L0 记录的头信息 + content_hash/record_hash/prev_hash/签名（无 content）；
    * `slot_event`：槽事件链的头信息（无 sealed 载荷、无明文 quote）；
    * `security_event`：`security_audit.jsonl` 的事件（轮换/删除凭证/保留策略），本身已无明文。
    """
    if not isinstance(at, str) or not at:
        raise SecurityError("export needs an explicit timestamp")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ledger_rows = [
        _ledger_header(record) for record in sorted(
            getattr(ledger, "records", ()), key=lambda item: int(getattr(item, "seq", 0)),
        )
    ]
    slot_rows = [
        {"kind": "slot_event", **header}
        for header in store.event_headers()
    ]
    security_rows = [
        {"kind": "security_event", **dict(event)}
        for event in store.audit_events()
    ]

    audit_path = out / "audit.jsonl"
    lines, size, sha = _write_jsonl(audit_path, [*ledger_rows, *slot_rows, *security_rows])
    counts = {
        "ledger_records": len(ledger_rows),
        "slot_events": len(slot_rows),
        "security_events": len(security_rows),
        "lines": lines,
    }
    files = [{"name": "audit.jsonl", "sha256": sha, "bytes": size, "lines": lines}]
    manifest = {
        "kind": "planz_slotstore_audit_export",
        "contract_version": SLOTSTORE_CONTRACT_VERSION,
        "created_at": at,
        "files": files,
        "counts": counts,
        "keys": store.key_ring.describe(),
        "retention_policy": store.retention_policy.describe(),
        "contains_plaintext": False,
        "note": (
            "审计导出只含事件头/哈希/版本/时间/计数；不含 L0 content、槽载荷或任何明文。"
        ),
    }
    tenant = getattr(store, "tenant_id", "local")
    if tenant != "local":
        # 租户隔离：非 local 导出在清单里带 tenant（local 导出与旧版一致）
        manifest["tenant_id"] = tenant
    manifest_path = out / "manifest.json"
    manifest_bytes = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, indent=2, separators=(",", ": "),
    ).encode("utf-8")
    with manifest_path.open("wb") as fh:
        fh.write(manifest_bytes + b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    manifest_sha = hashlib.sha256(manifest_bytes + b"\n").hexdigest()
    files = [
        {"name": "audit.jsonl", "sha256": sha, "bytes": size, "lines": lines},
        {"name": "manifest.json", "sha256": manifest_sha,
         "bytes": len(manifest_bytes) + 1, "lines": 1},
    ]
    # sha256 清单（对导出文件逐一列哈希；manifest 自身不自我引用，由清单覆盖）
    sums_body = "".join(
        f"{entry['sha256']}  {entry['name']}\n" for entry in files
    ).encode("utf-8")
    sums_path = out / "SHA256SUMS"
    with sums_path.open("wb") as fh:
        fh.write(sums_body)
        fh.flush()
        os.fsync(fh.fileno())
    files.append({
        "name": "SHA256SUMS",
        "sha256": hashlib.sha256(sums_body).hexdigest(),
        "bytes": len(sums_body),
        "lines": len(files),
    })
    return ExportResult(
        out_dir=str(out), files=tuple(dict(item) for item in files),
        counts=counts, sha256=sha,
    )


def redact_payload(payload: Mapping[str, Any], *, policy: Optional[RetentionPolicy] = None) -> dict:
    """脱敏一份槽载荷（导出/人工查看用）：PII 槽的 quote 一律替换为占位符。"""
    result = dict(payload)
    meta = dict(result.get("meta") or {})
    slot = result.get("slot")
    is_pii = bool(meta.get("pii"))
    if not is_pii and policy is not None and isinstance(slot, Mapping):
        is_pii = policy.is_pii(str(slot.get("attribute", "")))
    if is_pii:
        if isinstance(slot, Mapping):
            masked = dict(slot)
            masked["value_quote"] = "***REDACTED_PII***"
            result["slot"] = masked
        proposal = dict(result.get("proposal") or {})
        if proposal:
            proposal["value_quote"] = "***REDACTED_PII***"
            result["proposal"] = proposal
        # meta.value_norm 也是明文值（用于 supersede 比较），一并打码
        meta.pop("value_norm", None)
        meta["value_redacted"] = True
        meta["redacted"] = True
    result["meta"] = meta
    return result


def export_slots_redacted(
    *,
    store,
    out_path: os.PathLike | str,
    at: str,
) -> dict:
    """导出槽元数据（**导出时脱敏**）：PII 槽值打码，不可解密槽只留状态。

    返回 `{path, slots, redacted_slots, unreadable_slots, sha256}`（无明文清单）。
    """
    if not isinstance(at, str) or not at:
        raise SecurityError("export needs an explicit timestamp")
    rows: list[dict] = []
    redacted = 0
    unreadable = 0
    for slot_id in store.slot_ids():
        state = store.state(slot_id)
        row: dict[str, Any] = {
            "kind": "slot_export",
            "slot_id": slot_id,
            "status": state.get("status"),
            "at": at,
        }
        payload = store.try_load_slot(slot_id) if hasattr(store, "try_load_slot") else None
        if payload is None:
            unreadable += 1
            row["readable"] = False
            rows.append(row)
            continue
        meta = payload.get("meta") or {}
        slot = payload.get("slot") or {}
        is_pii = bool(meta.get("pii")) or store.retention_policy.is_pii(
            str(slot.get("attribute", ""))
        )
        row.update({
            "readable": True,
            "l0_id": str((payload.get("proposal") or {}).get("l0_id", "")),
            "attribute": str(slot.get("attribute", "")),
            "entity_key": str(meta.get("entity_key", "")),
            "pii": is_pii,
            "ttl_days": meta.get("ttl_days"),
            "expires_at": meta.get("expires_at"),
            "redacted": is_pii,
        })
        if is_pii:
            redacted += 1
            row["value"] = "***REDACTED_PII***"
        else:
            row["value"] = str(slot.get("value_quote", ""))
        rows.append(row)
    path = Path(out_path)
    lines, size, sha = _write_jsonl(path, rows)
    return {
        "path": str(path),
        "slots": len(rows),
        "redacted_slots": redacted,
        "unreadable_slots": unreadable,
        "lines": lines,
        "bytes": size,
        "sha256": sha,
    }

# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：append-only 槽存储 + 生命周期（forget / TTL / crypto-shred）。

边界（用户裁决 D-PZ-5 / D-PZ-13 / D-PZ-14）
────────────────────────────────────────────────────────────────────────────
* 本包在 **core 之外**：`memory_kernel/` 不 import 本包，也不因本包改变任何判定；
  槽事件只是召回索引 / soft signal，**永不做硬判定**（D-PZ-12）。
* 事件流 **只追加**：`proposed / verified / rejected / invalidated`，与账本同款的
  hash 链（复用 `memory_kernel.slot_contract.slot_event_hash`）；没有 update / delete API。
* 槽载荷（含被否决的提案）**落盘即加密**；载荷只在 `proposed/verified/rejected` 事件上
  sealed 一次/每事件，`invalidated` 是 tombstone（不含载荷）。
* `forget(l0_id)` = 级联失效该 L0 的所有槽 + **丢弃每个槽的 DEK**（crypto-shredding）；
  manifest / tombstone / 事件链 **保留**（可审计"这里曾经有什么、为什么没了"），
  但载荷不可再解密——"不留可读残留"。
* TTL：PII 槽在提案时绑定 `expires_at`（`emitted_at + PLANZ_SLOT_TTL_DAYS`）；
  `sweep(now)` 追加 `invalidated(reason="ttl_expired")` 并 shred。时间全部由调用方传入。
* 安全与合规（internal-task）：双代 `KeyRing`（active 写入 / previous 解密）、
  `rotate_key()` 重包装 DEK + 轮换审计；`forget(verify_deletion=True)` 扫描落盘文件
  断言无明文残留并产出 `DeletionReceipt`；`RetentionPolicy` 强制 PII 属性 TTL；
  审计事件只进 `security_audit.jsonl`（零明文）。

确定性
──────
`emitted_at` 由调用方给；随机数（DEK / nonce）通过 `rng` 注入，测试可用固定流。
同输入 + 同 rng 流 ⇒ 同 payload_hash、同事件哈希链（密文字节也一致）。
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from memory_kernel.canon import canonical_json as _encode_json, digest, normalize, sha256_hex
from memory_kernel.slot_contract import (
    SLOT_EVENT_KINDS,
    SLOT_SCHEMA_VERSION,
    StateSlot,
    SlotEvent,
    ZERO_EVENT_HASH,
    make_slot_event,
    slot_event_hash,
)

from . import crypto
from .security import (
    SECURITY_AUDIT_FILE,
    AuditLog,
    DeletionReceipt,
    DeletionScanner,
    DeletionVerificationError,
    KeyRing,
    KeyRotationError,
    RetentionPolicy,
    RotationResult,
)
from .tenant import (
    DEFAULT_TENANT,
    LEGACY_LOCAL_MARKER,
    TenantAccessDenied,
    tenant_storage_root,
    validate_tenant_id,
)
from .namespace import (
    NamespaceAccessDenied,
    NamespaceContext,
    NamespaceError,
    SharedAclRegistry,
    SharedNamespaceNotConfigured,
    SharedSlotView,
    namespace_storage_root,
    parse_namespace,
    validate_principal_id,
)

__all__ = [
    "DOMAIN_PAYLOAD_HASH",
    "DOMAIN_SLOT_ID",
    "DEFAULT_TTL_DAYS",
    "ENV_TTL_DAYS",
    "EVENT_KINDS",
    "EventChainBroken",
    "ForgetResult",
    "ProposalResult",
    "SLOT_EVENTS_FILE",
    "SLOT_KEYS_FILE",
    "FORGOTTEN_FILE",
    "SECURITY_AUDIT_FILE",
    "SlotStore",
    "SlotStoreError",
    "SlotUnreadable",
    "derive_slot_id",
    "iso_after_days",
    "parse_ts",
    "utc_now_iso",
]

#: 事件文件（append-only）
SLOT_EVENTS_FILE = "slot_events.jsonl"
#: 每个槽的 DEK 包装清单（**唯一允许"删除"的文件**：crypto-shredding 的落点）
SLOT_KEYS_FILE = "slot_keys.json"
#: forget 的 tombstone 日志（只追加，不含载荷）
FORGOTTEN_FILE = "forgotten.jsonl"

#: 封闭集合（直接复用 core 契约，避免两套枚举漂移）
EVENT_KINDS = SLOT_EVENT_KINDS

#: PII 槽默认 TTL（天）；env 可配
DEFAULT_TTL_DAYS = 30.0
ENV_TTL_DAYS = "PLANZ_SLOT_TTL_DAYS"

#: 域分隔（本包私有；不新增 core 契约常量）
DOMAIN_SLOT_ID = b"MEM/SLOTSTORE/SLOT-ID/v1"
DOMAIN_PAYLOAD_HASH = b"MEM/SLOTSTORE/PAYLOAD-HASH/v1"
DOMAIN_META_BIND = b"MEM/SLOTSTORE/META-BIND/v1"

#: 生命周期原因码（写进 `invalidated` 事件的 meta）
REASON_FORGET = "forget"
REASON_TTL_EXPIRED = "ttl_expired"
REASON_SUPERSEDED = "superseded_by_verified_slot"
REASON_CASCADE = "l0_foreign_key_cascade"


class SlotStoreError(Exception):
    """槽存储失败的基类（显式失败）。"""


class EventChainBroken(SlotStoreError):
    """事件链损坏：拒绝加载（不静默修补）。"""

    def __init__(self, line_no: int, reason: str) -> None:
        super().__init__(f"slot event chain broken at line {line_no}: {reason}")
        self.line_no = line_no
        self.reason = reason


class SlotUnreadable(SlotStoreError):
    """slot 载荷不可读（DEK 已被 crypto-shred / 缺键 / 密文损坏）。"""


# --------------------------------------------------------------------------- #
# 时间工具（全部显式传入；store 不读时钟）
# --------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    """当前 UTC 时间的 ISO-8601 串（只有调用方可以用；方便代理层取时点）。"""
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_ts(text: str) -> _dt.datetime:
    """解析 ISO-8601（支持 `Z`）；无时区按 UTC。非法 → ValueError（显式）。"""
    if not isinstance(text, str) or not text:
        raise ValueError(f"timestamp must be a non-empty str, got {text!r}")
    raw = text.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = _dt.datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"timestamp is not ISO-8601: {text!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed


def iso_after_days(emitted_at: str, days: float) -> str:
    """`emitted_at + days`（TTL 到期时点）；确定性：同输入同输出。"""
    if not isinstance(days, (int, float)) or isinstance(days, bool) or days < 0:
        raise ValueError(f"ttl days must be a non-negative number, got {days!r}")
    base = parse_ts(emitted_at)
    return (base + _dt.timedelta(days=float(days))).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ttl_days_from_env(env: Optional[Mapping[str, str]]) -> float:
    source = os.environ if env is None else env
    raw = source.get(ENV_TTL_DAYS)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_TTL_DAYS
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{ENV_TTL_DAYS} must be a number of days, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{ENV_TTL_DAYS} must be >= 0, got {value!r}")
    return value


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _canonical_json(obj: Any) -> str:
    return _encode_json(obj)


def _plain_hash(obj: Any) -> str:
    """**仅内存用**的明文指纹（用于进程内提案去重；不落盘、不进事件）。"""
    return sha256_hex(_canonical_json(obj).encode("utf-8"))


def _payload_hash(dek: bytes, canonical: str) -> str:
    """槽载荷的键控摘要（per-slot DEK 派生；shred 后不可复算——与 crypto-shredding 语义一致）。"""
    key = hmac.new(dek, DOMAIN_PAYLOAD_HASH, hashlib.sha256).digest()
    return hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _meta_payload_hash(
    kind: str,
    slot_id: str,
    l0_id: str,
    emitted_at: str,
    meta: Mapping[str, Any],
) -> str:
    """tombstone 事件的 meta 绑定摘要（**域分隔、不含密钥**）。

    为什么不含密钥：meta 只有 reason/槽 id/时点/到期时间，**没有 PII**；
    而密钥轮换后旧 tombstone 仍必须可校验（密钥一旦退役，键控摘要就永远验不了）。
    链只能"防误改/发现篡改"，不能防"把整条链重写"——那需要外部锚定，见安全文档。
    """
    body = _canonical_json({
        "kind": kind,
        "slot_id": slot_id,
        "l0_id": l0_id,
        "emitted_at": emitted_at,
        "meta": dict(meta),
    })
    return digest(DOMAIN_META_BIND, body)


def derive_slot_id(l0_id: str, attribute: str, value_quote: str, value_span: Iterable[int]) -> str:
    """确定性 slot_id（同 anchor + 同属性 + 同引文 + 同区间 ⇒ 同 id）。

    确定性是刻意的：重复抽取同一条 L0 不会产生"同内容不同 id"的重复槽。
    """
    start, end = list(value_span)
    return "s_" + digest(DOMAIN_SLOT_ID, l0_id, attribute, normalize(value_quote), str(start), str(end))[:24]


def _check_span(raw: Any, *, what: str) -> tuple[int, int]:
    if isinstance(raw, (str, bytes)) or not hasattr(raw, "__len__") or len(raw) != 2:
        raise ValueError(f"{what} must be a 2-item sequence, got {raw!r}")
    start, end = raw[0], raw[1]
    for idx, item in enumerate((start, end)):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{what}[{idx}] must be int, got {type(item).__name__}")
        if item < 0:
            raise ValueError(f"{what}[{idx}] must be >= 0, got {item!r}")
    if start > end:
        raise ValueError(f"{what} must satisfy start <= end, got {(start, end)!r}")
    return (start, end)


def _atomic_write_json(path: Path, obj: Any) -> None:
    """原子写（tmp + os.replace + fsync）：密钥清单只能整体替换，禁止半写。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = _encode_json(obj).encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _encode_json(obj).encode("utf-8")
    with path.open("ab") as fh:
        fh.write(line + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------- #
# 结果对象
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProposalResult:
    status: str
    reason: str
    slot_id: str
    l0_id: str
    details: Mapping[str, Any] = field(default_factory=dict)
    duplicate: bool = False
    event_kinds: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "OK"


@dataclass(frozen=True)
class ForgetResult:
    l0_id: str
    slot_ids: tuple[str, ...]
    invalidated: tuple[str, ...]
    shredded: tuple[str, ...]
    already_forgotten: bool
    #: 删除凭证（`verify_deletion=True` 时产出；只含 id/哈希/计数，不含被删内容）
    receipt: Optional[DeletionReceipt] = None


# --------------------------------------------------------------------------- #
# SlotStore
# --------------------------------------------------------------------------- #
class SlotStore:
    """append-only、hash 链、载荷加密的槽存储（单机 v0）。

    `root` 下三个文件：
      * `slot_events.jsonl` —— 只追加事件链（公开元数据 + sealed 载荷）
      * `slot_keys.json`    —— 每个槽的 DEK 包装（crypto-shred 时删除对应条目）
      * `forgotten.jsonl`   —— forget tombstone 日志（只追加，不含载荷）
    """

    def __init__(
        self,
        root: os.PathLike | str,
        *,
        master_key: bytes,
        tenant_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        namespace: Optional[str] = "private",
        previous_keys: Sequence[bytes] = (),
        ttl_days: Optional[float] = None,
        backend: Optional[str] = None,
        rng: Optional[Callable[[int], bytes]] = None,
        env: Optional[Mapping[str, str]] = None,
        default_extractor_version: str = "extract-v0",
        max_intervening: int = 2,
        retention_policy: Optional[RetentionPolicy] = None,
        warn: bool = True,
    ) -> None:
        if not isinstance(master_key, (bytes, bytearray)) or len(master_key) < 16:
            raise crypto.MissingKeyError("slot store master_key must be bytes with length >= 16")
        self._tenant_id = validate_tenant_id(tenant_id)
        self._principal_id = validate_principal_id(principal_id)
        ns_kind, shared_id = parse_namespace(namespace)
        self._shared_id = shared_id
        self._namespace = "private" if ns_kind == "private" else f"shared:{shared_id}"
        self._namespace_ctx = NamespaceContext(
            tenant_id=self._tenant_id,
            namespace=self._namespace,
            principal_id=self._principal_id,
        )
        #: 租户根：local = root；其他 = root/tenants/<id>/
        self._root = Path(root)
        self._tenant_base = tenant_storage_root(self._root, self._tenant_id)
        #: 租户级 ACL 注册表（仅 shared 命名空间需要；无配置 → fail-closed）
        self._shared_acl: Optional[SharedAclRegistry] = None
        if self._shared_id is not None:
            self._shared_acl = SharedAclRegistry(self._tenant_base, tenant_id=self._tenant_id)
            # 读 ACL 在打开时先校验一次（未授权读 → 审计 + 拒绝，零数据副作用）
            self._require_shared_acl("open", write=False)
            self._base = namespace_storage_root(
                self._tenant_base, principal_id=None, namespace=self._namespace,
            )
        else:
            self._base = namespace_storage_root(
                self._tenant_base, principal_id=self._principal_id, namespace=self._namespace,
            )
        self._base.mkdir(parents=True, exist_ok=True)
        self._events_path = self._base / SLOT_EVENTS_FILE
        self._keys_path = self._base / SLOT_KEYS_FILE
        self._forgotten_path = self._base / FORGOTTEN_FILE
        self._key_ring = KeyRing.from_keys(bytes(master_key), previous_keys)
        #: 兼容旧字段：DEK 包装/新写入使用 active 密钥
        self._master_key = self._key_ring.active
        self._backend = crypto.resolve_backend(backend, env=env, warn=warn)
        self._rng = rng or os.urandom
        self._ttl_days = _ttl_days_from_env(env) if ttl_days is None else float(ttl_days)
        if self._ttl_days < 0:
            raise ValueError(f"ttl_days must be >= 0, got {ttl_days!r}")
        self._retention_policy = retention_policy or RetentionPolicy.from_env(
            env, default_ttl_days=self._ttl_days,
        )
        self._default_extractor_version = default_extractor_version
        self._max_intervening = int(max_intervening)
        self._lock = threading.RLock()
        self._legacy_local = self._detect_legacy_local()
        self._scanner = DeletionScanner(self._base)
        self._audit = AuditLog(self._base / SECURITY_AUDIT_FILE)

        self._events: list[SlotEvent] = []
        self._raw: list[dict] = []
        self._keys: dict[str, dict] = {}
        self._forgotten: set[str] = set()
        # 仅内存：slot_id -> {明文指纹}（用于"重复抽取同一条 L0 不重复写事件"）
        self._seen_plain: dict[str, set[str]] = {}
        self._load_events()
        self._load_keys()
        self._load_forgotten()
        self._rebuild_seen()

    # ------------------------------------------------------------------ 属性
    @property
    def root(self) -> Path:
        return self._root

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def base_dir(self) -> Path:
        """该命名空间实际落盘目录（默认 private = 租户根；agent/shared = 子目录）。"""
        return self._base

    @property
    def tenant_base(self) -> Path:
        """租户根目录（ACL 文件/跨命名空间所有权的锚点）。"""
        return self._tenant_base

    @property
    def principal_id(self) -> Optional[str]:
        """写入方 agent（private 按 agent 隔离；shared 写入记录 writer_principal）。"""
        return self._principal_id

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def namespace_key(self) -> str:
        """`<tenant>:<namespace>` 组合键（审计/导出/槽 id 前缀）。"""
        return self._namespace_ctx.key

    @property
    def is_shared_namespace(self) -> bool:
        return self._shared_id is not None

    @property
    def is_default_layout(self) -> bool:
        """默认旧布局（private + 无 principal）：事件行不加任何新字段。"""
        return self._namespace_ctx.is_default_private

    # ---- 命名空间 ACL 门（shared 专用；拒绝 → 审计 + 异常，零数据副作用） ----
    def _require_shared_acl(self, op: str, *, write: bool, owner_only: bool = False,
                            at: Optional[str] = None) -> None:
        if not self.is_shared_namespace:
            return  # private（含默认旧布局）不需要命名空间 ACL
        if self._shared_acl is None:
            raise SharedNamespaceNotConfigured(
                "shared namespace operations require a shared ACL registry"
            )
        self._shared_acl.require_latest(
            str(self._shared_id), self._principal_id, op=op,
            at=at or utc_now_iso(), write=write, owner_only=owner_only,
        )

    def _require_shared_owner(self, op: str, *, at: str) -> None:
        if not self.is_shared_namespace:
            return
        self._require_shared_acl(op, write=True, owner_only=True, at=at)

    def _maybe_require_read(self, op: str, *, at: Optional[str] = None) -> None:
        if self.is_shared_namespace:
            self._require_shared_acl(op, write=False, at=at)

    def _maybe_require_write(self, op: str, *, at: Optional[str] = None) -> None:
        if self.is_shared_namespace:
            self._require_shared_acl(op, write=True, at=at)

    def slot_writer(self, slot_id: str) -> Optional[str]:
        """槽的写入方 principal（从事件行读取；旧布局行没有该字段 → None）。"""
        for raw in self._raw:
            if raw.get("slot_id") == slot_id and raw.get("writer_principal"):
                return str(raw["writer_principal"])
        return None

    def read_shared_slot(self, slot_id: str) -> SharedSlotView:
        """共享读路径：ACL 读校验后返回载荷 + 来源 writer_principal + trust。"""
        if not self.is_shared_namespace:
            raise NamespaceError(
                "read_shared_slot() is only available on shared namespaces"
            )
        self._require_shared_acl("read", write=False)
        payload = self._try_load_payload(slot_id)
        if payload is None:
            raise SlotUnreadable(f"slot {slot_id!r} payload is unreadable")
        writer = self.slot_writer(slot_id)
        state: dict = {}
        if self._shared_acl is not None:
            state = self._shared_acl.describe(str(self._shared_id)) or {}
        owner = state.get("owner")
        if writer is not None and writer == owner:
            trust = "owner"
        elif writer is not None and (state.get("members") or {}).get(writer, {}).get("write"):
            trust = "delegated_writer"
        else:
            trust = "unknown"
        return SharedSlotView(
            slot_id=slot_id,
            tenant_id=self._tenant_id,
            namespace=self._namespace,
            writer_principal=writer,
            trust=trust,
            payload=payload,
        )

    @property
    def shared_acl(self) -> Optional[SharedAclRegistry]:
        return self._shared_acl

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def ttl_days(self) -> float:
        return self._ttl_days

    @property
    def key_ring(self) -> KeyRing:
        return self._key_ring

    @property
    def retention_policy(self) -> "RetentionPolicy":
        return self._retention_policy

    @property
    def security_audit_path(self) -> Path:
        return self._audit.path

    def audit_events(self) -> tuple[dict, ...]:
        """安全审计事件（只含 id/哈希/计数/版本/时间，零明文）。"""
        return self._audit.events()

    def event_headers(self) -> list[dict]:
        """槽事件头（审计导出用；**不含 sealed 载荷、不含明文 meta**）。"""
        headers: list[dict] = []
        for order, raw in enumerate(self._raw):
            meta = raw.get("meta") or {}
            header = {
                "order": order,
                "event": str(raw.get("kind", "")),
                "slot_id": str(raw.get("slot_id", "")),
                "l0_id": str(raw.get("l0_id", "")),
                "emitted_at": str(raw.get("emitted_at", "")),
                "payload_hash": str(raw.get("payload_hash", "")),
                "prev_event_hash": str(raw.get("prev_event_hash", "")),
                "event_hash": str(raw.get("event_hash", "")),
                "has_payload": bool(raw.get("sealed")),
                "reason": meta.get("reason") if isinstance(meta, Mapping) else None,
                "schema_version": str(raw.get("schema_version", "")),
            }
            if not self.is_local_tenant:
                header["tenant"] = self._tenant_id
            if not self.is_default_layout:
                # 共享/agent-private：事件头带命名空间与写入方（不含明文）
                header["namespace"] = self._namespace
                header["writer_principal"] = raw.get("writer_principal")
            headers.append(header)
        return headers

    @property
    def ttl_policy(self) -> "RetentionPolicy":  # pragma: no cover - 别名
        return self._retention_policy

    def crypto_info(self) -> dict:
        info = crypto.crypto_info(self._backend, env={})
        info["key_fingerprint"] = self._key_ring.active_kid
        info["key_ring"] = self._key_ring.describe()
        info["ttl_days"] = self._ttl_days
        info["retention_policy"] = self._retention_policy.describe()
        return info

    # ------------------------------------------------------------------ 租户 ACL / 命名空间
    @property
    def is_local_tenant(self) -> bool:
        return self._tenant_id == DEFAULT_TENANT

    @property
    def legacy_local(self) -> bool:
        """该租户目录是否由 `migrate_local_to_tenant()` 从 local 布局认领而来。"""
        return self._legacy_local

    def _detect_legacy_local(self) -> bool:
        """检测迁移标记：只有"标记 tenant 与本 store 一致"才认领历史无标记事件行。"""
        if self.is_local_tenant:
            return False
        marker = self._base / LEGACY_LOCAL_MARKER
        if not marker.exists():
            return False
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SlotStoreError(f"legacy local marker is corrupt: {exc}") from exc
        if data.get("tenant_id") != self._tenant_id:
            raise crypto.CryptoError(
                f"legacy local marker tenant={data.get('tenant_id')!r} does not match "
                f"store tenant {self._tenant_id!r} (fail-closed)"
            )
        return True

    def qualify_slot_id(self, slot_id: str) -> str:
        """把租户内 slot_id 变成命名空间维度键。

        * 默认旧布局：local 原样、非 local 前缀 `<tenant>:`（与 internal-task 一致，零变化）；
        * agent-private：`<tenant>:agent:<principal>:...`；
        * shared：`<tenant>:shared:<shared_id>:...`。
        """
        value = str(slot_id)
        if self.is_default_layout:
            if self.is_local_tenant or value.startswith(f"{self._tenant_id}:"):
                return value
            return f"{self._tenant_id}:{value}"
        if self.is_shared_namespace:
            prefix = f"{self._tenant_id}:shared:{self._shared_id}:"
        else:
            prefix = f"{self._tenant_id}:agent:{self._principal_id}:"
        if value.startswith(prefix):
            return value
        return prefix + value

    def _check_tenant(self, tenant_id: Optional[str], op: str, *, at: Optional[str] = None) -> None:
        """ACL：显式 tenant 与 store 绑定租户不符 → 审计 + `TenantAccessDenied`（fail-closed）。"""
        if tenant_id is None:
            return
        requested = str(tenant_id)
        if requested == self._tenant_id:
            return
        self._audit_append("tenant_access_denied", at=at or utc_now_iso(), detail={
            "op": op,
            "store_tenant": self._tenant_id,
            "requested_tenant": requested[:64],
        })
        raise TenantAccessDenied(op, self._tenant_id, requested)

    def _audit_append(self, event: str, *, at: str, detail: Mapping[str, Any]) -> dict:
        """写安全审计；非 local 租户自动在 detail 里带 `tenant`（local 输出与旧版逐字节一致）。"""
        payload = dict(detail)
        if not self.is_local_tenant:
            payload.setdefault("tenant", self._tenant_id)
        if not self.is_default_layout:
            # 命名空间维度的审计：namespace 键 + 写入方 principal（默认旧布局不加字段）
            payload.setdefault("namespace", self._namespace)
            if self._principal_id is not None:
                payload.setdefault("principal", self._principal_id)
        return self._audit.append(event, at=at, detail=payload)

    # ------------------------------------------------------------------ 加载
    def _load_events(self) -> None:
        if not self._events_path.exists():
            return
        prev = ZERO_EVENT_HASH
        with self._events_path.open("rb") as fh:
            for idx, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise EventChainBroken(idx, f"invalid json: {exc}") from exc
                try:
                    event = SlotEvent.from_dict(
                        {key: obj[key] for key in (
                            "kind", "slot_id", "l0_id", "emitted_at",
                            "payload_hash", "prev_event_hash", "event_hash",
                        )}
                    )
                except (KeyError, ValueError) as exc:
                    raise EventChainBroken(idx, f"invalid event: {exc}") from exc
                if event.prev_event_hash != prev:
                    raise EventChainBroken(idx, "prev_event_hash mismatch")
                if not event.is_self_consistent():
                    raise EventChainBroken(idx, "event_hash does not match payload")
                if event.kind not in EVENT_KINDS:  # SlotEvent 已校验，双保险
                    raise EventChainBroken(idx, f"unknown kind {event.kind!r}")
                # 租户混写/串租户加载：事件行标记必须与本 store 的租户严格一致（fail-closed）。
                # local 的历史行没有 tenant 字段（与引入租户前逐字节一致）；出现 tenant 即视为混写。
                line_tenant = obj.get("tenant")
                if self.is_local_tenant:
                    if line_tenant is not None:
                        raise EventChainBroken(
                            idx,
                            f"cross-tenant event line in local store (tenant={line_tenant!r})",
                        )
                elif line_tenant != self._tenant_id:
                    # 允许"legacy local 认领"：迁移标记存在时，历史行没有 tenant 字段
                    if not (self._legacy_local and line_tenant is None):
                        raise EventChainBroken(
                            idx,
                            f"event line tenant mismatch: line tenant={line_tenant!r}, "
                            f"store tenant={self._tenant_id!r}",
                        )
                # 命名空间混写（internal-task-internal-task）：agent-private / shared 的事件行必须带本命名空间标记；
                # 默认旧布局则不允许出现 namespace 字段（跨 namespace 串写 → 链校验失败）。
                expected_ns = self._namespace_ctx.event_marker()
                line_ns = obj.get("namespace")
                if expected_ns is None:
                    if line_ns is not None:
                        raise EventChainBroken(
                            idx,
                            f"event line carries namespace={line_ns!r} in default private layout",
                        )
                elif line_ns != expected_ns:
                    raise EventChainBroken(
                        idx,
                        f"event line namespace mismatch: line={line_ns!r}, "
                        f"store={expected_ns!r}",
                    )
                elif not isinstance(obj.get("writer_principal"), str):
                    raise EventChainBroken(
                        idx, "namespaced event line is missing writer_principal",
                    )
                if not obj.get("sealed"):
                    # tombstone：payload_hash 必须是主密钥对 (kind/slot/l0/时点/meta) 的绑定摘要
                    meta = obj.get("meta") or {}
                    if not isinstance(meta, Mapping):
                        raise EventChainBroken(idx, "tombstone meta is not a mapping")
                    expected_meta_hash = _meta_payload_hash(
                        event.kind, event.slot_id, event.l0_id, event.emitted_at, meta,
                    )
                    if event.payload_hash != expected_meta_hash:
                        raise EventChainBroken(idx, "tombstone meta binding mismatch")
                self._events.append(event)
                self._raw.append(obj)
                prev = event.event_hash

    def _load_keys(self) -> None:
        if not self._keys_path.exists():
            return
        with self._keys_path.open("rb") as fh:
            try:
                data = json.loads(fh.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SlotStoreError(f"slot key manifest is corrupt: {exc}") from exc
        manifest_kid = data.get("kid")
        if manifest_kid is not None and manifest_kid not in self._key_ring.kids():
            raise crypto.CryptoError(
                "slot key manifest was written with a different master key "
                f"(manifest kid={manifest_kid!r}, ring kids={list(self._key_ring.kids())}); "
                "provide the previous key via PLANZ_SLOT_KEY_PREVIOUS (fail-closed)"
            )
        slots = data.get("slots")
        if not isinstance(slots, dict):
            raise SlotStoreError("slot key manifest is missing the 'slots' mapping")
        manifest_tenant = data.get("tenant")
        if self.is_local_tenant:
            if manifest_tenant is not None:
                raise crypto.CryptoError(
                    f"key manifest carries tenant={manifest_tenant!r} but store is local "
                    "(cross-tenant load, fail-closed)"
                )
        elif manifest_tenant != self._tenant_id:
            if not (self._legacy_local and manifest_tenant is None):
                raise crypto.CryptoError(
                    f"key manifest tenant={manifest_tenant!r} does not match store tenant "
                    f"{self._tenant_id!r} (fail-closed)"
                )
        self._keys = {str(k): dict(v) for k, v in slots.items()}

    def _load_forgotten(self) -> None:
        if not self._forgotten_path.exists():
            return
        with self._forgotten_path.open("rb") as fh:
            for idx, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise SlotStoreError(f"forgotten log line {idx} is corrupt: {exc}") from exc
                l0_id = obj.get("l0_id")
                if isinstance(l0_id, str) and l0_id:
                    self._forgotten.add(l0_id)

    def _rebuild_seen(self) -> None:
        """把可解密的历史载荷的**明文指纹**装进内存（不落盘；仅用于去重）。"""
        for slot_id in self._slot_ids():
            payload = self._try_load_payload(slot_id)
            if payload is not None:
                self._seen_plain.setdefault(slot_id, set()).add(_plain_hash(payload))

    # ------------------------------------------------------------------ 只读视图
    def __len__(self) -> int:
        return len(self._events)

    @property
    def events(self) -> tuple[SlotEvent, ...]:
        return tuple(self._events)

    def slot_ids(self) -> tuple[str, ...]:
        return tuple(self._slot_ids())

    def _slot_ids(self) -> list[str]:
        seen: list[str] = []
        for event in self._events:
            if event.slot_id not in seen:
                seen.append(event.slot_id)
        return seen

    def events_for(self, slot_id: str) -> tuple[SlotEvent, ...]:
        return tuple(event for event in self._events if event.slot_id == slot_id)

    def is_forgotten(self, l0_id: str) -> bool:
        return l0_id in self._forgotten

    def l0_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for event in self._events:
            if event.l0_id not in seen:
                seen.append(event.l0_id)
        return tuple(seen)

    def state(self, slot_id: str, *, tenant_id: Optional[str] = None) -> dict:
        """纯 replay 一个槽的事件流 → 当前确定性状态（不解密载荷）。"""
        self._check_tenant(tenant_id, "state")
        self._maybe_require_read("state", at=None)
        state: dict[str, Any] = {
            "slot_id": slot_id,
            "status": "none",
            "verified": False,
            "invalidated": False,
            "events": 0,
            "last_kind": None,
            "last_reason": None,
        }
        for event in self._events:
            if event.slot_id != slot_id:
                continue
            state["events"] += 1
            state["last_kind"] = event.kind
            raw_meta = self._raw_for(event) or {}
            meta = raw_meta.get("meta") or {}
            if event.kind == "proposed":
                state["status"] = "proposed"
                state["verified"] = False
            elif event.kind == "verified":
                state["status"], state["verified"] = "verified", True
            elif event.kind == "rejected":
                state["status"], state["verified"] = "rejected", False
                state["last_reason"] = meta.get("reason")
            elif event.kind == "invalidated":
                state["status"], state["verified"], state["invalidated"] = "invalidated", False, True
                state["last_reason"] = meta.get("reason")
        return state

    def _raw_for(self, event: SlotEvent) -> Optional[dict]:
        for raw in self._raw:
            if raw.get("event_hash") == event.event_hash:
                return raw
        return None

    def _event_raw(self, slot_id: str) -> list[dict]:
        return [
            raw for raw in self._raw
            if raw.get("slot_id") == slot_id
        ]

    # ------------------------------------------------------------------ 写作 API
    def propose(
        self,
        proposal: Mapping[str, Any],
        *,
        emitted_at: str,
        ledger,
        tenant_id: Optional[str] = None,
    ) -> ProposalResult:
        """写入一个提案：`proposed` → `verified` / `rejected`（同一锁内原子完成）。

        校验由 `verify.verify_proposal` 做（纯函数、无模型）；本方法只负责
        "按校验结果追加事件 + 加密载荷 + 生命周期"。重复提交同一提案（同 slot_id +
        同明文指纹）时**不重复写事件**，返回 `duplicate=True`。

        `tenant_id`：显式声明调用方租户；与 store 绑定租户不符 → ACL 拒绝 + 审计。
        """
        parse_ts(emitted_at)  # fail fast：非法时点不得写事件
        self._check_tenant(tenant_id, "propose", at=emitted_at)
        self._maybe_require_write("propose", at=emitted_at)
        normalized = self._normalise_proposal(proposal)
        # PII 保留策略：命中属性集的提案强制 pii=True + 默认 TTL（不改变显式 ttl_days）
        normalized = {**normalized, **self._retention_policy.apply(normalized)}
        slot_id = normalized.get("slot_id") or derive_slot_id(
            normalized["l0_id"], normalized["attribute"],
            normalized["value_quote"], normalized["value_span"],
        )
        # 租户命名空间：local 原样（旧行为逐字节一致）；其他租户加 `<tenant>:` 前缀
        slot_id = self.qualify_slot_id(str(slot_id))
        normalized["slot_id"] = slot_id
        with self._lock:
            # ---- 已 forget 的 L0：拒绝且**不携带载荷**（不给删除后的记忆留可读残留） ----
            if normalized["l0_id"] in self._forgotten:
                plain_sha = _plain_hash({"l0_id": normalized["l0_id"], "slot_id": slot_id})
                if plain_sha in self._seen_plain.get(slot_id, set()):
                    return ProposalResult(
                        "REJECTED", "L0_FORGOTTEN", slot_id, normalized["l0_id"],
                        {"l0_id": normalized["l0_id"]}, duplicate=True, event_kinds=(),
                    )
                self._append(
                    kind="rejected",
                    slot_id=slot_id,
                    l0_id=normalized["l0_id"],
                    emitted_at=emitted_at,
                    sealed=None,
                    meta={"reason": "L0_FORGOTTEN", "forgotten": True},
                )
                self._seen_plain.setdefault(slot_id, set()).add(plain_sha)
                return ProposalResult(
                    "REJECTED", "L0_FORGOTTEN", slot_id, normalized["l0_id"],
                    {"l0_id": normalized["l0_id"]}, event_kinds=("rejected",),
                )

            record = self._get_record(ledger, normalized["l0_id"])
            content = normalize(str(getattr(record, "content", ""))) if record is not None else ""
            slot, payload, meta = self._build_payload(normalized, record, content, emitted_at)

            plain_sha = _plain_hash(payload)
            if plain_sha in self._seen_plain.get(slot_id, set()):
                state = self.state(slot_id)
                return ProposalResult(
                    state.get("status", "none").upper() if state["status"] != "verified" else "OK",
                    str(state.get("last_reason") or ""),
                    slot_id, normalized["l0_id"], {}, duplicate=True, event_kinds=(),
                )

            dek = self._ensure_dek(slot_id)
            canonical = _canonical_json(payload)
            payload_hash = _payload_hash(dek, canonical)
            sealed = self._seal(slot_id, dek, canonical)
            event_kinds: list[str] = []
            self._append(
                kind="proposed", slot_id=slot_id, l0_id=normalized["l0_id"],
                emitted_at=emitted_at, payload_hash=payload_hash, sealed=sealed,
                meta={"reason": "awaiting_verification"},
            )
            event_kinds.append("proposed")

            from .verify import verify_proposal  # 局部 import：保持模块依赖单向

            status, reason, details = verify_proposal(
                normalized, ledger,
                forgotten=self._forgotten,
                max_intervening=self._max_intervening,
            )
            verdict_meta = {
                "reason": reason or "OK",
                "verified": status == "OK",
                "details": self._sanitise_details(details),
            }
            self._append(
                kind="verified" if status == "OK" else "rejected",
                slot_id=slot_id, l0_id=normalized["l0_id"], emitted_at=emitted_at,
                payload_hash=payload_hash, sealed=sealed, meta=verdict_meta,
            )
            event_kinds.append("verified" if status == "OK" else "rejected")
            self._seen_plain.setdefault(slot_id, set()).add(plain_sha)
            if status == "OK":
                event_kinds.extend(self._apply_supersede(slot_id, payload, emitted_at))
            if status == "OK" and bool(meta.get("pii")):
                # PII 槽登记（审计只记属性标签/时点/计数，不记值）
                self._audit_append("pii_slot_registered", at=emitted_at, detail={
                    "slot_id": slot_id,
                    "l0_id": normalized["l0_id"],
                    "attribute": str(normalized["attribute"]),
                    "ttl_days": meta.get("ttl_days"),
                    "expires_at": meta.get("expires_at"),
                    "slot_event_head": self._events[-1].event_hash if self._events else ZERO_EVENT_HASH,
                })
            return ProposalResult(
                status, reason, slot_id, normalized["l0_id"],
                dict(details), event_kinds=tuple(event_kinds),
            )

    # ------------------------------------------------------------------ 生命周期
    def forget(
        self,
        l0_id: str,
        *,
        emitted_at: str,
        reason: str = REASON_FORGET,
        verify_deletion: bool = True,
        tenant_id: Optional[str] = None,
    ) -> ForgetResult:
        """`forget(l0_id)`：级联失效该 L0 的全部槽 + crypto-shred（丢弃 DEK）。

        * 先追加 `invalidated`（携带原因），**再**丢 DEK：任何时刻都不会出现
          "载荷仍可读但状态已失效" 的空窗；
        * `verify_deletion=True`（默认）：在丢弃 DEK 前后扫描 slot store 落盘文件，
          断言被删槽的明文片段**不残留**；产出 `DeletionReceipt`（id/哈希/计数，
          零明文）并入安全审计日志。**残留 > 0 → 抛 `DeletionVerificationError`**
          （数据事故，显式失败，不静默放行）；
        * L0 账本本身不可变（公理 1），这里只动**引用它的槽**——L0 的删除权是
          另一条独立路径（SPEC §2 / §2.5.3），不在本批；
        * 幂等：已 forget 过 → `already_forgotten=True`，仍会确保密钥已被丢弃。
        """
        if not isinstance(l0_id, str) or not l0_id:
            raise ValueError(f"l0_id must be a non-empty str, got {l0_id!r}")
        parse_ts(emitted_at)
        self._check_tenant(tenant_id, "forget", at=emitted_at)
        self._require_shared_owner("forget", at=emitted_at)
        with self._lock:
            already = l0_id in self._forgotten
            slot_ids = tuple(self._slot_ids_for_l0(l0_id))
            # 删除前先收集"应当消失的明文片段"（此时载荷仍可解密；不落盘、不回显）
            needles = self._collect_needles(slot_ids)
            invalidated: list[str] = []
            shredded: list[str] = []
            for slot_id in slot_ids:
                state = self.state(slot_id)
                if state["status"] not in ("invalidated", "none"):
                    self._append(
                        kind="invalidated", slot_id=slot_id, l0_id=l0_id,
                        emitted_at=emitted_at,
                        sealed=None,
                        meta={
                            "reason": reason,
                            "forgotten": True,
                            "cascade": REASON_CASCADE,
                        },
                    )
                    invalidated.append(slot_id)
            for slot_id in slot_ids:
                if self._shred_keys(slot_id):
                    shredded.append(slot_id)
            if not already:
                forgotten_entry = {
                    "l0_id": l0_id,
                    "emitted_at": emitted_at,
                    "reason": reason,
                    "slot_ids": list(slot_ids),
                    "invalidated": invalidated,
                    "shredded": shredded,
                }
                if not self.is_local_tenant:
                    forgotten_entry["tenant"] = self._tenant_id
                if not self.is_default_layout:
                    forgotten_entry["namespace"] = self._namespace
                    if self._principal_id is not None:
                        forgotten_entry["principal"] = self._principal_id
                _append_jsonl(self._forgotten_path, forgotten_entry)
                self._forgotten.add(l0_id)
            receipt: Optional[DeletionReceipt] = None
            if verify_deletion:
                files, hits, needle_hashes = self._scanner.scan(needles)
                chain_ok, chain_detail = self.verify_chain()
                chain_head = self._events[-1].event_hash if self._events else ZERO_EVENT_HASH
                receipt = DeletionReceipt(
                    l0_id=l0_id,
                    at=emitted_at,
                    slot_ids=slot_ids,
                    invalidated=tuple(invalidated),
                    shredded=tuple(shredded),
                    needle_count=len(needles),
                    needle_sha256=needle_hashes,
                    files_scanned=files,
                    plaintext_hits=hits,
                    chain_ok=bool(chain_ok),
                    chain_head=chain_head,
                )
                self._audit_append("deletion_receipt", at=emitted_at, detail={
                    "l0_id": l0_id,
                    "slot_ids": list(slot_ids),
                    "invalidated": list(invalidated),
                    "shredded": list(shredded),
                    "needle_count": len(needles),
                    "needle_sha256": list(needle_hashes),
                    "files_scanned": list(files),
                    "plaintext_hits": hits,
                    "chain_ok": bool(chain_ok),
                    "chain_head": chain_head,
                    "verified": receipt.verified,
                })
                if not receipt.verified:
                    self._audit_append("deletion_verification_failed", at=emitted_at, detail={
                        "l0_id": l0_id,
                        "plaintext_hits": hits,
                        "chain_ok": bool(chain_ok),
                        "chain_detail": str(chain_detail or "")[:200],
                    })
                    raise DeletionVerificationError(receipt)
            return ForgetResult(
                l0_id=l0_id,
                slot_ids=slot_ids,
                invalidated=tuple(invalidated),
                shredded=tuple(shredded),
                already_forgotten=already,
                receipt=receipt,
            )

    def _collect_needles(self, slot_ids: Iterable[str]) -> list[str]:
        """从（删除前仍可解密的）槽载荷里取出应消失的明文片段（去重、长度 >= 2）。"""
        needles: set[str] = set()
        for slot_id in slot_ids:
            payload = self._try_load_payload(slot_id)
            if not payload:
                continue
            slot = payload.get("slot") or {}
            proposal = payload.get("proposal") or {}
            for source in (slot.get("value_quote"), proposal.get("value_quote")):
                if isinstance(source, str) and len(source) >= 2:
                    needles.add(source)
        return sorted(needles)

    def rotate_key(
        self,
        new_master_key: bytes,
        *,
        emitted_at: str,
        note: str = "",
    ) -> RotationResult:
        """密钥轮换：把每个槽的 DEK 重包装到新密钥，新写入只用新密钥。

        * 解密旧包装时按 `kid` 在环里选密钥（需要 `previous_keys` 提供前代密钥）；
        * **先构建完整的新 manifest，全部成功才落盘**——任一步失败 → `KeyRotationError`，
          文件不变（不产生"一半新一半旧"的状态）；
        * 轮换后旧密钥**不再必需**（新 manifest/密文都用新 kid），但仍保留在环里直到
          调用方显式重建 store（便于回滚与旧备份解密）；
        * 写审计事件 `key_rotation`（old/new kid + 计数 + 时点，无密钥字节）。
        """
        parse_ts(emitted_at)
        if not isinstance(new_master_key, (bytes, bytearray)) or len(new_master_key) < 16:
            raise crypto.MissingKeyError("new master key must be bytes with length >= 16")
        new_key = bytes(new_master_key)
        new_kid = crypto.key_fingerprint(new_key)
        old_kid = self._key_ring.active_kid
        with self._lock:
            if new_kid == old_kid:
                self._audit_append("key_rotation", at=emitted_at, detail={
                    "old_kid": old_kid, "new_kid": new_kid, "noop": True,
                    "slots_rewrapped": 0, "slots_unreadable": 0, "note": str(note)[:200],
                })
                return RotationResult(
                    old_kid=old_kid, new_kid=new_kid, slots_rewrapped=0,
                    slots_unreadable=0, at=emitted_at, noop=True,
                )
            if new_kid in self._key_ring.kids():
                raise KeyRotationError(
                    f"new key kid={new_kid!r} already exists in the key ring as a previous key; "
                    "generate a fresh key instead of reusing a retired one"
                )
            rewrapped: dict[str, dict] = {}
            try:
                for slot_id, entry in self._keys.items():
                    wrapped = entry.get("wrapped")
                    if not isinstance(wrapped, Mapping):
                        raise KeyRotationError(
                            f"slot {slot_id!r} key entry has no wrapped DEK; cannot rotate"
                        )
                    blob = crypto.SealedBlob.from_dict(wrapped)
                    previous_key = self._key_ring.require(blob.kid)
                    dek = crypto.decrypt(
                        previous_key, blob, aad=b"dek:" + slot_id.encode("utf-8"),
                    )
                    new_blob = crypto.encrypt(
                        new_key, dek, aad=b"dek:" + slot_id.encode("utf-8"),
                        backend=self._backend, rng=self._rng, warn=False,
                    )
                    rewrapped[slot_id] = {"wrapped": new_blob.to_dict()}
            except (crypto.CryptoError, SlotStoreError) as exc:
                raise KeyRotationError(
                    f"key rotation aborted, nothing changed: {exc}"
                ) from exc
            self._keys = rewrapped
            self._key_ring = self._key_ring.with_active(new_key)
            self._master_key = self._key_ring.active
            self._persist_keys()
            unreadable = [
                slot_id for slot_id in self._slot_ids()
                if self._try_load_payload(slot_id) is None
            ]
            result = RotationResult(
                old_kid=old_kid, new_kid=new_kid,
                slots_rewrapped=len(rewrapped), slots_unreadable=len(unreadable),
                at=emitted_at, noop=False,
            )
            self._audit_append("key_rotation", at=emitted_at, detail={
                "old_kid": old_kid,
                "new_kid": new_kid,
                "slots_rewrapped": result.slots_rewrapped,
                "slots_unreadable": result.slots_unreadable,
                "noop": False,
                "note": str(note)[:200],
                "known_kids": list(self._key_ring.kids()),
            })
            if unreadable:
                raise KeyRotationError(
                    "rotation completed but some slots are unreadable afterwards: "
                    f"{sorted(unreadable)[:5]} (see audit 'key_rotation')"
                )
            return result

    def sweep(self, now: str, *, tenant_id: Optional[str] = None) -> tuple[str, ...]:
        """TTL 清扫：把已过期的 PII 槽 `invalidated(ttl_expired)` + shred；返回处理过的槽。

        `now` 由调用方给（可注入），所以扫描结果与"机器当前时间"无关、可复现。
        """
        now_dt = parse_ts(now)
        self._check_tenant(tenant_id, "sweep", at=now)
        self._require_shared_owner("sweep", at=now)
        expired: list[str] = []
        with self._lock:
            for slot_id in sorted(self._slot_ids()):
                state = self.state(slot_id)
                if state["status"] not in ("proposed", "verified"):
                    continue
                payload = self._try_load_payload(slot_id)
                if payload is None:
                    continue
                meta = payload.get("meta") or {}
                expires_at = meta.get("expires_at")
                if not expires_at:
                    continue
                if parse_ts(str(expires_at)) <= now_dt:
                    emitted_at = iso_after_days(str(expires_at), 0)
                    self._append(
                        kind="invalidated", slot_id=slot_id,
                        l0_id=str(payload.get("proposal", {}).get("l0_id", "")),
                        emitted_at=emitted_at,
                        sealed=None,
                        meta={"reason": REASON_TTL_EXPIRED, "expires_at": str(expires_at)},
                    )
                    self._shred_keys(slot_id)
                    expired.append(slot_id)
            if expired:
                self._audit_append("ttl_sweep", at=now, detail={
                    "expired_slots": list(expired),
                    "slot_count": len(expired),
                    "ttl_days": self._retention_policy.pii_ttl_days,
                })
        return tuple(expired)

    def shred(self, slot_id: str, *, emitted_at: str, reason: str = "manual_shred",
              tenant_id: Optional[str] = None) -> bool:
        """手动 crypto-shred 一个槽（同样先 invalidated 再丢密钥）。幂等。"""
        parse_ts(emitted_at)
        self._check_tenant(tenant_id, "shred", at=emitted_at)
        self._require_shared_owner("shred", at=emitted_at)
        with self._lock:
            state = self.state(slot_id)
            if state["status"] == "none":
                raise SlotStoreError(f"unknown slot {slot_id!r}")
            event_l0 = self._event_raw(slot_id)
            l0_id = str(event_l0[-1].get("l0_id", "")) if event_l0 else ""
            if state["status"] != "invalidated":
                self._append(
                    kind="invalidated", slot_id=slot_id, l0_id=l0_id,
                    emitted_at=emitted_at,
                    sealed=None, meta={"reason": reason},
                )
            return self._shred_keys(slot_id)

    def _apply_supersede(self, new_slot_id: str, new_payload: Mapping, emitted_at: str) -> list[str]:
        """S1 守卫：只有**已验证**的槽才能被替换；`proposed/rejected` 永不参与替换。"""
        new_meta = new_payload.get("meta") or {}
        new_key = (new_meta.get("entity_key", ""), new_meta.get("attribute", ""))
        new_order = (int(new_meta.get("turn_index", 0) or 0), str(new_meta.get("emitted_at", emitted_at)))
        new_value = (new_meta.get("value_norm", ""), new_meta.get("polarity", ""))
        invalidated: list[str] = []
        for old_slot_id in sorted(self._slot_ids()):
            if old_slot_id == new_slot_id:
                continue
            if self.state(old_slot_id)["status"] != "verified":
                continue
            old_payload = self._try_load_payload(old_slot_id)
            if old_payload is None:
                continue  # 不可读（已 shred）→ 不参与替换；状态本身也应是 invalidated
            old_meta = old_payload.get("meta") or {}
            if (old_meta.get("entity_key", ""), old_meta.get("attribute", "")) != new_key:
                continue
            old_order = (int(old_meta.get("turn_index", 0) or 0), str(old_meta.get("emitted_at", "")))
            if old_order >= new_order:
                continue
            old_value = (old_meta.get("value_norm", ""), old_meta.get("polarity", ""))
            if old_value == new_value:
                continue
            self._append(
                kind="invalidated", slot_id=old_slot_id,
                l0_id=str(old_payload.get("proposal", {}).get("l0_id", "")),
                emitted_at=emitted_at,
                sealed=None,
                meta={
                    "reason": REASON_SUPERSEDED,
                    "old_slot_id": old_slot_id,
                    "new_slot_id": new_slot_id,
                },
            )
            invalidated.append(old_slot_id)
        return invalidated

    # ------------------------------------------------------------------ 读取（解密）
    def load_slot(self, slot_id: str, *, tenant_id: Optional[str] = None) -> dict:
        """解密并返回槽载荷；不可读（shred/缺键/损坏/跨租户）→ `SlotUnreadable`。"""
        self._check_tenant(tenant_id, "load_slot")
        self._maybe_require_read("load_slot")
        payload = self._try_load_payload(slot_id)
        if payload is None:
            state = self.state(slot_id)
            if state["status"] == "none":
                raise SlotUnreadable(f"unknown slot {slot_id!r}")
            raise SlotUnreadable(
                f"slot {slot_id!r} payload is unreadable (crypto-shredded or key missing; "
                f"status={state['status']!r})"
            )
        return payload

    def try_load_slot(self, slot_id: str, *, tenant_id: Optional[str] = None) -> Optional[dict]:
        """同 `load_slot` 但不抛异常：不可读返回 `None`（导出/审计用）。"""
        self._check_tenant(tenant_id, "try_load_slot")
        self._maybe_require_read("try_load_slot")
        return self._try_load_payload(slot_id)

    def _try_load_payload(self, slot_id: str) -> Optional[dict]:
        raw = None
        for entry in self._event_raw(slot_id):
            if entry.get("sealed"):
                raw = entry
                break
        if raw is None:
            return None
        key_entry = self._keys.get(slot_id)
        if key_entry is None:
            return None
        try:
            dek = self._unwrap_dek(slot_id, key_entry)
            return json.loads(self._open(slot_id, dek, raw["sealed"]).decode("utf-8"))
        except (crypto.CryptoError, SlotStoreError, ValueError, UnicodeDecodeError):
            return None

    def current_slots(
        self,
        *,
        entity_key: Optional[str] = None,
        attribute: Optional[str] = None,
    ) -> list[dict]:
        """当前 `verified` 槽（按 slot_id 排序，确定性）；不可解密的不返回。"""
        self._maybe_require_read("current_slots")
        out: list[dict] = []
        for slot_id in sorted(self._slot_ids()):
            if self.state(slot_id)["status"] != "verified":
                continue
            payload = self._try_load_payload(slot_id)
            if payload is None:
                continue
            meta = payload.get("meta") or {}
            if entity_key is not None and meta.get("entity_key") != entity_key:
                continue
            if attribute is not None and meta.get("attribute") != attribute:
                continue
            payload = dict(payload)
            payload["slot_id"] = slot_id
            out.append(payload)
        return out

    def tombstones(self) -> list[dict]:
        """失效槽的 manifest 视图（不解密，可审计"曾经有什么、为什么没了"）。"""
        out: list[dict] = []
        for slot_id in sorted(self._slot_ids()):
            state = self.state(slot_id)
            if state["status"] != "invalidated":
                continue
            raw = self._event_raw(slot_id)
            last = raw[-1] if raw else {}
            out.append({
                "slot_id": slot_id,
                "l0_id": last.get("l0_id"),
                "kind": last.get("kind"),
                "emitted_at": last.get("emitted_at"),
                "reason": (last.get("meta") or {}).get("reason"),
                "payload_readable": self._keys.get(slot_id) is not None,
                "events": state["events"],
            })
        return out

    def verify_chain(self) -> tuple[bool, Optional[str]]:
        """重算整条事件链（含事件自哈希与 prev 指针）。"""
        prev = ZERO_EVENT_HASH
        for event in self._events:
            expected = slot_event_hash(
                event.kind, event.slot_id, event.l0_id, event.emitted_at,
                event.payload_hash, event.prev_event_hash,
            )
            if event.event_hash != expected:
                return False, f"event_hash mismatch for slot {event.slot_id!r}"
            if event.prev_event_hash != prev:
                return False, f"prev_event_hash mismatch for slot {event.slot_id!r}"
            prev = event.event_hash
        return True, None

    # ------------------------------------------------------------------ 内部实现
    def _slot_ids_for_l0(self, l0_id: str) -> list[str]:
        seen: list[str] = []
        for event in self._events:
            if event.l0_id == l0_id and event.slot_id not in seen:
                seen.append(event.slot_id)
        return seen

    def _append(
        self,
        *,
        kind: str,
        slot_id: str,
        l0_id: str,
        emitted_at: str,
        sealed: Optional[crypto.SealedBlob],
        meta: Mapping[str, Any],
        payload_hash: Optional[str] = None,
    ) -> SlotEvent:
        prev = self._events[-1].event_hash if self._events else ZERO_EVENT_HASH
        if sealed is None:
            # tombstone 事件（invalidated / 无载荷拒绝）没有 DEK，用**域分隔摘要**把
            # meta 绑进 payload_hash：meta 被篡改 → 复算不符 → 链校验失败（不静默）。
            # 刻意**不用主密钥**：meta 不含 PII，且轮换后旧 tombstone 仍必须可校验。
            payload_hash = _meta_payload_hash(kind, slot_id, l0_id, emitted_at, meta)
        elif payload_hash is None:
            raise SlotStoreError("payload-carrying event requires an explicit payload_hash")
        event = make_slot_event(
            kind=kind,
            slot_id=slot_id,
            l0_id=l0_id,
            emitted_at=emitted_at,
            payload_hash=payload_hash,
            prev_event_hash=prev,
        )
        line = event.to_dict()
        line["sealed"] = sealed.to_dict() if sealed is not None else None
        line["meta"] = dict(meta)
        line["schema_version"] = SLOT_SCHEMA_VERSION
        if not self.is_local_tenant:
            # 租户标记（不在 core SlotEvent 的 hash 口径里；由目录隔离 + 加载期校验共同保证）
            line["tenant"] = self._tenant_id
        namespace_marker = self._namespace_ctx.event_marker()
        if namespace_marker is not None:
            # 非默认命名空间（agent-private / shared）：记录 namespace + 写入方 principal
            line["namespace"] = namespace_marker
            line["writer_principal"] = self._principal_id
        _append_jsonl(self._events_path, line)
        self._events.append(event)
        self._raw.append(line)
        return event

    def _normalise_proposal(self, proposal: Mapping[str, Any]) -> dict:
        if not isinstance(proposal, Mapping):
            raise TypeError(f"proposal must be a mapping, got {type(proposal).__name__}")
        l0_id = proposal.get("l0_id")
        if not isinstance(l0_id, str) or not l0_id:
            raise ValueError("proposal.l0_id must be a non-empty str")
        attribute = proposal.get("attribute")
        if not isinstance(attribute, str) or not attribute:
            raise ValueError("proposal.attribute must be a non-empty str")
        value_quote = proposal.get("value_quote")
        if not isinstance(value_quote, str) or not value_quote:
            raise ValueError("proposal.value_quote must be a non-empty str")
        value_span = _check_span(proposal.get("value_span"), what="proposal.value_span")
        if value_span[0] == value_span[1]:
            raise ValueError("proposal.value_span must be non-empty")
        polarity = proposal.get("polarity", "unknown")
        from memory_kernel.slot_contract import POLARITIES

        if polarity not in POLARITIES:
            raise ValueError(f"proposal.polarity must be one of {POLARITIES}, got {polarity!r}")
        quote_kind = proposal.get("quote_kind", "verbatim")
        from .verify import QUOTE_KINDS

        if quote_kind not in QUOTE_KINDS:
            raise ValueError(f"proposal.quote_kind must be one of {QUOTE_KINDS}, got {quote_kind!r}")
        ttl_days = proposal.get("ttl_days")
        pii = bool(proposal.get("pii", False))
        if ttl_days is not None:
            if not isinstance(ttl_days, (int, float)) or isinstance(ttl_days, bool) or ttl_days < 0:
                raise ValueError(f"proposal.ttl_days must be a non-negative number, got {ttl_days!r}")
            ttl_days = float(ttl_days)
        elif pii:
            ttl_days = self._ttl_days
        normalized = {
            "slot_id": proposal.get("slot_id"),
            "l0_id": l0_id,
            "attribute": attribute,
            "value_quote": value_quote,
            "value_span": value_span,
            "subject_span": _check_span(proposal["subject_span"], what="proposal.subject_span")
            if proposal.get("subject_span") is not None else value_span,
            "attribute_span": _check_span(proposal["attribute_span"], what="proposal.attribute_span")
            if proposal.get("attribute_span") is not None else value_span,
            "char_span": _check_span(proposal["char_span"], what="proposal.char_span")
            if proposal.get("char_span") is not None else None,
            "polarity": polarity,
            "quote_kind": quote_kind,
            "record_ref": proposal.get("record_ref"),
            "adopted_ref": proposal.get("adopted_ref"),
            "kind": proposal.get("kind", "literal"),
            "extractor_version": str(proposal.get("extractor_version", self._default_extractor_version)),
            "model_id": proposal.get("model_id"),
            "prompt_hash": proposal.get("prompt_hash"),
            "entity_key": str(proposal.get("entity_key", "")),
            "pii": pii,
            "ttl_days": ttl_days,
        }
        for ref_name in ("record_ref", "adopted_ref"):
            ref = normalized[ref_name]
            if ref is not None and not isinstance(ref, Mapping):
                raise ValueError(f"proposal.{ref_name} must be a mapping when given")
        return normalized

    def _build_payload(
        self,
        normalized: Mapping[str, Any],
        record,
        content: str,
        emitted_at: str,
    ) -> tuple[Optional[StateSlot], dict, dict]:
        record_id = str(getattr(record, "id", normalized["l0_id"]))
        l0_hash = str(getattr(record, "content_hash", "")) if record is not None else None
        char_span = normalized.get("char_span") or (0, len(content))
        slot: Optional[StateSlot] = None
        if record is not None and l0_hash:
            try:
                slot = StateSlot(
                    slot_id=str(normalized["slot_id"]),
                    l0_id=record_id,
                    l0_hash=l0_hash,
                    char_span=tuple(char_span),
                    subject_span=tuple(normalized["subject_span"]),
                    attribute=str(normalized["attribute"]),
                    attribute_span=tuple(normalized["attribute_span"]),
                    value_span=tuple(normalized["value_span"]),
                    value_quote=normalize(str(normalized["value_quote"])),
                    polarity=str(normalized["polarity"]),
                    extractor_version=str(normalized["extractor_version"]),
                    model_id=normalized.get("model_id"),
                    prompt_hash=normalized.get("prompt_hash"),
                )
            except ValueError:
                slot = None  # 区间不合法 → 交给 verifier 给 QUOTE_MISMATCH 理由
        ttl_days = normalized.get("ttl_days")
        meta = {
            "entity_key": str(normalized.get("entity_key", "")),
            "attribute": str(normalized["attribute"]),
            "turn_index": int(getattr(record, "turn_index", 0) or 0) if record is not None else 0,
            "source_id": str(getattr(record, "source_id", "")) if record is not None else "",
            "episode_id": str(getattr(record, "episode_id", "")) if record is not None else "",
            "emitted_at": emitted_at,
            "pii": bool(normalized.get("pii", False)),
            "ttl_days": ttl_days,
            "expires_at": iso_after_days(emitted_at, float(ttl_days)) if ttl_days is not None else None,
            "value_norm": normalize(str(normalized["value_quote"])),
            "polarity": str(normalized["polarity"]),
        }
        payload = {
            "proposal": self._proposal_for_storage(normalized),
            "slot": slot.to_dict() if slot is not None else None,
            "meta": meta,
        }
        return slot, payload, meta

    @staticmethod
    def _proposal_for_storage(normalized: Mapping[str, Any]) -> dict:
        stored = dict(normalized)
        for key in ("value_span", "subject_span", "attribute_span", "char_span"):
            if stored.get(key) is not None:
                stored[key] = list(stored[key])
        return stored

    #: 事件 meta 里**禁止出现**的用户原文键（明文只允许在加密载荷里）
    _PLAINTEXT_DENY = frozenset({
        "value_quote", "expected", "actual", "normalized_quote", "text",
        "cue", "adoption_cue", "value_norm",
    })

    @classmethod
    def _sanitise_details(cls, details: Mapping[str, Any]) -> dict:
        """details 里的失败码/哈希/区间可审计；**任何用户原文都不得进明文事件**。"""
        out: dict[str, Any] = {}
        for key, value in (details or {}).items():
            if key in cls._PLAINTEXT_DENY:
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                out[key] = value
            elif isinstance(value, (list, tuple)) and all(isinstance(v, (str, int, float)) for v in value):
                out[key] = list(value)
            elif isinstance(value, Mapping):
                out[key] = {
                    str(k): v for k, v in value.items()
                    if k not in cls._PLAINTEXT_DENY
                    and (isinstance(v, (str, int, float, bool)) or v is None)
                }
        return out

    # ---- 密钥与密文 ----
    def _ensure_dek(self, slot_id: str) -> bytes:
        entry = self._keys.get(slot_id)
        if entry is not None:
            return self._unwrap_dek(slot_id, entry)
        dek = self._rng(32)
        if not isinstance(dek, bytes) or len(dek) != 32:
            raise SlotStoreError("rng must return 32 bytes for slot DEK")
        wrapped = crypto.encrypt(
            self._key_ring.active, dek, aad=b"dek:" + slot_id.encode("utf-8"),
            backend=self._backend, rng=self._rng, warn=False,
        )
        self._keys[slot_id] = {"wrapped": wrapped.to_dict()}
        self._persist_keys()
        return dek

    def _unwrap_dek(self, slot_id: str, entry: Mapping[str, Any]) -> bytes:
        wrapped = entry.get("wrapped")
        if not isinstance(wrapped, Mapping):
            raise SlotStoreError(f"slot {slot_id!r} key entry has no wrapped DEK")
        blob = crypto.SealedBlob.from_dict(wrapped)
        # 按密文自带的 kid 选密钥（双代支持）；kid 不在环里 → fail-closed
        key = self._key_ring.require(blob.kid)
        return crypto.decrypt(key, blob, aad=b"dek:" + slot_id.encode("utf-8"))

    def _seal(self, slot_id: str, dek: bytes, canonical: str) -> crypto.SealedBlob:
        return crypto.encrypt(
            dek, canonical.encode("utf-8"), aad=b"slot:" + slot_id.encode("utf-8"),
            backend=self._backend, rng=self._rng, warn=False,
        )

    def _open(self, slot_id: str, dek: bytes, sealed: Mapping[str, Any]) -> bytes:
        return crypto.decrypt(dek, sealed, aad=b"slot:" + slot_id.encode("utf-8"))

    def _persist_keys(self) -> None:
        manifest = {
            "version": 2,
            "kid": self._key_ring.active_kid,
            "known_kids": list(self._key_ring.kids()),
            "backend": self._backend,
            "slots": self._keys,
        }
        if not self.is_local_tenant:
            # 租户命名空间标记（local 输出与旧版逐字节一致）
            manifest["tenant"] = self._tenant_id
        if not self.is_default_layout:
            # 命名空间维度（agent-private / shared）；默认旧布局不写
            manifest["namespace"] = self._namespace
            if self._principal_id is not None:
                manifest["principal"] = self._principal_id
        _atomic_write_json(self._keys_path, manifest)

    def _shred_keys(self, slot_id: str) -> bool:
        """丢弃一个槽的 DEK（crypto-shredding）。返回是否真的删掉了密钥。"""
        if slot_id not in self._keys:
            return False
        del self._keys[slot_id]
        self._persist_keys()
        # 内存里的明文指纹也一并丢掉（不让去重索引成为内容残留）
        self._seen_plain.pop(slot_id, None)
        return True

    @staticmethod
    def _get_record(ledger, anchor_id: str):
        from .verify import _get_record

        return _get_record(ledger, anchor_id)

# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：共享命名空间 + 命名空间级 ACL（internal-task-internal-task）。

设计依据：`docs/MULTI-AGENT-MEMORY.md`（§1 身份与写作用域、§2.3 跨 Agent 引用、§6 验收）。
限代理/槽存储层，**不改 core**；ACL 只在存储入口 fail-closed，永不被 enforce/emit 感知。

模型
────
* 命名空间 = `(tenant_id, namespace)` 组合键；`namespace_key = f"{tenant}:{namespace}"`。
* **private**（默认，按 agent）：每个 agent 的私有槽；默认布局（principal 未指定）与引入
  本能力前**逐字节一致**（旧数据/旧租户行为零变化）。
* **shared**（显式 opt-in）：必须先在租户级 ACL 注册表里 `create_shared()`（owner 创建），
  其他人由 owner 显式 `grant(read/write)` 才能访问；**没有 ACL 配置时共享不可用（fail-closed）**。
* 写入事件记录 `writer_principal`（提交入账的 agent）；共享读路径额外返回来源 writer + trust
  （供上层跨 Agent 引用门使用，对应 MAR-1/2 的 soft/hard 判定输入）。

落盘布局（`tenant_base` = local 为 state slots 根，非 local 为 `<root>/tenants/<id>/`）
────────────────────────────────────────────────────────────────────────────
```
<tenant_base>/                         private（默认 legacy 布局；principal=None）
<tenant_base>/agents/<principal>/      private（按 agent；显式 principal）
<tenant_base>/shared/<shared_id>/      shared（owner 创建 + ACL 显式授权）
<tenant_base>/shared_acl.jsonl         ACL 只追加事件流（create/grant/revoke）
<tenant_base>/security_audit.jsonl     租户级安全审计（ACL 变更/越权拒绝都留痕）
```

红线
────
1. 跨租户一律拒绝（tenant 路径边界由现有 `tenant.py` 保证）；本模块不提供跨租户路径。
2. 越权未授权读写 → `NamespaceAccessDenied` + 审计（**零数据副作用**：不写槽、不读明文）。
3. 删除（`forget`/`shred`/`sweep`）在 shared 里**只有 owner** 可做；被授权 writer 不能删。
4. 本模块只做**确定性 ACL/事件**，不调用模型、不读时钟（时点由调用方传入）。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .security import AuditLog, SECURITY_AUDIT_FILE

__all__ = [
    "ACL_FILE",
    "AGENTS_DIR",
    "DEFAULT_NAMESPACE",
    "NamespaceAccessDenied",
    "NamespaceContext",
    "NamespaceError",
    "SharedAclRegistry",
    "SharedNamespaceNotConfigured",
    "SharedSlotView",
    "SHARED_DIR",
    "parse_namespace",
    "namespace_key",
    "namespace_storage_root",
    "resolve_namespace",
    "validate_principal_id",
    "validate_shared_id",
]

#: 私有命名空间（默认）
DEFAULT_NAMESPACE = "private"
#: 共享命名空间前缀
SHARED_PREFIX = "shared:"
#: 租户级 ACL 事件文件
ACL_FILE = "shared_acl.jsonl"
#: 目录名
AGENTS_DIR = "agents"
SHARED_DIR = "shared"

_ACL_EVENT_KINDS = ("create", "grant", "revoke")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class NamespaceError(Exception):
    """命名空间/ACL 的基类错误（显式失败）。"""


class SharedNamespaceNotConfigured(NamespaceError):
    """共享命名空间不存在或 ACL 未配置（fail-closed：共享默认不可用）。"""


class NamespaceAccessDenied(NamespaceError):
    """未授权的命名空间读写/删除（ACL 拒绝；调用方已写审计）。"""

    def __init__(self, op: str, *, tenant_id: str, namespace: str,
                 principal_id: Optional[str]) -> None:
        super().__init__(
            f"namespace access denied: op={op!r} tenant={tenant_id!r} "
            f"namespace={namespace!r} principal={principal_id!r}"
        )
        self.op = op
        self.tenant_id = tenant_id
        self.namespace = namespace
        self.principal_id = principal_id


def validate_principal_id(value: Optional[str]) -> Optional[str]:
    """principal id：`None` = 旧默认（无 agent 维度）；给定则必须合法（无路径分隔符）。"""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"principal_id must be a non-empty str or None, got {value!r}")
    if value != value.strip():
        raise ValueError(f"principal_id must not have surrounding whitespace, got {value!r}")
    if not _ID_RE.match(value):
        raise ValueError(
            "principal_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}, "
            f"got {value!r}"
        )
    return value


def validate_shared_id(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("shared_id must be a non-empty str")
    if not _ID_RE.match(value):
        raise ValueError(
            "shared_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}, "
            f"got {value!r}"
        )
    return value


def parse_namespace(value: Optional[str]) -> tuple[str, Optional[str]]:
    """解析命名空间：`None`/`private` → ("private", None)；`shared:<id>` → ("shared", id)。

    非法值（含空 shared 名、路径分隔符、未知前缀）→ ValueError（fail-closed，不猜）。
    """
    if value is None:
        return DEFAULT_NAMESPACE, None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"namespace must be a non-empty str, got {value!r}")
    raw = value.strip()
    if raw == DEFAULT_NAMESPACE:
        return DEFAULT_NAMESPACE, None
    if raw.startswith(SHARED_PREFIX):
        return "shared", validate_shared_id(raw[len(SHARED_PREFIX):])
    if raw.startswith("agent:"):
        raise ValueError(
            "agent namespaces are derived from principal_id; pass namespace='private' "
            "plus principal_id instead of 'agent:<id>'"
        )
    raise ValueError(
        f"unknown namespace {value!r}; expected 'private' or 'shared:<shared_id>'"
    )


def namespace_key(tenant_id: str, namespace: str) -> str:
    """命名空间组合键：`<tenant>:<private|shared:id>`（审计/日志/槽 id 前缀用）。"""
    kind, shared_id = parse_namespace(namespace)
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("tenant_id must be a non-empty str")
    suffix = DEFAULT_NAMESPACE if kind == DEFAULT_NAMESPACE else f"{SHARED_PREFIX}{shared_id}"
    return f"{tenant_id}:{suffix}"


def namespace_storage_root(
    tenant_base: os.PathLike | str,
    *,
    principal_id: Optional[str] = None,
    namespace: Optional[str] = None,
) -> Path:
    """命名空间落盘根：默认 private=tenant_base（旧布局）；agent-private/shared 用子目录。"""
    base = Path(tenant_base)
    kind, shared_id = parse_namespace(namespace)
    principal = validate_principal_id(principal_id)
    if kind == "shared":
        return base / SHARED_DIR / str(shared_id)
    if principal is None:
        return base
    return base / AGENTS_DIR / principal


@dataclass(frozen=True)
class NamespaceContext:
    """一个已解析的命名空间上下文（store 绑定用）。"""

    tenant_id: str
    namespace: str                     # "private" | "shared:<id>"
    principal_id: Optional[str] = None

    @property
    def kind(self) -> str:
        return parse_namespace(self.namespace)[0]

    @property
    def shared_id(self) -> Optional[str]:
        return parse_namespace(self.namespace)[1]

    @property
    def key(self) -> str:
        return namespace_key(self.tenant_id, self.namespace)

    @property
    def is_default_private(self) -> bool:
        """是否旧默认布局（principal 未指定 + private）——决定事件行是否加新字段。"""
        return self.kind == "private" and self.principal_id is None

    def event_marker(self) -> Optional[str]:
        """事件行 `namespace` 标记：默认旧布局返回 None（逐字节零变化）。"""
        if self.is_default_private:
            return None
        return self.namespace


@dataclass(frozen=True)
class SharedSlotView:
    """共享命名空间的读结果：载荷 + 来源 writer + trust（供上层引用门使用）。"""

    slot_id: str
    tenant_id: str
    namespace: str
    writer_principal: Optional[str]
    trust: str                       # "owner" | "delegated_writer" | "unknown"
    payload: Mapping[str, Any] = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "tenant_id": self.tenant_id,
            "namespace": self.namespace,
            "writer_principal": self.writer_principal,
            "trust": self.trust,
            # 载荷单独放（调用方按需读取；这里不隐藏数据，ACL 已在读取入口校验）
            "payload": dict(self.payload),
        }


class SharedAclRegistry:
    """租户级共享命名空间 ACL（append-only JSONL + 内存 replay；确定性、无模型）。

    ACL 事件（`shared_acl.jsonl`，每行一个）：
      * `{"event":"create","shared_id","owner","tenant","at"}`
      * `{"event":"grant","shared_id","principal","read":bool,"write":bool,"by","at"}`
      * `{"event":"revoke","shared_id","principal","by","at"}`
    所有变更同时写租户级安全审计（`security_audit.jsonl`：`shared_namespace_*`），
    越权拒绝写 `namespace_access_denied`。审计只含 id/操作/时点，零明文。
    """

    def __init__(self, tenant_base: os.PathLike | str, *, tenant_id: str) -> None:
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("tenant_id must be a non-empty str")
        self._base = Path(tenant_base)
        self._tenant_id = tenant_id
        self._path = self._base / ACL_FILE
        self._audit = AuditLog(self._base / SECURITY_AUDIT_FILE)
        self._namespaces: dict[str, dict[str, Any]] = {}
        self._load()

    # ------------------------------------------------------------------ 属性
    @property
    def path(self) -> Path:
        return self._path

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    def exists(self, shared_id: str) -> bool:
        return shared_id in self._namespaces

    def describe(self, shared_id: str) -> Optional[dict]:
        state = self._namespaces.get(shared_id)
        if state is None:
            return None
        return {
            "shared_id": shared_id,
            "owner": state["owner"],
            "created_at": state.get("created_at"),
            "members": {
                principal: {"read": bool(grant.get("read")), "write": bool(grant.get("write"))}
                for principal, grant in sorted(state["members"].items())
            },
        }

    def namespaces(self) -> tuple[str, ...]:
        return tuple(sorted(self._namespaces))

    def reload(self) -> "SharedAclRegistry":
        """重新从 append-only ACL 文件 replay（撤销/授权跨进程立即生效，fail-closed）。"""
        with_audit = self._audit
        self._namespaces = {}
        self._audit = with_audit
        self._load()
        return self

    def require_latest(
        self,
        shared_id: str,
        principal_id: Optional[str],
        *,
        op: str,
        at: str,
        write: bool = False,
        owner_only: bool = False,
    ) -> None:
        """先 reload ACL 再判定：多实例/多进程授权变更立即生效（不依赖内存快照）。"""
        self.reload().require(
            shared_id, principal_id, op=op, at=at, write=write, owner_only=owner_only,
        )

    # ------------------------------------------------------------------ 变更
    def create_shared(self, shared_id: str, *, owner: str, at: str) -> dict:
        """创建共享命名空间（owner 唯一）；已存在/非法 id → 显式失败。"""
        sid = validate_shared_id(shared_id)
        principal = validate_principal_id(owner)
        if principal is None:
            raise ValueError("shared namespace owner must be an explicit principal_id")
        self._require_ts(at)
        if sid in self._namespaces:
            raise NamespaceError(f"shared namespace {sid!r} already exists")
        entry = {
            "event": "create", "shared_id": sid, "owner": principal,
            "tenant": self._tenant_id, "at": at,
        }
        self._append(entry)
        self._namespaces[sid] = {
            "owner": principal, "created_at": at, "members": {},
            "events": [entry],
        }
        self._audit.append("shared_namespace_created", at=at, detail={
            "shared_id": sid, "owner": principal, "tenant": self._tenant_id,
            "namespace": f"shared:{sid}",
        })
        return entry

    def grant(
        self,
        shared_id: str,
        principal_id: str,
        *,
        by: str,
        at: str,
        can_read: bool = True,
        can_write: bool = False,
    ) -> dict:
        """owner 授权其他 agent 读/写（非 owner 调用 → `NamespaceAccessDenied` + 审计）。"""
        sid = validate_shared_id(shared_id)
        principal = validate_principal_id(principal_id)
        actor = validate_principal_id(by)
        if principal is None or actor is None:
            raise ValueError("grant needs explicit principal_id and by")
        self._require_ts(at)
        state = self._require_shared(sid)
        if actor != state["owner"]:
            self._deny_audit("grant", sid, actor, at)
            raise NamespaceAccessDenied(
                "grant", tenant_id=self._tenant_id, namespace=f"shared:{sid}",
                principal_id=actor,
            )
        if principal == state["owner"]:
            raise NamespaceError("owner already has full access; no grant needed")
        if not bool(can_read) and not bool(can_write):
            raise ValueError("grant must allow at least read or write")
        if bool(can_write):
            can_read = True  # 写隐含读
        entry = {
            "event": "grant", "shared_id": sid, "principal": principal,
            "read": bool(can_read), "write": bool(can_write),
            "by": actor, "tenant": self._tenant_id, "at": at,
        }
        self._append(entry)
        state["members"][principal] = {
            "read": bool(can_read), "write": bool(can_write), "by": actor, "at": at,
        }
        state["events"].append(entry)
        self._audit.append("shared_namespace_granted", at=at, detail={
            "shared_id": sid, "principal": principal, "read": bool(can_read),
            "write": bool(can_write), "by": actor, "tenant": self._tenant_id,
        })
        return entry

    def revoke(self, shared_id: str, principal_id: str, *, by: str, at: str) -> dict:
        """owner 撤销授权（撤销后访问立即被拒；历史事件保留）。"""
        sid = validate_shared_id(shared_id)
        principal = validate_principal_id(principal_id)
        actor = validate_principal_id(by)
        self._require_ts(at)
        state = self._require_shared(sid)
        if actor != state["owner"]:
            self._deny_audit("revoke", sid, actor, at)
            raise NamespaceAccessDenied(
                "revoke", tenant_id=self._tenant_id, namespace=f"shared:{sid}",
                principal_id=actor,
            )
        entry = {
            "event": "revoke", "shared_id": sid, "principal": principal,
            "by": actor, "tenant": self._tenant_id, "at": at,
        }
        self._append(entry)
        state["members"].pop(principal or "", None)
        state["events"].append(entry)
        self._audit.append("shared_namespace_revoked", at=at, detail={
            "shared_id": sid, "principal": principal, "by": actor,
            "tenant": self._tenant_id,
        })
        return entry

    # ------------------------------------------------------------------ 判定
    def check(self, shared_id: str, principal_id: Optional[str], *, write: bool = False) -> bool:
        """ACL 判定：owner 全权；member 需 read（读）或 write（写）；其余拒绝。"""
        sid = validate_shared_id(shared_id)
        principal = validate_principal_id(principal_id)
        state = self._namespaces.get(sid)
        if state is None:  # 不存在 → fail-closed（共享默认不可用）
            return False
        if principal is None:
            return False
        if principal == state["owner"]:
            return True
        grant = state["members"].get(principal)
        if grant is None:
            return False
        if write:
            return bool(grant.get("write"))
        return bool(grant.get("read") or grant.get("write"))

    def require(
        self,
        shared_id: str,
        principal_id: Optional[str],
        *,
        op: str,
        at: str,
        write: bool = False,
        owner_only: bool = False,
    ) -> None:
        """ACL 门：不通过 → 写审计 `namespace_access_denied` + 抛 `NamespaceAccessDenied`。

        审计写在租户级 `security_audit.jsonl`（拒绝不产生任何数据副作用）。
        """
        sid = validate_shared_id(shared_id)
        principal = validate_principal_id(principal_id)
        state = self._namespaces.get(sid)
        if state is None:
            self._audit.append("namespace_access_denied", at=at, detail={
                "op": op, "shared_id": sid, "principal": principal,
                "tenant": self._tenant_id, "reason": "shared_namespace_missing",
            })
            raise SharedNamespaceNotConfigured(
                f"shared namespace {sid!r} does not exist under tenant {self._tenant_id!r} "
                "(create it via SharedAclRegistry.create_shared; fail-closed)"
            )
        allowed = self.check(sid, principal, write=write)
        if owner_only:
            allowed = allowed and principal == state["owner"]
        if not allowed:
            self._deny_audit(op, sid, principal, at)
            raise NamespaceAccessDenied(
                op, tenant_id=self._tenant_id, namespace=f"shared:{sid}",
                principal_id=principal,
            )

    # ------------------------------------------------------------------ 内部
    def _deny_audit(self, op: str, shared_id: str,
                    principal: Optional[str], at: str) -> None:
        self._audit.append("namespace_access_denied", at=at, detail={
            "op": op, "shared_id": shared_id, "principal": principal,
            "tenant": self._tenant_id,
        })

    def _require_shared(self, shared_id: str) -> dict:
        state = self._namespaces.get(shared_id)
        if state is None:
            raise SharedNamespaceNotConfigured(
                f"shared namespace {shared_id!r} does not exist "
                "(create it first; fail-closed)"
            )
        return state

    @staticmethod
    def _require_ts(at: str) -> None:
        if not isinstance(at, str) or not at:
            raise ValueError("ACL changes need an explicit timestamp")

    def _append(self, entry: Mapping[str, Any]) -> None:
        if entry.get("event") not in _ACL_EVENT_KINDS:
            raise NamespaceError(f"unknown ACL event {entry.get('event')!r}")
        self._base.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with self._path.open("ab") as fh:
            fh.write(line + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open("rb") as fh:
            for idx, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise NamespaceError(f"shared ACL log line {idx} is corrupt: {exc}") from exc
                self._replay(entry, idx)

    def _replay(self, entry: Mapping[str, Any], idx: int) -> None:
        kind = entry.get("event")
        sid = entry.get("shared_id")
        if kind not in _ACL_EVENT_KINDS or not isinstance(sid, str) or not sid:
            raise NamespaceError(f"shared ACL log line {idx} is invalid: {dict(entry)!r}")
        if kind == "create":
            owner = entry.get("owner")
            if not isinstance(owner, str) or not owner:
                raise NamespaceError(f"shared ACL line {idx}: create without owner")
            self._namespaces.setdefault(sid, {
                "owner": owner, "created_at": entry.get("at"), "members": {}, "events": [],
            })
        else:
            state = self._namespaces.get(sid)
            if state is None:
                raise NamespaceError(
                    f"shared ACL line {idx}: {kind} before create for {sid!r}"
                )
            principal = entry.get("principal")
            if not isinstance(principal, str) or not principal:
                raise NamespaceError(f"shared ACL line {idx}: {kind} without principal")
            if kind == "grant":
                state["members"][principal] = {
                    "read": bool(entry.get("read")),
                    "write": bool(entry.get("write")),
                    "by": entry.get("by"),
                    "at": entry.get("at"),
                }
            else:
                state["members"].pop(principal, None)
        self._namespaces[sid]["events"].append(dict(entry))


def resolve_namespace(
    tenant_base: os.PathLike | str,
    *,
    tenant_id: str,
    principal_id: Optional[str] = None,
    namespace: Optional[str] = "private",
) -> tuple[Path, Optional[str]]:
    """解析落盘目录 + 事件行 marker；shared 不存在 → `SharedNamespaceNotConfigured`。"""
    kind, shared_id = parse_namespace(namespace)
    base = namespace_storage_root(
        tenant_base, principal_id=principal_id, namespace=namespace,
    )
    if kind == "shared":
        registry = SharedAclRegistry(tenant_base, tenant_id=tenant_id)
        if not registry.exists(str(shared_id)):
            raise SharedNamespaceNotConfigured(
                f"shared namespace {shared_id!r} does not exist under tenant {tenant_id!r} "
                "(fail-closed)"
            )
        return base, f"{SHARED_PREFIX}{shared_id}"
    if principal_id is None:
        return base, None  # 默认旧布局：不加 marker（逐字节零变化）
    return base, DEFAULT_NAMESPACE

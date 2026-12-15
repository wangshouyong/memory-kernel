# SPDX-License-Identifier: Apache-2.0
"""保留/遗忘引擎：TTL 到期 → append-only `expire` 事件 → 槽 sweep + forget 级联。

**本引擎不持有、不删除 L0**：L0 账本只追加（公理 1），L0 物理删除权属 SPEC §2.5.3 / U14，
**未裁决、未实现**。本引擎只做三件事：
1. 依据策略计算「哪些 (l0_id, attribute) 到期」；
2. 写 append-only 审计事件（哈希链，零明文）；
3. 通过 `SlotStorePort` 触发槽级联动（invalidated + crypto-shred）与访问层遗忘标记。

所有时间由调用方注入（`now`/`at`），引擎不读时钟 → 同输入同输出。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .adapter import ReceiptView, SlotStorePort
from .policy import RetentionRuleSet, _fmt_ts, _parse_ts

EVENT_KINDS = ("expire", "expire_applied", "forget_marker", "forget_applied", "sweep")

#: L0 物理删除状态（对外能力边界，不得改写为"已删除"）
L0_DELETION_STATUS = "not_implemented (U14 open)"

#: 审计事件中禁止出现的键（防把原文写进日志）
_FORBIDDEN_KEYS = {"content", "text", "quote", "raw", "payload_plain"}

EVENTS_FILE = "retention_events.jsonl"


class RetentionError(Exception):
    pass


class RetentionChainBroken(RetentionError):
    pass


def _canonical(obj: Mapping[str, Any]) -> str:
    return json.dumps(dict(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_event(event: Mapping[str, Any]) -> str:
    body = {k: v for k, v in event.items() if k != "event_hash"}
    return _canonical(body)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_no_plaintext(obj: Any, where: str) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in _FORBIDDEN_KEYS:
                raise RetentionError(f"forbidden audit key {k!r} in {where}")
            _check_no_plaintext(v, where)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_no_plaintext(v, where)


def expiry_key(policy_version: str, tenant: Optional[str], l0_id: str,
               attribute: str, expires_at: str) -> str:
    return _sha256(f"expire|{policy_version}|{tenant or ''}|{l0_id}|{attribute}|{expires_at}")


@dataclass(frozen=True)
class ExpiryCandidate:
    expiry_key: str
    l0_id: str
    tenant: Optional[str]
    source: Optional[str]
    attribute: str
    ttl_days: Optional[float]
    emitted_at: str
    expires_at: str
    status: str  # due | not_yet | already_expired | applied | forgotten

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class RetentionEngine:
    """单机、确定性、append-only 审计的保留/遗忘引擎。"""

    def __init__(self, state_dir: os.PathLike | str, *,
                 policy: RetentionRuleSet,
                 slotstore: Optional[SlotStorePort] = None,
                 tenant_id: Optional[str] = None) -> None:
        if not isinstance(policy, RetentionRuleSet):
            raise RetentionError("policy must be a RetentionRuleSet")
        if tenant_id is not None and not (isinstance(tenant_id, str) and tenant_id.strip()):
            raise RetentionError(f"tenant_id must be non-empty str or None, got {tenant_id!r}")
        self._dir = Path(state_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / EVENTS_FILE
        self._policy = policy
        self._slotstore = slotstore
        self._tenant_id = tenant_id
        self._events: list[dict] = []
        self._by_expiry_key: dict[str, dict] = {}
        self._applied_keys: set[str] = set()
        self._expired_l0: dict[str, int] = {}
        self._forgotten: dict[str, dict] = {}
        self._forget_applied: dict[str, dict] = {}
        self._sweeps: list[dict] = []
        self._load()

    # ---------------------------------------------------------------- 读取 --
    @property
    def policy(self) -> RetentionRuleSet:
        return self._policy

    @property
    def state_dir(self) -> Path:
        return self._dir

    def events(self) -> tuple[dict, ...]:
        return tuple(self._events)

    def is_forgotten(self, l0_id: str) -> bool:
        return l0_id in self._forgotten

    def forgotten_l0_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._forgotten))

    def access_check(self, l0_id: str) -> dict:
        """访问层遗忘标记查询（**不是** L0 删除；L0 仍在账本里）。"""
        forgotten = self.is_forgotten(l0_id)
        return {"l0_id": l0_id, "forgotten": forgotten,
                "action": "deny" if forgotten else "allow",
                "l0_deleted": False,
                "l0_deletion_status": L0_DELETION_STATUS}

    # ---------------------------------------------------------------- 计划 --
    def _meta(self, row: Mapping[str, Any], attribute: str) -> dict:
        return {"tenant": row.get("tenant", self._tenant_id),
                "source": row.get("source"), "attribute": attribute}

    def plan_expiry(self, rows: Iterable[Mapping[str, Any]], *, now: str) -> dict:
        """计算候选到期项（不写事件、不触发槽）。"""
        _parse_ts(now)  # fail fast
        candidates: list[ExpiryCandidate] = []
        skipped_no_ttl = 0
        for row in rows:
            l0_id = str(row.get("l0_id") or "")
            emitted_at = row.get("emitted_at")
            if not l0_id or not emitted_at:
                raise RetentionError(f"row missing l0_id/emitted_at: {row!r}")
            attrs = row.get("attributes") or []
            if not isinstance(attrs, (list, tuple)) or not attrs:
                raise RetentionError(f"row {l0_id!r} needs non-empty attributes list")
            for attribute in sorted({str(a) for a in attrs}):
                meta = self._meta(row, attribute)
                ttl = self._policy.ttl_days(meta)
                if ttl is None:
                    skipped_no_ttl += 1
                    continue
                expires_at = self._policy.expires_at(meta, str(emitted_at))
                key = expiry_key(self._policy.policy_version, str(meta.get("tenant") or ""),
                                 l0_id, attribute, str(expires_at))
                if l0_id in self._forgotten:
                    status = "forgotten"
                elif key in self._applied_keys:
                    status = "applied"
                elif key in self._by_expiry_key:
                    status = "already_expired"
                elif _parse_ts(str(expires_at)) <= _parse_ts(now):
                    status = "due"
                else:
                    status = "not_yet"
                candidates.append(ExpiryCandidate(
                    expiry_key=key, l0_id=l0_id, tenant=meta.get("tenant"),
                    source=meta.get("source"), attribute=attribute, ttl_days=ttl,
                    emitted_at=str(emitted_at), expires_at=str(expires_at), status=status))
        candidates.sort(key=lambda c: (c.l0_id, c.attribute))
        summary: dict[str, int] = {}
        for c in candidates:
            summary[c.status] = summary.get(c.status, 0) + 1
        return {"now": now, "policy_version": self._policy.policy_version,
                "tenant_id": self._tenant_id, "summary": summary,
                "skipped_no_ttl": skipped_no_ttl,
                "candidates": [c.to_dict() for c in candidates]}

    def plan_forget(self, l0_id: str, *, at: str) -> dict:
        """给出 forget 级联计划（不写事件）：槽动作 + 审计动作 + L0 动作边界。"""
        _parse_ts(at)
        if not isinstance(l0_id, str) or not l0_id:
            raise RetentionError("l0_id must be non-empty str")
        slot_ids = tuple(self._slotstore.slot_ids_for_l0(l0_id)) if self._slotstore else ()
        return {
            "l0_id": l0_id,
            "at": at,
            "already_forgotten": self.is_forgotten(l0_id),
            "slot_ids": list(slot_ids),
            "slot_actions": [{"slot_id": s, "action": "invalidated+shred"} for s in slot_ids],
            "audit_actions": ["append:forget_marker", "append:forget_applied(receipt)"],
            "l0_action": "mark_forgotten_only",
            "l0_deleted": False,
            "l0_deletion_status": L0_DELETION_STATUS,
            "note": "L0 物理删除未实现（U14 未裁决）；本计划不删除 L0 账本任何记录",
        }

    # ---------------------------------------------------------------- 执行 --
    def _append(self, *, kind: str, at: str, l0_id: Optional[str] = None,
                attribute: Optional[str] = None, detail: Optional[Mapping[str, Any]] = None,
                source: Optional[str] = None, ttl_days: Optional[float] = None,
                emitted_at: Optional[str] = None, expires_at: Optional[str] = None,
                reason: Optional[str] = None) -> dict:
        if kind not in EVENT_KINDS:
            raise RetentionError(f"unknown event kind {kind!r}")
        detail = dict(detail or {})
        _check_no_plaintext(detail, f"event {kind}")
        prev = self._events[-1]["event_hash"] if self._events else "0" * 64
        event = {
            "seq": len(self._events),
            "kind": kind,
            "at": at,
            "policy_version": self._policy.policy_version,
            "tenant_id": self._tenant_id,
            "l0_id": l0_id,
            "source": source,
            "attribute": attribute,
            "ttl_days": ttl_days,
            "emitted_at": emitted_at,
            "expires_at": expires_at,
            "reason": reason,
            "detail": detail,
            "prev_event_hash": prev,
        }
        event["event_hash"] = _sha256(canonical_event(event))
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        self._events.append(event)
        self._index(event)
        return event

    def _index(self, event: Mapping[str, Any]) -> None:
        kind = event["kind"]
        detail = event.get("detail") or {}
        if kind == "expire":
            self._by_expiry_key[str(detail.get("expiry_key"))] = dict(event)
            self._expired_l0[event["l0_id"]] = self._expired_l0.get(event["l0_id"], 0) + 1
        elif kind == "expire_applied":
            for key in detail.get("expiry_keys") or ():
                self._applied_keys.add(str(key))
        elif kind == "forget_marker":
            self._forgotten[str(event["l0_id"])] = dict(event)
        elif kind == "forget_applied":
            self._forget_applied[str(event["l0_id"])] = dict(event)
        elif kind == "sweep":
            self._sweeps.append(dict(event))

    def _load(self) -> None:
        if not self._path.exists():
            return
        prev = "0" * 64
        for line_no, line in enumerate(self._path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RetentionChainBroken(f"line {line_no}: invalid json: {exc}") from exc
            if event.get("seq") != len(self._events):
                raise RetentionChainBroken(f"line {line_no}: seq mismatch")
            if event.get("prev_event_hash") != prev:
                raise RetentionChainBroken(f"line {line_no}: prev hash mismatch")
            if event.get("event_hash") != _sha256(canonical_event(event)):
                raise RetentionChainBroken(f"line {line_no}: event hash mismatch")
            if event.get("kind") not in EVENT_KINDS:
                raise RetentionChainBroken(f"line {line_no}: unknown kind {event.get('kind')!r}")
            _check_no_plaintext(event.get("detail") or {}, f"line {line_no}")
            prev = event["event_hash"]
            self._events.append(event)
            self._index(event)

    def verify_chain(self) -> dict:
        prev = "0" * 64
        for i, event in enumerate(self._events):
            if event.get("seq") != i or event.get("prev_event_hash") != prev \
                    or event.get("event_hash") != _sha256(canonical_event(event)):
                return {"ok": False, "n": len(self._events), "failed_at": i}
            prev = event["event_hash"]
        return {"ok": True, "n": len(self._events), "head": prev}

    def _require_slotstore(self) -> SlotStorePort:
        if self._slotstore is None:
            raise RetentionError("this operation requires a SlotStorePort adapter "
                                 "(expiry/forget must cascade to slots, not just audit)")
        return self._slotstore

    def run_expiry(self, rows: Iterable[Mapping[str, Any]], *, now: str) -> dict:
        """执行到期：写 expire 事件 → 槽 sweep(now) → 每个到期 L0 forget 级联 → 写 audit。"""
        slotstore = self._require_slotstore()
        plan = self.plan_expiry(rows, now=now)
        due = [c for c in plan["candidates"] if c["status"] == "due"]
        for cand in due:
            self._append(
                kind="expire", at=now, l0_id=cand["l0_id"], attribute=cand["attribute"],
                source=cand["source"], ttl_days=cand["ttl_days"],
                emitted_at=cand["emitted_at"], expires_at=cand["expires_at"],
                detail={"expiry_key": cand["expiry_key"]})
        by_l0: dict[str, list[dict]] = {}
        for cand in due:
            by_l0.setdefault(cand["l0_id"], []).append(cand)
        swept = tuple(slotstore.sweep(now))
        if swept:
            self._append(kind="sweep", at=now, detail={"expired_slot_ids": list(swept)})
        applied: list[str] = []
        receipts: dict[str, dict] = {}
        for l0_id in sorted(by_l0):
            receipt = slotstore.forget(l0_id, at=now, reason="retention_expired")
            keys = [c["expiry_key"] for c in by_l0[l0_id]]
            audit = receipt.to_audit()
            self._append(kind="expire_applied", at=now, l0_id=l0_id,
                         detail={**audit, "expiry_keys": keys})
            applied.append(l0_id)
            receipts[l0_id] = audit
        return {"now": now, "plan_summary": plan["summary"],
                "expire_events": len(due), "applied_l0s": applied,
                "swept_slots": list(swept), "receipts": receipts,
                "l0_deleted": False, "l0_deletion_status": L0_DELETION_STATUS}

    def forget(self, l0_id: str, *, at: str, reason: str = "user_request") -> dict:
        """遗忘联动：访问层标记 + 槽级联（invalidated+shred）+ 审计凭证。幂等。"""
        slotstore = self._require_slotstore()
        plan = self.plan_forget(l0_id, at=at)
        if plan["already_forgotten"]:
            receipt = slotstore.forget(l0_id, at=at, reason=reason)  # 仍确保密钥已丢
            return {"l0_id": l0_id, "at": at, "already_forgotten": True,
                    "plan": plan, "receipt": receipt.to_audit(),
                    "new_events": 0, "l0_deleted": False,
                    "l0_deletion_status": L0_DELETION_STATUS}
        self._append(kind="forget_marker", at=at, l0_id=l0_id, reason=reason,
                     detail={"slot_ids": plan["slot_ids"]})
        receipt = slotstore.forget(l0_id, at=at, reason=reason)
        audit = receipt.to_audit()
        self._append(kind="forget_applied", at=at, l0_id=l0_id, reason=reason, detail=audit)
        return {"l0_id": l0_id, "at": at, "already_forgotten": False,
                "plan": plan, "receipt": audit, "new_events": 2,
                "verified": receipt.verified, "l0_deleted": False,
                "l0_deletion_status": L0_DELETION_STATUS}

    # ---------------------------------------------------------------- 报告 --
    def report(self) -> dict:
        counts: dict[str, int] = {}
        for event in self._events:
            counts[event["kind"]] = counts.get(event["kind"], 0) + 1
        chain = self.verify_chain()
        return {
            "contract_version": "planz-retention-v0.1",
            "policy_version": self._policy.policy_version,
            "tenant_id": self._tenant_id,
            "n_events": len(self._events),
            "counts": dict(sorted(counts.items())),
            "expired_l0s": len(self._expired_l0),
            "applied_expiry_keys": len(self._applied_keys),
            "forgotten_l0s": len(self._forgotten),
            "forget_applied_l0s": len(self._forget_applied),
            "sweeps": len(self._sweeps),
            "chain": chain,
            "l0_deleted": False,
            "l0_deletion_status": L0_DELETION_STATUS,
            "boundary": "L0 物理删除未实现（U14 未裁决）；本引擎只做访问层遗忘标记 + 槽级联动 + 审计",
        }

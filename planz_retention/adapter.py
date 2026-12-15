# SPDX-License-Identifier: Apache-2.0
"""槽存储适配器（`SlotStorePort` 协议 + `planz_slotstore` 实现）。

本包只依赖协议，不 import `planz_slotstore` 的顶层（延迟导入，便于离线测试/替代实现）：
* `forget(l0_id, at, reason)` → 级联失效引用该 L0 的槽 + crypto-shred；返回零明文 receipt；
* `sweep(now)` → 槽级 TTL 清扫（PII slot 的 expires_at）；
* `slot_ids_for_l0(l0_id)` → 级联计划用（只返回槽 id）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

#: 删除/过期 receipt 的固定字段（零明文：id/哈希/计数/结果，不含被删内容）
RECEIPT_FIELDS = ("l0_id", "at", "slot_ids", "invalidated", "shredded", "needle_count",
                  "needle_sha256", "files_scanned", "plaintext_hits", "chain_ok",
                  "chain_head", "verified")


def receipt_digest(receipt: Mapping[str, Any]) -> str:
    """receipt → 稳定 sha256（审计事件里只存这个 + 计数/结论，不存原文）。"""
    canonical = json.dumps({k: receipt.get(k) for k in RECEIPT_FIELDS},
                           ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_receipt(obj: Any) -> Optional[dict]:
    """把 `planz_slotstore.DeletionReceipt` / dict / None 归一成白名单 dict。"""
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        raw = obj.to_dict()
    elif isinstance(obj, Mapping):
        raw = dict(obj)
    else:
        raise TypeError(f"unsupported receipt type: {type(obj)!r}")
    return {k: raw.get(k) for k in RECEIPT_FIELDS}


@dataclass(frozen=True)
class ReceiptView:
    """本包内部使用的删除凭证视图（零明文）。"""

    receipt: Optional[dict]

    @property
    def verified(self) -> bool:
        return bool(self.receipt and self.receipt.get("verified"))

    @property
    def slot_ids(self) -> tuple[str, ...]:
        return tuple(self.receipt.get("slot_ids") or ()) if self.receipt else ()

    @property
    def invalidated(self) -> tuple[str, ...]:
        return tuple(self.receipt.get("invalidated") or ()) if self.receipt else ()

    @property
    def shredded(self) -> tuple[str, ...]:
        return tuple(self.receipt.get("shredded") or ()) if self.receipt else ()

    def to_audit(self) -> dict:
        """写进 append-only 审计事件的摘要（不含任何原文）。"""
        if not self.receipt:
            return {"receipt": None}
        return {
            "receipt_sha256": receipt_digest(self.receipt),
            "verified": bool(self.receipt.get("verified")),
            "slot_count": len(self.receipt.get("slot_ids") or ()),
            "invalidated_count": len(self.receipt.get("invalidated") or ()),
            "shredded_count": len(self.receipt.get("shredded") or ()),
            "plaintext_hits": self.receipt.get("plaintext_hits"),
            "chain_ok": self.receipt.get("chain_ok"),
        }


@runtime_checkable
class SlotStorePort(Protocol):
    """测试可注入 fake；生产用 `SlotStoreAdapter`。"""

    def forget(self, l0_id: str, *, at: str, reason: str) -> ReceiptView: ...

    def sweep(self, now: str) -> tuple[str, ...]: ...

    def slot_ids_for_l0(self, l0_id: str) -> tuple[str, ...]: ...


class SlotStoreAdapter:
    """`planz_slotstore.SlotStore` → `SlotStorePort`（延迟导入，不反向依赖）。"""

    def __init__(self, store: Any, *, tenant_id: Optional[str] = None) -> None:
        self._store = store
        self._tenant_id = tenant_id

    @property
    def store(self) -> Any:
        return self._store

    def forget(self, l0_id: str, *, at: str, reason: str) -> ReceiptView:
        result = self._store.forget(l0_id, emitted_at=at, reason=reason,
                                    tenant_id=self._tenant_id)
        return ReceiptView(normalize_receipt(getattr(result, "receipt", None)))

    def sweep(self, now: str) -> tuple[str, ...]:
        return tuple(self._store.sweep(now, tenant_id=self._tenant_id))

    def slot_ids_for_l0(self, l0_id: str) -> tuple[str, ...]:
        events = self._store.events
        if callable(events):  # 兼容 property / method 两种暴露方式
            events = events()
        seen: list[str] = []
        for event in events:
            if event.l0_id == l0_id and event.slot_id not in seen:
                seen.append(event.slot_id)
        return tuple(seen)

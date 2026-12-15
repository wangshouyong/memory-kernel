# SPDX-License-Identifier: Apache-2.0
"""append-only 决策事件日志（JSONL + hash 链；纯 stdlib）。

纪律：
- **只追加**：没有 update/delete API；打开已有文件只做追加与校验；
- **确定性**：`emitted_at` 由调用方注入；同输入 + 同 emitted_at → 逐字节相同；
- **幂等**：同一决策（同一 event_id）重复写入返回已有事件、不追加第二行；
- **可校验**：每条事件带 `prev_event_hash`，`verify_chain()` 逐条重算，损坏显式报错
  （不静默修补）。链是完整性链，不是签名链/外锚链（与 core 同口径：只能发现误改/局部篡改）。
"""
from __future__ import annotations

import json
import os
from typing import Optional

from .model import (DEDUP_CONTRACT_VERSION, Decision, canonical_bytes,
                    event_hash)


class ChainBroken(Exception):
    """事件链校验失败（哈希/前驱/序号不一致）。"""


class DecisionLog:
    """append-only 决策日志。`path=None` 时纯内存（测试/预演用）。"""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._events: list[dict] = []
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self._events.append(json.loads(line))

    # -- 只读视图 ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self._events)

    def events(self) -> tuple[dict, ...]:
        return tuple(self._events)

    @property
    def head_hash(self) -> str:
        return self._events[-1]["event_hash"] if self._events else ""

    def find(self, event_id: str) -> Optional[dict]:
        for ev in self._events:
            if ev.get("event_id") == event_id:
                return ev
        return None

    # -- 追加（唯一的写入口） ---------------------------------------------
    def append(self, decision: Decision, *, emitted_at: str,
               note: str = "") -> dict:
        """追加一条决策事件；幂等（同 event_id 已存在则直接返回）。"""
        event_id = decision.event_id
        existing = self.find(event_id)
        if existing is not None:
            return dict(existing, idempotent=True)
        prev = self.head_hash
        payload = {
            "schema": "dedup-event-v1",
            "contract_version": DEDUP_CONTRACT_VERSION,
            "seq": len(self._events),
            "event_id": event_id,
            "decision": decision.decision,
            "reason": decision.reason,
            "old_id": decision.old_id,
            "new_id": decision.new_id,
            "key": list(decision.key),
            "evidence": dict(decision.evidence),
            "confidence": decision.confidence,
            "note": note,
            "emitted_at": emitted_at,
            "prev_event_hash": prev,
        }
        payload["event_hash"] = event_hash(payload)
        self._events.append(payload)
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        return dict(payload, idempotent=False)

    def verify_chain(self) -> bool:
        """逐条重算链；失败抛 `ChainBroken`（不返回 False 了事）。"""
        prev = ""
        for idx, ev in enumerate(self._events):
            if ev.get("seq") != idx:
                raise ChainBroken(f"event {idx}: seq mismatch {ev.get('seq')!r}")
            if ev.get("prev_event_hash") != prev:
                raise ChainBroken(f"event {idx}: prev_event_hash mismatch")
            recorded = ev.get("event_hash")
            recomputed = event_hash(ev)
            if recorded != recomputed:
                raise ChainBroken(f"event {idx}: event_hash mismatch")
            prev = recorded
        return True

    def dump(self, path: str) -> None:
        """导出为规范 JSONL（不改内存链；用于审计/对比）。"""
        with open(path, "w", encoding="utf-8") as fh:
            for ev in self._events:
                fh.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")

    def canon_bytes(self) -> bytes:
        """全部事件的规范字节（确定性检查用）。"""
        return canonical_bytes(self._events)


def verify_chain(events: list[dict]) -> bool:
    """独立校验给定事件列表的 hash 链。"""
    prev = ""
    for idx, ev in enumerate(events):
        if ev.get("seq") != idx or ev.get("prev_event_hash") != prev:
            raise ChainBroken(f"event {idx}: sequence/predecessor mismatch")
        if ev.get("event_hash") != event_hash(ev):
            raise ChainBroken(f"event {idx}: event_hash mismatch")
        prev = ev["event_hash"]
    return True

# SPDX-License-Identifier: Apache-2.0
"""注入式对接：L0 记录 / 槽 → Candidate；决策 → 事件日志。

**只读**：本模块不修改传入记录（不碰 L0、不改槽存储）；调用方负责把决策事件消费到自己的审计/审计导出。
duck-typed：不 import memory_kernel，因此对 AnchorRecord/StateSlot 只是"像结构体一样读字段"。
"""
from __future__ import annotations

from typing import Iterable, Optional

from .log import DecisionLog
from .model import Candidate
from .rules import BatchResult

#: AnchorRecord.speaker → 默认 trust（与多 Agent 设计一致：用户原话最高，助手/工具输出保守）
SPEAKER_TRUST = {
    "user": "verified_source",
    "assistant": "agent_claim",
    "tool": "agent_claim",
    "system": "unknown",
    "document": "unknown",
    "external": "unknown",
}


def candidate_from_anchor_record(rec, *, trust: Optional[str] = None,
                                 ts: Optional[float] = None) -> Candidate:
    """L0 记录（AnchorRecord 或同构对象）→ Candidate（只读快照）。

    L0 级去重只有"内容重复"与"同说话人"两个信号 → 事实键用 `(speaker, "")`：
    同说话人的不同内容在 L0 级没有可判事实键，会落到 unresolved（这是刻意的：
    不给 L0 级冲突编造 subject/attribute）。
    """
    speaker = (getattr(rec, "speaker", "") or "").strip().lower()
    rec_id = getattr(rec, "id", None) or getattr(rec, "l0_id", None) or getattr(rec, "slot_id", None)
    if not rec_id:
        raise ValueError("record has no id/l0_id/slot_id")
    speaker_key = speaker or "unknown"
    return Candidate(
        candidate_id=str(rec_id),
        content=str(getattr(rec, "content", "") or ""),
        subject=speaker_key,
        attribute="",
        value_norm=str(getattr(rec, "content", "") or ""),
        trust=trust or SPEAKER_TRUST.get(speaker, "unknown"),
        authority="unknown",
        ts=ts,
        source_id=str(getattr(rec, "source_id", "") or ""),
        episode_id=str(getattr(rec, "episode_id", "") or ""),
        turn_index=getattr(rec, "turn_index", None),
    )


def candidates_from_anchor_records(records: Iterable, *, ts_by_id: Optional[dict] = None,
                                   trust_by_id: Optional[dict] = None) -> list[Candidate]:
    """批量把 L0 记录转成 Candidate（只读；不修改 records）。"""
    out = []
    ts_by_id = ts_by_id or {}
    trust_by_id = trust_by_id or {}
    for rec in records:
        rec_id = getattr(rec, "id", None) or getattr(rec, "l0_id", None)
        out.append(candidate_from_anchor_record(
            rec, trust=trust_by_id.get(rec_id) if rec_id else None,
            ts=ts_by_id.get(rec_id) if rec_id else None))
    return out


def candidate_from_slot(slot, *, subject: str, trust: str = "agent_claim",
                        authority: str = "owner", ts: Optional[float] = None) -> Candidate:
    """槽（StateSlot 或同构对象）→ Candidate。

    `subject` 必须由调用方提供（`StateSlot.subject_span` 是字符区间，不是文本）；
    `value_norm` 用槽的 `value_quote`（逐字校验后的值），事实键 = `(subject, attribute)`。
    """
    slot_id = getattr(slot, "slot_id", None)
    if not slot_id:
        raise ValueError("slot has no slot_id")
    value = str(getattr(slot, "value_norm", None) or getattr(slot, "value_quote", "") or "")
    l0_id = str(getattr(slot, "l0_id", "") or "")
    return Candidate(
        candidate_id=str(slot_id),
        content=value,
        subject=subject,
        attribute=str(getattr(slot, "attribute", "") or ""),
        value_norm=value,
        trust=trust,
        authority=authority,
        ts=ts,
        source_id=l0_id,
        episode_id=str(getattr(slot, "l0_hash", "") or ""),
        turn_index=None,
    )


def candidates_from_slots(slots: Iterable, *, subject_by_slot: dict,
                          trust_by_slot: Optional[dict] = None,
                          authority_by_slot: Optional[dict] = None,
                          ts_by_slot: Optional[dict] = None) -> list[Candidate]:
    """批量把槽转成 Candidate（只读；调用方给 subject/trust/authority/ts 映射）。"""
    trust_by_slot = trust_by_slot or {}
    authority_by_slot = authority_by_slot or {}
    ts_by_slot = ts_by_slot or {}
    out = []
    for slot in slots:
        sid = getattr(slot, "slot_id", None)
        if sid not in subject_by_slot:
            raise KeyError(f"missing subject for slot {sid!r}")
        out.append(candidate_from_slot(
            slot, subject=subject_by_slot[sid],
            trust=trust_by_slot.get(sid, "agent_claim"),
            authority=authority_by_slot.get(sid, "owner"),
            ts=ts_by_slot.get(sid)))
    return out


def emit_events(batch: BatchResult, log: DecisionLog, *, emitted_at: str,
                note: str = "") -> list[dict]:
    """把一批决策按输入顺序写入 append-only 日志（幂等）。返回写入/命中的事件。"""
    return [log.append(d, emitted_at=emitted_at, note=note) for d in batch.decisions]

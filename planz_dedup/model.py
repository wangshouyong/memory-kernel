# SPDX-License-Identifier: Apache-2.0
"""候选/决策数据模型与确定性哈希（纯 stdlib，无 I/O、无时钟、无模型）。

哈希约定镜像 `memory_kernel/canon.py` 的"域分隔 + 长度前缀"思路，但本包**不 import core**
（旁路决策层可独立运行；不改 core 也不需要 core 改动）。
"""
from __future__ import annotations

import hashlib
import struct
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

DEDUP_CONTRACT_VERSION = "planz-dedup-v0.2"

TRUST_RANK = {"unknown": 0, "agent_claim": 1, "verified_source": 2}
AUTHORITY_RANK = {"unknown": 0, "authorized": 1, "owner": 2}
TRUST_LEVELS = tuple(TRUST_RANK)
AUTHORITY_LEVELS = tuple(AUTHORITY_RANK)

DECISIONS = ("keep_new", "keep_old", "merge", "unresolved")

CONFIDENCE_EXACT_DUPLICATE = 1.0
CONFIDENCE_MERGE = 0.9
CONFIDENCE_RULE = 1.0
CONFIDENCE_UNRESOLVED = 0.0

_FRAME_DOMAIN_CONTENT = b"PLANZ/DEDUP/CONTENT/v1"
FRAME_DOMAIN_EVENT = b"PLANZ/DEDUP/EVENT/v1"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _frame(*parts: bytes | str) -> bytes:
    out = bytearray()
    for part in parts:
        b = part.encode("utf-8") if isinstance(part, str) else bytes(part)
        out += struct.pack(">I", len(b))
        out += b
    return bytes(out)


def content_hash(text: str) -> str:
    """内容哈希（NFC 后）；用于"完全重复"判定。"""
    return hashlib.sha256(_frame(_FRAME_DOMAIN_CONTENT, _nfc(text))).hexdigest()


def canonical_bytes(payload: Any) -> bytes:
    import json
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def event_hash(payload: dict) -> str:
    """事件哈希：对除 event_hash 外的规范化载荷做域分隔 sha256。"""
    body = {k: v for k, v in payload.items() if k != "event_hash"}
    return hashlib.sha256(_frame(FRAME_DOMAIN_EVENT, canonical_bytes(body))).hexdigest()


def fact_key(subject: str, attribute: str) -> tuple[str, str]:
    """事实键：同 (subject, attribute) 才可能冲突；NFC + strip，不做语义等价。"""
    return (_nfc(subject).strip(), _nfc(attribute).strip())


@dataclass(frozen=True)
class Candidate:
    """一条候选记录（只读输入）。

    字段语义：
    - `candidate_id`：调用方侧 id（如 L0 record id / slot id），本包不改它；
    - `content`：原始内容（用于"完全重复"判定与内容哈希）；
    - `subject/attribute`：事实键（槽/原子事实层提供；L0 级去重可留空）；
    - `value_norm`：归一值（同键不同 value 才冲突）；
    - `trust`：verified_source > agent_claim > unknown（低 trust 永不覆盖高 trust）；
    - `authority`：owner > authorized > unknown（同 trust 时比写入者权威）；
    - `ts`：调用方注入的时间（秒，≥0）；缺省 None = 时间不可比（→ unresolved）；
    - `writer_principal`：写入方主体（多 Agent 场景如 `agent:A`）；None/"" = 单 Agent/未标注；
    - `agent_claim`：内容是否是 Agent 自述/自产（供引用门 MAR-2 判定；**不参与去重优先级排序**，
      去重仍只看 trust/authority/time，避免把"是谁写的"和"值可不可信"混成一条规则）；
    - `source_id/episode_id/turn_index`：仅用于审计与展示，不参与排序。
    """

    candidate_id: str
    content: str
    subject: str = ""
    attribute: str = ""
    value_norm: str = ""
    trust: str = "unknown"
    authority: str = "unknown"
    ts: Optional[float] = None
    source_id: str = ""
    episode_id: str = ""
    turn_index: Optional[int] = None
    writer_principal: Optional[str] = None
    agent_claim: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty str")
        if not isinstance(self.content, str):
            raise ValueError("content must be a str")
        if self.trust not in TRUST_RANK:
            raise ValueError(f"trust must be one of {TRUST_LEVELS}, got {self.trust!r}")
        if self.authority not in AUTHORITY_RANK:
            raise ValueError(f"authority must be one of {AUTHORITY_LEVELS}, got {self.authority!r}")
        if self.ts is not None:
            if not isinstance(self.ts, (int, float)) or self.ts < 0:
                raise ValueError("ts must be a non-negative number or None")
        if self.writer_principal is not None and (
                not isinstance(self.writer_principal, str) or not self.writer_principal.strip()):
            raise ValueError("writer_principal must be a non-empty str or None")
        if not isinstance(self.agent_claim, bool):
            raise ValueError("agent_claim must be a bool")

    @property
    def content_hash(self) -> str:
        return content_hash(self.content)

    @property
    def key(self) -> tuple[str, str]:
        return fact_key(self.subject, self.attribute)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id, "content_hash": self.content_hash,
            "subject": self.subject, "attribute": self.attribute,
            "value_norm": self.value_norm, "trust": self.trust,
            "authority": self.authority, "ts": self.ts,
            "source_id": self.source_id, "episode_id": self.episode_id,
            "turn_index": self.turn_index,
            "writer_principal": self.writer_principal, "agent_claim": self.agent_claim,
        }


@dataclass(frozen=True)
class Decision:
    """一条成对决策（确定性；`evidence` 全部可 JSON 序列化）。"""

    decision: str
    reason: str
    old_id: str
    new_id: str
    key: tuple[str, str] = ("", "")
    evidence: dict = field(default_factory=dict)
    confidence: float = CONFIDENCE_RULE

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}, got {self.decision!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be within [0, 1]")

    @property
    def is_conflict(self) -> bool:
        """True = 发生了"同事实不同值"的取舍（keep_*/unresolved）。

        `unrelated_fact` 的 keep_new 不是冲突（两条记录各自独立的事实键）。
        """
        if self.reason == "unrelated_fact":
            return False
        return self.decision in ("keep_new", "keep_old", "unresolved")

    @property
    def is_merge(self) -> bool:
        return self.decision == "merge"

    def to_dict(self) -> dict:
        return {
            "decision": self.decision, "reason": self.reason,
            "old_id": self.old_id, "new_id": self.new_id,
            "key": list(self.key), "evidence": dict(self.evidence),
            "confidence": self.confidence,
            "is_conflict": self.is_conflict,
        }

    @property
    def event_id(self) -> str:
        """幂等键：同一对候选 + 同一决策内容 → 同一 event_id。"""
        return event_hash({"schema": "dedup-decision-v1",
                           "decision": self.decision, "reason": self.reason,
                           "old_id": self.old_id, "new_id": self.new_id,
                           "key": list(self.key), "evidence": dict(self.evidence),
                           "confidence": self.confidence})

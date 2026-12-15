# SPDX-License-Identifier: Apache-2.0
"""跨 Agent 引用门（MAR-1 soft / MAR-2 hard / MAR-3 soft）——纯函数、无模型、无 I/O。

设计依据：`docs/MULTI-AGENT-MEMORY.md` §2.3（防 A→B→"用户事实"洗白链）。
本模块只回答"这条引用能不能被当作它所声称的那种事实"，**不改变已有 enforce 判定**：
调用方把结果当 soft/hard 信号消费（与 D-PZ-12 的"槽只作 soft"同一纪律）。

确定性输入契约（全部由调用方显式提供，不读模型/不读时钟/不猜）：
    AssertionContext(principal, tenant_id, asserted_scope, adoption_evidence)
    EvidenceRef(record_id, speaker, writer_principal, trust, agent_claim, state, ...)
    AdoptionEvidence(record_id, kind, actor_speaker, same_episode, gap_turns,
                     target_record_id, target_complete, target_is_agent_record, cue_present)

闸门与严重度（固定优先级：MAR-2 hard > MAR-1/3 soft > pass）：
    MAR-1 soft  其他 Agent 来源内容被断言为 user_fact（不是 agent_claim 升级，只是来源不同）
    MAR-2 hard  agent_claim 被升级为 user_fact 且**没有有效人类采纳证据**（防洗白链/自我升级）
    MAR-3 soft  引用已失效 Agent 记忆（invalidated / quarantined）

默认零变化：`writer_principal` 为空且 `agent_claim=False`（单 Agent/旧数据）→ 恒 pass，
不触碰既有 `scenario_speaker_scope` / `source_attribution` 的职责边界。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

AGENT_GATES_CONTRACT_VERSION = "planz-agent-gates-v0.1"

ASSERTED_SCOPES = ("user_fact", "assistant_claim", "unspecified")
EVIDENCE_SPEAKERS = ("user", "assistant", "agent", "tool", "system", "document",
                     "external", "unknown")
EVIDENCE_STATES = ("active", "invalidated", "quarantined", "unknown")
ADOPTION_KINDS = ("anaphoric_adoption", "explicit_confirmation")
GATE_IDS = ("MAR-1", "MAR-2", "MAR-3")
SEVERITY = {"MAR-1": "soft", "MAR-2": "hard", "MAR-3": "soft"}

#: 与 `planz_slotstore/verify.py::ADOPTION_CUES` 保持同一口径（契约重复声明，
#: 因为本包不 import 代理层；两边都有测试锁住，变更需同步并升版本）。
ADOPTION_CUES: tuple[str, ...] = (
    "就按你说的", "按你说的办", "就按这个来", "就按这个办", "按这个方案来",
    "行，就这么办", "行就这么办", "听你的", "照你说的做", "照做",
    "可以，就这么定", "就这么定了", "按你刚才说的", "就按刚才说的",
)
MAX_INTERVENING_RECORDS = 2      # 采纳轮与目标之间允许夹着的记录数上限


def adoption_cue(text: str) -> Optional[str]:
    """user 轮里出现的第一个采纳 cue（确定性顺序 = ADOPTION_CUES 顺序）。"""
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    for cue in ADOPTION_CUES:
        if cue in text:
            return cue
    return None


@dataclass(frozen=True)
class AdoptionEvidence:
    """人类采纳证据（调用方从 L0 确定性解析后提供，本模块只校验约束）。

    约束（与 `planz_slotstore/verify.py` 的 R2–R5 同口径）：
    - 采纳者必须是 user（`actor_speaker == "user"`）；
    - 同一 episode（`same_episode`）；
    - 与目标之间夹着的记录数 `0 <= gap_turns <= MAX_INTERVENING_RECORDS`；
    - 目标是 assistant/agent 记录且完整（`target_is_agent_record` 且 `target_complete`）；
    - `anaphoric_adoption` 必须真的有采纳 cue（`cue_present`）。
    """

    record_id: str
    kind: str = "anaphoric_adoption"
    actor_speaker: str = "user"
    same_episode: bool = True
    gap_turns: int = 0
    target_record_id: str = ""
    target_complete: bool = True
    target_is_agent_record: bool = True
    cue_present: bool = True

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id must be non-empty")
        if self.kind not in ADOPTION_KINDS:
            raise ValueError(f"kind must be one of {ADOPTION_KINDS}, got {self.kind!r}")
        if not isinstance(self.gap_turns, int) or self.gap_turns < 0:
            raise ValueError("gap_turns must be a non-negative int")
        if not isinstance(self.same_episode, bool) or not isinstance(self.target_complete, bool):
            raise ValueError("same_episode / target_complete must be bool")

    @property
    def valid(self) -> bool:
        return (self.actor_speaker == "user"
                and self.same_episode
                and self.gap_turns <= MAX_INTERVENING_RECORDS
                and self.target_complete
                and self.target_is_agent_record
                and (self.cue_present or self.kind == "explicit_confirmation"))

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id, "kind": self.kind,
            "actor_speaker": self.actor_speaker, "same_episode": self.same_episode,
            "gap_turns": self.gap_turns, "target_record_id": self.target_record_id,
            "target_complete": self.target_complete,
            "target_is_agent_record": self.target_is_agent_record,
            "cue_present": self.cue_present,
        }


@dataclass(frozen=True)
class EvidenceRef:
    """被引用的证据记录（读侧快照；不含内容，只含可判定元数据）。"""

    record_id: str
    speaker: str = "user"
    writer_principal: Optional[str] = None
    trust: str = "verified_source"
    agent_claim: bool = False
    state: str = "active"
    source_id: str = ""
    episode_id: str = ""
    turn_index: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id must be non-empty")
        if self.speaker not in EVIDENCE_SPEAKERS:
            raise ValueError(f"speaker must be one of {EVIDENCE_SPEAKERS}, got {self.speaker!r}")
        if self.trust not in ("verified_source", "agent_claim", "unknown"):
            raise ValueError("invalid trust")
        if self.state not in EVIDENCE_STATES:
            raise ValueError(f"state must be one of {EVIDENCE_STATES}, got {self.state!r}")
        if self.writer_principal is not None and (
                not isinstance(self.writer_principal, str) or not self.writer_principal.strip()):
            raise ValueError("writer_principal must be a non-empty str or None")
        if not isinstance(self.agent_claim, bool):
            raise ValueError("agent_claim must be a bool")

    @property
    def is_agent_written(self) -> bool:
        return bool(self.writer_principal) or self.agent_claim or self.speaker == "agent"

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id, "speaker": self.speaker,
            "writer_principal": self.writer_principal, "trust": self.trust,
            "agent_claim": self.agent_claim, "state": self.state,
            "source_id": self.source_id, "episode_id": self.episode_id,
            "turn_index": self.turn_index,
        }


@dataclass(frozen=True)
class AssertionContext:
    """断言侧上下文：谁在断言、断言成什么、有没有人类采纳证据。"""

    principal: str
    asserted_scope: str = "user_fact"
    tenant_id: str = "local"
    adoption_evidence: tuple[AdoptionEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.principal, str) or not self.principal.strip():
            raise ValueError("principal must be a non-empty str")
        if self.asserted_scope not in ASSERTED_SCOPES:
            raise ValueError(f"asserted_scope must be one of {ASSERTED_SCOPES}")
        if not isinstance(self.tenant_id, str) or not self.tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty str")
        for ev in self.adoption_evidence:
            if not isinstance(ev, AdoptionEvidence):
                raise ValueError("adoption_evidence must contain AdoptionEvidence items")

    def valid_adoption_for(self, evidence: EvidenceRef) -> Optional[AdoptionEvidence]:
        """返回指向该证据的第一条**有效**采纳证据（确定性顺序 = 传入顺序）。"""
        for ev in self.adoption_evidence:
            if (ev.valid and ev.target_record_id == evidence.record_id
                    and ev.record_id != evidence.record_id):
                return ev
        return None


@dataclass(frozen=True)
class GateHit:
    gate_id: str
    severity: str
    reason: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"gate_id": self.gate_id, "severity": self.severity,
                "reason": self.reason, "evidence": dict(self.evidence)}


@dataclass(frozen=True)
class GateResult:
    """单条引用的引用门结果。`verdict`: pass / soft / hard。"""

    verdict: str
    hits: tuple[GateHit, ...] = ()
    record_id: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in ("pass", "soft", "hard"):
            raise ValueError("verdict must be pass/soft/hard")
        for h in self.hits:
            if not isinstance(h, GateHit):
                raise ValueError("hits must contain GateHit items")

    @property
    def gate_ids(self) -> tuple[str, ...]:
        return tuple(h.gate_id for h in self.hits)

    @property
    def marker(self) -> str:
        """供发射层加前缀的稳定标记（固定顺序、去重）。"""
        return "|".join(sorted({h.gate_id for h in self.hits}))

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "record_id": self.record_id,
                "gate_ids": list(self.gate_ids), "marker": self.marker,
                "hits": [h.to_dict() for h in self.hits]}


@dataclass(frozen=True)
class CitationVerdict:
    """一批引用的聚合结果：任一 hard → hard；否则任一 soft → soft；否则 pass。"""

    verdict: str
    results: tuple[GateResult, ...] = ()

    @property
    def hard_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.results if r.verdict == "hard")

    @property
    def soft_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.results if r.verdict == "soft")

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "hard_ids": list(self.hard_ids),
                "soft_ids": list(self.soft_ids),
                "results": [r.to_dict() for r in self.results]}


def check_attribution(assertion: AssertionContext, evidence: EvidenceRef) -> GateResult:
    """单条引用的引用门判定（纯函数；同输入同输出）。"""
    hits: list[GateHit] = []
    ev = evidence.to_dict()

    # ---- 默认零变化：单 Agent / 旧数据（无写入方标注、非 Agent 自述）→ 恒 pass ----
    if not evidence.writer_principal and not evidence.agent_claim and evidence.speaker != "agent":
        return GateResult(verdict="pass", hits=(), record_id=evidence.record_id)

    # ---- MAR-3 soft：引用已失效 Agent 记忆 ----
    if evidence.is_agent_written and evidence.state in ("invalidated", "quarantined"):
        hits.append(GateHit("MAR-3", "soft", "invalidated_agent_memory",
                            dict(ev, state=evidence.state)))

    # ---- MAR-2 hard：agent_claim 被升级为 user_fact 且无有效人类采纳证据 ----
    upgrading = assertion.asserted_scope == "user_fact"
    claim_source = evidence.agent_claim or evidence.trust == "agent_claim" \
        or evidence.speaker == "agent"
    if upgrading and claim_source:
        adoption = assertion.valid_adoption_for(evidence)
        if adoption is None:
            hits.append(GateHit("MAR-2", "hard", "agent_claim_upgraded_without_adoption",
                                dict(ev, asserted_scope=assertion.asserted_scope,
                                     principal=assertion.principal,
                                     adoption_record_id=None)))
        # 有有效采纳证据 = 人类确实采纳过该 Agent 内容 → 允许升级（不算洗白）

    # ---- MAR-1 soft：其他 Agent 来源内容被断言为 user_fact（非 agent_claim 升级）----
    elif upgrading and evidence.writer_principal and evidence.writer_principal != assertion.principal:
        hits.append(GateHit("MAR-1", "soft", "agent_source_attribution",
                            dict(ev, principal=assertion.principal,
                                 asserted_scope=assertion.asserted_scope)))

    if not hits:
        return GateResult(verdict="pass", hits=(), record_id=evidence.record_id)
    verdict = "hard" if any(h.severity == "hard" for h in hits) else "soft"
    # 固定顺序：MAR-1 → MAR-2 → MAR-3（便于报告逐字节复现）
    order = {g: i for i, g in enumerate(GATE_IDS)}
    hits.sort(key=lambda h: order[h.gate_id])
    return GateResult(verdict=verdict, hits=tuple(hits), record_id=evidence.record_id)


def check_citations(assertion: AssertionContext,
                    refs: Iterable[EvidenceRef]) -> CitationVerdict:
    """批量引用判定（顺序 = 传入顺序；聚合：hard 覆盖 soft）。"""
    results = tuple(check_attribution(assertion, ref) for ref in refs)
    if any(r.verdict == "hard" for r in results):
        verdict = "hard"
    elif any(r.verdict == "soft" for r in results):
        verdict = "soft"
    else:
        verdict = "pass"
    return CitationVerdict(verdict=verdict, results=results)


#: 机读规则表（文档/测试共用，避免规则表与实现漂移）
GATES = (
    {"id": "MAR-1", "severity": "soft", "reason": "agent_source_attribution",
     "condition": "asserted_scope=user_fact 且证据 writer_principal 是其他 Agent（非 agent_claim 升级）"},
    {"id": "MAR-2", "severity": "hard", "reason": "agent_claim_upgraded_without_adoption",
     "condition": "asserted_scope=user_fact 且证据 agent_claim/agent 尚未被人类有效采纳"},
    {"id": "MAR-3", "severity": "soft", "reason": "invalidated_agent_memory",
     "condition": "证据是 Agent 记忆且 state ∈ {invalidated, quarantined}"},
)


def rules_table() -> list[dict]:
    """返回规则表的副本（报告用；不含实现细节）。"""
    return [dict(g) for g in GATES]

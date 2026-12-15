# SPDX-License-Identifier: Apache-2.0
"""Plan Z 去重/合并/冲突决策 v0 —— 确定性规则 + append-only 决策日志。

本包是**旁路决策层**：
- 不改 `memory_kernel/`、不改 L0、不改槽存储；只读候选记录，产出决策事件；
- 纯 stdlib、无 I/O（除显式文件日志）、无时钟（时间由调用方注入）；同输入同输出；
- 与 L0/槽的对接是注入式的：调用方把候选记录转换成 `Candidate`，本包只回决策。

导出：
    Candidate（含 writer_principal / agent_claim 多写入者字段）, Decision, BatchResult,
    decide, dedup, DEDUP_CONTRACT_VERSION（v0.2）
    DecisionLog, verify_chain
    candidates_from_anchor_records, candidates_from_slots, emit_events
    conflict_stats
    —— 跨 Agent 引用门（MAR-1/2/3）：gates 模块（AGENT_GATES_CONTRACT_VERSION v0.1）
       check_attribution, check_citations, AssertionContext, EvidenceRef,
       AdoptionEvidence, GateResult, CitationVerdict, rules_table
"""
from __future__ import annotations

from .model import (CONFIDENCE_EXACT_DUPLICATE, CONFIDENCE_MERGE, CONFIDENCE_RULE,
                    DEDUP_CONTRACT_VERSION, TRUST_RANK, AUTHORITY_RANK,
                    Candidate, Decision, fact_key)
from .rules import DEFAULT_TIME_PROXIMITY_S, BatchResult, GroupResult, decide, dedup
from .log import DecisionLog, verify_chain
from .adapter import (candidates_from_anchor_records, candidates_from_slots,
                      emit_events)
from .stats import conflict_stats
from .gates import (ADOPTION_CUES, AGENT_GATES_CONTRACT_VERSION, ASSERTED_SCOPES,
                    GATES, AdoptionEvidence, AssertionContext, CitationVerdict,
                    EvidenceRef, GateHit, GateResult, adoption_cue, check_attribution,
                    check_citations, rules_table)

__all__ = [
    "CONFIDENCE_EXACT_DUPLICATE", "CONFIDENCE_MERGE", "CONFIDENCE_RULE",
    "DEDUP_CONTRACT_VERSION", "TRUST_RANK", "AUTHORITY_RANK",
    "Candidate", "Decision", "BatchResult", "GroupResult", "fact_key",
    "DEFAULT_TIME_PROXIMITY_S", "decide", "dedup",
    "DecisionLog", "verify_chain",
    "candidates_from_anchor_records", "candidates_from_slots", "emit_events",
    "conflict_stats",
    "ADOPTION_CUES", "AGENT_GATES_CONTRACT_VERSION", "ASSERTED_SCOPES", "GATES",
    "AdoptionEvidence", "AssertionContext", "CitationVerdict", "EvidenceRef",
    "GateHit", "GateResult", "adoption_cue", "check_attribution",
    "check_citations", "rules_table",
]

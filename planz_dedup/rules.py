# SPDX-License-Identifier: Apache-2.0
"""确定性冲突规则（trust → 权威 → 时间 → unresolved）与批处理。

规则优先级（固定，不可配置顺序；阈值可配置）：
1. **完全重复**（NFC 后内容哈希相同）→ merge，confidence 1.0；
2. **不同事实键** → keep_new（不是冲突：两条记录各自独立）；
3. **同事实键、同值** → merge（表述不同，值一致，无冲突），confidence 0.9；
4. **trust 不同** → 高 trust 胜：new 高 → keep_new；new 低 → keep_old（**低 trust 永不覆盖高 trust**）；
5. **trust 相同、authority 不同** → owner > authorized > unknown；
6. **trust+authority 相同、时间不可比（缺 ts）** → unresolved；
7. **时间差 ≤ time_proximity_s** → unresolved（**不静默取后写**；边界含等号）；
8. **时间差 > time_proximity_s** → 更晚者胜（Δ>0 → keep_new，Δ<0 → keep_old）；
9. **ts 完全相同但值不同** → unresolved。

所有函数无 I/O、无时钟、无随机；`ts` / `emitted_at` 由调用方注入。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .model import (AUTHORITY_RANK, CONFIDENCE_EXACT_DUPLICATE, CONFIDENCE_MERGE,
                    CONFIDENCE_RULE, CONFIDENCE_UNRESOLVED, TRUST_RANK,
                    Candidate, Decision, fact_key)

DEFAULT_TIME_PROXIMITY_S = 300.0


@dataclass(frozen=True)
class GroupResult:
    """同一事实键的批处理结果。"""

    key: tuple[str, str]
    winner_id: str
    merged_ids: tuple[str, ...] = ()
    kept_old_ids: tuple[str, ...] = ()
    unresolved_ids: tuple[str, ...] = ()
    conflict: bool = False

    def to_dict(self) -> dict:
        return {
            "key": list(self.key), "winner_id": self.winner_id,
            "merged_ids": list(self.merged_ids), "kept_old_ids": list(self.kept_old_ids),
            "unresolved_ids": list(self.unresolved_ids), "conflict": self.conflict,
        }


@dataclass(frozen=True)
class BatchResult:
    """一批候选的去重/冲突结果（decisions 按输入顺序，确定性）。"""

    decisions: tuple[Decision, ...]
    groups: dict[tuple[str, str], GroupResult] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "decisions": [d.to_dict() for d in self.decisions],
            "groups": {f"{k[0]}|{k[1]}": g.to_dict() for k, g in self.groups.items()},
        }

    @property
    def conflict_decisions(self) -> tuple[Decision, ...]:
        return tuple(d for d in self.decisions if d.is_conflict)

    @property
    def merge_decisions(self) -> tuple[Decision, ...]:
        return tuple(d for d in self.decisions if d.is_merge)


def _evidence_base(old: Candidate, new: Candidate, proximity: float) -> dict:
    return {
        "old_trust": old.trust, "new_trust": new.trust,
        "old_authority": old.authority, "new_authority": new.authority,
        "old_ts": old.ts, "new_ts": new.ts,
        "time_proximity_s": proximity,
        "old_content_hash": old.content_hash, "new_content_hash": new.content_hash,
        "old_value_norm": old.value_norm, "new_value_norm": new.value_norm,
        "old_writer_principal": old.writer_principal,
        "new_writer_principal": new.writer_principal,
        "old_agent_claim": old.agent_claim, "new_agent_claim": new.agent_claim,
    }


def decide(old: Candidate, new: Candidate, *,
           time_proximity_s: float = DEFAULT_TIME_PROXIMITY_S) -> Decision:
    """对一对候选（old 先出现、new 后出现）给出确定性决策。"""
    if time_proximity_s < 0:
        raise ValueError("time_proximity_s must be >= 0")
    if old.candidate_id == new.candidate_id:
        raise ValueError("decide() requires two distinct candidate ids")
    ev = _evidence_base(old, new, time_proximity_s)

    # 1) 完全重复：内容哈希相同（跨事实键也算重复内容）
    if old.content_hash == new.content_hash:
        ev["rule"] = "exact_duplicate"
        return Decision("merge", "exact_duplicate", old.candidate_id, new.candidate_id,
                        old.key, ev, CONFIDENCE_EXACT_DUPLICATE)

    # 2) 不同事实键：不是冲突
    okey, nkey = old.key, new.key
    if okey != nkey:
        ev["rule"] = "unrelated_fact"
        return Decision("keep_new", "unrelated_fact", old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_RULE)

    # 3) 同事实键、同值：无冲突合并
    if old.value_norm == new.value_norm:
        ev["rule"] = "same_value"
        return Decision("merge", "same_value", old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_MERGE)

    # 4) trust：高 trust 胜，低 trust 永不覆盖高 trust
    old_rank, new_rank = TRUST_RANK[old.trust], TRUST_RANK[new.trust]
    if new_rank != old_rank:
        ev["rule"] = "trust_higher" if new_rank > old_rank else "trust_lower_cannot_override"
        decision = "keep_new" if new_rank > old_rank else "keep_old"
        return Decision(decision, ev["rule"], old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_RULE)

    # 5) authority：同 trust 比写入者权威
    old_auth, new_auth = AUTHORITY_RANK[old.authority], AUTHORITY_RANK[new.authority]
    if new_auth != old_auth:
        ev["rule"] = "authority_higher" if new_auth > old_auth else "authority_lower_cannot_override"
        decision = "keep_new" if new_auth > old_auth else "keep_old"
        return Decision(decision, ev["rule"], old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_RULE)

    # 6) 时间不可比
    if old.ts is None or new.ts is None:
        ev["rule"] = "time_unknown"
        ev["delta_s"] = None
        return Decision("unresolved", "time_unknown", old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_UNRESOLVED)

    delta = float(new.ts) - float(old.ts)
    ev["delta_s"] = delta
    if delta == 0:
        ev["rule"] = "time_equal"
        return Decision("unresolved", "time_equal", old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_UNRESOLVED)
    if abs(delta) <= float(time_proximity_s):
        ev["rule"] = "time_proximity"
        return Decision("unresolved", "time_proximity", old.candidate_id, new.candidate_id,
                        okey, ev, CONFIDENCE_UNRESOLVED)
    ev["rule"] = "time_newer"
    decision = "keep_new" if delta > 0 else "keep_old"
    return Decision(decision, "time_newer", old.candidate_id, new.candidate_id,
                    okey, ev, CONFIDENCE_RULE)


def dedup(candidates: Iterable[Candidate], *,
          time_proximity_s: float = DEFAULT_TIME_PROXIMITY_S) -> BatchResult:
    """批处理：按输入顺序（= 调用方/账本追加顺序）逐条与当前赢家比较。

    确定性：不排序、不依赖 dict 哈希顺序之外的随机性；同输入同输出。
    unresolved 的组不会被"后续候选"自动解决（保持 unresolved，交由人工裁决）。
    """
    decisions: list[Decision] = []
    groups: dict[tuple[str, str], GroupResult] = {}
    winner: dict[tuple[str, str], Candidate] = {}
    merged: dict[tuple[str, str], list[str]] = {}
    kept_old: dict[tuple[str, str], list[str]] = {}
    unresolved: dict[tuple[str, str], list[str]] = {}

    for cand in candidates:
        key = cand.key
        if key not in winner:
            winner[key] = cand
            groups[key] = GroupResult(key=key, winner_id=cand.candidate_id)
            merged[key], kept_old[key], unresolved[key] = [], [], []
            continue
        d = decide(winner[key], cand, time_proximity_s=time_proximity_s)
        decisions.append(d)
        if d.decision == "keep_new":
            winner[key] = cand
        elif d.decision == "keep_old":
            kept_old[key].append(cand.candidate_id)
        elif d.decision == "merge":
            merged[key].append(cand.candidate_id)
        else:  # unresolved
            unresolved[key].append(cand.candidate_id)
        groups[key] = GroupResult(
            key=key, winner_id=winner[key].candidate_id,
            merged_ids=tuple(merged[key]), kept_old_ids=tuple(kept_old[key]),
            unresolved_ids=tuple(unresolved[key]),
            conflict=bool(kept_old[key] or unresolved[key] or merged[key]),
        )
    return BatchResult(decisions=tuple(decisions), groups=groups)

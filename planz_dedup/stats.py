# SPDX-License-Identifier: Apache-2.0
"""冲突统计（确定性聚合；从 BatchResult 或决策事件统计）。

口径：
- `conflicts`: 同事实不同值的取舍次数（keep_new + keep_old + unresolved）；
- `unresolved`: 未裁决次数（不静默取后写 = 这里必须可见）；
- `merges`: 合并次数（完全重复 + 同值不同表述）；
- `by_decision` / `by_reason` / `by_key`: 固定排序，便于报告逐字节复现。
"""
from __future__ import annotations

from collections import Counter

from .rules import BatchResult


def conflict_stats(result: BatchResult) -> dict:
    decisions = result.decisions
    by_decision = Counter(d.decision for d in decisions)
    by_reason = Counter(d.reason for d in decisions)
    by_key = Counter(f"{d.key[0]}|{d.key[1]}" for d in decisions)
    conflicts = [d for d in decisions if d.is_conflict]
    return {
        "n_decisions": len(decisions),
        "n_groups": len(result.groups),
        "conflicts": len(conflicts),
        "unresolved": by_decision.get("unresolved", 0),
        "merges": by_decision.get("merge", 0),
        "keep_new": by_decision.get("keep_new", 0),
        "keep_old": by_decision.get("keep_old", 0),
        "by_decision": {k: by_decision[k] for k in sorted(by_decision)},
        "by_reason": {k: by_reason[k] for k in sorted(by_reason)},
        "by_key": {k: by_key[k] for k in sorted(by_key)},
        "unresolved_groups": sorted(
            f"{k[0]}|{k[1]}" for k, g in result.groups.items() if g.unresolved_ids),
    }

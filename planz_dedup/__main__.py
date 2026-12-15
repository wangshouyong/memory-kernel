# SPDX-License-Identifier: Apache-2.0
"""`python -m planz_dedup`：固定场景的确定性演示（无 I/O、无模型、无网络）。

输出：逐条决策 + 冲突统计（报告/复现用）。场景覆盖完全重复/同值合并/低 trust 不覆盖/
时间接近 unresolved/更晚胜出/不同事实键。
"""
from __future__ import annotations

import json

from .log import DecisionLog
from .model import Candidate
from .rules import dedup
from .stats import conflict_stats


def demo_candidates() -> list[Candidate]:
    return [
        Candidate(candidate_id="l0-01", content="我把 Docker 卸载了", subject="u1",
                  attribute="tool_inventory", value_norm="Docker", trust="verified_source",
                  authority="owner", ts=1000.0),
        Candidate(candidate_id="l0-02", content="我把 Docker 卸载了", subject="u1",
                  attribute="tool_inventory", value_norm="Docker", trust="verified_source",
                  authority="owner", ts=1010.0),                       # 完全重复 -> merge
        Candidate(candidate_id="l0-03", content="不再用 Docker 了", subject="u1",
                  attribute="tool_inventory", value_norm="Docker", trust="agent_claim",
                  authority="authorized", ts=1100.0),                  # 同值 -> merge
        Candidate(candidate_id="l0-04", content="改成用 Podman", subject="u1",
                  attribute="tool_inventory", value_norm="Podman", trust="unknown",
                  authority="unknown", ts=1200.0),                     # 低 trust 不覆盖
        Candidate(candidate_id="l0-05", content="又换回 Podman", subject="u1",
                  attribute="tool_inventory", value_norm="Podman", trust="verified_source",
                  authority="owner", ts=1210.0),                       # 时间接近 -> unresolved
        Candidate(candidate_id="l0-06", content="改用 Podman 三个月了", subject="u1",
                  attribute="tool_inventory", value_norm="Podman", trust="verified_source",
                  authority="owner", ts=9000.0),                       # 更晚 -> keep_new
        Candidate(candidate_id="l0-07", content="我喜欢喝美式", subject="u1",
                  attribute="preference", value_norm="喝美式", trust="verified_source",
                  authority="owner", ts=1300.0),                       # 不同事实键
        Candidate(candidate_id="l0-08", content="我最近手头紧", subject="u1",
                  attribute="financial_status", value_norm="缺钱", trust="agent_claim",
                  authority="authorized", ts=1400.0),                  # 不同事实键
    ]


def main() -> None:
    batch = dedup(demo_candidates(), time_proximity_s=300.0)
    log = DecisionLog()
    for decision in batch.decisions:
        log.append(decision, emitted_at="2026-11-14T02:30:00+08:00")
    print(json.dumps({
        "contract_version": "planz-dedup-v0.1",
        "n_candidates": len(demo_candidates()),
        "n_decisions": len(batch.decisions),
        "chain_ok": log.verify_chain(),
        "head_hash": log.head_hash,
        "decisions": [d.to_dict() for d in batch.decisions],
        "groups": {f"{k[0]}|{k[1]}": g.to_dict() for k, g in batch.groups.items()},
        "stats": conflict_stats(batch),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

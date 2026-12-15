# SPDX-License-Identifier: Apache-2.0
"""事实视图层（V）：从 append-only 决策事件现算「当前有效事实集」。
v2 增量：`search()` 遇到被隐藏项时，用它的**规范形**顶上原位置（缺口 1 · 方案 A），
因此 `hidden` 的语义是"这条不该被单独展示"，不是"这条消失了"。

契约：`docs/AGENT-APP-MEMORY-LAYERS-CONTRACT.md` §3（分层）与 §4（铁律 A/B）。

边界（写死在本模块，不靠调用方自觉）：

* **只读事件，不碰 L0**：本层只把「谁被谁取代」算成一张映射。被取代的记录**仍然在账本里**
  ——`answer_cited` 照样能核验它的逐字引用（铁律 A：取代 ≠ 不可引用）。
* **不写任何东西**：纯函数 + 只读 JSONL（`from_jsonl`）；无时钟、无随机、无模型。
  同输入同输出，可整层丢弃重算。
* **不静默挑赢家**：`unresolved` 不产生取代关系（两条都留在视图里）；同一 id 被指向两个
  不同赢家、或取代链成环 → 进 `ambiguous`，同样**不隐藏**。宁可多显示一条，也不替用户裁决。
* **`merge` 保留先出现的那条**（`old_id`）为规范形；完全重复（confidence 1.0）与同键同值
  （0.9）都适用。
* **`keep_new` + `reason="unrelated_fact"` 不是取代**：两条各自独立的事实键，都保留。

已知限制（如实）：

* 本层只认 `planz_dedup` 的事件词表（`keep_new` / `keep_old` / `merge` / `unresolved`）；
  词表外的决策直接 `ValueError`，不猜、不忽略。
* 事件里的 id 是**调用方侧 id**（生产上是 L0 anchor id）；本层不校验该 id 在账本里是否
  存在——不存在的 id 只会变成一条永远匹配不到的隐藏项，不影响可引用性。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

VIEW_CONTRACT_VERSION = "planz-view-v2"

#: 决策词表（与 `planz_dedup.model.DECISIONS` 同源；这里是本层接受的子集 + 语义）
DECISION_KEEP_NEW = "keep_new"
DECISION_KEEP_OLD = "keep_old"
DECISION_MERGE = "merge"
DECISION_UNRESOLVED = "unresolved"
_KNOWN_DECISIONS = (DECISION_KEEP_NEW, DECISION_KEEP_OLD, DECISION_MERGE, DECISION_UNRESOLVED)

#: `keep_new` 下这个 reason 表示「两条不同事实键」，不是冲突也不是取代。
UNRELATED_FACT_REASON = "unrelated_fact"

#: 取代链最长跟随深度（防御病态数据；超深 → ambiguous，不隐藏）。
MAX_CHAIN_DEPTH = 64

#: 视图状态词表（出现在 `search()` 单条结果的 `view.state` 上）
VIEW_STATE_SUPERSEDED = "superseded"
VIEW_STATE_CONFLICTED = "conflicted"
VIEW_STATE_AMBIGUOUS = "ambiguous"
#: `search()` 用被隐藏项的**规范形**顶替它时，规范形那条带这个状态（`view.replaced` 指向被顶掉的 id）
VIEW_STATE_CANONICAL = "canonical"

__all__ = [
    "FactView",
    "VIEW_CONTRACT_VERSION",
    "VIEW_STATE_SUPERSEDED",
    "VIEW_STATE_CONFLICTED",
    "VIEW_STATE_AMBIGUOUS",
    "VIEW_STATE_CANONICAL",
    "MAX_CHAIN_DEPTH",
]


@dataclass(frozen=True)
class FactView:
    """一次算好的有效事实集。构造后只读；`search()` 只用它做「隐藏 + 标注」。

    字段语义：
    - `superseded_by`：被取代 id → 规范形 id（已解链；值一定不在 `hidden` 里）；
    - `conflicted`：出现过 `unresolved` 的 id（两条都留在视图里）；
    - `ambiguous`：链成环 / 一 id 多赢家 / 超深链——**不隐藏**，只标注；
    - `events`：读入的事件条数（审计用）；
    - `skipped`：被忽略的事件摘要（`unrelated_fact`），供审计对账。
    """

    superseded_by: Mapping[str, str] = field(default_factory=dict)
    conflicted: frozenset[str] = frozenset()
    ambiguous: frozenset[str] = frozenset()
    events: int = 0
    skipped: tuple[dict[str, Any], ...] = ()
    contract_version: str = VIEW_CONTRACT_VERSION

    # ---- 派生只读视图 ---------------------------------------------------- #
    @property
    def hidden(self) -> frozenset[str]:
        """`search()` 要隐藏的 id 集合 = 已解链 & 未被标 conflicted/ambiguous。"""
        return frozenset(self.superseded_by)

    def canonical(self, anchor: str) -> str:
        """`anchor` 的规范形；不在取代关系里则返回自身。"""
        return self.superseded_by.get(anchor, anchor)

    def state_of(self, anchor: str) -> Optional[str]:
        """`search()` 单条结果上的状态；`None` = 视图层对它没有意见。"""
        if anchor in self.superseded_by:
            return VIEW_STATE_SUPERSEDED
        if anchor in self.conflicted:
            return VIEW_STATE_CONFLICTED
        if anchor in self.ambiguous:
            return VIEW_STATE_AMBIGUOUS
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "events": self.events,
            "superseded": len(self.superseded_by),
            "conflicted": len(self.conflicted),
            "ambiguous": len(self.ambiguous),
            "skipped": len(self.skipped),
        }

    # ---- 构造 ------------------------------------------------------------ #
    @classmethod
    def from_events(cls, events: Iterable[Mapping[str, Any]]) -> "FactView":
        """从决策事件算视图。事件形状见 `planz_dedup.log.DecisionLog`（扁平 JSON）。"""
        direct: dict[str, str] = {}
        conflicted: set[str] = set()
        ambiguous: set[str] = set()
        skipped: list[dict[str, Any]] = []
        count = 0

        for idx, event in enumerate(events):
            if not isinstance(event, Mapping):
                raise ValueError(f"event[{idx}] must be a mapping, got {type(event).__name__}")
            count += 1
            decision = event.get("decision")
            reason = event.get("reason") or ""
            old_id = event.get("old_id")
            new_id = event.get("new_id")

            if decision not in _KNOWN_DECISIONS:
                raise ValueError(
                    f"event[{idx}]: unknown decision {decision!r}; "
                    f"expected one of {list(_KNOWN_DECISIONS)}"
                )
            for name, value in (("old_id", old_id), ("new_id", new_id)):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"event[{idx}]: {name} must be a non-empty str")

            if decision == DECISION_UNRESOLVED:
                # 不裁决：两条都留在视图里，只标注冲突。
                conflicted.update((old_id, new_id))
                continue
            if decision == DECISION_KEEP_NEW and reason == UNRELATED_FACT_REASON:
                # 两条各自独立的事实键，互不取代（不是冲突，也不是重复）。
                skipped.append({"event": idx, "old_id": old_id, "new_id": new_id,
                                "reason": reason})
                continue

            if decision == DECISION_KEEP_NEW:
                loser, winner = old_id, new_id
            elif decision == DECISION_KEEP_OLD:
                loser, winner = new_id, old_id
            else:  # merge：保留先出现的一条为规范形
                loser, winner = new_id, old_id

            if loser == winner:  # pragma: no cover - 防御：同 id 自取代是坏数据
                raise ValueError(f"event[{idx}]: decision {decision!r} references the same id")

            prev = direct.get(loser)
            if prev is not None and prev != winner:
                # 同一 id 被指向两个不同赢家：不猜，标 ambiguous（不隐藏）。
                ambiguous.add(loser)
                skipped.append({"event": idx, "old_id": old_id, "new_id": new_id,
                                "reason": f"conflicting_winners:{prev}!={winner}"})
                continue
            direct[loser] = winner

        # ---- 解链（跟到终点；环/超深 → 链上所有节点标 ambiguous，不隐藏） ----- #
        resolved: dict[str, str] = {}
        for start in list(direct):
            chain: list[str] = [start]
            cur = direct[start]
            ok = True
            while cur in direct:
                if cur in chain or len(chain) > MAX_CHAIN_DEPTH:
                    ok = False
                    break
                chain.append(cur)
                cur = direct[cur]
            if ok:
                resolved[start] = cur
            else:
                ambiguous.update(chain)

        # 冲突优先：被判 conflicted 的 id 永远不隐藏（宁可多显示一条）。
        hidden = {k: v for k, v in resolved.items()
                  if k not in conflicted and k not in ambiguous}

        return cls(
            superseded_by=hidden,
            conflicted=frozenset(conflicted),
            ambiguous=frozenset(ambiguous),
            events=count,
            skipped=tuple(skipped),
        )

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "FactView":
        """读 `planz_dedup.DecisionLog` 的 JSONL（只读）。无法解析 → `ValueError`（fail-closed）。"""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"decision log not found: {target}")
        events: list[dict[str, Any]] = []
        with target.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{target}:{lineno}: invalid JSON: {exc}") from exc
                if not isinstance(obj, Mapping):
                    raise ValueError(f"{target}:{lineno}: event must be a JSON object")
                events.append(dict(obj))
        return cls.from_events(events)

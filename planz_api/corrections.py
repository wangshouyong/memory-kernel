# SPDX-License-Identifier: Apache-2.0
"""把「用户自我更正」的确定性识别结果**决策化**（缺口 2，方案 A）。

背景：`memory_kernel.context_filter.superseded_map_for_episode` 早就能在同一 episode 里
识别出「后来那句更正了前一句」。但过去它只喂给 `SupersededHintIndex`，产出一个**提示字段**
——不改变检索结果。于是用户说「不是衣柜，是书桌第二个抽屉」，系统照样把衣柜当答案。

本模块做的是：把同一套**已经存在**的确定性判据，转成 `planz_dedup` 的 `Decision` 事件，
写进 append-only 决策日志，让事实视图层自然生效。

边界（与公理一致）：

* **不新造判据**：完全复用 `superseded_map_for_episode`（同 source+episode、turn_index 更后、
  `speaker=="user"`、`zh_corrected`、内容词交集达标）。本模块只做「分桶 + 转事件」。
* **不改 L0**：只产出事件；被更正的记录仍在账本里，照样可被逐字引用核验（铁律 A）。
* **确定性**：无时钟、无随机、无模型；同账本 → 同事件集合（顺序按 `(source, episode, old_id)`
  排序，保证可复现）。`emitted_at` 由调用方注入。
* **可丢弃重放**：事件日志是派生层，整份删掉重算不影响账本。

已知限制：

* 判据是**词法启发式**，会误判也会漏判；因此事件的 `reason` 固定为
  `user_correction_heuristic`，`confidence` 固定 0.9（低于确定性规则的 1.0），
  便于以后按 reason/confidence 分层裁决。
* 只处理「同一 episode 内、更晚的 user 消息更正前文」这一种形态；跨 episode、跨会话的更正
  不在本模块内。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from memory_kernel.context_filter import superseded_map_for_episode

__all__ = [
    "CORRECTION_REASON",
    "CORRECTION_CONFIDENCE",
    "corrections_from_ledger",
]

#: 事件 reason：写死成一个封闭标签，方便以后按来源筛选/回滚。
CORRECTION_REASON = "user_correction_heuristic"
#: 判据是启发式 ⇒ 置信度低于确定性规则（`CONFIDENCE_RULE` = 1.0）。
CORRECTION_CONFIDENCE = 0.9


def _bucket_by_episode(records: Iterable[Any]) -> dict[tuple[str, str], list[Any]]:
    buckets: dict[tuple[str, str], list[Any]] = {}
    for rec in records:
        key = (str(getattr(rec, "source_id", "") or ""), str(getattr(rec, "episode_id", "") or ""))
        buckets.setdefault(key, []).append(rec)
    return buckets


def corrections_from_ledger(ledger: Any) -> tuple[Any, ...]:
    """从账本算出「用户自我更正」决策事件（`planz_dedup.Decision` 元组）。

    `ledger` 只需要可迭代（`for rec in ledger`）。返回顺序固定：
    按 `(source_id, episode_id, old_id)` 字典序，保证同输入同输出。
    """
    # 延迟导入：`planz_dedup` 是旁路决策层，导入失败要给清楚的错误而不是静默降级。
    try:
        from planz_dedup.model import Decision  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - 本仓内必然可用
        raise RuntimeError(
            "corrections_from_ledger 需要 planz_dedup（决策层）；当前环境导入失败"
        ) from exc

    buckets = _bucket_by_episode(ledger)
    decisions: list[Any] = []
    for key in sorted(buckets):
        records = buckets[key]
        mapping = superseded_map_for_episode(records)
        for old_id in sorted(mapping):
            new_id = mapping[old_id]
            if not old_id or not new_id or old_id == new_id:
                continue
            decisions.append(
                Decision(
                    decision="keep_new",
                    reason=CORRECTION_REASON,
                    old_id=old_id,
                    new_id=new_id,
                    key=("", ""),
                    evidence={
                        "rule": "memory_kernel.context_filter.superseded_map_for_episode",
                        "source_id": key[0],
                        "episode_id": key[1],
                    },
                    confidence=CORRECTION_CONFIDENCE,
                )
            )
    return tuple(decisions)

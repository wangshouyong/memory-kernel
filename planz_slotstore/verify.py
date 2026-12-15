# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：槽提案的**确定性**校验（不调模型、不读时钟、不做 I/O）。

规则照私有参考实现（未进 core）冻结（README §3 / 补丁一）：

1. `l0_id` 可解析（ledger 里真实存在）且 `speaker == "user"`——证据必须是用户轮；
2. `content_hash == sha256(record.content)`（账本哈希自校验）；
3. `record.content[a:b] == value_quote`（**在 NFC 存储串上**逐字命中，NFC 在比较前做）；
4. `record_ref` / `adopted_ref` 目标必须 `speaker == "assistant"` 且 `is_complete is True`
   （`None` = 未证明 → 拒绝，绝不"当作完整"）；
5. `quote_kind == "anaphoric_adoption"` 额外要求 user 轮含采纳 cue，且目标按确定性邻接规则解析。

单侧性：本模块只**拒绝**不合法的提案，不替模型补全、不猜。所有状态码都是稳定字符串
（会出现在事件流/遥测里）。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from memory_kernel.canon import normalize, sha256_hex

__all__ = [
    "OK",
    "REJECTED",
    "ADOPTED_REF_MISSING",
    "AMBIGUOUS",
    "ADOPTION_CUES",
    "EVIDENCE_NOT_USER",
    "GAP_TOO_LARGE",
    "HASH_MISMATCH",
    "L0_FORGOTTEN",
    "L0_MISSING",
    "MAX_INTERVENING_RECORDS",
    "NO_ADOPTION_CUE",
    "NO_TARGET",
    "QUOTE_MISMATCH",
    "RECORD_REF_MISSING",
    "REF_NOT_ASSISTANT",
    "TARGET_INCOMPLETE",
    "TARGET_MISSING",
    "adoption_cue",
    "resolve_adoption_target",
    "verify_proposal",
]

OK = "OK"
REJECTED = "REJECTED"

# ---- 稳定失败码（与参考实现同名，便于两边对账） ----
L0_MISSING = "L0_MISSING"
L0_FORGOTTEN = "L0_FORGOTTEN"
EVIDENCE_NOT_USER = "EVIDENCE_NOT_USER"
HASH_MISMATCH = "HASH_MISMATCH"
QUOTE_MISMATCH = "QUOTE_MISMATCH"
RECORD_REF_MISSING = "RECORD_REF_MISSING"
ADOPTED_REF_MISSING = "ADOPTED_REF_MISSING"
REF_NOT_ASSISTANT = "REF_NOT_ASSISTANT"
TARGET_MISSING = "TARGET_MISSING"
TARGET_INCOMPLETE = "TARGET_INCOMPLETE"
NO_ADOPTION_CUE = "NO_ADOPTION_CUE"
NO_TARGET = "NO_TARGET"
GAP_TOO_LARGE = "GAP_TOO_LARGE"
AMBIGUOUS = "AMBIGUOUS"

#: 采纳 cue（闭集；与参考实现一致，改这里等于改契约）
ADOPTION_CUES: tuple[str, ...] = (
    "就按你说的", "按你说的办", "就按这个来", "就按这个办", "按这个方案来",
    "行，就这么办", "行就这么办", "听你的", "照你说的做", "照做",
    "可以，就这么定", "就这么定了", "按你刚才说的", "就按刚才说的",
)

#: 采纳时目标与 user 轮之间允许夹着的记录数上限（确定性邻接）
MAX_INTERVENING_RECORDS = 2

#: 提案里允许的 `quote_kind`
QUOTE_KINDS = ("verbatim", "anaphoric_adoption")


def _get_record(view: Any, anchor_id: str):
    """从 ledger / callable / 只读视图里取一条 L0 记录；取不到返回 None。

    支持三种形态（代理层不绑定具体 ledger 实现，便于测试与冷归档 resolver）：
    * `Callable[[str], Optional[AnchorRecord]]`
    * 有 `try_get(id)` 的对象（`AnchorLedger`）
    * 有 `get(id)` 且取不到抛异常的对象
    """
    if not isinstance(anchor_id, str) or not anchor_id:
        return None
    if callable(view) and not hasattr(view, "try_get") and not hasattr(view, "get"):
        return view(anchor_id)
    if hasattr(view, "try_get"):
        return view.try_get(anchor_id)
    if hasattr(view, "get"):
        try:
            return view.get(anchor_id)
        except Exception:
            return None
    raise TypeError(f"unsupported ledger view {type(view).__name__}: expected callable/try_get/get")


def _iter_records(view: Any) -> list:
    """枚举账本里的记录（采纳邻接解析需要）；没有枚举接口时返回空列表。"""
    for attr in ("records", "_records"):
        value = getattr(view, attr, None)
        if value is not None and not callable(value):
            return list(value)
    if callable(view) and not hasattr(view, "try_get"):
        try:
            return list(view("") or [])  # 约定：callable 视图的枚举不是必须能力
        except Exception:
            return []
    return []


def adoption_cue(text: str) -> Optional[str]:
    """user 轮里出现的第一个采纳 cue（确定性顺序 = ADOPTION_CUES 顺序）。"""
    if not isinstance(text, str):
        return None
    for cue in ADOPTION_CUES:
        if cue in text:
            return cue
    return None


def _is_complete_true(rec: Any) -> bool:
    return getattr(rec, "is_complete", None) is True


def _speaker(rec: Any) -> Optional[str]:
    return getattr(rec, "speaker", None)


def _content(rec: Any) -> str:
    return normalize(str(getattr(rec, "content", "")))


def _record_id(rec: Any, fallback: str = "") -> str:
    return str(getattr(rec, "id", fallback))


def _turn_index(rec: Any) -> int:
    value = getattr(rec, "turn_index", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _source(rec: Any) -> tuple[str, str]:
    return str(getattr(rec, "source_id", "")), str(getattr(rec, "episode_id", ""))


def _check_span(raw: Any, *, what: str) -> tuple[int, int]:
    if isinstance(raw, (str, bytes)) or not hasattr(raw, "__len__") or len(raw) != 2:
        raise ValueError(f"{what} must be a 2-item sequence, got {raw!r}")
    start, end = raw[0], raw[1]
    for idx, item in enumerate((start, end)):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{what}[{idx}] must be int, got {type(item).__name__}")
        if item < 0:
            raise ValueError(f"{what}[{idx}] must be >= 0, got {item!r}")
    if start > end:
        raise ValueError(f"{what} must satisfy start <= end, got {(start, end)!r}")
    return (start, end)


def resolve_adoption_target(
    records: Iterable[Any],
    user_rec: Any,
    *,
    max_intervening: int = MAX_INTERVENING_RECORDS,
) -> dict:
    """补丁一的确定性邻接绑定（R1–R5）。

    目标 = **同 episode、该 user 轮之前最后一条 assistant 记录**；绝不向前跳过不完整的候选。
    返回 dict：`status / reason / target_id / gap / cue / quote_span`。
    """
    if user_rec is None:
        return {"status": REJECTED, "reason": NO_TARGET, "target_id": None}
    source_id, episode_id = _source(user_rec)
    content = _content(user_rec)
    cue = adoption_cue(content)
    if cue is None:
        return {"status": REJECTED, "reason": NO_ADOPTION_CUE, "target_id": None}
    user_turn = _turn_index(user_rec)
    candidates = [
        rec for rec in records
        if _speaker(rec) == "assistant"
        and _source(rec) == (source_id, episode_id)
        and _turn_index(rec) < user_turn
    ]
    if not candidates:
        return {"status": REJECTED, "reason": NO_TARGET, "target_id": None}
    candidates.sort(key=lambda rec: (_turn_index(rec), _record_id(rec)))
    target = candidates[-1]
    target_turn = _turn_index(target)
    if not _is_complete_true(target):
        return {
            "status": REJECTED,
            "reason": TARGET_INCOMPLETE,
            "target_id": _record_id(target),
            "target_complete": getattr(target, "is_complete", None),
        }
    between = [
        rec for rec in records
        if _source(rec) == (source_id, episode_id)
        and target_turn < _turn_index(rec) < user_turn
        and _record_id(rec) != _record_id(user_rec)
    ]
    gap = len(between)
    if gap > max_intervening:
        return {
            "status": REJECTED, "reason": GAP_TOO_LARGE,
            "target_id": _record_id(target), "gap": gap,
        }
    same_turn = [rec for rec in candidates if _turn_index(rec) == target_turn]
    if len(same_turn) > 1:
        return {
            "status": REJECTED, "reason": AMBIGUOUS, "target_id": None,
            "candidates": [_record_id(rec) for rec in same_turn],
        }
    idx = content.find(cue)
    return {
        "status": OK,
        "reason": "",
        "target_id": _record_id(target),
        "target_turn": target_turn,
        "target_complete": True,
        "gap": gap,
        "cue": cue,
        "quote_span": [idx, idx + len(cue)],
    }


def _ref_record_id(ref: Any, *, what: str) -> tuple[str, Optional[tuple[int, int]], Optional[str]]:
    """解析 record_ref / adopted_ref 的 (record_id, quote_span, error)。"""
    if not isinstance(ref, Mapping):
        return "", None, f"{what}_missing"
    record_id = ref.get("record_id")
    if not isinstance(record_id, str) or not record_id:
        return "", None, f"{what}_missing"
    span: Optional[tuple[int, int]] = None
    raw_span = ref.get("quote_span")
    if raw_span is not None:
        try:
            span = _check_span(raw_span, what=f"{what}.quote_span")
        except ValueError:
            return record_id, None, "ref_span"
    return record_id, span, None


def verify_proposal(
    proposal: Mapping[str, Any],
    ledger,
    *,
    forgotten: Iterable[str] = (),
    max_intervening: int = MAX_INTERVENING_RECORDS,
) -> tuple[str, str, dict]:
    """确定性校验一个槽提案。返回 `(status, reason, details)`；**不改变任何状态**。

    `ledger` 可以是 `AnchorLedger`、`Callable[[str], record]` 或任何带 `try_get/get` 的只读视图。
    `forgotten` 是被 `forget()` 过的 l0_id 集合——forget 是**级联失效**，之后任何针对该 L0
    的新提案一律拒绝（不允许用新槽把已删除的记忆复活）。
    """
    if not isinstance(proposal, Mapping):
        raise TypeError(f"proposal must be a mapping, got {type(proposal).__name__}")
    forgotten_set = frozenset(str(x) for x in (forgotten or ()))
    l0_id = proposal.get("l0_id")
    if not isinstance(l0_id, str) or not l0_id:
        return REJECTED, L0_MISSING, {"reason": "l0_id_missing"}
    if l0_id in forgotten_set:
        return REJECTED, L0_FORGOTTEN, {"l0_id": l0_id}
    rec = _get_record(ledger, l0_id)
    if rec is None:
        return REJECTED, L0_MISSING, {"l0_id": l0_id}
    details: dict[str, Any] = {"l0_id": _record_id(rec, l0_id)}
    if _speaker(rec) != "user":
        return REJECTED, EVIDENCE_NOT_USER, {**details, "speaker": _speaker(rec)}
    content = _content(rec)
    if sha256_hex(content.encode("utf-8")) != str(getattr(rec, "content_hash", "")):
        return REJECTED, HASH_MISMATCH, details
    details["l0_hash"] = str(getattr(rec, "content_hash", ""))
    details["l0_length"] = len(content)
    details["l0_source_id"] = str(getattr(rec, "source_id", ""))
    details["l0_episode_id"] = str(getattr(rec, "episode_id", ""))
    details["l0_turn_index"] = _turn_index(rec)

    # ---- 3. 逐字命中（NFC 后在存储串上比较；offset 也按 NFC 码点计） ----
    raw_span = proposal.get("value_span")
    if raw_span is None:
        return REJECTED, QUOTE_MISMATCH, {**details, "reason": "value_span_missing"}
    try:
        span = _check_span(raw_span, what="value_span")
    except ValueError as exc:
        return REJECTED, QUOTE_MISMATCH, {**details, "reason": str(exc)}
    start, end = span
    if not (0 <= start < end <= len(content)):
        return REJECTED, QUOTE_MISMATCH, {**details, "reason": "span_out_of_bounds", "span": list(span)}
    value_quote = proposal.get("value_quote")
    if not isinstance(value_quote, str):
        return REJECTED, QUOTE_MISMATCH, {**details, "reason": "value_quote_missing"}
    expected = normalize(value_quote)
    if content[start:end] != expected:
        return REJECTED, QUOTE_MISMATCH, {
            **details, "reason": "literal_span", "span": list(span),
            "expected": expected, "actual": content[start:end],
        }
    details["value_span"] = list(span)
    details["value_quote"] = expected

    quote_kind = proposal.get("quote_kind", "verbatim")
    if quote_kind not in QUOTE_KINDS:
        return REJECTED, QUOTE_MISMATCH, {**details, "reason": f"quote_kind {quote_kind!r} is not one of {QUOTE_KINDS}"}
    details["quote_kind"] = quote_kind

    # ---- 4a. record_ref：assistant 目标必须完整（None ≠ 完整） ----
    record_ref = proposal.get("record_ref")
    if record_ref is not None:
        target_id, ref_span, err = _ref_record_id(record_ref, what="record_ref")
        if err == "record_ref_missing":
            return REJECTED, RECORD_REF_MISSING, details
        if err == "ref_span":
            return REJECTED, QUOTE_MISMATCH, {**details, "reason": "ref_span_malformed"}
        target = _get_record(ledger, target_id)
        if target is None:
            return REJECTED, TARGET_MISSING, {**details, "record_id": target_id}
        if _speaker(target) != "assistant":
            return REJECTED, REF_NOT_ASSISTANT, {**details, "speaker": _speaker(target)}
        if not _is_complete_true(target):
            return REJECTED, TARGET_INCOMPLETE, {
                **details, "record_id": target_id,
                "is_complete": getattr(target, "is_complete", None),
            }
        if ref_span is not None:
            target_content = _content(target)
            t_start, t_end = ref_span
            if not (0 <= t_start < t_end <= len(target_content)) or target_content[t_start:t_end] != expected:
                return REJECTED, QUOTE_MISMATCH, {**details, "reason": "ref_span"}
        details["record_ref"] = target_id
    elif quote_kind == "verbatim" and proposal.get("kind") == "record_ref":
        return REJECTED, RECORD_REF_MISSING, details

    # ---- 4b/5. anaphoric adoption：cue + 目标完整（R2–R5 由 resolver 保证） ----
    if quote_kind == "anaphoric_adoption":
        cue = adoption_cue(content)
        if cue is None:
            return REJECTED, NO_ADOPTION_CUE, details
        adopted_ref = proposal.get("adopted_ref")
        if adopted_ref is not None:
            target_id, _, err = _ref_record_id(adopted_ref, what="adopted_ref")
            if err is not None:
                return REJECTED, ADOPTED_REF_MISSING, details
        else:
            resolved = resolve_adoption_target(
                _iter_records(ledger), rec, max_intervening=max_intervening
            )
            if resolved["status"] != OK:
                return REJECTED, str(resolved["reason"]), {**details, **resolved}
            target_id = str(resolved["target_id"])
        target = _get_record(ledger, target_id)
        if target is None:
            return REJECTED, TARGET_MISSING, {**details, "record_id": target_id}
        if _speaker(target) != "assistant":
            return REJECTED, REF_NOT_ASSISTANT, {**details, "speaker": _speaker(target)}
        if not _is_complete_true(target):
            return REJECTED, TARGET_INCOMPLETE, {
                **details, "record_id": target_id,
                "is_complete": getattr(target, "is_complete", None),
            }
        details["adopted_ref"] = target_id
        details["adoption_cue"] = cue

    details["value_norm"] = details["value_quote"]
    return OK, "", details

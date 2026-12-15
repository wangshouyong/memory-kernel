# SPDX-License-Identifier: Apache-2.0
"""internal-task：未锚定窗口（SPEC §2.3 U2 八条）——纯状态机 + 能力上限 + 监控口径。

契约：`docs/UNANCHORED-WINDOW.md`（状态机、转移条件、TTL 语义、隔离范围、cap 表、不越界声明）。

本模块只做四件事，且全部是**纯函数 / frozen 数据**：

  * 状态机：`AnchorWindowState`（不可变）+ `status_of(state, seq)` 按序号返回
    `anchored / unanchored / quarantined / anchor_failed`；
  * 对账：`reconcile(...)` 用 `anchor_root.verify_checkpoint` 的结构化结论 + 外锚持有的 root
    做"预期 vs 实际"，产出**新状态**（成功前移 / 失败全段隔离 / TTL 超时永久失败）；
  * 能力上限：`cap_of(status)` → `AnchorCap`（verdict 上限 / `full_checks_ran` / `degrade_reason` /
    是否永久）+ `cap_for_seqs` 取最严；`enforce()` 只消费它（§2.3 第 1/3/4 条）；
  * 监控：`window_metrics(...)`（unanchored 比例 / pending 长度 / 对账延迟 p99）+
    `circuit_breaker_recommended(...)`（**只给建议，默认不停写**，§2.3 第 5 条）。

设计约束（与 `anchor_root.py` / `emission_lock.py` 同一姿态）：

  * **无 I/O、无时钟、无随机**：时间一律由调用方传入（`now_ts` / `pending_since_ts`）；
    时间缺失时 TTL 判定落"未验证"（`None`），不猜、不默认过期；
  * **无持久化、无调度**：pending 队列的落盘与定时对账是调用方职责，本模块只给状态值；
  * **不改既有冻结契约**：不新增 `REJECT_CAUSES`，不改 `DEGRADE_REASON_OF` /
    `DEGRADE_REASON_PREDICATE_ORDER` / `DEGRADE_REASON_LABELS`（见 `docs/UNANCHORED-WINDOW.md` §3/§8-2）；
  * **终态不复活**：`quarantined` / `anchor_failed` 是永久值；跨窗口 epoch 管理不在本层（§8-4）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence

from .anchor_root import Checkpoint

__all__ = [
    "ANCHOR_STATUSES",
    "DEFAULT_STOP_WRITES_ON_BREACH",
    "DEFAULT_TTL_SECONDS",
    "STATUS_RANK",
    "TTL_MAX_SECONDS",
    "TTL_MIN_SECONDS",
    "AnchorCap",
    "AnchorStatus",
    "AnchorWindowState",
    "CircuitBreakerAdvice",
    "CircuitBreakerThresholds",
    "cap_for_seq",
    "cap_for_seqs",
    "cap_of",
    "circuit_breaker_recommended",
    "reconcile",
    "register_write",
    "status_of",
    "strictest_cap",
    "ttl_expired",
    "ttl_remaining",
    "window_metrics",
]

_HEX_DIGITS = frozenset("0123456789abcdef")


# --------------------------------------------------------------------------- #
# 1. 状态与常量
# --------------------------------------------------------------------------- #
class AnchorStatus:
    """四个锚定状态（封闭集合，取值即字符串，便于直接进 JSON / 审计）。"""

    ANCHORED = "anchored"
    UNANCHORED = "unanchored"
    QUARANTINED = "quarantined"
    ANCHOR_FAILED = "anchor_failed"


#: 封闭状态集合（顺序 = 文档顺序，不是严重度顺序）。
ANCHOR_STATUSES: tuple[str, ...] = (
    AnchorStatus.ANCHORED,
    AnchorStatus.UNANCHORED,
    AnchorStatus.QUARANTINED,
    AnchorStatus.ANCHOR_FAILED,
)

#: 严重度：`cap_for_seqs` 取最大值；`quarantined` 最严（永久 + 口径上不可引用）。
STATUS_RANK: dict[str, int] = {
    AnchorStatus.ANCHORED: 0,
    AnchorStatus.UNANCHORED: 1,
    AnchorStatus.ANCHOR_FAILED: 2,
    AnchorStatus.QUARANTINED: 3,
}

#: SPEC §2.3-1 的建议窗口 24–72h；本模块不强制（越界只记录，调用方按业务风险定）。
TTL_MIN_SECONDS = 24 * 60 * 60
TTL_MAX_SECONDS = 72 * 60 * 60
#: 缺省 TTL（48h，SPEC 建议区间的中点）。
DEFAULT_TTL_SECONDS = 48 * 60 * 60
#: 停写**不是**默认行为（SPEC §2.3-5「停写是最后手段」）；这里显式写成常量，防止将来被"优化"成默认。
DEFAULT_STOP_WRITES_ON_BREACH = False


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    """整型 + 下界强校验（`bool` 不算 int：`True` 会被静默当成 1）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(name: str, value: object) -> float:
    """有限数值强校验（拒绝 bool / NaN / inf：NaN 会让所有比较静默为 False）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _is_hex64(value: object) -> bool:
    """是否是 64 位十六进制 sha256 摘要（大小写不敏感；与 `anchor_root` 同口径）。"""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_DIGITS for ch in value.lower())


@dataclass(frozen=True)
class AnchorWindowState:
    """一段账本序号区间上的锚定状态（**不可变值**；所有转移都返回新对象）。

    字段语义（半开区间，只看序号、不看记录内容）：

      * `anchored_seq_end` —— `seq < 它` 已通过外锚对账；只在 `reconcile` 成功时增加
        （对账失败落在已锚定区间内时会**缩回**断裂点，见 `docs/UNANCHORED-WINDOW.md` §2.3）；
      * `pending_from` —— pending 对账窗口起点（= 最近一次通过的 `checkpoint.seq_end`）；
      * `pending_since_ts` —— **调用方给的时间**：窗口内**最早**一条未对账记录的写入 ts；
        `None` = 时间未提供 ⇒ TTL 不判定（不猜）；
      * `quarantined_from` —— 对账失败的断裂点；`seq >= 它` **全部**隔离（不是单条）；
      * `anchor_failed_from` —— TTL 失败起点；`seq >= 它` 永久 `anchor_failed`；
      * `ttl_seconds` —— 对账 TTL（SPEC 建议 24–72h，见 `TTL_MIN_SECONDS/TTL_MAX_SECONDS`）。

    不变式（构造期强校验，不静默纠正）：
    `0 <= anchored_seq_end <= pending_from`；两个终态边界 `>= pending_from`；`ttl_seconds > 0`。
    终态一旦置位不被任何输入清除 —— `reconcile` 在终态上幂等短路。
    """

    anchored_seq_end: int = 0
    pending_from: int = 0
    pending_since_ts: Optional[float] = None
    quarantined_from: Optional[int] = None
    anchor_failed_from: Optional[int] = None
    ttl_seconds: float = float(DEFAULT_TTL_SECONDS)

    def __post_init__(self) -> None:
        anchored_end = _require_int("anchored_seq_end", self.anchored_seq_end)
        pending_from = _require_int("pending_from", self.pending_from)
        if anchored_end > pending_from:
            raise ValueError(
                f"anchored_seq_end ({anchored_end}) must be <= pending_from ({pending_from})"
            )
        if self.pending_since_ts is not None:
            object.__setattr__(
                self, "pending_since_ts", _require_number("pending_since_ts", self.pending_since_ts)
            )
        for name in ("quarantined_from", "anchor_failed_from"):
            value = getattr(self, name)
            if value is None:
                continue
            boundary = _require_int(name, value)
            if boundary < pending_from:
                raise ValueError(
                    f"{name} ({boundary}) must be >= pending_from ({pending_from}): "
                    "a terminal boundary may not sit inside the pending window's start"
                )
        object.__setattr__(self, "ttl_seconds", _require_number("ttl_seconds", self.ttl_seconds))
        if self.ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be > 0, got {self.ttl_seconds!r}")

    # ---- 便捷性质（只读，不改状态） ------------------------------------- #
    @property
    def is_terminal(self) -> bool:
        """是否已进终态（`quarantined` / `anchor_failed`）——终态不可复活。"""
        return self.quarantined_from is not None or self.anchor_failed_from is not None

    @property
    def ttl_in_spec_range(self) -> bool:
        """TTL 是否落在 SPEC 建议的 24–72h（越界不报错，只作为口径提示）。"""
        return TTL_MIN_SECONDS <= self.ttl_seconds <= TTL_MAX_SECONDS


def _require_state(state: object) -> AnchorWindowState:
    if not isinstance(state, AnchorWindowState):
        raise TypeError(f"state must be AnchorWindowState, got {type(state).__name__}")
    return state


def status_of(state: AnchorWindowState, seq: int) -> str:
    """按序号返回锚定状态（纯函数、全函数：任何 `seq >= 0` 都有答案）。

    判定顺序（终态优先，与 `docs/UNANCHORED-WINDOW.md` §1.1 一致）：

      1. `seq >= quarantined_from` → `quarantined`（最严格；失效是硬证据）
      2. `seq >= anchor_failed_from` → `anchor_failed`
      3. `seq < anchored_seq_end` → `anchored`
      4. 其余 → `unanchored`（pending 窗口内，等待对账 / TTL）
    """
    state = _require_state(state)
    seq = _require_int("seq", seq)
    if state.quarantined_from is not None and seq >= state.quarantined_from:
        return AnchorStatus.QUARANTINED
    if state.anchor_failed_from is not None and seq >= state.anchor_failed_from:
        return AnchorStatus.ANCHOR_FAILED
    if seq < state.anchored_seq_end:
        return AnchorStatus.ANCHORED
    return AnchorStatus.UNANCHORED


# --------------------------------------------------------------------------- #
# 2. 能力上限（cap）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AnchorCap:
    """一条记录"最高能到哪"（`enforce()` / `emit_answer()` 只消费这个结构）。

    字段语义：

      * `verdict_cap` —— 允许的最高 verdict（`anchored` = `verified`，其余 = `degraded`）；
      * `allow_verified` —— 是否允许 `verified`（三态非 anchored 一律 `False`）；
      * `full_checks_ran` —— 必须写进 `coverage.full_checks_ran` 的值（非 anchored 强制 `False`：
        "外锚都没对上"时不得声称贵检查全部通过，语域按 §4.1 格序压到 `hedged`）；
      * `degrade_reason` —— 封闭三值之一，或 `None`（anchored）；
      * `upgrade_allowed` —— 将来是否还能前移到 `anchored`；
      * `permanent` —— 是否永久（`quarantined` / `anchor_failed`）；
      * `reference_allowed` —— **口径**字段：是否允许作为依据对外引用 / 进检索。
        注意：`enforce()` **不**据它改判（不新增 `rejected_cause`，见 §3 与 §8-3）。
    """

    status: str
    verdict_cap: str
    allow_verified: bool
    full_checks_ran: bool
    degrade_reason: Optional[str]
    upgrade_allowed: bool
    permanent: bool
    reference_allowed: bool


#: `status → cap` 的唯一真值表（改这里就是改契约；文档 `docs/UNANCHORED-WINDOW.md` §3 同表）。
_CAP_TABLE: dict[str, AnchorCap] = {
    AnchorStatus.ANCHORED: AnchorCap(
        status=AnchorStatus.ANCHORED,
        verdict_cap="verified",
        allow_verified=True,
        full_checks_ran=True,
        degrade_reason=None,
        upgrade_allowed=True,
        permanent=False,
        reference_allowed=True,
    ),
    AnchorStatus.UNANCHORED: AnchorCap(
        status=AnchorStatus.UNANCHORED,
        verdict_cap="degraded",
        allow_verified=False,
        full_checks_ran=False,
        degrade_reason="unanchored_window",
        upgrade_allowed=True,
        permanent=False,
        reference_allowed=True,
    ),
    AnchorStatus.ANCHOR_FAILED: AnchorCap(
        status=AnchorStatus.ANCHOR_FAILED,
        verdict_cap="degraded",
        allow_verified=False,
        full_checks_ran=False,
        degrade_reason="anchor_failed",
        upgrade_allowed=False,
        permanent=True,
        reference_allowed=True,
    ),
    AnchorStatus.QUARANTINED: AnchorCap(
        status=AnchorStatus.QUARANTINED,
        verdict_cap="degraded",
        allow_verified=False,
        full_checks_ran=False,
        degrade_reason="quarantined",
        upgrade_allowed=False,
        permanent=True,
        reference_allowed=False,
    ),
}

#: `degrade_reason` 的封闭三值（`enforce` 侧不做映射表，直接用 cap 里的值）。
ANCHOR_DEGRADE_REASONS: tuple[str, ...] = (
    "unanchored_window",
    "anchor_failed",
    "quarantined",
)


def cap_of(status: str) -> AnchorCap:
    """状态 → cap（封闭映射；未知状态 `ValueError`，不返回默认值）。"""
    if status not in _CAP_TABLE:
        raise ValueError(f"unknown anchor status {status!r} (expect one of {ANCHOR_STATUSES})")
    return _CAP_TABLE[status]


def cap_for_seq(state: AnchorWindowState, seq: int) -> AnchorCap:
    """单条记录的 cap = `cap_of(status_of(state, seq))`。"""
    return cap_of(status_of(state, seq))


def strictest_cap(caps: Iterable[AnchorCap]) -> AnchorCap:
    """取最严 cap（`quarantined > anchor_failed > unanchored > anchored`）。

    空序列 → `anchored`（不设限）：没有引用就没有"被引记录未锚定"这回事。
    """
    strictest = _CAP_TABLE[AnchorStatus.ANCHORED]
    for cap in caps:
        if not isinstance(cap, AnchorCap):
            raise TypeError(f"caps must contain AnchorCap, got {type(cap).__name__}")
        if STATUS_RANK[cap.status] > STATUS_RANK[strictest.status]:
            strictest = cap
    return strictest


def cap_for_seqs(state: AnchorWindowState, seqs: Iterable[int]) -> AnchorCap:
    """多条被引记录取最严 cap（一条未对账 ⇒ 整条断言不得 verified）。

    顺序敏感但**结果与顺序无关**（取最大值），只做确定性遍历、不排序（不引入额外失败面）。
    """
    return strictest_cap(cap_for_seq(state, seq) for seq in seqs)


# --------------------------------------------------------------------------- #
# 3. 时间（全部由调用方给）
# --------------------------------------------------------------------------- #
def _pending_age_seconds(state: AnchorWindowState, now_ts: Optional[float]) -> Optional[float]:
    """窗口年龄（秒）；时间缺失或窗口已关闭（终态）返回 `None`（**不猜**）。"""
    if state.is_terminal:
        return None
    if state.pending_since_ts is None or now_ts is None:
        return None
    return _require_number("now_ts", now_ts) - state.pending_since_ts


def ttl_expired(state: AnchorWindowState, now_ts: Optional[float]) -> Optional[bool]:
    """TTL 是否已到期：`True / False`，时间缺失 → `None`（未验证）。

    判定：`now_ts - pending_since_ts >= ttl_seconds`（到达即到期）。终态恒 `False`
    （已经判过了，不需要再"过期"）。
    """
    state = _require_state(state)
    if state.is_terminal:
        return False
    age = _pending_age_seconds(state, now_ts)
    if age is None:
        return None
    return age >= state.ttl_seconds


def ttl_remaining(state: AnchorWindowState, now_ts: Optional[float]) -> Optional[float]:
    """距 TTL 到期还有多少秒（可为负）；时间缺失 → `None`。"""
    state = _require_state(state)
    age = _pending_age_seconds(state, now_ts)
    if age is None:
        return None
    return state.ttl_seconds - age


# --------------------------------------------------------------------------- #
# 4. 状态转移（写入 / 对账）
# --------------------------------------------------------------------------- #
def register_write(
    state: AnchorWindowState, *, seq: int, ts: Optional[float] = None
) -> AnchorWindowState:
    """写入路径（SPEC §2.3 第 1 句）：新记录进 pending 对账队列。

    纯函数、**不做"能不能写"的判断**（外锚不可用不停写，§2.3 第 6 条）：

      * `seq >= pending_from` 合法；落在已锚定区间 → `ValueError`
        （已锚定区间被追加 = 账本被改写，必须走 `reconcile` 失败路径，不允许静默接受）；
      * 首次写入固定 `pending_since_ts = ts`（**不**被后续写入重置：TTL 从窗口最早一条起算，
        否则持续写入可无限推迟 TTL）；
      * 终态状态不接收新写入（`seq` 必落在 `>= anchor_failed_from` ⇒ 该记录也已永久失败；
        此时返回原状态，调用方据 `status_of` 如实呈现）。
    """
    state = _require_state(state)
    seq = _require_int("seq", seq)
    if state.is_terminal:
        # 终态区间内写入不会"复活"：状态不变（写入本身仍成功，SEE §2.3-6「不停写」）
        return state
    if seq < state.pending_from:
        raise ValueError(
            f"seq {seq} is inside the anchored range [0, {state.pending_from}): "
            "appending to anchored records means the ledger was rewritten; "
            "use reconcile() failure path instead"
        )
    if state.pending_since_ts is not None or ts is None:
        return state
    return replace(state, pending_since_ts=_require_number("ts", ts))


def _expected_root_of(expected: object) -> Optional[str]:
    """把外锚持有的期望 root 归一成小写 hex64（`Checkpoint` / 字符串 / 带 `.root` 的对象）。"""
    if expected is None:
        return None
    if isinstance(expected, str):
        if not _is_hex64(expected):
            raise ValueError(f"expected root must be a 64-char hex sha256 digest, got {expected!r}")
        return expected.lower()
    root = getattr(expected, "root", None)
    if isinstance(root, str) and _is_hex64(root):
        return root.lower()
    raise TypeError(
        "expected must be a Checkpoint, a 64-char hex root string, or None, "
        f"got {type(expected).__name__}"
    )


def _verification_ok(verification: object) -> Optional[bool]:
    """把 `verify_checkpoint` 的结论归一成 `True / False / None`。

    `None` = **本轮没有对账结论**（外锚仍不可用）⇒ 只走 TTL 路径。接受：
    `None` / `bool` / 任何带 `ok: bool` 的对象（`anchor_root.CheckpointVerification`）。
    """
    if verification is None:
        return None
    if isinstance(verification, bool):
        return verification
    ok = getattr(verification, "ok", None)
    if isinstance(ok, bool):
        return ok
    raise TypeError(
        "actual_verification must be None, a bool, or an object with .ok: bool "
        f"(e.g. anchor_root.CheckpointVerification), got {type(verification).__name__}"
    )


def _break_seq_of(
    state: AnchorWindowState, verification: object, checkpoint: Optional[Checkpoint]
) -> int:
    """对账失败的断裂点（确定性三级回退；不猜"具体哪条坏了"）。

    1. `verification.seq`（`verify_checkpoint` 指的断裂位置）；
    2. `checkpoint.seq_start`（root 不匹配覆盖整个窗口 ⇒ 从窗口起点起算）；
    3. `state.pending_from`。
    """
    seq = getattr(verification, "seq", None)
    if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
        return seq
    if checkpoint is not None:
        return checkpoint.seq_start
    return state.pending_from


def reconcile(
    state: AnchorWindowState,
    *,
    now_ts: Optional[float] = None,
    expected: object = None,
    actual_verification: object = None,
    checkpoint: Optional[Checkpoint] = None,
) -> AnchorWindowState:
    """对账（SPEC §2.3 第 2/3/4 条）：纯函数，返回**新状态**，永不修改入参。

    三种调用形态：

      1. **成功**：`expected` + `actual_verification=verify_checkpoint(...)` + `checkpoint`
         → 要求 `ok is True` 且 `expected == checkpoint.root`；前移
         `anchored_seq_end = checkpoint.seq_end`（旧区间保持 anchored）。
      2. **失败**：`actual_verification` 给出但 `ok is False`，或 `expected != checkpoint.root`
         → `quarantined_from = 断裂点`，**断裂点之后全部隔离**；锚定区间缩回
         `min(anchored_seq_end, 断裂点)`（断裂点落在已锚定区间内 = 此前那次通过被推翻）。
      3. **无结论**：`actual_verification=None`（外锚仍不可用）→ 只看 TTL：
         `now_ts - pending_since_ts >= ttl_seconds` ⇒ `anchor_failed_from = pending_from`
         （永久不得升级为事实）；否则状态不变（继续 pending，**不影响可写性**）。

    优先级与幂等：

      * 终态（`quarantined` / `anchor_failed`）→ 原样返回（"永久"是产品语义，不是实现懒）；
      * 同一轮"失败"与"TTL 超时"同时成立 → 取 `quarantined`（硬证据优先，且更严）；
      * 时间缺失 / `now_ts=None` → TTL 不判定（`ttl_expired` 返回 `None`），状态不变。

    参数校验（`ValueError` / `TypeError`，不静默回退）：
      成功必须给 `checkpoint`（前移到哪不能猜）；`checkpoint.seq_end` 倒退 → `ValueError`；
      `expected` 给了但 `actual_verification` 没给 → `ValueError`（无法对账）。
    """
    state = _require_state(state)
    now = None if now_ts is None else _require_number("now_ts", now_ts)
    if checkpoint is not None and not isinstance(checkpoint, Checkpoint):
        raise TypeError(f"checkpoint must be anchor_root.Checkpoint or None, got {type(checkpoint).__name__}")
    expected_root = _expected_root_of(expected)
    ok = _verification_ok(actual_verification)
    if expected_root is not None and ok is None:
        # 期望有、结论没有 ⇒ 无从对账。静默当成"还没对上"会把"漏跑 verify_checkpoint"藏起来。
        raise ValueError(
            "reconcile: expected root given without actual_verification — "
            "caller must pass the verify_checkpoint() result (or None on both sides)"
        )

    # 1) 终态短路：永久就是永久，任何后续对账都不能把它"升级"回去。
    if state.is_terminal:
        return state

    # 2) 有对账结论才谈对账。
    if ok is not None:
        if expected_root is not None and checkpoint is None:
            raise ValueError(
                "reconcile: expected root given without checkpoint — nothing to compare against"
            )
        if ok and checkpoint is not None and expected_root is not None \
                and expected_root != checkpoint.root:
            # verification 说本地链成立，但它不是外锚承诺的那一条 ⇒ 依然是失败（不信任何一侧）
            ok = False

        if ok:
            if checkpoint is None:
                raise ValueError(
                    "reconcile: successful reconciliation requires checkpoint "
                    "(can't advance anchored_seq_end without knowing where to)"
                )
            if checkpoint.seq_end < state.anchored_seq_end:
                raise ValueError(
                    f"checkpoint.seq_end ({checkpoint.seq_end}) < anchored_seq_end "
                    f"({state.anchored_seq_end}): coverage may not move backwards"
                )
            # 终态已在上面短路 ⇒ 这里两个终态边界必为 None；不写 replace(..., None)：
            # 语义上"成功对账"从不负责清除终态。
            return replace(
                state,
                anchored_seq_end=checkpoint.seq_end,
                pending_from=checkpoint.seq_end,
                pending_since_ts=None,
            )

        # 失败：断裂点之后**全部**隔离（单条隔离会让下游仍被引用）
        break_seq = _break_seq_of(state, actual_verification, checkpoint)
        # `pending_since_ts` 故意**保留**：它是"失败那个窗口从何时开始"的审计证据；
        # 窗口已关闭（终态），指标层对终态的窗口年龄返回 None（见 `_pending_age_seconds`）。
        return replace(
            state,
            anchored_seq_end=min(state.anchored_seq_end, break_seq),
            pending_from=break_seq,
            quarantined_from=break_seq,
        )

    # 3) 无对账结论：外锚仍不可用 → 只更新 TTL（不停写、不影响可写性）
    expired = ttl_expired(state, now)
    if expired:
        return replace(state, anchor_failed_from=state.pending_from)
    return state


# --------------------------------------------------------------------------- #
# 5. 监控（指标只读；熔断只给建议）
# --------------------------------------------------------------------------- #
def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """最近秩百分位（`ceil`，无插值）——确定性，与 `pipeline._percentile` 同口径。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return round(ordered[rank - 1], 4)


def _window_counts(
    state: AnchorWindowState, total_records: Optional[int]
) -> tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]:
    """按区间切分计数：`(total, anchored, unanchored, quarantined, anchor_failed)`。

    切分点（O(1)，不逐条遍历，也不需要记录内容）：

      * 非终态：`[0, anchored_end)` anchored，`[anchored_end, total)` unanchored（= pending 队列）；
      * 终态：`[0, anchored_end)` anchored，`[anchored_end, 断裂点)` unanchored，
        `[断裂点, total)` 全部落终态（隔离或 TTL 失败）。

    四段之和恒等于 `total`（调用方可据此自检；不是"估计"）。
    """
    if total_records is None:
        return None, None, None, None, None
    total = _require_int("total_records", total_records)
    anchored = min(state.anchored_seq_end, total)
    if state.quarantined_from is not None or state.anchor_failed_from is not None:
        boundary = state.quarantined_from
        if boundary is None:
            boundary = state.anchor_failed_from
        cut = min(boundary, total)
        anchored = min(anchored, cut)
        unanchored = max(0, cut - anchored)
        terminal = max(0, total - cut)
        if state.quarantined_from is not None:
            return total, anchored, unanchored, terminal, 0
        return total, anchored, unanchored, 0, terminal
    return total, anchored, max(0, total - anchored), 0, 0


def window_metrics(
    state: AnchorWindowState,
    *,
    now_ts: Optional[float] = None,
    total_records: Optional[int] = None,
    reconcile_latencies_ms: Sequence[float] = (),
) -> dict:
    """监控指标（SPEC §2.3 第 5 条）：unanchored 比例 / pending 队列长度 / 对账延迟 p99。

    **只读**：不改状态、不 raise（除入参类型错误）、不读时钟。缺输入 → 相应字段 `None`
    （"没测到"不是"正常"，也不是"超阈值"）。

    返回键（顺序固定）：

      * `total_records` / `anchored_records` / `unanchored_records` /
        `quarantined_records` / `anchor_failed_records` —— 条数（需 `total_records`）；
      * `unanchored_ratio` —— `unanchored_records / total_records`（`total=0` → `None`）；
      * `pending_length` —— pending 队列长度（终态下为 0）；
      * `pending_since_ts` / `pending_age_seconds` —— 窗口起点与年龄（调用方时钟）；
      * `ttl_seconds` / `ttl_remaining_seconds` / `ttl_expired`；
      * `reconcile_p99_ms` / `reconcile_samples` —— 对账延迟 p99 与样本数。
    """
    state = _require_state(state)
    latencies: list[float] = []
    for value in reconcile_latencies_ms:
        number = _require_number("reconcile_latencies_ms[]", value)
        if number < 0:
            raise ValueError(f"reconcile latency must be >= 0, got {value!r}")
        latencies.append(number)

    total, anchored, unanchored, quarantined, anchor_failed = _window_counts(state, total_records)
    ratio = None
    if total is not None and total > 0:
        ratio = round(unanchored / total, 6)

    return {
        "total_records": total,
        "anchored_records": anchored,
        "unanchored_records": unanchored,
        "quarantined_records": quarantined,
        "anchor_failed_records": anchor_failed,
        "unanchored_ratio": ratio,
        "pending_length": unanchored,
        "pending_since_ts": state.pending_since_ts,
        "pending_age_seconds": _pending_age_seconds(state, now_ts),
        "ttl_seconds": state.ttl_seconds,
        "ttl_remaining_seconds": ttl_remaining(state, now_ts),
        "ttl_expired": ttl_expired(state, now_ts),
        "reconcile_p99_ms": _percentile(latencies, 99),
        "reconcile_samples": len(latencies),
    }


@dataclass(frozen=True)
class CircuitBreakerThresholds:
    """熔断阈值（`circuit_breaker_recommended` 的入参；**阈值不是裁决**）。

    `sustained_windows` 必须 `>= 2`：等于 1 就是"一次超阈值就停写"，与 SPEC §2.3-5
    「持续超阈值才熔断」冲突，构造期直接拒绝。
    """

    unanchored_ratio: float = 0.5
    pending_length: int = 1000
    reconcile_p99_ms: float = 10 * 60 * 1000
    sustained_windows: int = 3

    def __post_init__(self) -> None:
        ratio = _require_number("unanchored_ratio", self.unanchored_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"unanchored_ratio must be within [0, 1], got {self.unanchored_ratio!r}")
        _require_int("pending_length", self.pending_length)
        if _require_number("reconcile_p99_ms", self.reconcile_p99_ms) <= 0:
            raise ValueError("reconcile_p99_ms must be > 0")
        # 1 = "一次超阈值就停写"，与 SPEC §2.3-5「持续超阈值才熔断」冲突，构造期直接拒绝
        _require_int("sustained_windows", self.sustained_windows, minimum=2)


@dataclass(frozen=True)
class CircuitBreakerAdvice:
    """熔断**建议**（不是动作）。`recommended=False` 是默认，`stop_writes_by_default` 恒 `False`。"""

    recommended: bool
    breaches: tuple[str, ...]
    unmeasured: tuple[str, ...]
    consecutive_breaches: int
    required_consecutive: int
    stop_writes_by_default: bool = DEFAULT_STOP_WRITES_ON_BREACH
    note: str = "停写是最后手段：本建议不改变任何状态，是否停写由调用方/人工裁决。"


def circuit_breaker_recommended(
    metrics: dict,
    thresholds: Optional[CircuitBreakerThresholds] = None,
    *,
    prior_breaches: int = 0,
) -> CircuitBreakerAdvice:
    """是否**建议**熔断停写（SPEC §2.3-5：持续超阈值才熔断，停写是最后手段）。

    纯函数：只读 `metrics`、返回建议对象，**不改状态、不停写、不抛业务异常**。

      * `breaches` —— 本轮超阈值的指标名（`unanchored_ratio` / `pending_length` /
        `reconcile_p99_ms`），固定顺序；
      * `unmeasured` —— 指标为 `None`（没测到）的项：既不算 breach 也不算正常；
      * `consecutive_breaches = prior_breaches + 1`（本轮有 breach 时）否则 `0`；
      * `recommended = consecutive_breaches >= required_consecutive`。

    `prior_breaches` 由调用方维护（本模块无状态）。`recommended=True` **不等于**停写：
    调用方仍须按 §2.3-5 由人裁决，并把理由写进审计。
    """
    if not isinstance(metrics, dict):
        raise TypeError(f"metrics must be a dict from window_metrics(), got {type(metrics).__name__}")
    th = thresholds or CircuitBreakerThresholds()
    if not isinstance(th, CircuitBreakerThresholds):
        raise TypeError("thresholds must be CircuitBreakerThresholds or None")
    prior = _require_int("prior_breaches", prior_breaches)

    checks = (
        ("unanchored_ratio", th.unanchored_ratio),
        ("pending_length", th.pending_length),
        ("reconcile_p99_ms", th.reconcile_p99_ms),
    )
    breaches: list[str] = []
    unmeasured: list[str] = []
    for name, limit in checks:
        value = metrics.get(name)
        if value is None:
            unmeasured.append(name)
            continue
        if _require_number(name, value) > float(limit):
            breaches.append(name)

    consecutive = prior + 1 if breaches else 0
    return CircuitBreakerAdvice(
        recommended=consecutive >= th.sustained_windows,
        breaches=tuple(breaches),
        unmeasured=tuple(unmeasured),
        consecutive_breaches=consecutive,
        required_consecutive=th.sustained_windows,
    )

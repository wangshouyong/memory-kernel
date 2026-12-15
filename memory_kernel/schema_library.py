# SPDX-License-Identifier: Apache-2.0
"""图式库 v1（internal-task / SPEC §6 学习层 · N10「图式单点故障」）。

契约：`docs/SCHEMA-LIBRARY.md`（本文档是行为权威，改行为先改契约）。

为什么需要这一层
────────────────
N10 的裁定是**结构精确匹配 + fallback 上限 + 覆盖率指标**：图式（schema）= 某类断言的
"已有证明步骤序列"，命中就复用、未命中就**退回从头构造证明**。要让它可审计，必须做到三件事：

1. **匹配只能是精确的**：键 = `(claim_type, obligation_set_signature)`，逐字段相等才算命中。
   本模块没有相似度、没有距离、没有匹配阈值参数（也不得新增）；未命中**不存在**"最近图式"这条
   第三条路。理由：模糊回退会把 N10 的"图式单点故障"从**有指标的 fallback** 变成**静默的错误复用**。
2. **统计只能排序**：命中/回退/未命中的计数只允许影响 `rank()` 的顺序，不得影响"哪个键命中"。
   统计也不会改变任何判定——本层是学习层的消费者，不是执法层。
3. **退化要能被说清**：覆盖率/`fallback` 率分母为 0 时输出 **unmeasured**（不是 0、也不是 1）；
   样本量不足 `n_min` 时同样 unmeasured，**不报假降级**；只有"已测 + 超阈值"才产出一条
   `SchemaLibraryDegraded` 告警对象。

边界（严格）
────────────
纯数据结构 + 纯函数：**无 I/O、无时钟、无网络、无随机、不落盘**。
`created_at` 由调用方按逻辑时间给，本层不读时钟、不解析、不比较它；统计持久化只走
`to_dict()` / `from_dict()`（纯数据）。本模块**不被任何默认路径 import**（默认零变化）。

另：`memory_kernel/engine_cache.py` 追加的两个纯函数（`decayed_weight` / `stale_after`）属 SPEC §6
的**性能启发式**——缓存衰减**不承担记忆语义、不改变任何判定**，与本模块的统计是两件事。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Optional, Union

__all__ = [
    "DEFAULT_THRESHOLDS",
    "DuplicateSchemaError",
    "FallbackDecision",
    "OUTCOME_FALLBACK",
    "OUTCOME_HIT",
    "OUTCOME_MISS",
    "SCHEMA_LIBRARY_SCHEME",
    "SchemaEntry",
    "SchemaKey",
    "SchemaLibrary",
    "SchemaLibraryDegraded",
    "SchemaStats",
    "SchemaThresholds",
    "UNMEASURED",
    "fallback_decision",
    "is_unmeasured",
]

#: 序列化方案标签（`to_dict()["scheme"]`）；`from_dict()` 逐字校验。
SCHEMA_LIBRARY_SCHEME = "schema-library-v1"

#: 义务集签名形状：64 位小写 hex，与 `canon.sign()` 的 sha256 hexdigest
#: （即 `repair.sign_obligation_set()` 的返回值）同形状。
SIGNATURE_RE = re.compile(r"^[0-9a-f]{64}$")

#: 三种互斥终态（契约 §4.1）。
OUTCOME_HIT = "hit"
OUTCOME_FALLBACK = "fallback"
OUTCOME_MISS = "miss"
OUTCOMES = frozenset({OUTCOME_HIT, OUTCOME_FALLBACK, OUTCOME_MISS})

#: `unmeasured_reason` 的封闭取值（契约 §4.3）。
REASON_NO_OBSERVATIONS = "no_observations"
REASON_N_BELOW_MIN = "n_below_min"

#: 退化告警的固定 kind / severity（契约 §7；warning 而非 critical，见契约 §8）。
ALERT_KIND = "schema_library_degraded"
ALERT_SEVERITY = "warning"

#: 精确未命中时的固定原因码（契约 §6.1）。
REASON_NO_EXACT_SCHEMA = "no_exact_schema"


# --------------------------------------------------------------------------- #
# unmeasured 哨兵
# --------------------------------------------------------------------------- #
class _Unmeasured:
    """「未测量」占位：既不是 0 也不是 1。

    `bool()` 显式抛错是刻意的：`if lib.coverage():` 会把"没测过"读成"命中率 0"，
    这正是 SPEC §6.1「unmeasured 不得当 0」禁止的形态；调用方必须写
    `if lib.coverage() is UNMEASURED:`。
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "unmeasured"

    def __bool__(self) -> bool:
        raise TypeError(
            "unmeasured is not a number; compare with `is UNMEASURED` "
            "(do not treat it as 0 or 1)"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Unmeasured)

    def __hash__(self) -> int:
        return hash(_Unmeasured)


#: 单例（模块级不可变哨兵）。
UNMEASURED = _Unmeasured()


def is_unmeasured(value: object) -> bool:
    """是否为 unmeasured 哨兵（`0.0` / `1.0` / `None` 都不算）。"""
    return isinstance(value, _Unmeasured)


# --------------------------------------------------------------------------- #
# 校验助手（拒绝而不是归一化：归一化会把两个不同的键悄悄合并 = 伪造匹配）
# --------------------------------------------------------------------------- #
def _require_plain_str(value: object, *, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where} must be str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{where} must be non-empty")
    if value != value.strip():
        raise ValueError(f"{where} must not have leading/trailing whitespace, got {value!r}")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{where} must not contain newlines, got {value!r}")
    return value


def _require_signature(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"obligation_set_signature must be str, got {type(value).__name__}"
        )
    if not SIGNATURE_RE.fullmatch(value):
        raise ValueError(
            "obligation_set_signature must be 64 lowercase hex chars "
            f"(sha256 hexdigest shape, see docs/SCHEMA-LIBRARY.md §2.1), got {value!r}"
        )
    return value


def _require_non_negative_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be int (not bool), got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where} must be >= 0, got {value}")
    return value


def _require_unit_interval(value: object, *, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where} must be finite, got {value!r}")
    if number < 0.0 or number > 1.0:
        raise ValueError(f"{where} must be within [0, 1], got {value!r}")
    return number


# --------------------------------------------------------------------------- #
# 键 / 条目 / 统计 / 阈值 / 告警 / 决策
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SchemaKey:
    """图式键（契约 §2）：**结构精确匹配** = 两个字段逐字段相等。

    * `claim_type`：断言类型（非空、无首尾空白、无换行）；
    * `obligation_set_signature`：本次执法配置下的义务集签名（64 位小写 hex，
      与 `repair.sign_obligation_set()` 同形状）。

    两者缺一不可：只按 `claim_type` 命中会把"义务集变了但类型没变"的图式错误复用（P5「义务不替换」
    在性能层被绕过）；只按签名命中会让不同断言类型共用一套证明步骤。
    """

    claim_type: str
    obligation_set_signature: str

    def __post_init__(self) -> None:
        _require_plain_str(self.claim_type, where="claim_type")
        _require_signature(self.obligation_set_signature)

    def as_dict(self) -> dict:
        return {
            "claim_type": self.claim_type,
            "obligation_set_signature": self.obligation_set_signature,
        }

    @classmethod
    def from_dict(cls, data: object) -> "SchemaKey":
        if not isinstance(data, dict):
            raise TypeError(f"SchemaKey.from_dict expects a dict, got {type(data).__name__}")
        extra = set(data) - {"claim_type", "obligation_set_signature"}
        if extra:
            raise ValueError(f"SchemaKey.from_dict: unexpected keys {sorted(extra)}")
        missing = {"claim_type", "obligation_set_signature"} - set(data)
        if missing:
            raise ValueError(f"SchemaKey.from_dict: missing keys {sorted(missing)}")
        return cls(claim_type=data["claim_type"],
                   obligation_set_signature=data["obligation_set_signature"])


@dataclass(frozen=True)
class SchemaEntry:
    """一条图式：键 + **有序**证明步骤 + 调用方逻辑时间（契约 §3）。

    `proof_steps` 的**顺序即语义**（不排序/不去重/不规范化）；本层不解释、不执行它。
    """

    key: SchemaKey
    proof_steps: tuple
    created_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, SchemaKey):
            raise TypeError(f"key must be SchemaKey, got {type(self.key).__name__}")
        steps = self.proof_steps
        if isinstance(steps, (str, bytes)):
            raise TypeError("proof_steps must be a sequence of str, not a single string")
        if not isinstance(steps, (tuple, list)):
            raise TypeError(
                f"proof_steps must be a tuple/list of str, got {type(steps).__name__}"
            )
        if not steps:
            raise ValueError("proof_steps must be non-empty (a schema with no steps is not a proof)")
        checked: list[str] = []
        for idx, step in enumerate(steps):
            checked.append(_require_plain_str(step, where=f"proof_steps[{idx}]"))
        _require_plain_str(self.created_at, where="created_at")
        # 只做"list → tuple"的结构冻结，不改变顺序/内容。
        object.__setattr__(self, "proof_steps", tuple(checked))

    def as_dict(self) -> dict:
        return {
            "key": self.key.as_dict(),
            "proof_steps": list(self.proof_steps),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> "SchemaEntry":
        if not isinstance(data, dict):
            raise TypeError(f"SchemaEntry.from_dict expects a dict, got {type(data).__name__}")
        extra = set(data) - {"key", "proof_steps", "created_at"}
        if extra:
            raise ValueError(f"SchemaEntry.from_dict: unexpected keys {sorted(extra)}")
        missing = {"key", "proof_steps", "created_at"} - set(data)
        if missing:
            raise ValueError(f"SchemaEntry.from_dict: missing keys {sorted(missing)}")
        steps = data["proof_steps"]
        if not isinstance(steps, (list, tuple)):
            raise TypeError("SchemaEntry.from_dict: proof_steps must be a list/tuple")
        return cls(key=SchemaKey.from_dict(data["key"]),
                   proof_steps=tuple(steps),
                   created_at=data["created_at"])


@dataclass(frozen=True)
class SchemaStats:
    """统计快照（不可变；契约 §4）。

    `per_key_counts` 是**按 key 字典序**的 `((SchemaKey, 次数), ...)`——排序保证同一份统计的
    `to_dict()` 逐字节稳定；`per_key` 属性给出只读映射视图。
    统计只允许影响 `rank()` 的顺序（契约 §5）。
    """

    hits: int = 0
    fallbacks: int = 0
    misses: int = 0
    per_key_counts: tuple = ()

    def __post_init__(self) -> None:
        _require_non_negative_int(self.hits, where="hits")
        _require_non_negative_int(self.fallbacks, where="fallbacks")
        _require_non_negative_int(self.misses, where="misses")
        counts = self.per_key_counts
        if not isinstance(counts, (tuple, list)):
            raise TypeError(
                "per_key_counts must be a sequence of (SchemaKey, int) pairs, "
                f"got {type(counts).__name__}"
            )
        seen: dict[SchemaKey, int] = {}
        for idx, pair in enumerate(counts):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError(f"per_key_counts[{idx}] must be a (SchemaKey, int) pair")
            key, count = pair
            if not isinstance(key, SchemaKey):
                raise TypeError(f"per_key_counts[{idx}][0] must be SchemaKey")
            _require_non_negative_int(count, where=f"per_key_counts[{idx}][1]")
            if key in seen:
                raise ValueError(f"per_key_counts: duplicate key {key!r}")
            seen[key] = count
        # 规范化顺序（只排序，不改数值）→ 序列化与比较逐字节稳定。
        object.__setattr__(
            self, "per_key_counts",
            tuple(sorted(seen.items(), key=lambda item: (item[0].claim_type,
                                                         item[0].obligation_set_signature))),
        )

    @property
    def total(self) -> int:
        return self.hits + self.fallbacks + self.misses

    @property
    def n(self) -> int:
        """样本量（= `total`）。"""
        return self.total

    @property
    def per_key(self):
        """`SchemaKey -> 观测次数` 的只读视图（排序后的快照）。"""
        return MappingProxyType(dict(self.per_key_counts))

    def count_for(self, key: SchemaKey) -> int:
        for existing, count in self.per_key_counts:
            if existing == key:
                return count
        return 0

    def as_dict(self) -> dict:
        return {
            "hits": self.hits,
            "fallbacks": self.fallbacks,
            "misses": self.misses,
            "per_key": [{"key": key.as_dict(), "count": count}
                        for key, count in self.per_key_counts],
        }


@dataclass(frozen=True)
class SchemaThresholds:
    """退化判定阈值（默认值即契约 §6.2；未做线上标定）。"""

    fallback_rate: float = 0.30
    n_min: int = 50

    def __post_init__(self) -> None:
        _require_unit_interval(self.fallback_rate, where="fallback_rate")
        if isinstance(self.n_min, bool) or not isinstance(self.n_min, int):
            raise TypeError(f"n_min must be int (not bool), got {type(self.n_min).__name__}")
        if self.n_min < 1:
            raise ValueError(f"n_min must be >= 1, got {self.n_min}")


DEFAULT_THRESHOLDS = SchemaThresholds()


@dataclass(frozen=True)
class SchemaLibraryDegraded:
    """「图式库退化」告警对象（契约 §7）：纯数据，不发送、不写日志、不改状态。"""

    rate: float
    n: int
    threshold: float
    n_min: int
    kind: str = ALERT_KIND
    severity: str = ALERT_SEVERITY

    def __post_init__(self) -> None:
        _require_unit_interval(self.rate, where="rate")
        _require_non_negative_int(self.n, where="n")
        _require_unit_interval(self.threshold, where="threshold")
        if isinstance(self.n_min, bool) or not isinstance(self.n_min, int) or self.n_min < 1:
            raise ValueError(f"n_min must be an int >= 1, got {self.n_min!r}")
        if self.n < self.n_min:
            raise ValueError(
                f"degraded alert requires n >= n_min ({self.n} < {self.n_min}); "
                "insufficient samples must stay unmeasured"
            )
        _require_plain_str(self.kind, where="kind")
        _require_plain_str(self.severity, where="severity")

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "rate": self.rate,
            "n": self.n,
            "threshold": self.threshold,
            "n_min": self.n_min,
        }


@dataclass(frozen=True)
class FallbackDecision:
    """一次 schema 层请求的**读**决策（契约 §6.1）；不记账。"""

    needed: bool
    reason: Optional[str]
    key: SchemaKey
    entry: Optional[SchemaEntry]

    def __post_init__(self) -> None:
        if not isinstance(self.needed, bool):
            raise TypeError(f"needed must be bool, got {type(self.needed).__name__}")
        if not isinstance(self.key, SchemaKey):
            raise TypeError(f"key must be SchemaKey, got {type(self.key).__name__}")
        if self.needed:
            if self.reason != REASON_NO_EXACT_SCHEMA:
                raise ValueError(
                    f"fallback decision must carry reason {REASON_NO_EXACT_SCHEMA!r}, "
                    f"got {self.reason!r}"
                )
            if self.entry is not None:
                raise ValueError("fallback decision must not carry an entry (no exact match)")
        else:
            if self.reason is not None:
                raise ValueError(f"hit decision must not carry a reason, got {self.reason!r}")
            if self.entry is None:
                raise ValueError("hit decision must carry the matched entry")

    def as_dict(self) -> dict:
        return {
            "needed": self.needed,
            "reason": self.reason,
            "key": self.key.as_dict(),
            "entry": None if self.entry is None else self.entry.as_dict(),
        }


class DuplicateSchemaError(ValueError):
    """同一 key 重复注册（未显式 `replace=True`）——拒绝而不是静默覆盖。"""


# --------------------------------------------------------------------------- #
# 图式库
# --------------------------------------------------------------------------- #
class SchemaLibrary:
    """图式库：精确匹配 + 三态记账 + 覆盖率/退化判定 + 确定性排序（契约 §2–§7）。

    * **不是线程安全对象**：单写者模型，并发由调用方加锁（本层无 I/O，包一层锁即够）；
    * **不改判定**：库是旁路能力，命中只提供"复用哪套步骤"，结论仍由执法层重算；
    * **不落盘**：持久化只走 `to_dict()` / `from_dict()`。

    ```python
    lib = SchemaLibrary()
    lib.register(SchemaEntry(key=key, proof_steps=("anchor", "verbatim"),
                             created_at="2026-11-16T00:00:00Z"))
    decision = fallback_decision(key, lib)          # 纯读，不记账
    lib.record("hit" if not decision.needed else "fallback", key)
    ```
    """

    def __init__(self, entries: Iterable[SchemaEntry] = ()) -> None:
        self._entries: dict = {}
        self._hits = 0
        self._fallbacks = 0
        self._misses = 0
        self._per_key: dict = {}
        for entry in entries:
            self.register(entry)

    # ---- 条目 ------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, SchemaKey) and key in self._entries

    def keys(self) -> tuple:
        """已注册的键（**注册顺序**；`rank()` 才做统计排序）。"""
        return tuple(self._entries)

    def entries(self) -> tuple:
        """已注册的条目（注册顺序）。"""
        return tuple(self._entries.values())

    def register(self, entry: SchemaEntry, *, replace: bool = False) -> SchemaEntry:
        """注册图式。同 key 重复注册**拒绝**；只有显式 `replace=True` 才覆盖（契约 §2.1）。

        覆盖条目**不重置**统计：统计是"观测"，不是"条目属性"。
        """
        if not isinstance(entry, SchemaEntry):
            raise TypeError(f"entry must be SchemaEntry, got {type(entry).__name__}")
        if not isinstance(replace, bool):
            raise TypeError(f"replace must be bool, got {type(replace).__name__}")
        if entry.key in self._entries and not replace:
            raise DuplicateSchemaError(
                f"schema key already registered: {entry.key!r}; "
                "pass replace=True to overwrite explicitly"
            )
        self._entries[entry.key] = entry
        return entry

    def lookup(self, key: SchemaKey) -> Optional[SchemaEntry]:
        """**结构精确匹配**：逐字段相等才返回条目，否则 `None`（没有"相近"这条路）。"""
        if not isinstance(key, SchemaKey):
            raise TypeError(f"key must be SchemaKey, got {type(key).__name__}")
        return self._entries.get(key)

    # ---- 记账 ------------------------------------------------------------ #
    def record(self, outcome: str, key: SchemaKey) -> SchemaStats:
        """记一次终态（`hit` / `fallback` / `miss`，互斥且穷尽）；返回统计快照。"""
        if not isinstance(outcome, str) or outcome not in OUTCOMES:
            raise ValueError(
                f"outcome must be one of {sorted(OUTCOMES)}, got {outcome!r}"
            )
        if not isinstance(key, SchemaKey):
            raise TypeError(f"key must be SchemaKey, got {type(key).__name__}")
        if outcome == OUTCOME_HIT:
            self._hits += 1
        elif outcome == OUTCOME_FALLBACK:
            self._fallbacks += 1
        else:
            self._misses += 1
        self._per_key[key] = self._per_key.get(key, 0) + 1
        return self.stats()

    def stats(self) -> SchemaStats:
        return SchemaStats(hits=self._hits, fallbacks=self._fallbacks,
                           misses=self._misses,
                           per_key_counts=tuple(self._per_key.items()))

    # ---- 指标 ------------------------------------------------------------ #
    def coverage(self) -> Union[float, _Unmeasured]:
        """命中率 = `hits / (hits + fallbacks + misses)`；分母 0 → `UNMEASURED`。"""
        total = self.stats().total
        if total == 0:
            return UNMEASURED
        return self._hits / total

    def fallback_rate(self) -> Union[float, _Unmeasured]:
        """fallback 率 = `fallbacks / (hits + fallbacks + misses)`；分母 0 → `UNMEASURED`。"""
        total = self.stats().total
        if total == 0:
            return UNMEASURED
        return self._fallbacks / total

    def coverage_report(self, *, n_min: Optional[int] = None) -> dict:
        """覆盖率报告（带样本量与 unmeasured 口径；契约 §4.3）。

        `0 < n < n_min` 时 `measured=False`（点估计不得作为结论），但 `value` 仍如实给出。
        """
        return self._report("coverage", self.coverage(), n_min=n_min)

    def _report(self, metric: str, value, *, n_min: Optional[int]) -> dict:
        stats = self.stats()
        total = stats.total
        if n_min is None:
            n_min = DEFAULT_THRESHOLDS.n_min
        if isinstance(n_min, bool) or not isinstance(n_min, int) or n_min < 1:
            raise ValueError(f"n_min must be an int >= 1, got {n_min!r}")
        if total == 0:
            reason: Optional[str] = REASON_NO_OBSERVATIONS
        elif total < n_min:
            reason = REASON_N_BELOW_MIN
        else:
            reason = None
        return {
            "metric": metric,
            "value": None if is_unmeasured(value) else float(value),
            "n": total,
            "n_min": n_min,
            "measured": reason is None,
            "unmeasured_reason": reason,
        }

    # ---- 退化判定 -------------------------------------------------------- #
    def degradation_report(self, thresholds: Optional[SchemaThresholds] = None) -> dict:
        """退化报告（契约 §6.3 / §7）：`status ∈ {healthy, degraded, unmeasured}`。

        只有 `status == "degraded"` 时 `alert` 非 None；`unmeasured` 时 `fallback_rate` 为 None。
        """
        th = DEFAULT_THRESHOLDS if thresholds is None else thresholds
        if not isinstance(th, SchemaThresholds):
            raise TypeError(
                f"thresholds must be SchemaThresholds, got {type(th).__name__}"
            )
        handle = self._report("fallback_rate", self.fallback_rate(), n_min=th.n_min)
        if handle["unmeasured_reason"] is not None:
            status = "unmeasured"
            alert = None
        elif handle["value"] > th.fallback_rate:
            status = "degraded"
            alert = SchemaLibraryDegraded(rate=handle["value"], n=handle["n"],
                                          threshold=th.fallback_rate, n_min=th.n_min)
        else:
            status = "healthy"
            alert = None
        return {
            "status": status,
            # 未测量时**不给点估计**（契约 §6.3）：要原始比值请显式调 `fallback_rate()`。
            "fallback_rate": None if status == "unmeasured" else handle["value"],
            "n": handle["n"],
            "n_min": th.n_min,
            "threshold": th.fallback_rate,
            "unmeasured_reason": handle["unmeasured_reason"],
            "alert": None if alert is None else alert.as_dict(),
        }

    def degraded(self, thresholds: Optional[SchemaThresholds] = None):
        """`SchemaLibraryDegraded` / `None`（已测且健康）/ `UNMEASURED`（样本不足）。

        三态是刻意的：`None` 与 `UNMEASURED` **不可混同**（契约 §6.3）。
        """
        report = self.degradation_report(thresholds)
        if report["status"] == "unmeasured":
            return UNMEASURED
        if report["status"] == "degraded":
            alert = report["alert"]
            return SchemaLibraryDegraded(rate=alert["rate"], n=alert["n"],
                                         threshold=alert["threshold"],
                                         n_min=alert["n_min"])
        return None

    # ---- 排序（统计只允许排序） ------------------------------------------ #
    def rank(self, entries: Optional[Iterable[SchemaEntry]] = None) -> tuple:
        """按统计排序（契约 §5）：观测次数降序 → `SchemaKey` 字典序 tie-break。

        与输入顺序、dict 插入顺序无关；不含任何语义相似度/时间新鲜度/随机性。
        """
        items = self.entries() if entries is None else tuple(entries)
        for entry in items:
            if not isinstance(entry, SchemaEntry):
                raise TypeError(
                    f"rank() expects SchemaEntry items, got {type(entry).__name__}"
                )
        return tuple(sorted(items, key=self._rank_key))

    def _rank_key(self, entry: SchemaEntry) -> tuple:
        key = entry.key
        # 前三项是契约排序键（次数、claim_type、签名）；末尾两项只在"同一 key 被传入多条"
        # （调用方错误）时兜底确定性，不改变契约语义。
        return (
            -self._per_key.get(key, 0),
            key.claim_type,
            key.obligation_set_signature,
            entry.proof_steps,
            entry.created_at,
        )

    # ---- 序列化（纯数据，不落盘） ---------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "scheme": SCHEMA_LIBRARY_SCHEME,
            "entries": [entry.as_dict() for entry in self._entries.values()],
            "stats": self.stats().as_dict(),
        }

    @classmethod
    def from_dict(cls, data: object) -> "SchemaLibrary":
        """从纯数据重建；严格校验，不做静默补齐/类型转换（契约 §10）。"""
        if not isinstance(data, dict):
            raise TypeError(f"SchemaLibrary.from_dict expects a dict, got {type(data).__name__}")
        extra = set(data) - {"scheme", "entries", "stats"}
        if extra:
            raise ValueError(f"SchemaLibrary.from_dict: unexpected keys {sorted(extra)}")
        missing = {"scheme", "entries", "stats"} - set(data)
        if missing:
            raise ValueError(f"SchemaLibrary.from_dict: missing keys {sorted(missing)}")
        if data["scheme"] != SCHEMA_LIBRARY_SCHEME:
            raise ValueError(
                f"schema library scheme must be {SCHEMA_LIBRARY_SCHEME!r}, "
                f"got {data['scheme']!r}"
            )
        raw_entries = data["entries"]
        if not isinstance(raw_entries, (list, tuple)):
            raise TypeError("SchemaLibrary.from_dict: entries must be a list")
        library = cls()
        for idx, raw in enumerate(raw_entries):
            try:
                library.register(SchemaEntry.from_dict(raw))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"SchemaLibrary.from_dict: entries[{idx}]: {exc}") from exc
        stats = data["stats"]
        if not isinstance(stats, dict):
            raise TypeError("SchemaLibrary.from_dict: stats must be a dict")
        extra_stats = set(stats) - {"hits", "fallbacks", "misses", "per_key"}
        if extra_stats:
            raise ValueError(
                f"SchemaLibrary.from_dict: unexpected stats keys {sorted(extra_stats)}"
            )
        missing_stats = {"hits", "fallbacks", "misses", "per_key"} - set(stats)
        if missing_stats:
            raise ValueError(
                f"SchemaLibrary.from_dict: missing stats keys {sorted(missing_stats)}"
            )
        raw_per_key = stats["per_key"]
        if not isinstance(raw_per_key, (list, tuple)):
            raise TypeError("SchemaLibrary.from_dict: stats.per_key must be a list")
        pairs: list[tuple] = []
        for idx, item in enumerate(raw_per_key):
            if not isinstance(item, dict):
                raise TypeError(
                    f"SchemaLibrary.from_dict: stats.per_key[{idx}] must be a dict"
                )
            extra_item = set(item) - {"key", "count"}
            if extra_item:
                raise ValueError(
                    f"SchemaLibrary.from_dict: stats.per_key[{idx}] unexpected keys "
                    f"{sorted(extra_item)}"
                )
            if "key" not in item or "count" not in item:
                raise ValueError(
                    f"SchemaLibrary.from_dict: stats.per_key[{idx}] needs key and count"
                )
            pairs.append((SchemaKey.from_dict(item["key"]), item["count"]))
        snapshot = SchemaStats(hits=stats["hits"], fallbacks=stats["fallbacks"],
                               misses=stats["misses"], per_key_counts=tuple(pairs))
        if snapshot.hits + snapshot.fallbacks + snapshot.misses != sum(
            count for _, count in snapshot.per_key_counts
        ):
            raise ValueError(
                "SchemaLibrary.from_dict: per_key counts must sum to "
                "hits+fallbacks+misses (statistics are not allowed to be inconsistent)"
            )
        library._replay(snapshot)  # noqa: SLF001 - 同类内部装配（统计不可由公开 API 直接写入）
        return library

    def _replay(self, snapshot: SchemaStats) -> None:
        """用已校验的统计快照填充计数器（仅 `from_dict()` 使用）。"""
        self._hits = snapshot.hits
        self._fallbacks = snapshot.fallbacks
        self._misses = snapshot.misses
        self._per_key = {key: count for key, count in snapshot.per_key_counts}


def fallback_decision(key: SchemaKey, library: SchemaLibrary) -> FallbackDecision:
    """本次请求是否需要"退回从头构造证明"（契约 §6.1）。

    纯**读**：不记账、不改库。调用方按决策显式调 `library.record("hit"/"fallback", key)`——
    读两次不会算两次，避免统计被探测流量污染。
    """
    if not isinstance(key, SchemaKey):
        raise TypeError(f"key must be SchemaKey, got {type(key).__name__}")
    if not isinstance(library, SchemaLibrary):
        raise TypeError(
            f"library must be SchemaLibrary, got {type(library).__name__}"
        )
    entry = library.lookup(key)
    if entry is None:
        return FallbackDecision(needed=True, reason=REASON_NO_EXACT_SCHEMA,
                                key=key, entry=None)
    return FallbackDecision(needed=False, reason=None, key=key, entry=entry)

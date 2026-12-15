# SPDX-License-Identifier: Apache-2.0
"""发射锁定快照（SPEC §3.3「锁定时刻」；契约 `docs/EMISSION-CONTRACT.md` §3.3）。

SPEC §3.3：

> 发射前最后一次执法完成时，快照 `predicate_version / policy_version` 进 L2，此后状态不可变；
> 锁定后发生的任何异常记为完整性事件，不改变已锁定状态。

本模块只把"锁定"落成**纯函数产出 + 注入式 sink**，不提供任何持久化：

1. **纯函数**：无 I/O、无时钟、无随机、不调模型。`locked_at` 是调用方传入的**序号/逻辑时钟**，
   本模块从不读墙钟（也没有任何方式读）。
2. **不落盘**：core 只调用一次注入的 `sink(obj)`；写盘/写 L2 由调用方在 sink 内完成。
   core 不重试、不吞异常、不做 I/O 转换——sink 抛异常 = 发射失败（fail-closed）。
3. **默认关闭**：`SnapshotPolicy()`（`enabled=False`）或 `snapshot_policy=None` 时连快照对象
   都不构造（`emit_answer` 的默认路径逐字节不变）。
4. **锁定后不可变**：`LockedSnapshot` 是 frozen dataclass；`record_integrity_event()` 只读
   `snapshot_hash`、返回**新的** `IntegrityEvent`，绝不改写已锁定快照。

字段、序列化与哈希的逐字节口径见契约 §3.3.2/§3.3.3；版本号 `SNAPSHOT_SCHEME` 是**方案级**
版本（与 `repair.OBLIGATION_SET_SCHEME` 同一种做法），不影响 `EMISSION_CONTRACT_VERSION`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence

from .canon import (
    DOMAIN_EMISSION_SNAPSHOT,
    DOMAIN_INTEGRITY_EVENT,
    DOMAIN_SNAPSHOT_COVERAGE,
    DOMAIN_SNAPSHOT_VERDICTS,
    canonical_json,
    digest,
)
from .enforce import POLICY_VERSION as ENFORCE_POLICY_VERSION
from .skeleton import POLICY_VERSION as SKELETON_POLICY_VERSION

#: 快照方案版本（契约 §3.3 的方案级版本；`EMISSION_CONTRACT_VERSION` 不受影响）。
SNAPSHOT_SCHEME = "emission-lock-v1"

__all__ = [
    "SNAPSHOT_SCHEME",
    "IntegrityEvent",
    "LockedSnapshot",
    "SnapshotPolicy",
    "build_snapshot",
    "is_snapshot_intact",
    "record_integrity_event",
    "snapshot_hash_of",
]


# --------------------------------------------------------------------------- #
# 逻辑时钟校验（core 不读时钟 ⇒ locked_at 必须由调用方给，且类型封闭）
# --------------------------------------------------------------------------- #
def _check_clock(value, *, name: str, allow_none: bool) -> None:
    """`int >= 0` 或非空 `str`（bool 不是合法时钟，单独拒绝——它是 int 的子类）。"""
    if value is None:
        if allow_none:
            return
        raise ValueError(
            f"{name} is required (caller-supplied logical clock); "
            "the core never invents or reads a clock"
        )
    if isinstance(value, bool):
        raise TypeError(f"{name} must be int >= 0 or non-empty str, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
        return
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must be a non-empty str, got {value!r}")
        return
    raise TypeError(
        f"{name} must be int >= 0 or non-empty str, got {type(value).__name__}"
    )


# --------------------------------------------------------------------------- #
# 配置（opt-in，默认关闭）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SnapshotPolicy:
    """发射锁定快照开关（契约 §3.3.4；与 `RegisterPolicy` 同风格：frozen + 默认关闭）。

    * `enabled=False`（默认）：`emit_answer()` **不构造快照、不调 sink**，输出与 §3.3 之前
      逐字节一致。
    * `enabled=True`：要求调用方同时给 `locked_at`（逻辑时钟），否则 `emit_answer()` 抛
      `ValueError`——不猜、不回落到 0 或当前时间。
    * `predicate_version`：可选的显式覆盖（默认 `None` = 取 `SkeletonPolicy.version`）。
      唯一需要它的场景是把场景谓词版本（`scenario-v1.1`）并入快照：该版本号的唯一常量在
      `repair.OBLIGATION_VERSIONS`，而 `repair` 依赖 `emit`，在本模块导入会成环——所以由
      调用方显式传入，本模块不复制常量、不自造版本号。
    """

    enabled: bool = False
    predicate_version: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be bool, got {type(self.enabled).__name__}")
        if self.predicate_version is not None:
            if not isinstance(self.predicate_version, str) or not self.predicate_version.strip():
                raise ValueError(
                    "predicate_version override must be a non-empty str "
                    f"(got {self.predicate_version!r})"
                )

    @classmethod
    def v1(cls, **overrides) -> "SnapshotPolicy":
        """正式 opt-in 构造器：`SnapshotPolicy.v1()` = enabled + 方案版本 `emission-lock-v1`。"""
        opts = dict(enabled=True)
        opts.update(overrides)
        return cls(**opts)


# --------------------------------------------------------------------------- #
# 快照（frozen；字段顺序即 as_dict/canonical 顺序，契约 §3.3.2）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LockedSnapshot:
    """发射锁定快照：锁定后不可变（frozen），字段含义见契约 §3.3.2。"""

    policy_version: str
    predicate_version: str
    locked_at: object  # int >= 0 或非空 str，由调用方传入
    verdicts_hash: str
    coverage_digest: str
    snapshot_hash: str

    def as_dict(self) -> dict:
        """固定键序（契约 §3.3.2 的表序），供 L2 落库/日志直接用。"""
        return {
            "policy_version": self.policy_version,
            "predicate_version": self.predicate_version,
            "locked_at": self.locked_at,
            "verdicts_hash": self.verdicts_hash,
            "coverage_digest": self.coverage_digest,
            "snapshot_hash": self.snapshot_hash,
        }

    def canonical(self) -> str:
        """规范 JSON（键排序、无空白）——与哈希口径同一序列化（契约 §3.3.3）。"""
        return canonical_json(self.as_dict())


def snapshot_hash_of(snapshot: LockedSnapshot) -> str:
    """用已存的 5 个字段重算 `snapshot_hash`（不读时间/账本/coverage 原值）。"""
    return digest(DOMAIN_EMISSION_SNAPSHOT, canonical_json({
        "coverage_digest": snapshot.coverage_digest,
        "locked_at": snapshot.locked_at,
        "policy_version": snapshot.policy_version,
        "predicate_version": snapshot.predicate_version,
        "verdicts_hash": snapshot.verdicts_hash,
    }))


def is_snapshot_intact(snapshot: LockedSnapshot) -> bool:
    """自校验：重算的 `snapshot_hash` 是否等于存储值（锁定后篡改可被检出）。"""
    if not isinstance(snapshot, LockedSnapshot):
        raise TypeError(f"expected LockedSnapshot, got {type(snapshot).__name__}")
    return snapshot.snapshot_hash == snapshot_hash_of(snapshot)


# --------------------------------------------------------------------------- #
# 纯构造
# --------------------------------------------------------------------------- #
def _verdict_entries(verdicts: Iterable) -> list[dict]:
    """把 `(verdict, failed)` 归一成**有序多重集**（契约 §3.3.3）。

    `failed` 只保留非空谓词名、**不去重**（重复即真实重复，静默去重会掩盖执行异常）；
    排序后与 claim 的输入顺序无关。
    """
    entries: list[dict] = []
    for item in verdicts:
        if isinstance(item, Mapping):
            verdict = item.get("verdict")
            failed = item.get("failed") or ()
        else:
            try:
                verdict, failed = item
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "each verdict must be (verdict, failed) or a mapping with "
                    f"verdict/failed, got {item!r}"
                ) from exc
        if verdict is not None and not isinstance(verdict, str):
            raise TypeError(f"verdict must be str or None, got {type(verdict).__name__}")
        if isinstance(failed, str):
            raise TypeError("failed must be a sequence of predicate names, not a str")
        entries.append({
            "failed": sorted(str(p) for p in (failed or ()) if str(p)),
            "verdict": verdict,
        })
    entries.sort(key=lambda entry: (entry["verdict"] or "", entry["failed"]))
    return entries


def _resolve_policy_version(coverages: Sequence[Mapping]) -> str:
    """`policy_version` 的唯一来源（契约 §3.3.2）：coverage 一致才采用，分歧 fail-closed。"""
    seen: list[str] = []
    for coverage in coverages:
        if not isinstance(coverage, Mapping):
            raise TypeError(
                "coverage entries must be mappings, "
                f"got {type(coverage).__name__}"
            )
        value = coverage.get("policy_version")
        if value is None:
            continue
        text = str(value)
        if text not in seen:
            seen.append(text)
    if not seen:
        return ENFORCE_POLICY_VERSION  # 无 claim 的发射（纯 narrative）才走到这里
    if len(seen) > 1:
        raise ValueError(
            "policy_version drift across claims "
            f"({sorted(seen)}); refusing to snapshot a mixed round"
        )
    return seen[0]


def build_snapshot(
    *,
    verdicts: Iterable,
    coverages: Sequence[Mapping] = (),
    locked_at,
    policy=None,
    predicate_version: Optional[str] = None,
) -> LockedSnapshot:
    """构造发射锁定快照（纯函数；契约 §3.3.2/§3.3.3）。

    * `verdicts`：**每条 claim** 的 `(verdict, failed谓词名)`（无引用 claim 记 `(None, ())`）；
    * `coverages`：走了 `enforce()` 的每条 claim 的 coverage（emit 顺序，原样采纳）；
    * `locked_at`：调用方逻辑时钟（`int >= 0` 或非空 `str`，必填）；
    * `policy`：提供 `SkeletonPolicy.version` 作为 `predicate_version` 默认值；
    * `predicate_version`：显式覆盖（见 `SnapshotPolicy`），不给则取 policy/常量。
    """
    _check_clock(locked_at, name="locked_at", allow_none=False)

    policy_version = _resolve_policy_version(coverages)
    if predicate_version is None:
        derived = getattr(policy, "version", None) if policy is not None else None
        predicate_version = derived if isinstance(derived, str) and derived else (
            SKELETON_POLICY_VERSION
        )
    if not isinstance(predicate_version, str) or not predicate_version.strip():
        raise ValueError(
            f"predicate_version must be a non-empty str, got {predicate_version!r}"
        )

    entries = _verdict_entries(verdicts)
    verdicts_hash = digest(DOMAIN_SNAPSHOT_VERDICTS, canonical_json(entries))

    document_coverage = {
        "claims": [dict(coverage) for coverage in coverages],
        "policy_version": policy_version,
    }
    coverage_digest = digest(DOMAIN_SNAPSHOT_COVERAGE, canonical_json(document_coverage))

    snapshot_hash = digest(DOMAIN_EMISSION_SNAPSHOT, canonical_json({
        "coverage_digest": coverage_digest,
        "locked_at": locked_at,
        "policy_version": policy_version,
        "predicate_version": predicate_version,
        "verdicts_hash": verdicts_hash,
    }))
    return LockedSnapshot(
        policy_version=policy_version,
        predicate_version=predicate_version,
        locked_at=locked_at,
        verdicts_hash=verdicts_hash,
        coverage_digest=coverage_digest,
        snapshot_hash=snapshot_hash,
    )


# --------------------------------------------------------------------------- #
# 锁定后异常：完整性事件（新对象，只关联、不改写）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class IntegrityEvent:
    """锁定后发现的异常（契约 §3.3.5）：只带 `snapshot_hash` 关联，不改写已锁定快照。"""

    snapshot_hash: str
    kind: str
    detail: str
    observed_at: object
    scheme: str
    snapshot_intact: bool
    event_hash: str

    def as_dict(self) -> dict:
        return {
            "snapshot_hash": self.snapshot_hash,
            "kind": self.kind,
            "detail": self.detail,
            "observed_at": self.observed_at,
            "scheme": self.scheme,
            "snapshot_intact": self.snapshot_intact,
            "event_hash": self.event_hash,
        }

    def canonical(self) -> str:
        return canonical_json(self.as_dict())


def record_integrity_event(
    snapshot: LockedSnapshot,
    kind: str,
    *,
    detail: str = "",
    observed_at=None,
    sink: Optional[Callable[[IntegrityEvent], object]] = None,
) -> IntegrityEvent:
    """构造完整性事件并（可选）交给注入的 sink（纯构造 + 一次回调；契约 §3.3.5）。

    `kind` 的取值枚举由产品定义（本模块只要求非空 str）。`observed_at` 同 `locked_at`：
    调用方逻辑时钟，可 `None`。**不修改** `snapshot`：只读其 `snapshot_hash`。
    sink 抛异常 ⇒ 向上抛（fail-closed，不吞）。
    """
    if not isinstance(snapshot, LockedSnapshot):
        raise TypeError(
            "record_integrity_event requires a LockedSnapshot "
            f"(got {type(snapshot).__name__})"
        )
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"kind must be a non-empty str, got {kind!r}")
    if not isinstance(detail, str):
        raise TypeError(f"detail must be str, got {type(detail).__name__}")
    _check_clock(observed_at, name="observed_at", allow_none=True)

    payload = {
        "detail": detail,
        "kind": kind,
        "observed_at": observed_at,
        "scheme": SNAPSHOT_SCHEME,
        "snapshot_hash": snapshot.snapshot_hash,
        "snapshot_intact": is_snapshot_intact(snapshot),
    }
    event = IntegrityEvent(
        snapshot_hash=snapshot.snapshot_hash,
        kind=kind,
        detail=detail,
        observed_at=observed_at,
        scheme=SNAPSHOT_SCHEME,
        snapshot_intact=payload["snapshot_intact"],
        event_hash=digest(DOMAIN_INTEGRITY_EVENT, canonical_json(payload)),
    )
    if sink is not None:
        sink(event)
    return event

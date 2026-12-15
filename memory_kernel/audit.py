# SPDX-License-Identifier: Apache-2.0
"""审计层：对照组抽样决策 + 污染率估计 + Wilson 置信区间。

SPEC §6.1 的硬规则：
  * 硬检查无条件全量，永不被采样；
  * 污染率报告必须带样本量与 CI；
  * 样本量不足时输出 unmeasured，禁止点估计。

internal-task 起本模块同时提供**生产抽样决策**（`sampling_decision`）与**离线分层计划**
（`merge_sparse_strata` / `plan_stratified_sampling` / `emit_sampling_plan`）：
  * 纯函数、无 I/O、无时钟、无随机源（全部 sha256 派生）→ 同输入逐位复现；
  * 控制组率恒在 5–10% 带内（config 构造时校验，越界直接报错，不静默）；
  * 决策哈希**不看 verdict/soft 失败**（label-blind），bucket 只是事后标签；
  * 未启用 / 无账本链尖 → `sampling_rate=0.0` + `unmeasured=True` + reason，不假装测过。
契约：`docs/AUDIT-SAMPLING-DESIGN.md` §4.4。
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Mapping, Optional


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def required_sample(p: float, rel_halfwidth: float = 0.2, z: float = 1.96) -> int:
    if p <= 0:
        return 0
    return math.ceil((z / rel_halfwidth) ** 2 * (1 - p) / p)


@dataclass
class Stratum:
    checked: int = 0
    dirty: int = 0


@dataclass
class ContaminationReport:
    strata: dict[str, Stratum]
    n_min: int = 100
    merged: list[str] = field(default_factory=list)

    def add(self, bucket: str, *, checked: bool, dirty: bool) -> None:
        if not checked:
            return
        s = self.strata.setdefault(bucket, Stratum())
        s.checked += 1
        s.dirty += int(dirty)

    def estimate(self) -> dict:
        out = {"overall": None, "by_stratum": {}, "unmeasured": [], "uncovered": 0}
        tot_n, tot_k = 0, 0
        for bucket, s in self.strata.items():
            if s.checked < self.n_min:
                out["unmeasured"].append(bucket)
                out["uncovered"] += s.checked
                continue
            lo, hi = wilson_ci(s.dirty, s.checked)
            out["by_stratum"][bucket] = {
                "n": s.checked,
                "dirty": s.dirty,
                "point": s.dirty / s.checked,
                "ci95": [lo, hi],
            }
            tot_n += s.checked
            tot_k += s.dirty
        if tot_n >= self.n_min:
            lo, hi = wilson_ci(tot_k, tot_n)
            out["overall"] = {
                "n": tot_n,
                "dirty": tot_k,
                "point": tot_k / tot_n,
                "ci95": [lo, hi],
            }
        else:
            out["unmeasured"].append("__overall__")
        return out


def stratified_sample(
    events: Iterable[dict], *, rate: float, seed: int = 0
) -> list[dict]:
    """确定性分层抽样：同一个 (event_id, seed) 永远得到同一个决策（可复放）。

    **legacy**：本函数无生产调用方（字段/口径是早期原型）；线上单条决策走
    `sampling_decision()`（§4.4.2），分层配额走 `plan_stratified_sampling()`。
    保留它只为兼容既有 import，不改变其行为。
    """
    import hashlib

    picked = []
    for ev in events:
        bucket = ev.get("bucket", "default")
        h = hashlib.sha256(f"{seed}|{ev['event_id']}|{bucket}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2**64
        if u < rate:
            picked.append(ev)
    return picked


# --------------------------------------------------------------------------- #
# internal-task：生产抽样决策（确定性纯函数 · 5–10% 控制带 · n_min 合并 · 预算）
# --------------------------------------------------------------------------- #
# 契约：docs/AUDIT-SAMPLING-DESIGN.md §4.4。三条不变量（构造处强制）：
#   1) 启用采样时 rate ∈ [SAMPLE_MIN_RATE, SAMPLE_MAX_RATE]（5–10% 硬带，越界 ValueError）；
#   2) unmeasured ⇒ rate==0.0 ∧ sampled==False ∧ decision_seed is None（绝不假装测过）；
#   3) 决策哈希只看 (decision_seed, stable_key) — 不含 verdict/bucket（label-blind）。
SAMPLE_MIN_RATE = 0.05
SAMPLE_TARGET_RATE = 0.08
SAMPLE_MAX_RATE = 0.10
RISK_BUCKETS = ("verified", "soft-degraded", "rejected")
UNMEASURED_REASONS = ("sampling_disabled", "no_ledger_tip")
SEED_DOMAIN = "audit-sampling/decision-seed/v1"
RECORD_DOMAIN = "audit-sampling/record/v1"
PLAN_DOMAIN = "audit-sampling/plan/v1"
_MERGE_DOMAIN = "merge"

_RISK_BUCKET_OF = {
    "verified": "verified",
    "degraded": "soft-degraded",
    "rejected": "rejected",
}


def _sha256_hex(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def _unit_interval(*parts: object) -> float:
    """[0, 1) 的确定性均匀数：sha256 前 8 字节 / 2**64（无 random、无时钟）。"""
    return int(_sha256_hex(*parts)[:16], 16) / 2**64


def risk_bucket(verdict: str) -> str:
    """verdict → 风险分层桶（`verified` / `soft-degraded` / `rejected`）。

    只做**标注**：不参与抽样哈希（见 `sampling_decision`），也不影响判定。
    未知 verdict 直接报错（不静默归到某个桶）。
    """
    try:
        return _RISK_BUCKET_OF[verdict]
    except KeyError:
        raise ValueError(
            f"unknown verdict {verdict!r}; expected one of {tuple(_RISK_BUCKET_OF)}"
        ) from None


@dataclass(frozen=True)
class SamplingConfig:
    """审计对照组配置（调用方注入；core 不读环境变量、不读时钟）。

    `tenant_id` = principal/tenant 作用域，参与 seed 派生（同一记录换租户 → 不同 seed）。
    `enabled=False` 时允许任意合法 rate（只用于显式关闭，不会被解释成"采样率 0"）。
    `salt` 是配置域分隔串（换 salt = 换一套互不相关的抽样序列，用于隔离实验）。
    """

    tenant_id: str = ""
    enabled: bool = True
    min_rate: float = SAMPLE_MIN_RATE
    target_rate: float = SAMPLE_TARGET_RATE
    max_rate: float = SAMPLE_MAX_RATE
    n_min: int = 100
    budget_units: float = 2400.0
    salt: str = "audit-sampling-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.tenant_id, str):
            raise TypeError("tenant_id must be str")
        if not isinstance(self.salt, str) or not self.salt:
            raise ValueError("salt must be a non-empty str")
        if not isinstance(self.n_min, int) or self.n_min < 1:
            raise ValueError("n_min must be a positive int")
        if not float(self.budget_units) > 0:
            raise ValueError("budget_units must be > 0")
        lo, mid, hi = float(self.min_rate), float(self.target_rate), float(self.max_rate)
        if not (0.0 <= lo <= mid <= hi <= 1.0):
            raise ValueError(
                f"rates must satisfy 0 <= min_rate <= target_rate <= max_rate <= 1: "
                f"{lo}/{mid}/{hi}"
            )
        if self.enabled and not (
            SAMPLE_MIN_RATE - 1e-12 <= lo <= mid <= hi <= SAMPLE_MAX_RATE + 1e-12
        ):
            raise ValueError(
                "enabled sampling must stay inside the 5%-10% control band "
                f"({SAMPLE_MIN_RATE}-{SAMPLE_MAX_RATE}); got {lo}/{mid}/{hi}"
            )


def config_fingerprint(config: SamplingConfig) -> str:
    """配置指纹（只含抽样旋钮，不含 tenant）：seed 派生与 plan_hash 的输入。"""
    return _sha256_hex(
        config.salt,
        repr(float(config.min_rate)),
        repr(float(config.target_rate)),
        repr(float(config.max_rate)),
        int(config.n_min),
        repr(float(config.budget_units)),
    )


def decision_seed(
    config: SamplingConfig, *, ledger_tip: str, policy_version: str
) -> str:
    """由 (tenant, ledger tip, config, policy_version) 派生 64-hex seed；无时间/无随机源。"""
    if not ledger_tip:
        raise ValueError("ledger_tip is required to derive a decision seed")
    return _sha256_hex(
        SEED_DOMAIN, policy_version, config.tenant_id, ledger_tip,
        config_fingerprint(config),
    )


@dataclass(frozen=True)
class SamplingDecision:
    """单条 emission 的抽样决策（写进 `coverage` 的审计元数据）。"""

    sampled: bool
    sampling_rate: float
    decision_seed: Optional[str]
    stratified_bucket: Optional[str] = None
    unmeasured: bool = True
    unmeasured_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.unmeasured:
            if self.sampled or float(self.sampling_rate) != 0.0 or self.decision_seed is not None:
                raise ValueError(
                    "unmeasured decision must have sampling_rate=0.0, sampled=False, "
                    "decision_seed=None (不得假装测过)"
                )
            if self.unmeasured_reason not in UNMEASURED_REASONS:
                raise ValueError(
                    f"unmeasured_reason must be one of {UNMEASURED_REASONS}, "
                    f"got {self.unmeasured_reason!r}"
                )
        else:
            if not self.decision_seed:
                raise ValueError("measured decision requires decision_seed")
            if not (SAMPLE_MIN_RATE - 1e-12 <= float(self.sampling_rate)
                    <= SAMPLE_MAX_RATE + 1e-12):
                raise ValueError(
                    "measured sampling_rate must stay in the 5%-10% control band, "
                    f"got {self.sampling_rate!r}"
                )
            if self.unmeasured_reason is not None:
                raise ValueError("measured decision must not carry unmeasured_reason")
        if self.stratified_bucket is not None and self.stratified_bucket not in RISK_BUCKETS:
            raise ValueError(
                f"stratified_bucket must be one of {RISK_BUCKETS}, "
                f"got {self.stratified_bucket!r}"
            )

    def with_bucket(self, bucket: Optional[str]) -> "SamplingDecision":
        """贴上风险桶标签。**不重算 sampled/seed**（bucket 不参与抽样哈希）。"""
        if bucket is None or bucket == self.stratified_bucket:
            return self
        return replace(self, stratified_bucket=bucket)

    def coverage_fields(self) -> dict:
        """coverage 里的审计键（固定顺序；不含判定字段）。"""
        return {
            "sampling_rate": float(self.sampling_rate),
            "decision_seed": self.decision_seed,
            "stratified_bucket": self.stratified_bucket,
            "sampled": bool(self.sampled),
            "unmeasured": bool(self.unmeasured),
            "unmeasured_reason": self.unmeasured_reason,
        }

    def as_dict(self) -> dict:
        return self.coverage_fields()


def sampling_decision(
    *,
    config: Optional[SamplingConfig],
    ledger_tip: Optional[str],
    stable_key: str,
    policy_version: str,
) -> SamplingDecision:
    """单条 emission 的确定性抽样决策（纯函数）。

    输入：`config`（含 tenant/rate/n_min…）、`ledger_tip`（账本链尖）、`stable_key`
    （record/emission 的稳定键，如 `anchor_id|offset|quote`）、`policy_version`。
    输出：`SamplingDecision`（sampled / sampling_rate / decision_seed / bucket(=None 待贴) /
    unmeasured / unmeasured_reason）。

    逐位复现：`sampled = sha256(RECORD_DOMAIN|decision_seed|stable_key) / 2**64 < target_rate`，
    全部输入都是显式数据，**不读时间/随机源/进程状态**；`bucket` 不参与哈希。
    """
    if not isinstance(stable_key, str):
        raise TypeError("stable_key must be str")
    if config is None or not config.enabled:
        return SamplingDecision(False, 0.0, None, None, True, "sampling_disabled")
    if not ledger_tip:
        return SamplingDecision(False, 0.0, None, None, True, "no_ledger_tip")
    seed = decision_seed(config, ledger_tip=ledger_tip, policy_version=policy_version)
    u = _unit_interval(RECORD_DOMAIN, seed, stable_key)
    return SamplingDecision(
        sampled=u < config.target_rate,
        sampling_rate=float(config.target_rate),
        decision_seed=seed,
        stratified_bucket=None,
        unmeasured=False,
        unmeasured_reason=None,
    )


# ---- 分层键 / n_min 合并（merge_chain） ----------------------------------- #

def predicate_signature(predicate_set: Iterable[str]) -> str:
    """谓词集合签名：去重 + 排序 + `+` 连接；空集 = `all_pass`（确定性、与输入顺序无关）。"""
    items = sorted({str(p) for p in predicate_set if str(p)})
    return "+".join(items) if items else "all_pass"


def stratum_key(predicate_set: Iterable[str], claim_type: str) -> str:
    """分层单位 = `(谓词集合签名, 断言类型)`（SPEC §6.1）。"""
    return f"{predicate_signature(predicate_set)}|{str(claim_type or 'unknown')}"


def _claim_type_of(key: str) -> str:
    return key.split("|", 1)[1] if "|" in key else key


@dataclass(frozen=True)
class MergeEntry:
    """一条 `merge_chain` 记录：稀疏层 → 已测量层（方向固定，不链式合并）。"""

    source: str
    target: str
    n: int

    def as_dict(self) -> dict:
        return {"from": self.source, "into": self.target, "n": int(self.n)}


@dataclass(frozen=True)
class MergeResult:
    counts: dict  # 合并后的「已测量层 → 事件数」（含并入的事件）
    merge_chain: tuple
    unmeasured: tuple  # ((stratum, events), ...) reason = n_below_min_after_merge


def merge_sparse_strata(
    counts: Mapping[str, int], *, n_min: int, seed: str = "audit-sampling-v1"
) -> MergeResult:
    """n_min 合并：稀疏层并入**同 claim_type** 的已测量层，记 `merge_chain`。

    规则（契约 §4.4.4）：
      * `N_h >= n_min` → 已测量层（直接测量）；
      * 稀疏层在"同 claim_type 的已测量层"里按 `sha256(seed|"merge"|稀疏层|候选层)` 升序取第一个；
      * 无候选 → 该层 `unmeasured`（reason 由调用方记 `n_below_min_after_merge`）；
      * 事件守恒：合并后层事件 + unmeasured 事件 == 输入总事件（不守恒直接报错）。
    """
    if not isinstance(n_min, int) or n_min < 1:
        raise ValueError("n_min must be a positive int")
    totals = {}
    for key, value in counts.items():
        if not isinstance(key, str):
            raise TypeError("stratum keys must be str")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"stratum {key!r} count must be a non-negative int")
        totals[key] = value

    direct = {k: n for k, n in totals.items() if n >= n_min}
    merged = dict(direct)
    chain: list[MergeEntry] = []
    unmeasured: list[tuple[str, int]] = []
    for key in sorted(totals):
        n = totals[key]
        if n >= n_min:
            continue
        candidates = [k for k in direct if _claim_type_of(k) == _claim_type_of(key)]
        if not candidates:
            unmeasured.append((key, n))
            continue
        candidates.sort(key=lambda k: _sha256_hex(seed, _MERGE_DOMAIN, key, k))
        target = candidates[0]
        merged[target] += n
        chain.append(MergeEntry(key, target, n))

    if sum(merged.values()) + sum(n for _, n in unmeasured) != sum(totals.values()):
        raise ValueError("merge accounting mismatch")
    return MergeResult(merged, tuple(chain), tuple(unmeasured))


# ---- 离线分层计划：n_min / 预算 / 5–10% 硬带 ------------------------------ #

@dataclass(frozen=True)
class StratumPlan:
    stratum: str
    n_pop: int
    target: int
    risk: float
    avg_cost: float
    merge_sources: tuple

    def as_dict(self) -> dict:
        return {
            "stratum": self.stratum,
            "n": int(self.n_pop),
            "target": int(self.target),
            "risk": round(float(self.risk), 4),
            "avg_cost": round(float(self.avg_cost), 4),
            "merge_sources": list(self.merge_sources),
        }


@dataclass(frozen=True)
class UnmeasuredStratum:
    stratum: str
    events: int
    reason: str

    def as_dict(self) -> dict:
        return {"stratum": self.stratum, "events": int(self.events),
                "reason": self.reason}


@dataclass(frozen=True)
class SamplingPlan:
    """离线抽样计划（可 JSON 化；core 只产出 dict，落盘由调用方回调完成）。"""

    config: SamplingConfig
    events_total: int
    events_covered: int
    sampled: int
    sampling_rate: Optional[float]
    band_ok: bool
    cost_units: float
    budget_ok: bool
    merge_chain: tuple
    strata: tuple
    unmeasured: tuple
    plan_hash: str

    def as_dict(self) -> dict:
        counts = {
            "events_total": int(self.events_total),
            "events_covered": int(self.events_covered),
            "events_unmeasured": int(self.events_total - self.events_covered),
            "strata_measured": len(self.strata),
            "strata_merged": len(self.merge_chain),
            "strata_unmeasured": len(self.unmeasured),
            "sampled": int(self.sampled),
            "sample_rate": self.sampling_rate,
        }
        return {
            "config": {
                "tenant_id": self.config.tenant_id,
                "enabled": bool(self.config.enabled),
                "min_rate": float(self.config.min_rate),
                "target_rate": float(self.config.target_rate),
                "max_rate": float(self.config.max_rate),
                "n_min": int(self.config.n_min),
                "budget_units": float(self.config.budget_units),
                "salt": self.config.salt,
            },
            "counts": counts,
            "control_band": {
                "min_rate": float(self.config.min_rate),
                "max_rate": float(self.config.max_rate),
                "band_ok": bool(self.band_ok),
            },
            "budget": {
                "budget_units": float(self.config.budget_units),
                "cost_units_estimated": round(float(self.cost_units), 6),
                "budget_ok": bool(self.budget_ok),
            },
            "merge_chain": [m.as_dict() for m in self.merge_chain],
            "strata": [s.as_dict() for s in self.strata],
            "unmeasured": [u.as_dict() for u in self.unmeasured],
            "plan_hash": self.plan_hash,
        }


def _check_risk(value: float, key: str) -> float:
    r = float(value)
    if not (0.0 <= r <= 1.0):
        raise ValueError(f"risk for stratum {key!r} must be within [0, 1], got {r!r}")
    return r


def plan_stratified_sampling(
    counts: Mapping[str, int],
    *,
    config: SamplingConfig,
    risk: Optional[Mapping[str, float]] = None,
    avg_cost: Optional[Mapping[str, float]] = None,
) -> SamplingPlan:
    """离线分层抽样计划：n_min 合并 + 预算上限 + 5–10% 硬带（确定性）。

    输入是**已聚合**的层事件数（`stratum_key -> events`），core 不接触明文。
    `risk` / `avg_cost` 是调用方给的层风险与单条审定成本（缺省 0.5 / 1.0）。
    """
    if not isinstance(config, SamplingConfig):
        raise TypeError("config must be audit.SamplingConfig")
    totals = {}
    for key, value in counts.items():
        if not isinstance(key, str):
            raise TypeError("stratum keys must be str")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"stratum {key!r} count must be a non-negative int")
        totals[key] = value
    total = sum(totals.values())
    risk_map = {k: _check_risk(v, k) for k, v in dict(risk or {}).items()}
    cost_map = {}
    for k, v in dict(avg_cost or {}).items():
        cost = float(v)
        if not cost > 0:
            raise ValueError(f"avg_cost for stratum {k!r} must be > 0")
        cost_map[k] = cost

    if not config.enabled:
        unmeasured = tuple(
            UnmeasuredStratum(k, totals[k], "sampling_disabled") for k in sorted(totals)
        )
        return SamplingPlan(
            config=config, events_total=total, events_covered=0, sampled=0,
            sampling_rate=0.0, band_ok=False, cost_units=0.0, budget_ok=True,
            merge_chain=(), strata=(), unmeasured=unmeasured,
            plan_hash=_plan_hash(config, total, (), (), ()),
        )

    merged = merge_sparse_strata(totals, n_min=config.n_min, seed=config.salt)
    merged_counts = merged.counts
    n_h: dict[str, int] = {}
    for key, n in merged_counts.items():
        target = max(config.n_min, int(math.ceil(config.target_rate * n)))
        n_h[key] = min(target, n)
    stratum_cost = {k: cost_map.get(k, 1.0) for k in n_h}
    stratum_risk = {k: risk_map.get(k, 0.5) for k in n_h}
    unmeasured_reason = {k: "n_below_min_after_merge" for k, _ in merged.unmeasured}

    def _cost() -> float:
        return sum(n_h[k] * stratum_cost[k] for k in n_h)

    def _reduce(*, reason: str) -> bool:
        """减 1 个样本：先减 n_min 以上的富余，富余耗尽再整层清空（确定性顺序）。"""
        cands = [k for k in sorted(n_h) if n_h[k] > 0]
        if not cands:
            return False
        rich = [k for k in cands if n_h[k] > config.n_min]
        if rich:
            k = sorted(rich, key=lambda x: (stratum_risk[x], -n_h[x], x))[0]
            n_h[k] -= 1
        else:
            k = sorted(cands, key=lambda x: (stratum_risk[x], -n_h[x], x))[0]
            n_h[k] = 0
            unmeasured_reason[k] = reason
        return True

    # 1) 预算上限：绝不静默超支
    while _cost() > float(config.budget_units) * (1 + 1e-9):
        if not _reduce(reason="budget_exhausted"):
            break
    # 2) 10% 硬上限：超限层转 unmeasured，不悄悄突破
    cap_total = int(math.floor(config.max_rate * total))
    rate_cap_applied = sum(n_h.values()) > cap_total
    while sum(n_h.values()) > cap_total:
        if not _reduce(reason="rate_cap_exhausted"):
            break
    # 3) 5% 下限：预算允许时按 N_h × risk 权重确定性补足
    min_total = int(math.ceil(config.min_rate * total))
    if total and sum(n_h.values()) < min_total and _cost() < float(config.budget_units):
        rate_left = min_total - sum(n_h.values())
        budget_left = float(config.budget_units) - _cost()
        weights = {k: merged_counts[k] * stratum_risk[k] for k in n_h if n_h[k] > 0}
        weight_sum = sum(weights.values()) or 1.0
        for k in sorted(weights, key=lambda x: (-weights[x], x)):
            capacity = merged_counts[k] - n_h[k]
            afford = int(budget_left / stratum_cost[k])
            take = max(0, min(int(rate_left * weights[k] / weight_sum), capacity, afford))
            n_h[k] += take
            budget_left -= take * stratum_cost[k]
            rate_left -= take
            if rate_left <= 0 or budget_left <= 0:
                break

    sampled = sum(n_h.values())
    cost_units = _cost()
    covered = sum(merged_counts[k] for k in n_h if n_h[k] > 0)
    unmeasured_events = sum(n for _, n in merged.unmeasured) + sum(
        merged_counts[k] for k in n_h if n_h[k] == 0
    )
    if covered + unmeasured_events != total:
        raise ValueError(
            "coverage accounting mismatch: "
            f"{covered}+{unmeasured_events} != {total}"
        )
    rate = (sampled / total) if total else None
    band_ok = bool(rate is not None and config.min_rate <= rate <= config.max_rate)

    merge_sources: dict[str, list[str]] = {}
    for entry in merged.merge_chain:
        merge_sources.setdefault(entry.target, []).append(entry.source)
    strata = tuple(
        StratumPlan(
            stratum=k,
            n_pop=merged_counts[k],
            target=n_h[k],
            risk=stratum_risk[k],
            avg_cost=stratum_cost[k],
            merge_sources=tuple(sorted(merge_sources.get(k, ()))),
        )
        for k in sorted(n_h) if n_h[k] > 0
    )
    unmeasured = tuple(
        [UnmeasuredStratum(k, n, "n_below_min_after_merge")
         for k, n in sorted(merged.unmeasured)]
        + [UnmeasuredStratum(k, merged_counts[k], unmeasured_reason[k])
           for k in sorted(n_h)
           if n_h[k] == 0 and unmeasured_reason.get(k) in
           ("budget_exhausted", "rate_cap_exhausted")]
    )
    return SamplingPlan(
        config=config,
        events_total=total,
        events_covered=covered,
        sampled=sampled,
        sampling_rate=rate,
        band_ok=band_ok,
        cost_units=cost_units,
        budget_ok=bool(cost_units <= float(config.budget_units) * (1 + 1e-9)),
        merge_chain=merged.merge_chain,
        strata=strata,
        unmeasured=unmeasured,
        plan_hash=_plan_hash(config, total, strata, unmeasured, merged.merge_chain),
    )


def _plan_hash(config, total, strata, unmeasured, merge_chain) -> str:
    return _sha256_hex(
        PLAN_DOMAIN,
        config_fingerprint(config),
        int(total),
        *[f"{s.stratum}:{s.target}" for s in strata],
        *[f"{u.stratum}:{u.reason}" for u in unmeasured],
        *[f"{m.source}>{m.target}:{m.n}" for m in merge_chain],
    )


def emit_sampling_plan(plan: SamplingPlan, sink: Callable[[dict], None]) -> dict:
    """把计划交给**调用方注入的**回调落盘（core 不做 I/O、不碰文件系统）。

    `sink` 契约：`callable(payload: dict) -> None`，payload 是 `plan.as_dict()`
    （JSON-able、无明文、含 `plan_hash`）。返回同一 payload，便于调用方/测试断言。
    """
    if not isinstance(plan, SamplingPlan):
        raise TypeError("plan must be audit.SamplingPlan")
    if not callable(sink):
        raise TypeError("sink must be callable(payload: dict) -> None")
    payload = plan.as_dict()
    sink(payload)
    return payload


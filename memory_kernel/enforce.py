# SPDX-License-Identifier: Apache-2.0
"""执法层：确定性判定，不经过生成模型。

判定顺序（`enforce()` 内固定，契约 `docs/ALGO-V4-CONTRACT.md` §6）：

  0. 证据解析（Plan Z C4，仅注入 `resolver` 时执行）——本地账本取不到的锚点交给注入的
     纯 callable 解析；解析失败 → **degrade**（`EVIDENCE_DEGRADE_REASON_OF`），不 hard、
     不静默 pass。`resolver=None` 时整段不执行 → 默认路径零行为变化；
  1. 锚定验证（哈希 + 全载荷签名）——无条件全量；
  2. Tier 0 谓词（verbatim / 否定 / 时间 / 说话人）——无条件全量；
  3. Tier 1 骨架——有断言文本且覆盖完整时执行（贵检查，可被采样跳过）；
  4. 引用集校验 `cite_set`——`policy.cite_set` 且 `claim.supporting` 非空时逐条校验 supporting
     （hard → rejected cause `citation_set`；soft → 至少 degraded）；
  5. 场景谓词 `scenario`——`policy.scenario` 且 `context` 非 None 时跑**五个**谓词
     （hard → rejected cause `scenario`；soft → 至少 degraded；v1.1 新增
     `scenario_evidence_incomplete`：残缺 assistant 回答不得作证据）；
  6. 锚定窗口 cap（internal-task，**仅注入 `anchor_state` 时**）——对被引记录取最严 cap，
     `verified` 降 `degraded` + `coverage.full_checks_ran=False`，**只降不升**、不改任何谓词判定、
     不新增 `rejected_cause`（契约 `docs/UNANCHORED-WINDOW.md` §4）。

3/4/5 都只在 `coverage_full=True` 时执行：`coverage_full=False` 的语义是"只跑无条件全量项"，
保持 v4 之前一样跳过全部后置检查。**默认策略（`SkeletonPolicy()`，无 context）行为逐字节
不变**：`policy.zh=False` / `cite_set=False` / `scenario=False` 时新增的代码路径一次都不进。

降级原因（v4.4，契约 §6）
────────────────────────────────────────────────────────────────────────────
`verdict == "degraded"` 时 `EnforcementResult.degrade_reason`（主原因）/ `.degrade_reasons`
（全部原因，固定顺序、去重）说明"为什么降级"：映射见 `DEGRADE_REASON_OF` / `degrade_reason_for`，
主原因取 `DEGRADE_REASON_PREDICATE_ORDER` 里第一个。**这一层只加语义标签，不改任何判定**：
`verified` / `rejected` 上两个字段分别是 `None` / `()`。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from .audit import (
    SamplingConfig,
    SamplingDecision,
    risk_bucket,
    sampling_decision,
)
from .cite_set import check_citation_set
from .ledger import AnchorLedger, AnchorRecord, RecordVerificationError
from .obligations import PredicateResult, apply_obligations, quantifier_generalization
from .scenario import (
    CLAIM_MODES,
    HISTORICAL_RECALL_CLAIM_MODE,
    UNSPECIFIED_CLAIM_MODE,
    ScenarioContext,
    check_scenario,
)
from .scenario_context import EVIDENCE_UNAVAILABLE_REASONS, EvidenceUnavailable
from .skeleton import (
    IDFModel,
    SkeletonPolicy,
    content_tokens,
    entities_for_ledger,
    idf_for_ledger,
    skeleton_check,
)
from .zh import has_cjk, zh_negated
# internal-task：未锚定窗口（SPEC §2.3 U2）。本模块只消费它的 cap（纯数据 + 纯函数），
# 自己不做任何时间/对账判断；`anchor_state=None`（默认）时整段不执行。
from .unanchored import AnchorCap, AnchorWindowState, cap_for_seqs

# v4.2：断言级否定极性的适用范围。自由转述（assistant 用自己的话总结）不该被
# 「claim 与引用片段否定极性必须一致」这条硬规则判死；只有摘录型/近似摘录的 claim
# 才承担这个义务。实测分布：N_negation（插否定）覆盖率 0.82–0.93、P_verbatim/O_baseline
# 1.0；自由转述的 P_paraphrase 0.00–0.40，0.6 是清晰分界。
_EXCERPT_CONTAINMENT = 0.6

VERDICTS = ("verified", "degraded", "rejected")
REJECT_CAUSES = (
    "invalid_anchor",
    "verbatim",
    "preserve_negation",
    "preserve_speaker",
    "skeleton",
    "budget_exhausted",
    "untrusted_writer",  # A2 预留（SPEC §3.3 前置条件 / D-PB-1 后置）：单租户写入路径
    #   不产生该 cause（无 producer）；保留枚举是为 A2 触发时契约稳定，见 docs/SPEC-DECISIONS §17-9。
    "search_empty",
    # v4 能力层（契约 §6）：引用集 hard 失败 / 场景谓词 hard 失败
    "citation_set",
    "scenario",
)

POLICY_VERSION = "p1"

# --------------------------------------------------------------------------- #
# 降级原因标签（v4.4，契约 §6）：verdict == "degraded" 时说明"为什么降级"
# --------------------------------------------------------------------------- #
# 产品要求：`degraded` 必须能说清"为什么降级"，但**不改判**——软失败仍是 `degraded`，
# 不升 `rejected`，也不影响任何既有判定（这些字段只在最终 `degraded` 返回时填充）。
#
# 映射是**确定性、封闭**的（谓词名 → 原因标签）：
#   skeleton_grounding     → "partial_evidence"     证据只部分接地（断言证据不足）
#   scenario_cross_session → "cross_session"        引用了当前会话之外的记录（指代不可解析）
#   over_citation          → "over_citation"        过度引用（supporting 无增量证据）
#   preserve_temporal      → "temporal"             引用丢掉/改写时间项
#   no_generalization      → "over_generalization"  把条件句扩大成一般断言
#   其它 skeleton_*        → "skeleton_<reason>"    其余骨架软失败按原 reason 命名
#                                                  （如 skeleton_temporal）
#   （未收录的软谓词）      → 谓词名本身（保持字段总是可解释，不静默丢弃）
DEGRADE_REASON_OF: dict[str, str] = {
    "skeleton_grounding": "partial_evidence",
    "skeleton_hard_unit_grounding": "partial_evidence",
    # v4.6：论元级失败单独命名，供发射门控用不同措辞（用户裁决：B 情况要细分原因）
    "skeleton_arg_object": "argument_mismatch",
    "skeleton_arg_subject": "argument_mismatch",
    "skeleton_arg_predicate": "argument_mismatch",
    "skeleton_arg_pred_family": "argument_mismatch",
    "skeleton_arg_unit_coverage": "argument_mismatch",
    "skeleton_plural_uncovered": "argument_mismatch",
    "scenario_cross_session": "cross_session",
    # v4.6：superseded 由 hard 改 soft（产品口径：保留但加"后来被更正过"前缀）
    "scenario_superseded": "scenario_superseded",
    # Plan Z C2：第 5 谓词当前是 hard-only（不会走降级路径）；映射保留是为了契约枚举完整、
    # 且将来若裁决把严重度改为 soft，"残缺回答"的措辞与骨架 grounding 同义（证据不完整）。
    "scenario_evidence_incomplete": "partial_evidence",
    "over_citation": "over_citation",
    "preserve_temporal": "temporal",
    "no_generalization": "over_generalization",
    # v4.7-meta（F1 Phase 1）：量词泛化复用 over_generalization 口径；来源归属单列标签
    "quantifier_generalization": "over_generalization",
    "source_attribution": "source_attribution",
}

# 主原因取**固定谓词顺序**里的第一个。顺序 = `enforce()` 的执行顺序（本模块 docstring 的
# 1→5 级：Tier 0 软谓词 → Tier 1 骨架 → Tier 2 引用集 → Tier 3 场景），不依赖 `failed`
# 列表的拼接顺序，因此新增检查项不会悄悄改变既有降级原因。
DEGRADE_REASON_PREDICATE_ORDER: tuple[str, ...] = (
    "preserve_temporal",
    "no_generalization",
    # v4.7-meta：执行顺序在 Tier 0（source_attribution 在 apply_obligations 内，
    # quantifier 紧随其后追加），故排在 no_generalization 之后、骨架族之前。
    "quantifier_generalization",
    "source_attribution",
    "skeleton_grounding",
    "skeleton_hard_unit_grounding",
    "skeleton_arg_object",
    "skeleton_arg_subject",
    "skeleton_arg_predicate",
    "skeleton_arg_pred_family",
    "skeleton_arg_unit_coverage",
    "skeleton_plural_uncovered",
    "over_citation",
    "scenario_cross_session",
    "scenario_superseded",
    "scenario_evidence_incomplete",
)

# `degrade_reasons` 里可能出现的**封闭**标签集（骨架族的 `skeleton_<reason>` 由
# `DEGRADE_REASON_OF` 之外的 fallback 生成，见 `degrade_reason_for`）。
DEGRADE_REASON_LABELS: tuple[str, ...] = (
    "temporal",
    "over_generalization",
    "partial_evidence",
    "argument_mismatch",
    "over_citation",
    "cross_session",
    "scenario_superseded",
    # Plan Z C3/C4：证据不可解析时的可见降级标签（由 resolver 失败路径产生，不是谓词映射）
    "evidence_archived",
    "evidence_unreachable",
    "evidence_destroyed",
    "evidence_missing",
    # Plan Z 两态（SPEC §15 D-TS-3）：historical_recall 下 superseded 的"历史记录"措辞
    "historical_record",
    # v4.7-meta（F1 Phase 1）：来源归属（user_fact 断言引 assistant/tool/document）
    "source_attribution",
)

# --------------------------------------------------------------------------- #
# Plan Z 两态记忆：(谓词, claim_mode) → 降级原因（SPEC §15 D-TS-3）
# --------------------------------------------------------------------------- #
# 裁决：**不改** `scenario_superseded` 谓词语义（它仍按 v4.4 判"同一事实的显式更正"，
# 仍 soft）；两态只影响 `degrade_reason` 的措辞：
#   * unspecified / current_basis → "scenario_superseded"（既有措辞："这条后来被更正过"）；
#   * historical_recall         → "historical_record"（"这是历史记录，当前状态可能已不同"）——
#     回忆历史时，被更正的旧状态本身是答案，不该被说成"已过时"。
# 「不新增第 5 语域」：这里只复用既有语域 + 新降级标签，不改 registers。
HISTORICAL_RECORD_DEGRADE_REASON = "historical_record"
MODE_DEGRADE_REASON_OF: dict[tuple[str, str], str] = {
    (HISTORICAL_RECALL_CLAIM_MODE, "scenario_superseded"): HISTORICAL_RECORD_DEGRADE_REASON,
}

# --------------------------------------------------------------------------- #
# Plan Z C3/C4：证据解析失败 → 降级原因（确定性封闭映射）
# --------------------------------------------------------------------------- #
# 方向（用户裁决）：无法证伪 → 不 hard；静默 pass = 假接受 → 不 pass。故一律 degrade，
# 并带可审计的 `degrade_reason`。原因由 resolver 抛出的 `EvidenceUnavailable.reason` 给出；
# 生产代理负责把网络/超时/解密失败归到 `EVIDENCE_UNAVAILABLE_REASONS` 的封闭集合里。
EVIDENCE_DEGRADE_REASON_OF: dict[str, str] = {
    "archived_timeout": "evidence_archived",
    "archived_unreachable": "evidence_unreachable",
    "destroyed": "evidence_destroyed",
    "missing": "evidence_missing",
}
# 解析失败时 `failed` 里的谓词名（不是场景谓词；报告层据此区分"证据取不到"与"证据不成立"）
EVIDENCE_RESOLUTION_PREDICATE = "evidence_resolution"

# --------------------------------------------------------------------------- #
# internal-task：未锚定窗口 cap（SPEC §2.3 U2）
# --------------------------------------------------------------------------- #
# `failed` 里的谓词名（与 `evidence_resolution` 同款"非谓词原因"先例：只做可见性，
# 不参与任何硬判定）。**不**登记进 `DEGRADE_REASON_OF` / `DEGRADE_REASON_PREDICATE_ORDER` /
# `DEGRADE_REASON_LABELS`——那三张表是冻结契约（`tests/test_degrade_reasons.py` 逐项锁定），
# 锚定原因（`unanchored_window` / `anchor_failed` / `quarantined`）由 `AnchorCap` 直接给出，
# 主原因恒取锚定原因（"取最严"），既有软原因随后去重保序。
ANCHOR_STATUS_PREDICATE = "anchor_status"

assert set(EVIDENCE_DEGRADE_REASON_OF) == set(EVIDENCE_UNAVAILABLE_REASONS), (
    "EVIDENCE_DEGRADE_REASON_OF must be total over EVIDENCE_UNAVAILABLE_REASONS"
)


def degrade_reason_for(
    predicate_name: str, claim_mode: str = UNSPECIFIED_CLAIM_MODE
) -> str:
    """把 (失败谓词名, claim_mode) 映射成降级原因标签（纯函数、确定性）。

    `skeleton_grounding` 是唯一被单独命名的骨架失败（partial_evidence）；其余骨架
    软失败保留 reason（`skeleton_temporal` 等），既不改写语义也不丢信息。
    Plan Z 两态（SPEC §15 D-TS-3）：只有 `historical_recall` + `scenario_superseded`
    这一组合改变措辞（→ `historical_record`），其余组合与加两态之前逐字节一致。
    """
    mode_mapped = MODE_DEGRADE_REASON_OF.get((claim_mode, predicate_name))
    if mode_mapped is not None:
        return mode_mapped
    mapped = DEGRADE_REASON_OF.get(predicate_name)
    if mapped is not None:
        return mapped
    if predicate_name.startswith("skeleton_"):
        return "skeleton_" + predicate_name[len("skeleton_"):]
    return predicate_name


def _effective_claim_mode(
    context: Optional[ScenarioContext], claim_mode: Optional[str]
) -> str:
    """决定本次判定的两态模式（**只认显式输入**，不推断）。

    优先级：`context.claim_mode`（非 unspecified，最贴近这条断言）> `claim_mode` 显式参数
    （管线级默认）> `unspecified`。`claim_mode=None` 且 context 缺省时与加两态之前逐字节
    一致。非法值显式报错，不静默回落。
    """
    ctx_mode = getattr(context, "claim_mode", None)
    if ctx_mode is not None and ctx_mode != UNSPECIFIED_CLAIM_MODE:
        mode = ctx_mode
    elif claim_mode is not None:
        mode = claim_mode
    else:
        mode = UNSPECIFIED_CLAIM_MODE
    if mode not in CLAIM_MODES:
        raise ValueError(f"claim_mode must be one of {CLAIM_MODES}, got {mode!r}")
    return mode


def _degrade_reason_rank(predicate_name: str) -> int:
    """固定谓词顺序的排序键；未收录的骨架名并到骨架族，其余排到末尾。"""
    if predicate_name in DEGRADE_REASON_PREDICATE_ORDER:
        return DEGRADE_REASON_PREDICATE_ORDER.index(predicate_name)
    if predicate_name.startswith("skeleton_"):
        return DEGRADE_REASON_PREDICATE_ORDER.index("skeleton_grounding")
    return len(DEGRADE_REASON_PREDICATE_ORDER)


def _degrade_reasons(
    results: list[PredicateResult], claim_mode: str = UNSPECIFIED_CLAIM_MODE
) -> tuple[str, ...]:
    """从失败谓词里抽取降级原因（固定顺序、同因去重）。

    只取 `severity == "soft"` 且 `not passed` 的谓词：硬失败会直接 `rejected`
    （不走本函数），所以 `degraded` 的原因集合与软失败集合一一对应。
    重复的同一原因（如多条 supporting 各自触发 `over_citation`）只保留一次。
    `claim_mode` 只影响 (谓词, mode) 的措辞映射（historical_recall 的 superseded）。
    """
    soft_failed = [r for r in results if not r.passed and r.severity == "soft"]
    ordered = sorted(soft_failed, key=lambda r: _degrade_reason_rank(r.name))  # stable
    out: list[str] = []
    for r in ordered:
        reason = degrade_reason_for(r.name, claim_mode)
        if reason not in out:
            out.append(reason)
    return tuple(out)


@dataclass(frozen=True)
class Citation:
    anchor_id: str
    offset: int
    quote: str

    @property
    def length(self) -> int:
        return len(self.quote)


@dataclass(frozen=True)
class Claim:
    citation: Citation
    asserted_speaker: Optional[str] = None
    claim_type: str = "excerpt"
    # Tier 1 骨架需要断言文本；不提供时只走 Tier 0（摘录型断言的常态）
    text: Optional[str] = None
    supporting: tuple[Citation, ...] = ()


@dataclass
class EnforcementResult:
    verdict: str
    coverage: dict
    rejected_cause: Optional[str] = None
    failed: list[PredicateResult] = field(default_factory=list)
    elapsed_us: float = 0.0
    anchor_id: Optional[str] = None
    # v4.4 降级原因：**只在 verdict == "degraded" 时填充**，其余情形保持 None / ()。
    # 字段加在末尾且都有默认值 → 既有构造点与读取点（registers.py 等）行为不变。
    degrade_reason: Optional[str] = None
    degrade_reasons: tuple[str, ...] = ()

    @property
    def hard_failed(self) -> list[str]:
        return [p.name for p in self.failed if p.severity == "hard" and not p.passed]

    @property
    def soft_failed(self) -> list[str]:
        return [p.name for p in self.failed if p.severity == "soft" and not p.passed]


class _ResolvedLedgerView:
    """只读账本视图：本地记录优先，缺失锚点由注入 resolver 解析后覆盖（Plan Z C4）。

    目的：让 Tier 0 / Tier 1 / 引用集 / 场景谓词看到**同一份**证据视图，从而满足
    "resolver 正常 → 与本地记录同结果"。本类不做任何 I/O——解析在
    `_resolve_missing_evidence()` 里一次性完成，这里只做确定性的字典查找。
    """

    def __init__(self, ledger, resolved: Mapping[str, AnchorRecord]) -> None:
        self._ledger = ledger
        # dict 保留插入顺序（= claim 里锚点的声明顺序），因此 records 的扩展顺序是确定的
        self._resolved = dict(resolved)

    def __len__(self) -> int:
        return len(self._ledger) + len(self._resolved)

    def __iter__(self):
        return iter(self.records)

    @property
    def records(self) -> tuple[AnchorRecord, ...]:
        return tuple(self._ledger.records) + tuple(self._resolved.values())

    @property
    def tip_hash(self):
        """链尖仍是底层账本的链尖：resolver 解析出的冷归档记录**不入链**。"""
        return getattr(self._ledger, "tip_hash", None)

    def get(self, anchor_id: str) -> AnchorRecord:
        rec = self._resolved.get(anchor_id)
        if rec is not None:
            return rec
        return self._ledger.get(anchor_id)

    def try_get(self, anchor_id: str) -> Optional[AnchorRecord]:
        rec = self._resolved.get(anchor_id)
        if rec is not None:
            return rec
        return self._ledger.try_get(anchor_id)


def _claim_anchor_ids(claim) -> list[str]:
    """claim 引用到的 anchor id（主引用 → supporting 声明顺序，去重保序）。"""
    out: list[str] = []
    seen: set[str] = set()

    def push(anchor_id) -> None:
        aid = str(anchor_id)
        if aid not in seen:
            seen.add(aid)
            out.append(aid)

    cit = getattr(claim, "citation", None)
    if cit is not None:
        push(cit.anchor_id)
    for sup in getattr(claim, "supporting", ()) or ():
        push(sup.anchor_id)
    return out


def _resolve_missing_evidence(
    ledger: AnchorLedger,
    claim,
    resolver: Callable[[str], AnchorRecord],
) -> tuple[Optional[object], Optional[tuple[str, str]], Optional[RecordVerificationError]]:
    """一次性解析本地账本里取不到的锚点（Plan Z C4）。

    返回 `(view, degrade, hard_failure)`：
      * `view`：可直接替代 `ledger` 的只读视图（全部本地命中时就是 `ledger` 本身）；
      * `degrade`：`(reason, detail)`，reason 属于 `EVIDENCE_UNAVAILABLE_REASONS`，
        调用方必须据此返回 degraded（**不得静默 pass**）；
      * `hard_failure`：本地有这条记录但验签失败 → 保持既有 hard 拒绝（篡改 = 攻击，不降级）。

    I/O 只可能发生在调用方注入的 resolver 里；core 不 sleep、不读时钟、不联网。
    """
    resolved: dict[str, AnchorRecord] = {}
    for anchor_id in _claim_anchor_ids(claim):
        try:
            ledger.get(anchor_id)
            continue
        except RecordVerificationError as exc:
            if "not found" not in exc.reason:
                # 本地记录在但被改/签名不符：既有 hard 拒绝路径，不因有 resolver 而降级
                return None, None, exc
        try:
            rec = resolver(anchor_id)
        except EvidenceUnavailable as exc:
            return None, (exc.reason, exc.detail or str(exc)), None
        if rec is None:
            return None, ("missing", f"anchor {anchor_id!r}: resolver returned no record"), None
        if not isinstance(rec, AnchorRecord):
            raise TypeError(
                "resolver must return AnchorRecord or raise EvidenceUnavailable, "
                f"got {type(rec).__name__}"
            )
        if rec.id != anchor_id:
            return None, (
                "missing",
                f"anchor {anchor_id!r}: resolver returned record {rec.id!r}",
            ), None
        try:
            # 冷归档记录必须过与本地记录完全相同的校验才允许进入执法路径
            ledger.verify(rec)
        except RecordVerificationError as exc:
            return None, (
                "archived_unreachable",
                f"anchor {anchor_id!r}: resolved record failed verification: {exc.reason}",
            ), None
        resolved[anchor_id] = rec
    if not resolved:
        return ledger, None, None
    return _ResolvedLedgerView(ledger, resolved), None, None


def _evidence_degraded_result(
    reason: str, detail: str, *, started_ns: int, anchor_id: Optional[str],
    coverage_full: bool, decision: Optional[SamplingDecision] = None,
) -> EnforcementResult:
    """证据不可解析时的可见降级（Plan Z C3/C4）：不 hard、不静默 pass。"""
    degrade = EVIDENCE_DEGRADE_REASON_OF[reason]
    return EnforcementResult(
        verdict="degraded",
        # 证据取不到 → 后续全量检查一次都没跑，coverage 如实标 False（不是"跑过且通过"）
        coverage=_coverage(False, decision=decision, bucket="soft-degraded"),
        failed=[
            PredicateResult(
                EVIDENCE_RESOLUTION_PREDICATE,
                False,
                "soft",
                f"evidence unavailable ({reason}): {detail}",
            )
        ],
        elapsed_us=_elapsed(started_ns),
        anchor_id=anchor_id,
        degrade_reason=degrade,
        degrade_reasons=(degrade,),
    )


def _anchor_seq_for(record, anchor_seq_of: Optional[Callable]) -> int:
    """取一条被引记录的账本序号（**不猜**：取不到就报错，不静默跳过）。

    `anchor_seq_of=None`（默认）→ 读 `record.seq`；给出时用注入的纯 callable。
    序号必须是非负 `int`（`bool` 不算）——猜错 seq 就是把 cap 施加到错误的记录上，
    会让"未锚定"的记录被当"已锚定"，正好把 §2.3 的护栏反过来用。
    """
    seq = getattr(record, "seq", None) if anchor_seq_of is None else anchor_seq_of(record)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(
            "anchor_seq_of must yield a non-negative int seq for record "
            f"{getattr(record, 'id', '?')!r}, got {seq!r}"
        )
    return seq


def _anchor_seqs_of_claim(
    source, claim, anchor_seq_of: Optional[Callable]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """被引记录（主引用 → supporting，去重保序）的 `(seqs, anchor_ids)`。

    账本里取不到的锚点（将由第 0/1 级报 `search_empty` / `invalid_anchor`）不参与 cap：
    不在这里重复报错，也不凭空给一个 seq。
    """
    seqs: list[int] = []
    ids: list[str] = []
    for anchor_id in _claim_anchor_ids(claim):
        record = source.try_get(anchor_id)
        if record is None:
            continue
        ids.append(anchor_id)
        seqs.append(_anchor_seq_for(record, anchor_seq_of))
    return tuple(seqs), tuple(ids)


def _apply_anchor_cap(
    result: EnforcementResult,
    cap: Optional[AnchorCap],
    *,
    full_checks: bool,
    cov,
    detail: str,
) -> EnforcementResult:
    """把锚定 cap 施加到最终判定上（**只降不升**；`cap=None` / 允许 verified 时原样返回）。

    施加内容（契约 `docs/UNANCHORED-WINDOW.md` §4）：

      1. `verified` → `degraded`（`unanchored` / `anchor_failed` / `quarantined` 一律不得事实）；
      2. `coverage.full_checks_ran` → `False`（经 `cov()` 重算，`stratified_bucket` 随之自洽）；
      3. `degrade_reason` 取锚定原因（最严、首位），`degrade_reasons` 去重保序；
      4. `failed` 追加一条 `anchor_status` soft 结果（可见性，不参与硬判定）。

    `rejected` 不被改写：它已经低于任何 cap（改它会把"未锚定"误判成"伪造"）。
    """
    if cap is None or cap.allow_verified or result.verdict == "rejected":
        return result
    reasons = (cap.degrade_reason,) + tuple(
        reason for reason in result.degrade_reasons if reason != cap.degrade_reason
    )
    return EnforcementResult(
        verdict="degraded",
        coverage=cov(bool(full_checks) and bool(cap.full_checks_ran), "degraded"),
        rejected_cause=result.rejected_cause,
        failed=list(result.failed) + [
            PredicateResult(ANCHOR_STATUS_PREDICATE, False, "soft", detail)
        ],
        elapsed_us=result.elapsed_us,
        anchor_id=result.anchor_id,
        degrade_reason=reasons[0],
        degrade_reasons=reasons,
    )


def enforce(
    ledger: AnchorLedger,
    claim: Claim,
    *,
    scope_mode: str = "clause",
    coverage_full: bool = True,
    extra: Optional[list[str]] = None,
    policy: Optional[SkeletonPolicy] = None,
    session_dates: Optional[Mapping] = None,
    idf_model: Optional[IDFModel] = None,
    context: Optional[ScenarioContext] = None,
    resolver: Optional[Callable[[str], AnchorRecord]] = None,
    claim_mode: Optional[str] = None,
    cache=None,
    sampling: Optional[SamplingConfig] = None,
    anchor_state: Optional[AnchorWindowState] = None,
    anchor_seq_of: Optional[Callable] = None,
) -> EnforcementResult:
    """确定性执法。**执行路径不调用任何模型**（公理 B）。

    `session_dates` / `idf_model` 只影响 Tier 1：
      - `session_dates`: {(source_id, episode_id): 会话日期串}，把会话日期并进证据时间池；
      - `idf_model`: IDF 权重表；不给且策略要求 IDF 时，从 `ledger` 现算并缓存
        （纯计数，仍然是确定性的、不碰模型）。

    `context`（v4，契约 §6）只影响第 5 级场景谓词：`None` 或 `policy.scenario=False` 时
    场景谓词不执行。`policy` 在所有层级都参与：`policy.zh` 同时传给 Tier 0 与 IDF 构建，
    保证中文词法层在 Tier 0/Tier 1 里用的是同一套分词口径。

    `resolver`（Plan Z C4）：`None`（默认）时行为与 C4 之前**逐字节一致**；给出时，本地账本
    取不到的锚点交给它解析（纯 callable，`anchor_id -> AnchorRecord`，失败抛
    `EvidenceUnavailable(reason)`）。解析成功 → 解析结果进同一份只读视图，后续各层与"记录
    本来就在本地"同结果；解析失败 → **可见降级**（`degrade_reason` 见
    `EVIDENCE_DEGRADE_REASON_OF`），绝不静默 pass。core 内不 sleep / 不读时钟 / 不联网。

    `claim_mode`（Plan Z 两态，SPEC §15 D-TS-3）：`None`（默认）时读 `context.claim_mode`，
    两者都没有 → `unspecified`（**判定逐字节不变**）。只影响 `degrade_reason` 的措辞
    （`historical_recall` 下 `scenario_superseded` → `historical_record`），**不改任何判定、
    不改谓词语义、不新增语域**。意图只认显式输入：本函数不读题面/answer_policy/模型输出。

    `cache`（internal-task，可选）：`EngineCache` 实例。本函数**不持有跨请求状态**：IDF/实体
    派生缓存全部来自注入的这个对象；`None`（默认）→ 进程级兼容默认缓存（结果与历史逐字节
    一致）。缓存只做 memoization，清空/重建不改任何判定（`tests/test_stateless.py`）。

    `sampling`（internal-task，可选）：`audit.SamplingConfig`。给出时把**审计对照组抽样决策**
    写进 `coverage`（`sampling_rate/decision_seed/stratified_bucket/sampled/unmeasured(_reason)`）；
    `None`（默认）→ `sampling_rate=0.0 + unmeasured=True + reason="sampling_disabled"`
    （不再写假的 `1.0`）。**纯元数据**：不改 verdict/cause/failed/degrade，也不改任何谓词执行
    （`full_checks_ran` 仍独立表示贵检查是否跑完）；决策只由 `(tenant, ledger tip, config,
    stable_key)` 的 sha256 派生，无时钟/无随机源。契约见 `docs/AUDIT-SAMPLING-DESIGN.md` §4.4。

    `anchor_state` / `anchor_seq_of`（internal-task，未锚定窗口，SPEC §2.3）：`anchor_state=None`
    （默认）时**整段不执行**，判定与加该参数之前逐字节一致。给出 `AnchorWindowState` 时，对被引
    记录（主引用 + `supporting`，去重保序）取最严 `AnchorCap`：`unanchored` / `anchor_failed` /
    `quarantined` 的记录一律**不得 verified** → verdict 降 `degraded`、
    `coverage.full_checks_ran=False`、`degrade_reason` 取 `unanchored_window` / `anchor_failed` /
    `quarantined`，并在 `failed` 追加 `anchor_status`。**只降不升、不改谓词判定、不新增
    `rejected_cause`、不改三张降级原因表**；本函数不读时钟、不做对账（状态由调用方持有）。
    `anchor_seq_of`：`None`（默认）读 `record.seq`；给出时必须是返回非负 `int` 的纯 callable
    （取不到 seq → `ValueError`，**不猜**）。契约见 `docs/UNANCHORED-WINDOW.md` §4。
    """
    started = time.perf_counter_ns()
    cit = claim.citation
    # 策略提前构造：Tier 0 的 zh 开关与第 4/5 级都要用它；构造是纯函数，默认值 = 历史 v2 行为
    pol = policy or SkeletonPolicy()
    # Plan Z 两态：context.claim_mode（非 unspecified）> claim_mode 参数 > unspecified（无推断）
    mode = _effective_claim_mode(context, claim_mode)

    # internal-task：审计对照组抽样决策（纯元数据，不参与任何判定）。
    # 只读账本链尖属性（O(1)，无 I/O）；未启用采样时连 tip 都不取，默认路径零额外开销。
    if sampling is not None and not isinstance(sampling, SamplingConfig):
        raise TypeError("sampling must be audit.SamplingConfig or None")
    audit_decision = sampling_decision(
        config=sampling,
        ledger_tip=_ledger_tip(ledger) if sampling is not None else None,
        # 稳定键 = 记录 id + 引用位置 + 引用文本；只在 sha256 输入里出现，不落 coverage
        stable_key=f"{cit.anchor_id}|{cit.offset}|{cit.quote}",
        policy_version=POLICY_VERSION,
    )

    def cov(full: bool, verdict: str) -> dict:
        """coverage 构造点：judged verdict → 风险桶标签（只标注，不改抽样哈希）。"""
        return _coverage(full, decision=audit_decision, bucket=risk_bucket(verdict))

    # internal-task：未锚定窗口的入参校验（`None` = 未启用；后面的整段 cap 逻辑都不执行）
    if anchor_state is not None and not isinstance(anchor_state, AnchorWindowState):
        raise TypeError("anchor_state must be unanchored.AnchorWindowState or None")
    if anchor_seq_of is not None and not callable(anchor_seq_of):
        raise TypeError("anchor_seq_of must be callable(record) -> int seq, or None")

    # 第 0 级（Plan Z C4，仅在注入 resolver 时启用）：解析本地账本缺失锚点。
    # resolver=None 时整段不执行 → 默认路径零行为变化。
    source = ledger
    if resolver is not None:
        view, degrade, hard_failure = _resolve_missing_evidence(ledger, claim, resolver)
        if hard_failure is not None:
            # 本地记录存在但验签失败：保持既有 hard 拒绝（篡改是攻击，不因有 resolver 而降级）
            return EnforcementResult(
                verdict="rejected",
                coverage=cov(coverage_full, "rejected"),
                rejected_cause="invalid_anchor",
                failed=[PredicateResult("anchor", False, "hard", hard_failure.reason)],
                elapsed_us=_elapsed(started),
                anchor_id=cit.anchor_id,
            )
        if degrade is not None:
            return _evidence_degraded_result(
                degrade[0], degrade[1], started_ns=started,
                anchor_id=cit.anchor_id, coverage_full=coverage_full,
                decision=audit_decision,
            )
        source = view

    # 第一级：锚定验证（哈希 + 全载荷签名）——无条件全量
    try:
        rec = source.get(cit.anchor_id)
    except RecordVerificationError as exc:
        return EnforcementResult(
            verdict="rejected",
            coverage=cov(coverage_full, "rejected"),
            rejected_cause="invalid_anchor" if "not found" not in exc.reason else "search_empty",
            failed=[PredicateResult("anchor", False, "hard", exc.reason)],
            elapsed_us=_elapsed(started),
            anchor_id=cit.anchor_id,
        )

    # 第六级（internal-task）：锚定窗口 cap。只在注入 `anchor_state` 时计算（纯查表，无 I/O、无时钟）。
    # 位置放在"主引用已验签成功"之后：被引记录的 seq 必须先可信，才谈得上查它的锚定状态。
    anchor_cap: Optional[AnchorCap] = None
    anchor_detail = ""
    if anchor_state is not None:
        seqs, anchor_ids = _anchor_seqs_of_claim(source, claim, anchor_seq_of)
        anchor_cap = cap_for_seqs(anchor_state, seqs)
        anchor_detail = (
            f"cited anchors {list(anchor_ids)} -> status={anchor_cap.status} "
            f"(cap={anchor_cap.verdict_cap}, permanent={anchor_cap.permanent})"
        )

    def capped(result: EnforcementResult, *, full: bool) -> EnforcementResult:
        """施加锚定 cap（`anchor_state=None` 时 `cap is None` → 原样返回 = 零变化）。"""
        return _apply_anchor_cap(result, anchor_cap, full_checks=full, cov=cov,
                                 detail=anchor_detail)

    # 第二级：verbatim + Tier 0 谓词——无条件全量
    results = apply_obligations(
        rec,
        cit.quote,
        cit.offset,
        scope_mode=scope_mode,
        asserted_speaker=claim.asserted_speaker,
        extra=extra,
        zh=pol.zh,
        # v4.7-meta（F1 Phase 1，默认关闭）：`source_attribution` soft 谓词 +
        # `asserted_scope` 只在该开关打开时参与（缺省 unspecified → 谓词不判）。
        source_type=pol.source_type,
        asserted_scope=(context.asserted_scope if context is not None else "unspecified"),
    )
    # 第二级补充（v4.1/v4.2）：断言文本级的中文否定极性。
    #   Tier 0 的 preserve_negation 只比较"引用片段 vs 证据子句"，看不到 claim 自己引入/丢掉的否定。
    #   中文真实语料里 N_negation 这一类（把"我去了"改写成"我没有去"）必须在这一层抓：
    #   claim 的否定极性 ≠ 所引片段的否定极性 → 硬失败。
    #   v4.2 收窄：只对**摘录型/近似摘录**的 claim 生效（token 覆盖率 ≥ _EXCERPT_CONTAINMENT）。
    #   自由转述（assistant 用自己的话总结、可能自己加否定）不适用这条硬规则，交给 Tier 1；
    #   否则会把合法的转述误杀（首轮实测 P_paraphrase strict 0.05→0.40 就是这里过报）。
    if pol.zh and claim.text and has_cjk(claim.text):
        claim_tokens = content_tokens(claim.text, zh=True)
        cite_tokens = content_tokens(cit.quote, zh=True)
        containment = (
            len(claim_tokens & cite_tokens) / len(claim_tokens) if claim_tokens else 0.0
        )
        if containment >= _EXCERPT_CONTAINMENT:
            claim_neg = zh_negated(claim.text)
            cite_neg = zh_negated(cit.quote)
            results.append(
                PredicateResult(
                    "preserve_negation_claim",
                    claim_neg == cite_neg,
                    "hard",
                    "" if claim_neg == cite_neg else
                    f"claim negation polarity mismatch: claim negated={claim_neg}, "
                    f"cited quote negated={cite_neg} (excerpt containment={containment:.2f})",
                )
            )
    # 第二级补充（v4.7-meta，F1 Phase 1）：量词泛化（soft-only，默认关闭）。
    # 判据单侧：claim 出现（未被否定的）量词，而全部证据都没有量词 → soft 失败。
    # 证据也有量词 / claim 无量词 → passed（宁可漏，不假杀）；不能产生 verified 资格。
    if pol.quantifier and claim.text:
        evidence_texts = [rec.content]
        for sup in claim.supporting:
            try:
                evidence_texts.append(source.get(sup.anchor_id).content)
            except Exception:
                continue  # 不可验证的 supporting 交给 Tier 1/cite_set 报，不在此重复
        results.append(quantifier_generalization(claim.text, evidence_texts))

    failed = [r for r in results if not r.passed]
    hard = [r for r in failed if r.severity == "hard"]
    soft = [r for r in failed if r.severity == "soft"]

    if hard:
        return EnforcementResult(
            verdict="rejected",
            coverage=cov(coverage_full, "rejected"),
            rejected_cause=hard[0].name,
            failed=results,
            elapsed_us=_elapsed(started),
            anchor_id=rec.id,
        )

    if not coverage_full:
        # §2.3-1/4：未锚定窗口内的记录即使"无条件全量项"全过，也不得 verified（cap 会降为 degraded）
        return capped(EnforcementResult(
            verdict="verified",
            coverage=cov(False, "verified"),
            failed=results,
            elapsed_us=_elapsed(started),
            anchor_id=rec.id,
        ), full=False)

    # 第三级（Tier 1）：骨架——只在有断言文本且覆盖完整时执行（贵检查，可被采样跳过）
    if claim.text and pol.enabled:
        supporting_records = []
        for sup in claim.supporting:
            try:
                supporting_records.append(source.get(sup.anchor_id))
            except RecordVerificationError as exc:
                return EnforcementResult(
                    verdict="rejected",
                    coverage=cov(True, "rejected"),
                    rejected_cause="invalid_anchor",
                    failed=results + [PredicateResult("anchor", False, "hard", exc.reason)],
                    elapsed_us=_elapsed(started),
                    anchor_id=rec.id,
                )
        idf = idf_model
        if pol.idf and idf is None:
            idf = idf_for_ledger(source, stem_ok=pol.stem, stop_mode=pol.stop_mode,
                                 zh=pol.zh, cache=cache)
        sk = skeleton_check(claim.text, [rec, *supporting_records], pol,
                            session_dates=session_dates, idf_model=idf,
                            entities=entities_for_ledger(source, cache=cache).get(rec.source_id))
        if not sk.ok:
            results = results + [
                PredicateResult(f"skeleton_{sk.reason}", False, sk.severity, sk.detail)
            ]
            if pol.failure_mode == "rejected":
                return EnforcementResult(
                    verdict="rejected",
                    coverage=cov(True, "rejected"),
                    rejected_cause="skeleton",
                    failed=results,
                    elapsed_us=_elapsed(started),
                    anchor_id=rec.id,
                )

    # 第四级（v4）：引用集校验——只在 cite_set 打开且有 supporting 时逐条校验（契约 §4）
    # 注意顺序：Tier 1 的 supporting anchor 预检先于本层，因此"有断言文本 + supporting anchor
    # 不存在"由 Tier 1 报 invalid_anchor；没有断言文本时本层报 citation_set（契约 §6 的顺序）。
    if pol.cite_set and claim.supporting:
        cite_results = check_citation_set(source, claim, zh=pol.zh, policy=pol)
        results = results + cite_results
        if any(p.severity == "hard" and not p.passed for p in cite_results):
            return EnforcementResult(
                verdict="rejected",
                coverage=cov(True, "rejected"),
                rejected_cause="citation_set",
                failed=results,
                elapsed_us=_elapsed(started),
                anchor_id=rec.id,
            )

    # 第五级（v4）：场景谓词——只在 scenario 打开且给定 context 时执行（契约 §5）
    if pol.scenario and context is not None:
        scen_results = check_scenario(source, claim, context, policy=pol)
        results = results + scen_results
        if any(p.severity == "hard" and not p.passed for p in scen_results):
            return EnforcementResult(
                verdict="rejected",
                coverage=cov(True, "rejected"),
                rejected_cause="scenario",
                failed=results,
                elapsed_us=_elapsed(started),
                anchor_id=rec.id,
            )

    soft_all = [r for r in results if not r.passed and r.severity == "soft"]
    # v4.4：degraded 时给出"为什么降级"（主原因 = 固定谓词顺序的第一个；全部原因去重保序）。
    # verified（无软失败）时保持默认 None / ()：字段只在 degraded 上有意义。
    # Plan Z 两态：mode 只改 (谓词, mode) 的措辞映射，不改判定（`_degrade_reasons` 内映射）。
    reasons = _degrade_reasons(results, mode) if soft_all else ()
    verdict = "degraded" if soft_all else "verified"
    # 第六级（internal-task）：锚定 cap 在本函数的**最终判定**上施加（只降不升）。
    return capped(EnforcementResult(
        verdict=verdict,
        coverage=cov(True, verdict),
        failed=results,
        elapsed_us=_elapsed(started),
        anchor_id=rec.id,
        degrade_reason=reasons[0] if reasons else None,
        degrade_reasons=reasons,
    ), full=coverage_full)


def _ledger_tip(ledger) -> Optional[str]:
    """账本链尖哈希（纯属性读取；无 I/O、无时钟）。

    只认显式 `tip_hash` 属性（`AnchorLedger` / `_ResolvedLedgerView` 提供）；
    没有该属性 → `None` → 抽样决策落 `unmeasured(no_ledger_tip)`，
    **不去猜**（不遍历记录、不读文件、不伪造 seed）。
    """
    tip = getattr(ledger, "tip_hash", None)
    return tip if isinstance(tip, str) and tip else None


def _coverage(
    full: bool,
    *,
    decision: Optional[SamplingDecision] = None,
    bucket: Optional[str] = None,
) -> dict:
    """coverage = SPEC §3.3 五字段 + internal-task 审计扩展三键（additive）。

    `full_checks_ran` 仍只表示"本次执法是否跑完贵检查"；`sampling_rate / decision_seed /
    stratified_bucket / sampled / unmeasured(_reason)` 只描述**审计对照组抽样状态**
    （不是"跑了多少比例的检查"），且**不得反向影响 verdict**（`tests/test_coverage_sampling.py`）。
    """
    if decision is None:
        decision = sampling_decision(
            config=None, ledger_tip=None, stable_key="", policy_version=POLICY_VERSION
        )
    if bucket is not None:
        decision = decision.with_bucket(bucket)
    out = {"policy_version": POLICY_VERSION, "full_checks_ran": full}
    out.update(decision.coverage_fields())
    return out


def _elapsed(started_ns: int) -> float:
    return (time.perf_counter_ns() - started_ns) / 1000.0

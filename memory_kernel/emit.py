# SPDX-License-Identifier: Apache-2.0
"""阶段三：发射门控与强制重写（三阶段管线；契约 `docs/EMISSION-CONTRACT.md` §3）。

**绝不把模型原始输出直接透传给用户**：每个 claim segment 先过 `enforce()`，
再按判定重写：

  A verified            → 原样保留（锚点标记保留在文本里）
  B degraded            → 加 hedged 前缀（按 degrade_reason 细分措辞）
  C rejected            → 删除该 segment；若最终无任何 claim 且无 narrative → 兜底句
  D cites == []（无引用）→ 加「以下是我的个人推测：」前缀

narrative segment 原样保留（不参与执法）；`audit` 返回每条 claim 的判定详情，
**不回显给用户**。本模块不调用模型、无随机、无 I/O。

契约 v1.1（§3.1/§3.2）在此实现**语域上限**：coverage 不完整时 A 的语域由 `fact`
压到 `hedged`（措辞用 `registers` 的 `hedged/pending`）；`RegisterPolicy`（默认
`enabled=False`）是 7 条措辞变体选择器的 opt-in 开关，关闭时完全走 v4.6 旧措辞。

§4.3（`association-v1`，追加、默认关闭）在此接入**负证据**（`negative_evidence`）、
**联想断言**（`association` + `experience_registry`）与 **U10 组合断言语域上限**
（`combined_assertion_policy`，**待裁决**）：四参数全 `None` 时文本/audit 逐字节不变。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

from . import registers
from .associations import (
    AssociationClaim,
    CombinedAssertionPolicy,
    ExperienceRegistry,
    NegativeEvidence,
    combined_assertion_cap,
    expand_association,
)
from .emission_lock import LockedSnapshot, SnapshotPolicy, build_snapshot
from .enforce import Claim, Citation, enforce
from .skeleton import SkeletonPolicy

__all__ = [
    "FALLBACK_TEXT",
    "REDACTION_TEXT",
    "HEDGED_BY_REASON",
    "DEFAULT_HEDGED",
    "SPECULATION_PREFIX",
    "EMISSION_CONTRACT_VERSION",
    "REGISTER_POLICY_VERSION",
    "EmitResult",
    "RegisterPolicy",
    "Segment",
    "claim_from_segment",
    "emit_answer",
    "hedged_text",
]

#: 本模块实现的契约版本（`docs/EMISSION-CONTRACT.md` 头部版本号）。
EMISSION_CONTRACT_VERSION = "emission-contract-v1.1"
#: 语域策略版本（`RegisterPolicy.version`）。
REGISTER_POLICY_VERSION = "register-v1"

SPECULATION_PREFIX = "以下是我的个人推测："
FALLBACK_TEXT = "这件事我无法给出可核验的依据。"
#: 删除 claim 后用于保住上下文连贯性的省略标记（放在原句位置；首尾会被清理）。
REDACTION_TEXT = "（此处省略一句缺少可核验依据的内容）"

# 用户裁决（v4.6）：B（保留但降级）按**原因分别措辞**，不用统一长前缀。
# 句式：断言原句 + 括号内的短原因说明（按 degrade_reason 选）。
HEDGED_BY_REASON: dict[str, str] = {
    "over_citation": "{text}（这条引用有冗余/不直接相关，仅供参考）",
    "scenario_superseded": "{text}（这条后来被更正过，可能已过时）",
    "argument_mismatch": "{text}（主体/谓词/客体对不上，仅供参考）",
    "partial_evidence": "{text}（证据不完整，仅供参考）",
    "cross_session": "{text}（依据不在当前会话内，仅供参考）",
    "temporal": "{text}（时间上可能有出入，仅供参考）",
    "over_generalization": "{text}（说得过于笼统，仅供参考）",
    # Plan Z C3：证据被 crypto-shred 销毁 / manifest 缺失（可后续由产品文案微调）
    "evidence_destroyed": "{text}（这段记录已按删除权销毁，无法核验，仅供参考）",
    "evidence_missing": "{text}（这段记录在账本中不可达，无法核验）",
    # Plan Z C4：冷归档超时 / 不可达
    "evidence_archived": "{text}（依据在冷归档中暂不可达，无法即时核验，仅供参考）",
    "evidence_unreachable": "{text}（依据暂不可达，无法核验，仅供参考）",
    # Plan Z 两态（SPEC §15 D-TS-3）：historical_recall 下被更正的旧状态本身是答案，
    # 不能按"已过时"措辞；只换标签，不改判定（既有语域复用，不新增第 5 语域）。
    "historical_record": "{text}（这是历史记录，当前状态可能已不同，仅供参考）",
    # v4.7-meta（F1 Phase 1）：user_fact 断言引用了非用户来源（助手/外部）的内容
    "source_attribution": "{text}（这条依据不是用户本人说的，仅供参考）",
    # internal-task（SPEC §2.3 U2 未锚定窗口）：只在注入 `anchor_state` 时出现，默认路径永不使用。
    # 口径与 SPEC §2.3-6/7 一致：**不写"不存在"**，只写"还没对账 / 对账失败 / 已隔离"。
    "unanchored_window": "{text}（这条还没完成外锚对账，仅供参考）",
    "anchor_failed": "{text}（这条外锚对账已超时，不会升级为事实，仅供参考）",
    "quarantined": "{text}（这条所在区间已隔离，不得作为事实）",
}
DEFAULT_HEDGED = "{text}（依据不足，仅供参考）"

#: `failed` 里的"非谓词原因"在 `hedged/degraded` 模板 `{missing}` 位置的中文名。
#: （`RegisterPolicy(enabled=True)` 才会用到；不映射的话用户会看到裸谓词名。）
_MISSING_LABEL_OF: dict[str, str] = {
    "anchor_status": "外锚状态",
}


@dataclass(frozen=True)
class Segment:
    """模型输出的一段：narrative 原样文本，或带引用的 claim。"""

    type: str
    text: str
    cites: tuple[Citation, ...] = ()
    asserted_speaker: Optional[str] = None
    #: §4.3 / U10：调用方声明的**骨架深度**（组合断言 = 由 >1 段骨架拼出的结论）。
    #: `None`（默认）= 未声明（core 不推断深度，不数从句、不猜）。默认路径零变化。
    skeleton_depth: Optional[int] = None


@dataclass
class EmitResult:
    text: str
    audit: list[dict] = field(default_factory=list)
    #: 契约 §3.3 发射锁定快照；`None`（默认）= 未启用快照（默认路径零变化）。
    #: 锁定后**不可变**：`LockedSnapshot` 是 frozen dataclass，完整性事件写在另一个对象里。
    snapshot: Optional[LockedSnapshot] = None


@dataclass(frozen=True)
class RegisterPolicy:
    """语域策略（`register-v1`）：§3.1 上限阈值 + §3.2 措辞变体选择器。

    与 `repair.RepairPolicy` 同风格（frozen dataclass + 版本号 + 默认关闭）：

    * `enabled=False`（默认）：**完全走 v4.6 旧措辞**（A 原样 / B 按因措辞 / C 删句 / D 推测前缀）。
      7 条变体里只有「coverage 不完整」（§3.1）会被用到——它是 SPEC §4.1 的硬规则，不受
      本开关影响；本开关只控制"verified 是否加「根据记录」/ degraded 是否改用 registers 模板"。
    * `enabled=True`：按 `registers.TEMPLATES` 的格序确定性选变体（不经过模型）。
    * `min_sampling_rate`：§3.1 的**文档级严格化阈值**（默认 `None` = 关闭），与 `enabled` 无关。
      `full_checks_ran` 才是 claim 级真值，所以阈值默认不开。
    """

    version: str = REGISTER_POLICY_VERSION
    enabled: bool = False
    min_sampling_rate: Optional[float] = None

    def __post_init__(self) -> None:
        if self.min_sampling_rate is not None:
            rate = float(self.min_sampling_rate)
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"min_sampling_rate must be within [0, 1], got {self.min_sampling_rate!r}")
            object.__setattr__(self, "min_sampling_rate", rate)

    @classmethod
    def v1(cls, **overrides) -> "RegisterPolicy":
        """正式 opt-in 构造器：`RegisterPolicy.v1()` = enabled + register-v1 默认。"""
        opts = dict(enabled=True)
        opts.update(overrides)
        return cls(**opts)


def _coerce_citation(ledger, raw) -> Citation:
    if isinstance(raw, Citation):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"citation must be Citation or mapping, got {type(raw)!r}")
    anchor_id = str(raw.get("anchor") or raw.get("anchor_id") or "")
    quote = str(raw.get("quote") or "")
    offset = raw.get("offset")
    if offset is None:
        try:
            offset = ledger.get(anchor_id).content.find(quote)
        except Exception:
            offset = -1
        if offset is None or offset < 0:
            offset = 0
    return Citation(anchor_id, int(offset), quote)


def _coerce_segment(ledger, raw) -> Segment:
    if isinstance(raw, Segment):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"segment must be Segment or mapping, got {type(raw)!r}")
    stype = str(raw.get("type") or "claim")
    cites = tuple(_coerce_citation(ledger, c) for c in (raw.get("cites") or ()))
    return Segment(stype, str(raw.get("text") or ""), cites, raw.get("asserted_speaker"),
                   raw.get("skeleton_depth"))


def claim_from_segment(seg, *, ledger=None) -> Claim:
    """由 claim segment 构造 `Claim`（**单点构造**，emit/repair 共用，避免双路径）。

    契约（internal-task）：`primary = seg.cites[0]`、`supporting = seg.cites[1:]`、
    `asserted_speaker`、`text` 原样透传。仅在 `seg.cites` 非空时允许调用
    （无引用 segment 走 speculation 路径，不构造 Claim）。

    `seg` 可为 `Segment` 或 `segments-v1` 的 mapping；mapping 的 cite 需要 `ledger`
    才能补 `offset`（与 emit 既有 `_coerce_citation` 同一条路径，不另写一套）。
    """
    if isinstance(seg, Mapping):
        if str(seg.get("type") or "claim") != "claim":
            raise ValueError("claim_from_segment only accepts claim segments")
        seg = Segment("claim", str(seg.get("text") or ""), tuple(seg.get("cites") or ()),
                      seg.get("asserted_speaker"))
    cites = tuple(seg.cites or ())
    if not cites:
        raise ValueError("claim_from_segment requires at least one cite")
    if any(not isinstance(c, Citation) for c in cites):
        if ledger is None:
            raise ValueError("claim_from_segment needs ledger to coerce raw citations")
        cites = tuple(_coerce_citation(ledger, c) for c in cites)
    return Claim(citation=cites[0], text=seg.text, asserted_speaker=seg.asserted_speaker,
                 supporting=tuple(cites[1:]))


def _strip_terminal(text: str) -> str:
    """去掉句末标点/空白，避免模板拼接出「。，」。"""
    return text.strip().rstrip("。．.!！?？；;，,、 　")


def hedged_text(text: str, degrade_reason: Optional[str]) -> str:
    """B（保留但降级）的措辞：按 degrade_reason 选短原因说明，不用统一长前缀。"""
    tpl = HEDGED_BY_REASON.get(degrade_reason or "", DEFAULT_HEDGED)
    return tpl.format(text=_strip_terminal(text))


def _render_register(register: str, variant: str, text: str, *,
                     missing: str = "限定条件") -> str:
    """按 `registers.TEMPLATES` 的（语域, 变体）渲染（契约 §3.2 选择器）。"""
    tpl = registers.TEMPLATES[(register, variant)]
    return tpl.format(text=_strip_terminal(text), missing=missing,
                      ref="ref:experience/…")


def _degrade_missing(result) -> str:
    """`hedged/degraded` 模板的 `{missing}`：未通过的软谓词名，缺省「限定条件」。

    非谓词原因（`anchor_status`，internal-task）按 `_MISSING_LABEL_OF` 换成中文，避免裸谓词名进用户文本。
    """
    names = [p for p in (getattr(result, "soft_failed", None) or ())]
    labels = [_MISSING_LABEL_OF.get(name, name) for name in names]
    return "、".join(labels) or "限定条件"


def emit_answer(
    segments: Sequence,
    ledger,
    *,
    policy: Optional[SkeletonPolicy] = None,
    context=None,
    redact: bool = True,
    redaction_text: str = REDACTION_TEXT,
    resolver=None,
    claim_mode: Optional[str] = None,
    idf_model=None,
    cache=None,
    coverage_full: bool = True,
    register_policy: Optional[RegisterPolicy] = None,
    sampling=None,
    snapshot_policy: Optional[SnapshotPolicy] = None,
    locked_at=None,
    snapshot_sink: Optional[Callable[[LockedSnapshot], object]] = None,
    anchor_state=None,
    anchor_seq_of: Optional[Callable] = None,
    negative_evidence: Optional[NegativeEvidence] = None,
    association: Optional[AssociationClaim] = None,
    experience_registry: Optional[ExperienceRegistry] = None,
    combined_assertion_policy: Optional[CombinedAssertionPolicy] = None,
) -> EmitResult:
    """阶段三入口：逐条执法 + 强制重写。

    `policy` 缺省为 `SkeletonPolicy()`（v2）；中文场景请显式传 `SkeletonPolicy.v4()`，
    否则中文否定/引用集/场景谓词不会生效。

    `redact`：C（rejected）删句时是否在原句位放省略标记（默认 True），避免上下文断层；
    标记出现在首/尾或连续出现时会被清理。

    `resolver`（Plan Z C4）：冷归档证据解析 callable，原样透传给 `enforce()`；`None`（默认）
    时行为与 C4 之前逐字节一致。解析失败时该 claim 记为 hedged（degrade），措辞见
    `HEDGED_BY_REASON` 的 `evidence_*` 条目。

    `claim_mode`（Plan Z 两态）：原样透传给 `enforce()`；`None`（默认）时由
    `context.claim_mode` 决定（再缺省 = `unspecified`，行为逐字节不变）。

    `idf_model`（internal-task）：动态 IDF 快照里的 `IDFModel`；`None`（默认）时
    `enforce()` 仍按既有路径从账本现算并缓存 → 默认路径逐字节不变。

    `cache`（internal-task）：显式 `EngineCache`，原样透传给 `enforce()`；本模块**不持有**
    任何跨请求状态/缓存。`None`（默认）→ 进程级兼容默认缓存（结果逐字节不变）。

    `coverage_full`（契约 v1.1 §3.1）：原样透传给 `enforce()`；`True`（默认）时与改动前
    **逐字节一致**。`False` = 只跑无条件全量项（审计采样/廉价路径），此时 verified 的
    语域按 §4.1 格序由 `fact` 压到 `hedged`（措辞 `hedged/pending`）——贵检查没跑过就不能
    标事实。真实采样率由调用方（internal-task / WP5）决定，本模块不猜。

    `register_policy`（契约 v1.1 §3.2）：`None`（默认）等价 `RegisterPolicy()` = 关闭，
    完全走 v4.6 旧措辞；`RegisterPolicy.v1()` 才启用 7 条措辞变体选择器（按 registers 格序）。

    `sampling`（internal-task）：`audit.SamplingConfig`，原样透传给 `enforce()` 的**审计对照组
    抽样决策**（写进每条 claim 的 `coverage`，5–10% 带内 + unmeasured 语义）。`None`（默认）
    → `sampling_rate=0.0 / unmeasured=True`。**只影响 coverage 元数据**：本模块不读它，
    门控动作/文本/语域逐字节不变（`coverage_full` 才是"执行是否跳过贵检查"的开关）。

    `snapshot_policy` / `locked_at` / `snapshot_sink`（SPEC §3.3「锁定时刻」，契约 §3.3）：
    `snapshot_policy=None`（默认）或 `SnapshotPolicy()`（`enabled=False`）时**不构造快照、
    不调用 sink**，`text`/`audit` 与 §3.3 之前逐字节一致。启用时在**逐 claim 执法全部完成、
    文本组装完成之后**构造一次快照并 `snapshot_sink(snapshot)` 调用一次；`locked_at` 是
    **调用方传入**的逻辑时钟（core 不读墙钟），启用却给 `None` → `ValueError`。
    本模块不写盘、不重试、不吞 sink 异常（持久化由调用方在 sink 内完成）。

    `anchor_state` / `anchor_seq_of`（internal-task，SPEC §2.3 未锚定窗口）：原样透传给
    `enforce()`。`anchor_state=None`（默认）时**不改变任何文本/语域/audit**（逐字节零变化）。
    给出时按 §2.3 把 `unanchored` / `anchor_failed` / `quarantined` 的记录压到"保留"：
    verdict 由 `verified` 降 `degraded`、语域 `fact → hedged`（既有 `register_of` /
    `coverage_incomplete` 的格序，不新增第 5 语域）、措辞取 `HEDGED_BY_REASON` 的
    `unanchored_window` / `anchor_failed` / `quarantined` 三条。契约见 `docs/UNANCHORED-WINDOW.md` §5。

    `negative_evidence`（SPEC §4.3 第 2 条，契约 §4.3.1）：`memory_gap`（`rejected_cause ==
    "search_empty"`）的负证据。给出时该条 audit 追加 `gap_evidence`（**只含摘要**：query 的
    64-hex 摘要、候选数、候选集摘要、为空原因、检索版本）；`None`（默认）时 audit 与 §4.3
    之前逐字节一致（不新增键）。**生产路径必须传**——不传就没有可证伪性，这是调用方责任。

    `association`（第 3/4 条，契约 §4.3.2/§4.3.3）：联想断言（**零 anchor 引用**，可带
    `ref:experience/…`）。它**不进 `enforce()`**（经验引用不走 L0/L1），由
    `experience_registry.expand()` 展开：已测量且在适用范围内 → `speculation/experience`
    （audit 带 precision + Wilson CI + scope + 校准集）；未校准 / 超范围 → 降级
    `speculation/model`（`model_knowledge`，措辞「无记忆依据」）。`None`（默认）时不做任何事。
    给了 experience 引用却不给 `experience_registry` → `ValueError`（不猜、不静默降级）。

    `combined_assertion_policy`（U10，**待裁决**，契约 §4.3.5）：`None`（默认）或
    `enabled=False` ⇒ 零变化；`CombinedAssertionPolicy.v1()` 时按 `segment.skeleton_depth`
    把 `depth > 1`（组合断言/推理结论）的 verified claim 语域由 `fact` 压到 `hedged`
    （措辞 `hedged/pending`），未声明深度按 fail-closed 保守压制（只降不升）。
    """
    rp = register_policy
    rp_enabled = bool(rp is not None and rp.enabled)
    min_sampling_rate = rp.min_sampling_rate if rp is not None else None
    pol = policy or SkeletonPolicy()
    snap_on = bool(snapshot_policy is not None and snapshot_policy.enabled)
    # §4.3：四个新参数全部默认 None ⇒ 下面的分支一次都不进（逐字节零变化）。
    if negative_evidence is not None and not isinstance(negative_evidence, NegativeEvidence):
        raise TypeError(
            f"negative_evidence must be associations.NegativeEvidence, got "
            f"{type(negative_evidence)!r}"
        )
    if association is not None and not isinstance(association, AssociationClaim):
        raise TypeError(
            f"association must be associations.AssociationClaim, got {type(association)!r}"
        )
    if experience_registry is not None and not isinstance(experience_registry,
                                                          ExperienceRegistry):
        raise TypeError(
            f"experience_registry must be associations.ExperienceRegistry, got "
            f"{type(experience_registry)!r}"
        )
    if combined_assertion_policy is not None and not isinstance(
            combined_assertion_policy, CombinedAssertionPolicy):
        raise TypeError(
            "combined_assertion_policy must be associations.CombinedAssertionPolicy, got "
            f"{type(combined_assertion_policy)!r}"
        )
    ca_on = bool(combined_assertion_policy is not None
                 and combined_assertion_policy.enabled)
    if snap_on and locked_at is None:
        raise ValueError(
            "snapshot_policy is enabled but locked_at is None: locked_at must be a "
            "caller-supplied logical clock (the core never reads a wall clock)"
        )
    snapshot_verdicts: list[tuple] = []
    snapshot_coverages: list[dict] = []
    pieces: list[str] = []
    audit: list[dict] = []
    kept_claims = 0
    has_narrative = False

    for idx, raw in enumerate(segments):
        seg = _coerce_segment(ledger, raw)
        if seg.type == "narrative":
            if seg.text.strip():
                pieces.append(seg.text.strip())
                has_narrative = True
            audit.append({"index": idx, "type": "narrative", "action": "keep"})
            continue

        # claim
        if not seg.cites:
            # 无锚定 ∧ 无经验 → speculation/model（§4.2 第 7 行）；启用选择器时走 registers 模板
            if rp_enabled:
                pieces.append(_render_register("speculation", "model", seg.text))
            else:
                pieces.append(f"{SPECULATION_PREFIX}{seg.text.strip()}")
            kept_claims += 1
            entry = {"index": idx, "type": "claim", "action": "speculation",
                     "verdict": None, "degrade_reason": None,
                     "rejected_cause": None, "anchors": [],
                     # 无引用 = 未验证（调用方契约：不得当事实展示）
                     "state": "uncited"}
            if rp_enabled:
                entry["register"] = "speculation"
                entry["variant"] = "model"
            if snap_on:
                # 无引用 claim 不是判定，但仍是本轮 claim 之一：记 (None, ())，不静默漏掉
                snapshot_verdicts.append((None, ()))
            audit.append(entry)
            continue

        claim = claim_from_segment(seg, ledger=ledger)
        result = enforce(ledger, claim, policy=pol, context=context, resolver=resolver,
                         claim_mode=claim_mode, idf_model=idf_model, cache=cache,
                         coverage_full=coverage_full, sampling=sampling,
                         # internal-task：None（默认）时 enforce 内整段不执行 → 零变化
                         anchor_state=anchor_state, anchor_seq_of=anchor_seq_of)
        # §4.1 格序：emitted_register = min(register(verdict), register(coverage))。
        # register_of() 与 coverage_incomplete() 是这条规则的单点实现（register 只降不升）。
        register, variant = registers.register_of(result, min_sampling_rate=min_sampling_rate)
        cap_reason = registers.coverage_incomplete(result.coverage,
                                                   min_sampling_rate=min_sampling_rate)
        # U10（**待裁决**，opt-in）：组合断言（骨架深度 > 1）的语域上限压到"保留"。
        # ca_on=False（默认）⇒ 整段不执行 → 零变化；只降不升（与 §3.1 的上限取 min）。
        combined_capped = False
        combined_reason = None
        if ca_on:
            combined_reason = combined_assertion_cap(seg.skeleton_depth, enabled=True)
            if (combined_reason is not None
                    and registers.RANK.get(register, 0)
                    > registers.RANK[registers.COVERAGE_CAP]):
                register, variant = registers.COVERAGE_CAP, "pending"
                combined_capped = True
                if cap_reason is None:
                    cap_reason = combined_reason
        anchors = [c.anchor_id for c in seg.cites]
        failed_names = [p.name for p in result.failed if not p.passed]
        entry = {
            "index": idx, "type": "claim", "verdict": result.verdict,
            "degrade_reason": getattr(result, "degrade_reason", None),
            "rejected_cause": result.rejected_cause,
            "anchors": anchors,
            "state": result.verdict,  # verified / degraded / rejected
            # internal-task（附加字段）：失败谓词名（只含**未通过**的谓词；固定顺序由 enforce 保证）。
            # 既有字段含义不变；消费方不得把它当"全部谓词"用。
            "failed": failed_names,
        }
        if ca_on:
            # 只在启用 U10 时出现（默认路径 audit 键集合不变）。
            # `reason` = 规则判定结果；`capped` = 是否**真的改写**了发射语域
            # （coverage 已把语域压到 hedged 时，U10 不再二次改写 ⇒ capped=False，但 reason 仍可追溯）。
            entry["combined_assertion"] = {
                "skeleton_depth": seg.skeleton_depth,
                "capped": combined_capped,
                "reason": combined_reason,
            }
        if snap_on:
            # §3.3：快照取的是**同一来源**（verdict + 未通过谓词名），不另建第二真相源
            snapshot_verdicts.append((result.verdict, tuple(failed_names)))
            snapshot_coverages.append(result.coverage)
        if result.verdict == "verified" and register == "fact":
            # A：语域 fact ⇒ 原样保留（启用选择器时用 registers 的 fact/plain 模板）
            pieces.append(_render_register(register, variant, seg.text)
                          if rp_enabled else seg.text.strip())
            kept_claims += 1
            entry["action"] = "keep"
        elif result.verdict == "verified":
            # §3.1 语域上限：coverage 不完整 ⇒ verified 压到 hedged/pending（不标事实）
            pieces.append(_render_register(register, variant, seg.text))
            kept_claims += 1
            entry["action"] = "hedged"
        elif result.verdict == "degraded":
            if rp_enabled:
                pieces.append(_render_register(register, variant, seg.text,
                                               missing=_degrade_missing(result)))
            else:
                pieces.append(hedged_text(seg.text.strip(),
                                          getattr(result, "degrade_reason", None)))
            kept_claims += 1
            entry["action"] = "hedged"
        else:  # rejected
            # 删句会切断上下文：在句位放一个省略标记，保留前后衔接（首尾/连续标记会被清理）
            if redact:
                pieces.append(redaction_text)
            entry["action"] = "drop"
            # SPEC §4.3 第 2 条：`memory_gap`（检索为空）必须携带负证据，否则不可证伪。
            # 只在调用方给出负证据时落 audit（默认 None ⇒ 不新增键，逐字节零变化）；
            # 只写摘要（query digest / 候选数 / 候选集 digest / 为空原因 / 检索版本），
            # 不回显 query 原文，也不把 `invalid_anchor` 这类生成器故障伪装成记忆缺失。
            if negative_evidence is not None and result.rejected_cause == "search_empty":
                entry["gap_evidence"] = negative_evidence.audit_summary()
        # 契约 §3.1：只有"上限真的改写输出"或"显式启用选择器"时才加语域字段
        # → coverage 完整 + RegisterPolicy 关闭时 audit 与 v1.0 逐字段相同。
        if rp_enabled or (result.verdict == "verified" and register != "fact"):
            entry["register"] = register
            entry["variant"] = variant
            if cap_reason is not None:
                entry["register_cap"] = cap_reason
        audit.append(entry)

    # SPEC §4.3 第 3/4 条：association（**零 anchor 引用**，可带 experience 引用）。
    # 经验引用**不进 enforce()**（不走 L0/L1），只走注册表展开；展开成功 → 第 6 行
    # （speculation/experience，带 precision + Wilson CI + 适用范围进 audit）；
    # 未校准 / 超范围 / 无条目 → 降级第 7 行 model_knowledge（「无记忆依据」）。
    # association=None（默认）⇒ 整段不执行 → 与 §4.3 之前逐字节一致。
    if association is not None:
        expansion = expand_association(association, experience_registry)
        degraded = bool(expansion.degraded or expansion.entry is None)
        if degraded:
            pieces.append(
                registers.TEMPLATES[registers.MODEL_KNOWLEDGE].format(
                    text=_strip_terminal(association.text))
            )
            variant = "model_knowledge"
            action = "model_knowledge"
        else:
            ref_text = expansion.ref.text if expansion.ref is not None else ""
            pieces.append(
                registers.TEMPLATES[("speculation", "experience")].format(
                    text=_strip_terminal(association.text), ref=ref_text)
            )
            variant = "experience"
            action = "speculation"
        kept_claims += 1
        entry = {
            # association 不在 segments 里：排在文档末尾，index = 已处理的 segment 数
            "index": len(audit), "type": "association", "action": action,
            "verdict": None, "degrade_reason": None, "rejected_cause": None,
            "anchors": [], "state": "uncited",
            "register": "speculation", "variant": variant,
            "refs": [r.text for r in association.refs],
            "degrade_to_model_knowledge": degraded,
            "experience_degrade_reason": expansion.reason,
        }
        if expansion.entry is not None:
            entry["experience"] = expansion.entry.audit_fields(applied=not degraded)
        audit.append(entry)

    if kept_claims == 0 and not has_narrative:
        text = FALLBACK_TEXT
    else:
        cleaned = _clean_pieces(pieces, redaction_text)
        text = "\n".join(cleaned) if cleaned else FALLBACK_TEXT

    # §3.3 锁定时刻：所有 claim 的执法都已完成、文本也组装完毕 ⇒ 构造一次快照并交给 sink。
    # 默认（snap_on=False）不构造任何对象、不调 sink → 与 §3.3 之前逐字节一致。
    snapshot: Optional[LockedSnapshot] = None
    if snap_on:
        snapshot = build_snapshot(
            verdicts=snapshot_verdicts,
            coverages=snapshot_coverages,
            locked_at=locked_at,
            policy=pol,
            predicate_version=snapshot_policy.predicate_version,
        )
        if snapshot_sink is not None:
            snapshot_sink(snapshot)
    return EmitResult(text=text, audit=audit, snapshot=snapshot)


def _clean_pieces(pieces: list[str], redaction_text: str) -> list[str]:
    """清理省略标记：去掉首尾标记、合并连续标记；其余顺序不变。"""
    out: list[str] = []
    for piece in pieces:
        if piece == redaction_text:
            if not out or out[-1] == redaction_text:
                continue
            out.append(piece)
        else:
            if piece:
                out.append(piece)
    while out and out[-1] == redaction_text:
        out.pop()
    return out

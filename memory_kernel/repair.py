# SPDX-License-Identifier: Apache-2.0
"""修复链（internal-task · SPEC §3.4 前半段：重生成 → 收窄 → 重走执法 → 降级/放弃）。

设计契约：`docs/REPAIR-CHAIN-DESIGN.md`；实现映射：`docs/REPAIR-CHAIN-IMPL.md`。

边界（不可违反）
────────────────
1. **本模块是确定性纯函数层**：`decide_repair()` / `shape_check()` / 收窄算子 / 审计构造
   全部不读时钟、不联网、不调模型；唯一的"模型"是注入的 `regenerator(request) -> RepairResponse`，
   本模块源码不 import 任何模型/网络库（与 `pipeline.py` 同一红线）。
2. **不绕过 `enforce()`**：重生成/收窄的每个候选都必须走完整 `enforce()`（锚定→Tier0→Tier1→
   cite_set→scenario），并只以真实 verdict 接受；本模块不构造 `EnforcementResult`、不改默认策略。
3. **不新增语域**：修复只产出两种终态——`verified`（事实）、`degraded`（保留，真实 soft 判定）；
   救不回则沿用 `emit_answer` 既有 C 行为（删句/兜底，未知语域）。无判定依据的"保留"渲染
   本版不实现（见 IMPL 文档「未做项」，需 emit 受控渲染钩子 + 产品裁决）。
4. **失败关闭**：形状非法 / usage 缺失 / 预算触顶 / 回放缺失 / 生成器异常 → 不采用该次修复，
   回落首轮门控结果；绝不静默接受收窄结果。
5. **默认零行为变化**：`RepairPolicy.enabled=False` 或 `repair_policy=None` 时，
   本模块只读不写，`emit_answer`/`pipeline` 输出与改动前逐字节一致。
6. **不重复判定**：claim→`Claim` 的构造统一走 `emit.claim_from_segment()`（单点构造）。
7. **P5 可校验（internal-task）**：给 `obligation_key` 时，每个收窄候选必须通过
   `verify_narrowing()`（义务集 `next ⊆ prev` + 双签名有效），否则**不采纳**该候选。
   不给密钥时（默认）**一次都不执行**签名/推导代码，审计的签名列全 `None`，判定不变。
   义务集是"被施加的义务"（按适用条件推导），不是"执行路径走到了哪一步"——
   原因见 `docs/REPAIR-CHAIN-IMPL.md` §9.2。
8. **图式库（internal-task / SPEC §6 N10）是 opt-in 的排序提示，不是"跳过执法"的许可**：
   `RepairPolicy.schema_library` 与 `RepairPolicy.schema_key_fn` **同时**给出才执行图式路径；
   任一为 `None`（默认）→ 整段不执行、审计不出现任何 `schema` 键（逐字节零变化）。
   * 键由调用方经 `schema_key_fn(claim, ctx)` 给出（core **不推断** `claim_type`，也不构造键）；
   * **命中**只把图式 `proof_steps` 里逐字出现的算子名排到前面（稳定排序），
     候选集合/谓词/阈值一律不变，每个候选仍走**整套** `enforce()`；结论永远由执法层给出；
   * **未命中** = 原有 fallback（原收窄链顺序），`fallback_decision()` 结果入审计；
   * `schema_key_fn` 返回 `None` → 记 `fallback` 且 `reason=no_schema_key`（不静默，也**不造假键**）；
   * 图式库 `degraded()` 只写审计告警（`audit.schema.degraded`），**不触发任何降级动作**。
   契约：`docs/REPAIR-CHAIN-IMPL.md` §10。

状态机（claim 级）
──────────────────
`pending → regenerating → rechecking → (accepted | narrowing → rechecking) → accepted/exhausted`
终态：`verified` / `degraded` / `dropped`（= 沿用现状删除，审计记 `exhausted`）。

审计（P6）：`repair_attempts`（模型调用次数，缓存命中不计）+ `tokens_spent`（Σ usage）必填；
未尝试任何修复时二者写 `null` 并给 `repair_state` 与 reason。时间字段只作运行审计，
不参与确定性判据（回放时用 `clock=None`）。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Sequence

from .canon import DOMAIN_OBLIGATION_SET, canonical_json as _encode_json
from .canon import sign as canon_sign
from .canon import verify_sign as canon_verify_sign
from .cite_set import OVER_CITATION_PREDICATES
from .emit import FALLBACK_TEXT, Segment, claim_from_segment, emit_answer
from .enforce import (
    # 契约 §9.2：义务集里的 `preserve_negation_claim` 必须与 enforce 用**同一个**阈值，
    # 因此直接复用该常量而不是复制一份（复制即漂移源）。
    _EXCERPT_CONTAINMENT,
    POLICY_VERSION as ENFORCE_POLICY_VERSION,
    Claim,
    Citation,
    enforce,
)
from .obligations import CONDITIONAL, obligation_scope
from .scenario import SCENARIO_PREDICATES
from .skeleton import SkeletonPolicy, content_tokens
from .zh import has_cjk, zh_negated

__all__ = [
    "DEFAULT_REPAIR_PROMPT_VERSION",
    "INSTRUCTION_IDS_OF_CAUSE",
    "NARROWABLE_CAUSES",
    "OBLIGATION_SET_SCHEME",
    "OBLIGATION_VERSIONS",
    "REGENERABLE_CAUSES",
    "REPAIR_POLICY_VERSION",
    "SCHEMA_REASON_KEY_ERROR",
    "SCHEMA_REASON_KEY_INVALID",
    "SCHEMA_REASON_NO_KEY",
    "NarrowingVerification",
    "RepairPolicy",
    "RepairRequest",
    "RepairResponse",
    "RepairResult",
    "build_obligation_set",
    "build_request",
    "canonical_obligation_set",
    "decide_repair",
    "narrow_candidates",
    "obligation_ids",
    "run_repair",
    "shape_check",
    "sign_obligation_set",
    "verify_narrowing",
    "verify_obligation_set_signature",
]

REPAIR_POLICY_VERSION = "repair-v1"
DEFAULT_REPAIR_PROMPT_VERSION = "repair-v1"

#: 失败原因 → 封闭指令 ID（只传机器可读码，不传自由文本 detail；见设计 §4.2）
INSTRUCTION_IDS_OF_CAUSE: dict[str, tuple[str, ...]] = {
    "verbatim": ("fix_verbatim",),
    "preserve_negation": ("fix_negation",),
    "preserve_speaker": ("fix_speaker",),
    "skeleton": ("fix_scope",),
    "citation_set": ("fix_single_cite",),
    "scenario": ("fix_scenario",),
}

#: 允许送重生成的原因（无可核验对象的 cause 不送：invalid_anchor/search_empty/...）
REGENERABLE_CAUSES: frozenset[str] = frozenset(INSTRUCTION_IDS_OF_CAUSE)

#: 允许纯删除收窄的原因（删句改不了 polarity/speaker/场景时间论元 → 排除）
NARROWABLE_CAUSES: frozenset[str] = frozenset({"skeleton", "citation_set", "verbatim"})

#: 终态 → 四语域（不新增语域；`dropped` 走 emit 既有 C 行为 = 未知）
_TERMINAL_REGISTER = {"verified": "fact", "degraded": "hedged", "dropped": "unknown"}

#: 收窄算子固定顺序（N4 默认关；每个算子只删不改）
_NARROW_OP_ORDER: tuple[str, ...] = (
    "drop_supporting_cites",
    "drop_generality_marker",
    "drop_subordinate_clause",
    "drop_redundant_temporal_modifier",
)

#: N2 封闭泛化词表（不得含否定词；删后极性必须不变）
_GENERALITY_MARKERS: tuple[str, ...] = (
    "所有", "每个", "每一", "一定", "总是", "任何", "一律", "全部", "从来", "永远",
    "all", "every", "always", "any", "each",
)
#: N3 从属子句连接词（逗号/分号后的 clause 若以这些词开头才允许删）
_CONNECTIVE_HEADS: tuple[str, ...] = (
    "and", "but", "or", "which", "that", "who", "although", "because", "so",
    "而且", "但是", "但", "不过", "并且", "因为", "所以", "同时", "以及",
)
#: 单算子最多产出的候选数（确定性截断）
_MAX_CANDIDATES_PER_OP = 8

#: 图式库接入的封闭原因码（进审计；自由文本一律不进判定字段）
#: * `no_schema_key`    —— 调用方的 `schema_key_fn` 返回 None（无法构造键；**不造假键**）
#: * `schema_key_invalid` —— 返回了非 `SchemaKey` 对象（类型错误，按失败关闭走 fallback）
#: * `schema_key_fn_error` —— 调用方函数抛异常（运行审计，不参与判定）
#: 未进入收窄时的原因码由调用点给出（`already_accepted` / `cause_not_narrowable` /
#: `claim_unbuildable` / `coverage_incomplete`），同样是封闭值。
SCHEMA_REASON_NO_KEY = "no_schema_key"
SCHEMA_REASON_KEY_INVALID = "schema_key_invalid"
SCHEMA_REASON_KEY_ERROR = "schema_key_fn_error"

_EN_NEG = re.compile(r"\b(?:not|no|never|none|without|cannot)\b|n't", re.IGNORECASE)
_PAREN_RE = re.compile(r"[（(][^（）()]{1,200}[）)]")


# --------------------------------------------------------------------------- #
# 纯函数小工具
# --------------------------------------------------------------------------- #
def _canonical_json(obj) -> str:
    """规范 JSON（键排序、无空白）——用于 request/response 内容寻址与逐字节重放。"""
    return _encode_json(obj)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _negation_state(text: str) -> bool:
    """极性状态（中文否定表 + 英文否定词）。收窄前后必须相同，否则该候选作废。"""
    return bool(zh_negated(text)) or bool(_EN_NEG.search(text or ""))


def _tidy(text: str) -> str:
    """删除片段后的最小清洗：合并空白、清理悬挂标点。不改变词序、不生成新词。"""
    out = re.sub(r"[ \t　]+", " ", text or "").strip()
    out = re.sub(r"\s+([，,。.；;：:！!？?、])", r"\1", out)
    out = re.sub(r"([，,；;：:])\s*(?=[，,。.；;：:！!？?]|$)", "", out)
    return out.strip(" ，,；;：:、 \t　")


def _content_cites(claim: Claim) -> tuple[Citation, ...]:
    return (claim.citation, *claim.supporting)


def _segment_sha(seg) -> str:
    """segment 内容指纹（只覆盖 text+cites+speaker；用于审计 before/after 对照）。"""
    if isinstance(seg, Mapping):
        return _sha256(_canonical_json({
            "text": str(seg.get("text") or ""),
            "cites": [{"anchor": str(c.get("anchor") or c.get("anchor_id") or ""),
                       "quote": str(c.get("quote") or "")}
                      for c in (seg.get("cites") or ())],
            "speaker": seg.get("asserted_speaker"),
        }))
    return _sha256(_canonical_json({
        "text": seg.text,
        "cites": [{"anchor": c.anchor_id, "quote": c.quote} for c in seg.cites],
        "speaker": seg.asserted_speaker,
    }))


# --------------------------------------------------------------------------- #
# 义务集签名与子集校验（SPEC §5 P5「义务不替换」；internal-task）
# 契约：`docs/REPAIR-CHAIN-IMPL.md` §9（序列化 / 域分隔 / 签名 / 失败语义 / 可复现性）。
#
# 为什么需要它：收窄"只删不改"此前只有代码结构上的保证（算子只有删除 + 每候选同一 policy
# 重跑整套 enforce）。签名把"这次通过不是靠换义务集"变成可校验断言：收窄前后的义务集
# 必须可比，且后者是前者的**子集**。
# --------------------------------------------------------------------------- #
OBLIGATION_SET_SCHEME = "obligation-set-v1"

#: 义务定义版本（`predicate_version`）：**谓词语义变更必须递增**，与 policy 版本是两件事。
#: `skeleton` 不在表里——它的版本直接取 `SkeletonPolicy.version`（自带版本化）。
OBLIGATION_VERSIONS: dict[str, str] = {
    "anchor": "anchor-v1",
    "evidence_resolution": "evidence-resolution-v1",
    "verbatim": "tier0-v1",
    "preserve_negation": "tier0-v1",
    "preserve_temporal": "tier0-v1",
    "preserve_speaker": "tier0-v1",
    "no_generalization": "tier0-v1",
    "preserve_negation_claim": "claim-negation-v4.2",
    "quantifier_generalization": "meta-v4.7",
    "source_attribution": "meta-v4.7",
    "over_citation_anchor": "cite-set-v1",
    "over_citation_verbatim": "cite-set-v1",
    "over_citation": "cite-set-v1",
    "scenario_timeline": "scenario-v1.1",
    "scenario_cross_session": "scenario-v1.1",
    "scenario_speaker_scope": "scenario-v1.1",
    "scenario_superseded": "scenario-v1.1",
    "scenario_evidence_incomplete": "scenario-v1.1",
}

#: 义务严重度**不进义务集**（见契约 §9.2）：本仓的 severity 是**分支相关**的
#: （实测 `scenario_superseded` 在"claim 无内容词"时 hard、其余 soft；
#:  `skeleton` 由 `policy.failure_mode` 决定），一张静态表会变成第二真相源。
#: hard↔soft 的**定义变更**属谓词语义变更 → 必须递增下面的 `predicate_version`；
#: `skeleton` 的强弱由 `failure_mode` 参数承载，已在 params 里被签名覆盖。

#: `SkeletonPolicy` 参与签名的字段名（`version` 由 predicate_version 承载、`tau` 是 `tau_soft` 别名）
_SKELETON_PARAM_FIELDS: tuple[str, ...] = tuple(
    name for name in (f.name for f in fields(SkeletonPolicy)) if name not in ("version", "tau")
)


def _asserted_scope_of(context) -> str:
    return str(getattr(context, "asserted_scope", "unspecified") or "unspecified")


def _skeleton_params(policy: SkeletonPolicy) -> dict:
    """骨架参数 = 策略**全部**开关（少列一个就是静默漏洞：改它不会被校验抓住）。"""
    return {name: getattr(policy, name) for name in _SKELETON_PARAM_FIELDS}


def _no_generalization_applies(claim, *, rec, scope_mode: str, extra) -> bool:
    """`no_generalization` 的适用条件（与 `apply_obligations` 同判据）。

    证据记录取不到时返回 False：此时 anchor 必判死、修复链也不针对该 cause，
    宁可漏列这一项，也不编一个"适用"出来（契约 §9.8 第 3 条）。
    """
    if "no_generalization" in tuple(extra or ()):
        return True
    if rec is None:
        return False
    cit = getattr(claim, "citation", None)
    if cit is None:
        return False
    try:
        scope = obligation_scope(
            rec, int(getattr(cit, "offset", 0) or 0),
            len(getattr(cit, "quote", "") or ""), str(scope_mode),
        )
    except Exception:
        return False
    return bool(CONDITIONAL.search(scope or ""))


def _claim_negation_applies(claim, policy: SkeletonPolicy) -> bool:
    """`preserve_negation_claim`（v4.2）：zh + claim 含 CJK + 摘录包含度 ≥ 0.6。

    包含度算法与 `enforce()` 逐字一致（`content_tokens(..., zh=True)`，默认 `stop_mode`）。
    """
    text = claim.text or ""
    if not (policy.zh and text and has_cjk(text)):
        return False
    cit = getattr(claim, "citation", None)
    quote = getattr(cit, "quote", "") or ""
    claim_tokens = content_tokens(text, zh=True)
    if not claim_tokens:
        return False
    cite_tokens = content_tokens(quote, zh=True)
    return (len(claim_tokens & cite_tokens) / len(claim_tokens)) >= _EXCERPT_CONTAINMENT


def build_obligation_set(
    claim: Claim,
    *,
    policy: Optional[SkeletonPolicy] = None,
    scope_mode: str = "clause",
    context=None,
    extra: Optional[Sequence[str]] = None,
    coverage_full: bool = True,
    rec=None,
    resolver: bool = False,
) -> dict:
    """推导这条断言在**本次执法配置**下被施加的义务集（契约 §9.2）。

    与终态**无关**：按适用条件推导，因此"收窄前判死"和"收窄后通过"看到的是同一种集合口径
    （否则通过必然多出一整段后置检查，子集关系会被结构性破坏）。

    纯函数：只读 claim / policy / context / 证据记录；不读时钟、不联网、不调模型。
    同输入 → 同规范序列化 → 同签名（逐位可复现）。
    """
    pol = policy or SkeletonPolicy()
    items: list[dict] = []

    def add(pid: str, *, version: Optional[str] = None,
            params: Optional[Mapping] = None) -> None:
        items.append({
            "id": pid,
            "version": str(version if version is not None else OBLIGATION_VERSIONS[pid]),
            "params": dict(params or {}),
        })

    if resolver:
        add("evidence_resolution")
    add("anchor")
    add("verbatim")
    tier0_params = {"scope_mode": str(scope_mode), "zh": bool(pol.zh)}
    add("preserve_negation", params=tier0_params)
    add("preserve_temporal", params=tier0_params)
    if getattr(claim, "asserted_speaker", None) is not None:
        add("preserve_speaker")
    if _no_generalization_applies(claim, rec=rec, scope_mode=scope_mode, extra=extra):
        add("no_generalization", params=tier0_params)
    if _claim_negation_applies(claim, pol):
        add("preserve_negation_claim", params={"containment_threshold": _EXCERPT_CONTAINMENT})
    if pol.quantifier and (claim.text or ""):
        add("quantifier_generalization")
    if pol.source_type:
        add("source_attribution", params={"asserted_scope": _asserted_scope_of(context)})
    if coverage_full and (claim.text or "") and pol.enabled:
        # `failure_mode` 在 params 里：hard/soft 的**策略级**强弱变化会被 params_changed 抓住
        add("skeleton", version=str(pol.version), params=_skeleton_params(pol))
    if coverage_full and pol.cite_set and tuple(getattr(claim, "supporting", ()) or ()):
        # 每条 supporting 最终命中 anchor→verbatim→相关性之中的**一个**；
        # 义务集按"这条断言被施加的三个检查"记，故三条都在（删掉 supporting 则整段消失）。
        cite_params = {"zh": bool(pol.zh), "stop_mode": str(pol.stop_mode)}
        for pid in OVER_CITATION_PREDICATES:
            add(pid, params=cite_params)
    if coverage_full and pol.scenario and context is not None:
        scen_params = {
            "asserted_scope": _asserted_scope_of(context),
            "claim_mode": str(getattr(context, "claim_mode", "unspecified") or "unspecified"),
        }
        for pid in SCENARIO_PREDICATES:
            add(pid, params=scen_params)
    items.sort(key=lambda item: str(item["id"]))
    return {
        "scheme": OBLIGATION_SET_SCHEME,
        "enforcement_version": ENFORCE_POLICY_VERSION,
        "obligations": items,
    }


def canonical_obligation_set(obligation_set: Mapping) -> str:
    """义务集规范序列化（契约 §9.3）：键排序、无空白、`ensure_ascii=False`。"""
    return _canonical_json(obligation_set)


def _require_key(key) -> bytes:
    """签名密钥：必须是非空 bytes。**不提供"无密钥签名"的静默模式**（那等于降级）。"""
    if key is None:
        raise ValueError("obligation-set signing requires a key (refusing unsigned mode)")
    if isinstance(key, (bytearray, memoryview)):
        key = bytes(key)
    if not isinstance(key, bytes) or not key:
        raise TypeError(f"key must be non-empty bytes, got {type(key)!r}")
    return key


def sign_obligation_set(obligation_set: Mapping, key) -> str:
    """义务集签名：`HMAC-SHA256(key, frame(DOMAIN_OBLIGATION_SET, canonical_json))`（契约 §9.4）。"""
    return canon_sign(_require_key(key), DOMAIN_OBLIGATION_SET,
                      canonical_obligation_set(obligation_set))


def verify_obligation_set_signature(obligation_set: Mapping, signature, key) -> bool:
    """常量时间比对的签名校验（`hmac.compare_digest`，见 `canon.verify_sign`）。"""
    return canon_verify_sign(_require_key(key), str(signature or ""),
                             DOMAIN_OBLIGATION_SET, canonical_obligation_set(obligation_set))


def _obligations_of(obligation_set) -> list:
    if not isinstance(obligation_set, Mapping):
        return []
    items = obligation_set.get("obligations")
    return list(items) if isinstance(items, (list, tuple)) else []


def obligation_ids(obligation_set: Mapping) -> tuple[str, ...]:
    """义务 id 序列（已排序；便于审计/测试直接比对）。"""
    return tuple(str(item.get("id")) for item in _obligations_of(obligation_set))


def _obligation_set_problem(obligation_set) -> Optional[str]:
    """封闭的"形状问题"码；`None` = 形状合法（契约 §9.5 的第 3 条）。"""
    if not isinstance(obligation_set, Mapping):
        return "not_mapping"
    if obligation_set.get("scheme") != OBLIGATION_SET_SCHEME:
        return "scheme"
    items = obligation_set.get("obligations")
    if not isinstance(items, (list, tuple)):
        return "obligations_not_list"
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            return "entry_not_mapping"
        for key_name in ("id", "version", "params"):
            if key_name not in item:
                return f"missing_{key_name}"
        if not isinstance(item.get("params"), Mapping):
            return "params_not_mapping"
        pid = str(item.get("id"))
        if pid in seen:
            return "duplicate_id"
        seen.add(pid)
    return None


@dataclass(frozen=True)
class NarrowingVerification:
    """收窄子集校验结果（契约 §9.5）。`ok=False` 时 `reason` 是封闭原因码，`detail` 给人读。"""

    ok: bool
    reason: str = "ok"
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "added": list(self.added),
            "removed": list(self.removed),
            "changed": list(self.changed),
            "detail": self.detail,
        }


def verify_narrowing(
    prev_signature: str,
    prev_set: Mapping,
    next_signature: str,
    next_set: Mapping,
    *,
    key,
) -> NarrowingVerification:
    """断言 `next_set ⊆ prev_set` 且两个签名都有效（契约 §9.5，SPEC §5 P5）。

    拒绝的三种"替换"（按固定顺序报第一个）：
      * `obligation_added`   —— 加了义务；
      * `version_changed`    —— 同 id 换了 predicate_version（等价于换义务）；
      * `params_changed`     —— 同 id 同 version 但阈值/开关变了。
    `removed`（next 少了的义务）**合法**：那正是"收窄只删"的证据。
    severity 不进义务集（见 `OBLIGATION_VERSIONS` 上方的说明）：本仓 severity 是分支相关的。
    """
    signing_key = _require_key(key)
    if not verify_obligation_set_signature(prev_set, prev_signature, signing_key):
        return NarrowingVerification(False, "signature_mismatch_prev",
                                     detail="prev_set 与 prev_signature 不匹配（集合被改/密钥不对/签名被篡改）")
    if not verify_obligation_set_signature(next_set, next_signature, signing_key):
        return NarrowingVerification(False, "signature_mismatch_next",
                                     detail="next_set 与 next_signature 不匹配（集合被改/密钥不对/签名被篡改）")
    prev_problem = _obligation_set_problem(prev_set)
    next_problem = _obligation_set_problem(next_set)
    if prev_problem is not None or next_problem is not None:
        return NarrowingVerification(
            False, "malformed_obligation_set",
            detail=f"prev={prev_problem or 'ok'}, next={next_problem or 'ok'}",
        )

    prev_map = {str(item["id"]): item for item in _obligations_of(prev_set)}
    next_map = {str(item["id"]): item for item in _obligations_of(next_set)}
    added = tuple(sorted(set(next_map) - set(prev_map)))
    removed = tuple(sorted(set(prev_map) - set(next_map)))
    version_changed: list[str] = []
    params_changed: list[str] = []
    for pid in sorted(set(prev_map) & set(next_map)):
        before, after = prev_map[pid], next_map[pid]
        if str(before["version"]) != str(after["version"]):
            version_changed.append(pid)
        elif dict(before["params"]) != dict(after["params"]):
            params_changed.append(pid)
    changed = tuple(version_changed) + tuple(params_changed)

    if added:
        return NarrowingVerification(False, "obligation_added", added, removed, changed,
                                     detail=f"next 新增义务 {list(added)}")
    if version_changed:
        return NarrowingVerification(False, "version_changed", added, removed, changed,
                                     detail=f"predicate_version 变了 {version_changed}")
    if params_changed:
        return NarrowingVerification(False, "params_changed", added, removed, changed,
                                     detail=f"params（阈值/开关）变了 {params_changed}")
    return NarrowingVerification(True, "ok", (), removed, ())


def _safe_rec(ledger, claim: Claim):
    """取被引主记录用于适用性推导；取不到返回 None（调用方按"少列一项"处理，不编结论）。"""
    cit = getattr(claim, "citation", None)
    if cit is None:
        return None
    try:
        return ledger.get(cit.anchor_id)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 策略（版本化；默认关闭 = 调用方 opt-in）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RepairPolicy:
    """修复链策略（`repair-v1`）。默认 `enabled=False`：不启用时修复链不产生任何副作用。"""

    version: str = REPAIR_POLICY_VERSION
    enabled: bool = False
    max_claims: int = 1                  # 每篇最多修几个 claim
    max_attempts_per_claim: int = 1       # 每个 claim 最多几次重生成
    max_narrow_ops: int = 3               # 收窄链长度上限（按 _NARROW_OP_ORDER 计）
    max_total_tokens: int = 6000          # P6 tokens 预算（超即冻结）
    max_total_ms: Optional[float] = None  # 生产熔断；回放/确定性测试置 None（默认）
    narrow_ops: tuple[str, ...] = _NARROW_OP_ORDER[:3]  # N4 默认关
    terminal_degrade_causes: frozenset[str] = frozenset({"skeleton", "citation_set"})
    # 图式库接入（internal-task · SPEC §6 N10）：**两者都非 None 才执行**，默认整段不执行。
    # `schema_key_fn(claim, ctx) -> SchemaKey | None` 由调用方提供：core 不推断 `claim_type`，
    # 也不构造键（臆造 key 会把"图式单点故障"变成静默的错误复用）。
    schema_library: Optional["SchemaLibrary"] = None   # noqa: F821 - 延迟导入，见 _schema_module()
    schema_key_fn: Optional[Callable[[Claim, Mapping], Optional["SchemaKey"]]] = None  # noqa: F821

    def __post_init__(self) -> None:
        if not isinstance(self.narrow_ops, tuple):
            object.__setattr__(self, "narrow_ops", tuple(self.narrow_ops))
        for name in self.narrow_ops:
            if name not in _NARROW_OP_ORDER:
                raise ValueError(f"unknown narrow op {name!r}")
        for name, value in (
            ("max_claims", self.max_claims),
            ("max_attempts_per_claim", self.max_attempts_per_claim),
            ("max_narrow_ops", self.max_narrow_ops),
            ("max_total_tokens", self.max_total_tokens),
        ):
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        if self.max_total_ms is not None and float(self.max_total_ms) <= 0:
            raise ValueError("max_total_ms must be > 0 or None")
        # 图式库：给了库却不给取键函数 = 半配置。**构造期就拒绝**（不静默当没配，也不替调用方猜键）。
        if self.schema_library is not None and self.schema_key_fn is None:
            raise ValueError(
                "schema_library requires schema_key_fn: core never infers claim_type, so the "
                "caller must provide callable(claim, ctx) -> SchemaKey | None; "
                "leave both None to disable the schema path"
            )
        if self.schema_key_fn is not None and not callable(self.schema_key_fn):
            raise TypeError(
                f"schema_key_fn must be callable, got {type(self.schema_key_fn).__name__}"
            )
        if self.schema_library is not None:
            # 结构校验（按最小方法集 duck-typing，避免默认路径 import schema_library）：
            # 缺方法就当场报错，而不是修复到一半 AttributeError。
            for name in ("lookup", "record", "stats", "degraded", "degradation_report"):
                if not callable(getattr(self.schema_library, name, None)):
                    raise TypeError(
                        "schema_library must provide a callable "
                        f"{name}(); got {type(self.schema_library).__name__}"
                    )

    @classmethod
    def v1(cls, **overrides) -> "RepairPolicy":
        """正式 opt-in 构造器：`RepairPolicy.v1()` = enabled + repair-v1 默认预算。"""
        opts = dict(enabled=True)
        opts.update(overrides)
        return cls(**opts)


# --------------------------------------------------------------------------- #
# 请求 / 响应 / 结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RepairRequest:
    """一次重生成请求（内容寻址：`sha256` 即回放键；见设计 §4.5）。"""

    claim_index: int
    question: str
    claim_text: str
    cites: tuple[dict, ...]                 # [{"anchor","quote"}]，声明顺序
    evidence_pool: tuple[tuple[str, str], ...]  # ((anchor_id, content))，冻结顺序
    rejected_cause: str
    failed_predicates: tuple[str, ...]
    instruction_ids: tuple[str, ...]
    attempt: int = 1
    repair_prompt_version: str = DEFAULT_REPAIR_PROMPT_VERSION

    def as_dict(self) -> dict:
        return {
            "claim_index": self.claim_index,
            "question": self.question,
            "claim": {"text": self.claim_text, "cites": list(self.cites)},
            "evidence_pool": [{"anchor": a, "content": c} for a, c in self.evidence_pool],
            "rejected_cause": self.rejected_cause,
            "failed_predicates": list(self.failed_predicates),
            "instruction_ids": list(self.instruction_ids),
            "attempt": self.attempt,
            "repair_prompt_version": self.repair_prompt_version,
        }

    def sha256(self) -> str:
        return _sha256(_canonical_json(self.as_dict()))


@dataclass(frozen=True)
class RepairResponse:
    """生成器返回（注入接口）。`usage` 必填（P6 `tokens_spent` 的唯一来源）。"""

    segments: tuple                 # 0/1 个 claim segment（mapping 或 emit.Segment）
    usage: Mapping[str, int] = field(default_factory=dict)
    model_id: str = ""

    def total_tokens(self) -> Optional[int]:
        try:
            prompt = int(self.usage.get("prompt_tokens", 0))
            completion = int(self.usage.get("completion_tokens", 0))
        except (TypeError, ValueError):
            return None
        total = prompt + completion
        if total <= 0:
            return None
        return total

    def sha256(self) -> str:
        segs = []
        for seg in self.segments or ():
            if isinstance(seg, Segment):
                segs.append({"type": seg.type, "text": seg.text,
                             "cites": [{"anchor": c.anchor_id, "quote": c.quote}
                                       for c in seg.cites]})
            elif isinstance(seg, Mapping):
                segs.append({"type": str(seg.get("type") or "claim"),
                             "text": str(seg.get("text") or ""),
                             "cites": [{"anchor": str(c.get("anchor") or c.get("anchor_id") or ""),
                                        "quote": str(c.get("quote") or "")}
                                       for c in (seg.get("cites") or ())]})
            else:
                segs.append({"type": "?invalid", "repr": repr(seg)})
        return _sha256(_canonical_json({
            "segments": segs,
            "usage": {str(k): int(v) for k, v in sorted((self.usage or {}).items())},
            "model_id": self.model_id,
        }))


@dataclass
class RepairResult:
    """`run_repair()` 返回：修复后的 segments + 最终门控结果 + P6 审计。"""

    segments: tuple
    audit: dict
    final_text: str
    final_audit: list[dict] = field(default_factory=list)

    @property
    def repair_state(self) -> str:
        return str((self.audit.get("document") or {}).get("repair_state"))

    @property
    def repaired_claims(self) -> int:
        return int((self.audit.get("document") or {}).get("repaired_claims", 0))


# --------------------------------------------------------------------------- #
# 决策层（纯函数）
# --------------------------------------------------------------------------- #
def decide_repair(baseline_audit: Sequence[Mapping], policy: RepairPolicy) -> dict:
    """由首轮 `emit_answer` 的 audit 决定"修不修、修哪几条"。

    纯函数；只依赖 audit 内容与 policy（不看时钟、不看模型）。
    返回 `{"state", "targets", "rejected_count", "truncated", "reason"}`。
    """
    if not policy.enabled:
        return {"state": "disabled", "targets": [], "rejected_count": 0,
                "truncated": 0, "reason": "policy_disabled"}
    rejected = [
        a for a in baseline_audit
        if a.get("type") == "claim" and a.get("state") == "rejected"
    ]
    if not rejected:
        return {"state": "not_needed", "targets": [], "rejected_count": 0,
                "truncated": 0, "reason": "no_rejected_claim"}
    targets = []
    for entry in rejected:
        cause = str(entry.get("rejected_cause") or "")
        if cause not in REGENERABLE_CAUSES and cause not in NARROWABLE_CAUSES:
            continue
        targets.append({
            "index": int(entry.get("index", -1)),
            "cause": cause,
            "failed": tuple(entry.get("failed") or ()),
        })
        if len(targets) >= policy.max_claims:
            break
    if not targets:
        return {"state": "ineligible", "targets": [], "rejected_count": len(rejected),
                "truncated": 0, "reason": "no_repairable_cause"}
    return {"state": "pending", "targets": targets, "rejected_count": len(rejected),
            "truncated": max(0, len(rejected) - len(targets)), "reason": ""}


def build_request(
    claim_index: int,
    claim: Claim,
    *,
    evidence_pool: Sequence[tuple[str, str]],
    cause: str,
    failed: Sequence[str],
    question: str = "",
    attempt: int = 1,
) -> RepairRequest:
    """构造确定性重生成请求（输入=原问题+冻结证据池+失败码指令 ID；不重检索）。"""
    instructions = INSTRUCTION_IDS_OF_CAUSE.get(cause, ())
    return RepairRequest(
        claim_index=int(claim_index),
        question=str(question or ""),
        claim_text=str(claim.text or ""),
        cites=tuple({"anchor": c.anchor_id, "quote": c.quote} for c in _content_cites(claim)),
        evidence_pool=tuple((str(a), str(c)) for a, c in evidence_pool),
        rejected_cause=str(cause),
        failed_predicates=tuple(str(p) for p in failed),
        instruction_ids=tuple(instructions),
        attempt=int(attempt),
    )


# --------------------------------------------------------------------------- #
# 形状预检（便宜、确定性；不能替代 enforce）
# --------------------------------------------------------------------------- #
def shape_check(
    response_segments: Sequence,
    *,
    evidence_pool: Sequence[tuple[str, str]],
    ledger,
) -> tuple[Optional[Segment], str]:
    """`RepairResponse.segments` → 单个合法 claim `Segment` 或 (None, reason)。

    规则（设计 §4.4 / §8.3）：
    * 只接受**恰好 1 个** claim；narrative/多余 segment 一律丢弃（由调用方审计）；
    * text 非空；cites 非空；anchor 必须在**冻结证据池**内；quote 必须是账本原文连续子串。
    """
    pool_ids = {a for a, _ in evidence_pool}
    claims = []
    for raw in response_segments or ():
        if isinstance(raw, Segment):
            if raw.type == "claim":
                claims.append(raw)
            continue
        if not isinstance(raw, Mapping):
            return None, "segment_not_mapping"
        if str(raw.get("type") or "claim") != "claim":
            continue
        claims.append(raw)
    if len(claims) != 1:
        return None, f"not_single_claim:{len(claims)}"
    seg = claims[0]
    if isinstance(seg, Mapping):
        text = str(seg.get("text") or "")
        speaker = seg.get("asserted_speaker")
        raw_cites = seg.get("cites") or ()
    else:
        text, speaker, raw_cites = seg.text, seg.asserted_speaker, seg.cites
    if not text.strip():
        return None, "empty_text"
    if not raw_cites:
        return None, "no_cites"
    cites: list[Citation] = []
    for raw in raw_cites:
        if isinstance(raw, Citation):
            anchor_id, quote, offset = raw.anchor_id, raw.quote, raw.offset
        elif isinstance(raw, Mapping):
            anchor_id = str(raw.get("anchor") or raw.get("anchor_id") or "")
            quote = str(raw.get("quote") or "")
            offset = raw.get("offset")
        else:
            return None, "cite_not_mapping"
        if anchor_id not in pool_ids:
            return None, "cite_out_of_pool"
        if not quote:
            return None, "empty_quote"
        try:
            rec = ledger.get(anchor_id)
        except Exception:
            return None, "cite_unresolved"
        if quote not in rec.content:
            return None, "quote_not_substring"
        if offset is None:
            offset = rec.content.find(quote)
        cites.append(Citation(anchor_id, int(offset), quote))
    return Segment("claim", text, tuple(cites), speaker), ""


# --------------------------------------------------------------------------- #
# 收窄算子（只删不改；每个候选都必须整套重执法）
# --------------------------------------------------------------------------- #
def _supporting_candidates(claim: Claim) -> list[tuple[Claim, dict]]:
    """N1：按固定顺序删 supporting（保 primary；先丢末位、再逐条向前）。"""
    out: list[tuple[Claim, dict]] = []
    n = len(claim.supporting)
    for k in range(n - 1, -1, -1):
        out.append((
            Claim(claim.citation, claim.asserted_speaker, claim.claim_type,
                  claim.text, tuple(claim.supporting[:k])),
            {"supporting": f"{n}->{k}"},
        ))
    return out


def _generality_candidates(claim: Claim) -> list[tuple[Claim, dict]]:
    """N2：删封闭泛化词（否定极性必须不变，否则该候选作废）。"""
    text = claim.text or ""
    out: list[tuple[Claim, dict]] = []
    n = len(_GENERALITY_MARKERS)
    for idx, marker in enumerate(_GENERALITY_MARKERS):
        if re.fullmatch(r"[A-Za-z][A-Za-z ]*", marker):
            m = re.search(rf"\b{re.escape(marker)}\b", text, re.IGNORECASE)
            start, end = (m.start(), m.end()) if m else (-1, -1)
        else:
            start = text.find(marker)
            end = start + len(marker) if start >= 0 else -1
        if start < 0:
            continue
        removed = text[start:end]
        if _negation_state(removed):
            continue
        new_text = _tidy(text[:start] + " " + text[end:])
        if not new_text or new_text == text or _negation_state(new_text) != _negation_state(text):
            continue
        out.append((
            Claim(claim.citation, claim.asserted_speaker, claim.claim_type,
                  new_text, claim.supporting),
            {"marker": marker, "span": [start, end], "order": idx},
        ))
        if len(out) >= _MAX_CANDIDATES_PER_OP:
            break
    return out


def _subordinate_candidates(claim: Claim) -> list[tuple[Claim, dict]]:
    """N3：删括号/插入语、删逗号/分号后的连接词从属子句（主句必须保留）。"""
    text = claim.text or ""
    out: list[tuple[Claim, dict]] = []
    for m in _PAREN_RE.finditer(text):
        new_text = _tidy(text[:m.start()] + text[m.end():])
        if _valid_narrowed(text, new_text):
            out.append((
                Claim(claim.citation, claim.asserted_speaker, claim.claim_type,
                      new_text, claim.supporting),
                {"op": "parenthetical", "span": [m.start(), m.end()]},
            ))
        if len(out) >= _MAX_CANDIDATES_PER_OP:
            return out
    parts = re.split(r"([,，;；])", text)
    for i in range(2, len(parts), 2):
        clause = parts[i].strip()
        lowered = clause.lower()
        if not any(lowered.startswith(head) for head in _CONNECTIVE_HEADS):
            continue
        new_text = _tidy("".join(parts[: i - 1]) + "".join(parts[i + 1:]))
        if not _valid_narrowed(text, new_text):
            continue
        out.append((
            Claim(claim.citation, claim.asserted_speaker, claim.claim_type,
                  new_text, claim.supporting),
            {"op": "connective_clause", "clause": clause[:60]},
        ))
        if len(out) >= _MAX_CANDIDATES_PER_OP:
            break
    return out


def _valid_narrowed(old: str, new: str) -> bool:
    if not new or new == old or len(new) < 2:
        return False
    if _negation_state(new) != _negation_state(old):
        return False
    return True


def narrow_candidates(claim: Claim, op: str) -> list[tuple[Claim, dict]]:
    """按算子名生成**确定顺序**的收窄候选（纯函数；不做判定）。"""
    if op == "drop_supporting_cites":
        return _supporting_candidates(claim)
    if op == "drop_generality_marker":
        return _generality_candidates(claim)
    if op == "drop_subordinate_clause":
        return _subordinate_candidates(claim)
    if op == "drop_redundant_temporal_modifier":
        # N4 默认关闭（需产品裁决）；显式开启时也只认封闭表，本版返回空（未实现 → 不静默降级）
        return []
    raise ValueError(f"unknown narrow op {op!r}")


# --------------------------------------------------------------------------- #
# 图式库接入（internal-task / SPEC §6 N10「图式单点故障」；契约 IMPL §10）
#
# 三条硬约束（不是注释，是设计）：
#   1. **opt-in**：`schema_library` 与 `schema_key_fn` 任一为 None → 整段不执行，
#      审计里不出现任何 `schema` 键（默认零变化靠"不写键"实现，而不是写 null）。
#   2. **命中不跳过执法**：图式只改算子尝试顺序（`_schema_hint_op_order`），
#      候选集合与谓词不变，每个候选照旧走整套 `enforce()`；结论永远来自执法层。
#   3. **不造假键**：`schema_key_fn` 返回 None 时**不构造**替代键、不记库统计，
#      只在审计里记 `fallback + no_schema_key`（图式库统计口径因此少这一样本，见 §10.9）。
# --------------------------------------------------------------------------- #
def _schema_enabled(repair_policy: "RepairPolicy") -> bool:
    """图式路径是否执行（两个开关都必须给；默认 False）。"""
    return (repair_policy.schema_library is not None
            and repair_policy.schema_key_fn is not None)


def _schema_module():
    """延迟导入图式库。

    `schema_library` 的契约是"不被任何默认路径 import（默认零变化）"——`repair` 本身在默认路径上，
    所以这里**只能**函数内导入：顶层 import 会让默认路径也加载它（并推翻那条契约）。
    """
    from . import schema_library as module  # noqa: PLC0415 - 契约要求的延迟导入
    return module


def _schema_ctx(index: int, cause: str, failed: Sequence[str], context) -> Mapping:
    """传给 `schema_key_fn` 的上下文映射（**冻结形状**；见 IMPL §10.3）。

    只放"修复链已经算出来的确定性事实"，不含时钟/随机/模型输出；只读视图（写入即 TypeError）。
    """
    return MappingProxyType({
        "index": int(index),
        "cause": str(cause),
        "failed": tuple(str(name) for name in failed),
        "repair_policy_version": REPAIR_POLICY_VERSION,
        "enforce_policy_version": ENFORCE_POLICY_VERSION,
        "asserted_scope": _asserted_scope_of(context),
        "claim_mode": str(getattr(context, "claim_mode", "unspecified") or "unspecified"),
    })


def _schema_hint_op_order(ops: Sequence[str], proof_steps: Sequence[str]) -> tuple[str, ...]:
    """用图式 `proof_steps` 给算子排序（**只排序**）。

    规则（唯一一条）：`proof_steps` 中**与算子名逐字相等**的项，按其在 `proof_steps` 里的
    首次出现次序提前；其余算子保持 `narrow_ops` 原相对顺序排在其后。
    其它步骤文本不解释、不执行、不影响任何判定——图式只是"先试哪把刀"的提示。
    """
    ops_t = tuple(ops)
    position = {op: i for i, op in enumerate(ops_t)}
    rank: dict[str, int] = {}
    for step in proof_steps:
        if step in position and step not in rank:
            rank[step] = len(rank)
    tail = len(rank)
    return tuple(sorted(ops_t, key=lambda op: (rank.get(op, tail), position[op])))


def _schema_for_claim(
    *,
    index: int,
    claim: Claim,
    cause: str,
    failed: Sequence[str],
    context,
    repair_policy: "RepairPolicy",
    ops: Sequence[str],
) -> tuple[dict, tuple[str, ...]]:
    """查询图式库一次，返回 `(claim 级 schema 审计块, 实际算子顺序)`；必要时记账。

    三态（互斥）：
      * `hit`      → `record("hit")`；算子顺序按 `proof_steps` 重排（**不跳过执法**）；
      * `fallback` → `record("fallback")`；顺序不变，`fallback_decision()` 结果入审计；
      * 无法构键   → **不记账**（无键可记，不造假键），只记 `fallback + no_schema_key`。
    任何异常/类型错误都按失败关闭走 fallback，绝不把"没查成"读成"命中"。
    """
    module = _schema_module()
    block: dict = {
        "enabled": True,
        "executed": True,
        "outcome": None,
        "reason": None,
        "error": None,
        "key": None,
        "decision": None,
        "hint_steps": [],
        "op_order": list(ops),
        "hint_applied": False,
    }
    ctx = _schema_ctx(index, cause, failed, context)
    try:
        key = repair_policy.schema_key_fn(claim, ctx)
    except Exception as exc:  # 调用方函数异常：失败关闭（不猜键、不改判定）
        block.update(outcome=module.OUTCOME_FALLBACK,
                     reason=SCHEMA_REASON_KEY_ERROR, error=type(exc).__name__)
        return block, tuple(ops)
    if key is None:
        # 无法构造键：**不构造替代键**（那是伪造匹配），只如实记 fallback 原因。
        block.update(outcome=module.OUTCOME_FALLBACK, reason=SCHEMA_REASON_NO_KEY)
        return block, tuple(ops)
    if not isinstance(key, module.SchemaKey):
        block.update(outcome=module.OUTCOME_FALLBACK, reason=SCHEMA_REASON_KEY_INVALID,
                     error=type(key).__name__)
        return block, tuple(ops)

    block["key"] = key.as_dict()
    decision = module.fallback_decision(key, repair_policy.schema_library)
    block["decision"] = decision.as_dict()
    if decision.needed:
        repair_policy.schema_library.record(module.OUTCOME_FALLBACK, key)
        block.update(outcome=module.OUTCOME_FALLBACK, reason=decision.reason)
        return block, tuple(ops)
    # 命中：只做排序提示（不解释 proof_steps、不省任何谓词）
    hinted = tuple(step for step in decision.entry.proof_steps if step in tuple(ops))
    order = _schema_hint_op_order(ops, decision.entry.proof_steps)
    repair_policy.schema_library.record(module.OUTCOME_HIT, key)
    block.update(outcome=module.OUTCOME_HIT, hint_steps=list(hinted),
                 op_order=list(order), hint_applied=order != tuple(ops))
    return block, order


def _schema_skip_fields(repair_policy: "RepairPolicy", *, reason: str) -> dict:
    """未进入收窄路径的 claim 的 schema 字段（默认关返回空 dict → 不写键）。"""
    if not _schema_enabled(repair_policy):
        return {}
    return {"schema": {
        "enabled": True,
        "executed": False,
        "outcome": None,
        "reason": reason,
        "error": None,
        "key": None,
        "decision": None,
        "hint_steps": [],
        "op_order": list(repair_policy.narrow_ops),
        "hint_applied": False,
    }}


def _schema_document_block(repair_policy: "RepairPolicy", *, executed: bool,
                           reason: str = "") -> Optional[dict]:
    """顶层 `audit["schema"]`（默认关 → None，**不写键**）。

    `degraded` 是告警数据，不是降级动作：本模块不会因为回落率高而改判定/删句/放弃修复。
    """
    library = repair_policy.schema_library
    if library is None:
        return None
    module = _schema_module()
    stats = library.stats()
    report = library.degradation_report()
    degraded = library.degraded()
    if degraded is None:
        degraded_out = None
    elif module.is_unmeasured(degraded):
        degraded_out = "unmeasured"
    else:
        degraded_out = degraded.as_dict()
    coverage = library.coverage()
    return {
        "enabled": True,
        "executed": bool(executed),
        "reason": reason or None,
        "stats": {"hits": stats.hits, "fallbacks": stats.fallbacks,
                  "misses": stats.misses, "total": stats.total},
        "coverage": None if module.is_unmeasured(coverage) else float(coverage),
        "degradation": report,
        "degraded": degraded_out,
    }


def _attach_schema(audit: dict, repair_policy: "RepairPolicy", *, executed: bool,
                   reason: str = "") -> dict:
    """给已有的 repair 审计挂 `schema` 块（默认关时不挂 → 逐字节不变）。"""
    block = _schema_document_block(repair_policy, executed=executed, reason=reason)
    if block is not None:
        audit["schema"] = block
    return audit


# --------------------------------------------------------------------------- #
# 编排层
# --------------------------------------------------------------------------- #
def _enforce(ledger, claim: Claim, policy: SkeletonPolicy, context) -> object:
    return enforce(ledger, claim, policy=policy, context=context)


def _failed_names(result) -> list[str]:
    return [p.name for p in result.failed if not p.passed]


def _baseline_counts(audit: Sequence[Mapping]) -> dict:
    counts = {"claims": 0, "verified": 0, "degraded": 0, "rejected": 0, "uncited": 0}
    for entry in audit:
        if entry.get("type") != "claim":
            continue
        counts["claims"] += 1
        state = str(entry.get("state") or "")
        if state in counts:
            counts[state] += 1
    return counts


def _default_evidence_pool(segments: Sequence, ledger) -> tuple[tuple[str, str], ...]:
    """缺省证据池 = 原文所有 cite 的 (anchor, content)，按首次出现顺序去重。"""
    pool: list[tuple[str, str]] = []
    seen: set[str] = set()
    for seg in segments:
        cites = getattr(seg, "cites", None)
        if cites is None and isinstance(seg, Mapping):
            cites = tuple(
                (str(c.get("anchor") or c.get("anchor_id") or ""), str(c.get("quote") or ""))
                for c in (seg.get("cites") or ())
            )
        for cite in cites or ():
            anchor_id = cite.anchor_id if isinstance(cite, Citation) else str(cite[0])
            if anchor_id in seen:
                continue
            seen.add(anchor_id)
            try:
                pool.append((anchor_id, ledger.get(anchor_id).content))
            except Exception:
                continue
    return tuple(pool)


def _disabled_audit(final, baseline, reason: str) -> dict:
    return {
        "policy_version": REPAIR_POLICY_VERSION,
        "generator": {"injected": False, "model": None, "prompt": DEFAULT_REPAIR_PROMPT_VERSION},
        "enabled": False,
        "baseline": _baseline_counts(baseline.audit),
        "budget": {},
        "used": {"attempts": None, "tokens": None, "ms": None},
        "claims": [],
        "document": {"repaired_claims": 0, "recovered": 0, "degraded_claims": 0,
                     "dropped_claims": 0, "registers": _register_counts(final.audit),
                     "fallback_used": final.text == FALLBACK_TEXT,
                     "repair_state": "disabled", "reason": reason},
    }


def _register_counts(audit: Sequence[Mapping]) -> dict:
    out = {"fact": 0, "hedged": 0, "unknown": 0, "speculation": 0}
    for entry in audit:
        if entry.get("type") != "claim":
            continue
        state = str(entry.get("state") or "")
        if state == "verified":
            out["fact"] += 1
        elif state == "degraded":
            out["hedged"] += 1
        elif state == "rejected":
            out["unknown"] += 1
        elif state == "uncited":
            out["speculation"] += 1
    return out


def _repair_one_claim(
    *,
    index: int,
    segments: list,
    target: Mapping,
    ledger,
    policy: SkeletonPolicy,
    context,
    repair_policy: RepairPolicy,
    regenerator,
    evidence_pool: Sequence[tuple[str, str]],
    question: str,
    replay,
    budget: dict,
    obligation_key: Optional[bytes] = None,
) -> tuple[Optional[Segment], dict]:
    """修一个 claim：重生成（有生成器时）→ 收窄 → 终态。返回 (replacement|None, audit entry)。

    `obligation_key`（P5，internal-task）：给出时对每个收窄候选算 `obligation_set_signature`
    并做子集校验；**校验失败 → 该候选不采纳**（失败关闭）。默认 `None` = 不做任何签名工作，
    审计里三个签名列写 `None`、`narrowing_violations` 写 0，判定与改动前逐字节相同。
    """
    seg = segments[index]
    claim = claim_from_segment(seg, ledger=ledger)
    initial = _enforce(ledger, claim, policy, context)
    entry: dict = {
        "index": index,
        "segment_sha256_before": _segment_sha(seg),
        "initial": {
            "verdict": initial.verdict,
            "cause": initial.rejected_cause,
            "failed": _failed_names(initial),
        },
        "attempts": [],
        "terminal": None,
        "terminal_register": None,
        "regenerated": False,
        "narrowed_from": None,
        # P5（SPEC §5）：签名列紧邻 narrowed_from；无密钥一律 None（不做"空密钥签名"）
        "obligation_set_signature": None,
        "narrowing_prev_signature": None,
        "narrowing_verified": None,
        "narrowing_violations": 0,
    }
    current = claim
    accepted_result = None

    # ---- 阶段 A：重生成 ----
    cause = str(target.get("cause") or "")
    if (regenerator is not None or replay is not None) and cause in REGENERABLE_CAUSES:
        for attempt in range(1, repair_policy.max_attempts_per_claim + 1):
            request = build_request(
                index, claim, evidence_pool=evidence_pool, cause=cause,
                failed=entry["initial"]["failed"], question=question, attempt=attempt,
            )
            attempt_rec: dict = {
                "step": "regenerate", "attempt": attempt,
                "request_sha256": request.sha256(),
                "instruction_ids": list(request.instruction_ids),
                "response_sha256": None, "usage": None, "ms": 0.0,
                "shape_ok": False, "shape_reason": None, "cached": False,
                "verdict_after": None, "cause_after": None, "failed_after": None,
                "accepted": False,
            }
            try:
                if replay is not None:
                    response = replay.get(request.sha256())
                    attempt_rec["cached"] = True
                    if response is None:
                        attempt_rec["shape_reason"] = "no_replay_response"
                        entry["attempts"].append(attempt_rec)
                        break
                else:
                    response = regenerator(request)
                if not isinstance(response, RepairResponse):
                    raise TypeError(f"regenerator must return RepairResponse, got {type(response)!r}")
            except Exception as exc:  # 生成器异常/超时：失败关闭
                attempt_rec["shape_reason"] = f"regenerator_error:{type(exc).__name__}"
                budget["attempts"] += 1
                entry["attempts"].append(attempt_rec)
                break
            tokens = response.total_tokens()
            attempt_rec["response_sha256"] = response.sha256()
            attempt_rec["usage"] = dict(response.usage or {})
            # P6：attempts = 实际模型调用次数（缓存命中不计）；形状失败照样计一次调用
            if not attempt_rec["cached"]:
                budget["attempts"] += 1
            if tokens is None:
                attempt_rec["shape_reason"] = "usage_missing"
                entry["attempts"].append(attempt_rec)
                break
            if budget["tokens"] + tokens > repair_policy.max_total_tokens:
                attempt_rec["shape_reason"] = "budget_tokens"
                entry["attempts"].append(attempt_rec)
                budget["budget_blocked"] = True
                break
            budget["tokens"] += tokens
            shape_seg, reason = shape_check(
                response.segments, evidence_pool=evidence_pool, ledger=ledger)
            attempt_rec["shape_ok"] = shape_seg is not None
            attempt_rec["shape_reason"] = reason or None
            if shape_seg is None:
                entry["attempts"].append(attempt_rec)
                continue
            candidate = claim_from_segment(shape_seg)
            result = _enforce(ledger, candidate, policy, context)
            attempt_rec["verdict_after"] = result.verdict
            attempt_rec["cause_after"] = result.rejected_cause
            attempt_rec["failed_after"] = _failed_names(result)
            entry["attempts"].append(attempt_rec)
            current = candidate
            entry["regenerated"] = True
            if result.verdict != "rejected":
                attempt_rec["accepted"] = True
                accepted_result = result
                break
            # 重生成仍 rejected → 用再生文本继续收窄（§2.1 的 `regenerating → rechecking`）

    # ---- 阶段 B：收窄（只删不改；每个候选整套重执法）----
    # 图式库（opt-in）：只在**进入收窄**时查询一次；命中只改算子顺序，不删候选、不省谓词。
    ops: tuple[str, ...] = tuple(repair_policy.narrow_ops)
    if accepted_result is not None:
        entry.update(**_schema_skip_fields(repair_policy, reason="already_accepted"))
    elif cause not in NARROWABLE_CAUSES:
        entry.update(**_schema_skip_fields(repair_policy, reason="cause_not_narrowable"))
    elif _schema_enabled(repair_policy):
        schema_block, ops = _schema_for_claim(
            index=index, claim=current, cause=cause,
            failed=entry["initial"]["failed"], context=context,
            repair_policy=repair_policy, ops=ops,
        )
        entry["schema"] = schema_block
    if accepted_result is None and cause in NARROWABLE_CAUSES:
        # P5 的"收窄前"基线：当前 claim（可能已被重生成替换）的义务集。整个阶段 B 内
        # `current` 只在候选被采纳时变（随即 break），所以这两个值算一次就够。
        prev_set = prev_sig = None
        if obligation_key is not None:
            prev_set = build_obligation_set(
                current, policy=policy, context=context, rec=_safe_rec(ledger, current))
            prev_sig = sign_obligation_set(prev_set, obligation_key)
            entry["narrowing_prev_signature"] = prev_sig
        ops_done = 0
        for op in ops:
            if ops_done >= repair_policy.max_narrow_ops:
                break
            ops_done += 1
            for candidate, detail in narrow_candidates(current, op):
                result = _enforce(ledger, candidate, policy, context)
                attempt_rec = {
                    "step": "narrow", "op": op, "detail": detail,
                    "policy_version": str(result.coverage.get("policy_version")),
                    "skeleton_version": policy.version,
                    "full_checks_ran": bool(result.coverage.get("full_checks_ran")),
                    "verdict_after": result.verdict,
                    "cause_after": result.rejected_cause,
                    "failed_after": _failed_names(result),
                    "accepted": False,
                    # P5：每候选一条义务集签名 + 子集校验结果（无密钥 → 双 None）
                    "obligation_set_signature": None,
                    "narrowing_verified": None,
                }
                narrowing_ok = True
                if obligation_key is not None:
                    next_set = build_obligation_set(
                        candidate, policy=policy, context=context,
                        rec=_safe_rec(ledger, candidate))
                    next_sig = sign_obligation_set(next_set, obligation_key)
                    verdict = verify_narrowing(prev_sig, prev_set, next_sig, next_set,
                                               key=obligation_key)
                    attempt_rec["obligation_set_signature"] = next_sig
                    attempt_rec["narrowing_verified"] = verdict.ok
                    narrowing_ok = verdict.ok
                    if not verdict.ok:
                        # 失败关闭：义务集被替换（加义务/换版本/改阈值/改强弱）→ 不采纳该候选
                        attempt_rec["narrowing_violation"] = verdict.reason
                        entry["narrowing_violations"] += 1
                entry["attempts"].append(attempt_rec)
                if not narrowing_ok:
                    continue
                if result.verdict != "rejected":
                    attempt_rec["accepted"] = True
                    current = candidate
                    accepted_result = result
                    break
            if accepted_result is not None:
                break

    # ---- 终态 ----
    if accepted_result is not None:
        terminal = accepted_result.verdict
        entry["terminal"] = terminal
        entry["terminal_register"] = _TERMINAL_REGISTER[terminal]
        entry["narrowed_from"] = {
            "text_sha256": _sha256(claim.text or ""),
            "cites": [c.anchor_id for c in _content_cites(claim)],
        }
        if obligation_key is not None:
            # 终态采纳那次执法所用 claim（= 收窄后的 current）的义务集签名
            entry["obligation_set_signature"] = sign_obligation_set(
                build_obligation_set(current, policy=policy, context=context,
                                     rec=_safe_rec(ledger, current)),
                obligation_key)
            if entry["narrowing_prev_signature"] is not None:
                entry["narrowing_verified"] = True
        replacement = Segment("claim", current.text, tuple(_content_cites(current)),
                              current.asserted_speaker)
        return replacement, entry

    entry["terminal"] = "dropped"
    entry["terminal_register"] = _TERMINAL_REGISTER["dropped"]
    return None, entry


def run_repair(
    segments: Sequence,
    *,
    ledger,
    policy: Optional[SkeletonPolicy] = None,
    context=None,
    repair_policy: Optional[RepairPolicy] = None,
    regenerator: Optional[Callable[[RepairRequest], RepairResponse]] = None,
    question: str = "",
    evidence_pool: Optional[Sequence[tuple[str, str]]] = None,
    replay: Optional[Mapping[str, RepairResponse]] = None,
    clock: Optional[Callable[[], float]] = None,
    obligation_key: Optional[bytes] = None,
) -> RepairResult:
    """修复链入口（确定性编排；模型只能经注入 `regenerator` 出现）。

    `replay`：request.sha256 → RepairResponse 的冻结映射（评测/单测重放；缺失该请求 = 不修）。
    `clock`：只在给出时记录 `ms`（运行审计）；确定性重放请传 `None`（默认）。
    `obligation_key`：P5（SPEC §5）义务集签名的密钥；`None`（默认）= 不启用，签名列全 `None`、
    判定与审计其余字段与未加该能力前逐字节相同（契约 `docs/REPAIR-CHAIN-IMPL.md` §9）。
    图式库（IMPL §10）走 `repair_policy.schema_library` / `schema_key_fn`（两者都非 None 才执行）；
    默认 `None` → 审计里**不出现** `schema` 键，与未加该能力前逐字节相同。

    侧信道提示：图式库是**可变对象**，`run_repair` 会调用它的 `record()`（命中/未命中记账）。
    因此"同输入 → 同审计"只在**同一个库的同一统计状态**下成立；审计里的 `audit["schema"].stats`
    是本次运行后的快照（含本次记账），跨运行比较请比较 `claims[].schema.outcome` 而非累计计数。
    """
    pol = policy or SkeletonPolicy()
    rp = repair_policy or RepairPolicy()
    if obligation_key is not None:
        obligation_key = _require_key(obligation_key)  # 非法密钥显式报错，不静默关掉
    seg_list = list(segments)
    baseline = emit_answer(seg_list, ledger, policy=pol, context=context)

    if not rp.enabled:
        audit = _disabled_audit(baseline, baseline, "policy_disabled")
        _attach_schema(audit, rp, executed=False, reason="policy_disabled")
        return RepairResult(tuple(seg_list), audit, baseline.text, baseline.audit)

    started = clock() if clock is not None else None
    decision = decide_repair(baseline.audit, rp)
    if decision["state"] != "pending":
        audit = _disabled_audit(baseline, baseline, str(decision.get("reason") or decision["state"]))
        audit["enabled"] = True
        audit["document"].update({
            "repair_state": decision["state"],
            "rejected_count": decision["rejected_count"],
        })
        _attach_schema(audit, rp, executed=False,
                       reason=str(decision.get("reason") or decision["state"]))
        return RepairResult(tuple(seg_list), audit, baseline.text, baseline.audit)

    if evidence_pool is None:
        evidence_pool = _default_evidence_pool(seg_list, ledger)

    budget = {"attempts": 0, "tokens": 0, "budget_blocked": False}
    claim_audits: list[dict] = []
    coverage_incomplete = False

    for target in decision["targets"]:
        index = int(target["index"])
        if index < 0 or index >= len(seg_list):
            continue
        seg = seg_list[index]
        try:
            probe = claim_from_segment(seg, ledger=ledger)
            probe_result = _enforce(ledger, probe, pol, context)
        except Exception:
            claim_audits.append({
                "index": index, "segment_sha256_before": _segment_sha(seg),
                "initial": {"verdict": "rejected", "cause": target.get("cause"),
                            "failed": list(target.get("failed") or ())},
                "attempts": [], "terminal": "dropped", "terminal_register": "unknown",
                "regenerated": False, "narrowed_from": None,
                # P5 签名列：跳过路径没有采纳判定，一律 None（与主路径同 schema）
                "obligation_set_signature": None, "narrowing_prev_signature": None,
                "narrowing_verified": None, "narrowing_violations": 0,
                "skipped": "claim_unbuildable",
                **_schema_skip_fields(rp, reason="claim_unbuildable"),
            })
            continue
        if not probe_result.coverage.get("full_checks_ran"):
            coverage_incomplete = True
            claim_audits.append({
                "index": index, "segment_sha256_before": _segment_sha(seg),
                "initial": {"verdict": probe_result.verdict,
                            "cause": probe_result.rejected_cause,
                            "failed": _failed_names(probe_result)},
                "attempts": [], "terminal": "dropped", "terminal_register": "unknown",
                "regenerated": False, "narrowed_from": None,
                "obligation_set_signature": None, "narrowing_prev_signature": None,
                "narrowing_verified": None, "narrowing_violations": 0,
                "skipped": "coverage_incomplete",
                **_schema_skip_fields(rp, reason="coverage_incomplete"),
            })
            continue
        if rp.max_total_ms is not None and started is not None and clock is not None:
            if (clock() - started) * 1000.0 > rp.max_total_ms:
                budget["budget_blocked"] = True
                break
        replacement, claim_audit = _repair_one_claim(
            index=index, segments=seg_list, target=target, ledger=ledger, policy=pol,
            context=context, repair_policy=rp, regenerator=regenerator,
            evidence_pool=evidence_pool, question=question, replay=replay, budget=budget,
            obligation_key=obligation_key,
        )
        claim_audits.append(claim_audit)
        if replacement is not None:
            seg_list[index] = replacement
        if budget.get("budget_blocked"):
            break

    final = emit_answer(seg_list, ledger, policy=pol, context=context)
    accepted = [c for c in claim_audits if c.get("terminal") in ("verified", "degraded")]
    dropped = [c for c in claim_audits if c.get("terminal") == "dropped"]
    if coverage_incomplete:
        state = "ineligible"
        reason = "coverage_incomplete"
    elif budget.get("budget_blocked"):
        state = "exhausted"
        reason = "budget_exhausted"
    elif not dropped:
        state = "complete"
        reason = ""
    elif accepted:
        state = "partial"
        reason = "some_claims_dropped"
    else:
        state = "exhausted"
        reason = "all_claims_exhausted"

    ms = round((clock() - started) * 1000.0, 4) if (started is not None and clock is not None) else None
    audit = {
        "policy_version": rp.version,
        "generator": {
            "injected": regenerator is not None,
            "model": None,
            "prompt": DEFAULT_REPAIR_PROMPT_VERSION,
        },
        "enabled": True,
        "baseline": _baseline_counts(baseline.audit),
        "budget": {
            "max_claims": rp.max_claims,
            "max_attempts_per_claim": rp.max_attempts_per_claim,
            "max_narrow_ops": rp.max_narrow_ops,
            "max_total_tokens": rp.max_total_tokens,
            "max_total_ms": rp.max_total_ms,
        },
        "used": {
            "attempts": int(budget["attempts"]),
            "tokens": int(budget["tokens"]),
            "ms": ms,
        },
        "claims": claim_audits,
        "document": {
            "repaired_claims": len(accepted),
            "recovered": len(accepted),
            "degraded_claims": sum(1 for c in accepted if c.get("terminal") == "degraded"),
            "dropped_claims": len(dropped),
            "registers": _register_counts(final.audit),
            "fallback_used": final.text == FALLBACK_TEXT,
            "repair_state": state,
            "reason": reason,
            "rejected_count": decision["rejected_count"],
            "truncated_targets": decision["truncated"],
        },
    }
    _attach_schema(audit, rp, executed=True)
    return RepairResult(tuple(seg_list), audit, final.text, final.audit)

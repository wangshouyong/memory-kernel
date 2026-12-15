# SPDX-License-Identifier: Apache-2.0
"""输出层：4 语域 + 措辞变体，语域由执法结果确定性派生。

SPEC §4：emitted_register = min(register(verdict_semantic), register(coverage))。
契约：`docs/EMISSION-CONTRACT.md` §3.1（语域上限）/ §3.2（措辞变体选择器）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

from .enforce import EnforcementResult

REGISTERS = ("fact", "hedged", "unknown", "speculation")
RANK = {"fact": 3, "hedged": 2, "unknown": 1, "speculation": 1}

#: 语域上限（§4.1 格序）允许的最高语域（coverage 不完整时）。
COVERAGE_CAP = "hedged"

TEMPLATES = {
    ("fact", "plain"): "根据记录，{text}",
    ("hedged", "degraded"): "我记得{text}，但这条在{missing}上可能有歧义。",
    ("hedged", "pending"): "我记得{text}，但这条我还没核实过。",
    ("unknown", "gap"): "这件事我不记得了。",
    ("unknown", "unverifiable"): "我给不出可核验的依据。",
    ("speculation", "experience"): "按我过去的经验推测，{text}（经验 {ref}）",
    ("speculation", "model"): "按我的知识推测，{text}（无记忆依据）",
    # ---- §4.3 追加（association-v1，internal-task）：只增不改 ----
    # 上面 7 条文本与语义**逐字符不变**；`register_of()` 仍只可能返回那 7 条里的 5 个键。
    # 下面两条是"经验联想超出适用范围 / 未校准"降级后的 `model_knowledge` 出口，
    # 以及"参数知识不标数字、只标无记忆依据"的出口（SPEC §4.3 第 4/5 条）。
    # 两个变体的用户可见语义与第 7 行一致（不新增第五语域），分开只为审计可追溯。
    ("speculation", "model_knowledge"): (
        "按我的知识推测，{text}（无记忆依据，这条不来自你的记录）"
    ),
    ("speculation", "no_memory_basis"): "按我的知识推测，{text}（无记忆依据）",
}

#: §4.3 第 6 条（措辞层）：本仓库**没有**回访/回调机制，任何模板都不得承诺"后台还在确认"。
#: 命中即违规（`tests/test_associations.py` 守卫）。无回访时唯一允许的措辞是
#: `hedged/pending`「这条我还没核实过」。
UNBACKED_PROMISE_PHRASES: tuple[str, ...] = (
    "后台正在确认",
    "正在确认中",
    "后台确认后告知",
    "稍后再次告知",
)

#: §4.3 第 4/5 条：经验联想/参数知识的两个降级变体（`emit` 直接用这两个键）。
MODEL_KNOWLEDGE = ("speculation", "model_knowledge")
NO_MEMORY_BASIS_VARIANT = ("speculation", "no_memory_basis")

_UNVERIFIABLE_CAUSES = {
    "verbatim",
    "invalid_anchor",
    "preserve_negation",
    "preserve_speaker",
    "skeleton",
    "budget_exhausted",
    "untrusted_writer",
}


@dataclass
class Rendered:
    register: str
    variant: str
    text: str
    reason: Optional[str] = None


def coverage_incomplete(coverage, *, min_sampling_rate: Optional[float] = None) -> Optional[str]:
    """coverage 是否不完整（SPEC §4.1 格序；契约 §3.1）。纯函数。

    返回 `None`（完整）或原因串：

    * `"coverage_missing"`：coverage 缺失 / 不是 mapping；
    * `"full_checks_ran_missing"`：没有 `full_checks_ran` 字段（不可判 ⇒ 按不完整处理）；
    * `"full_checks_ran_false"`：贵检查（Tier 1 / 引用集 / 场景谓词）未跑；
    * `"sampling_rate_below_threshold"`：仅当调用方显式给 `min_sampling_rate`（默认 None 关闭）时，
      `coverage["sampling_rate"]` 缺失或低于阈值。

    **为什么不默认看 `sampling_rate`**：`full_checks_ran` 是 claim 级真值，
    `sampling_rate` 是文档级统计。把"文档只抽样 5%"当成"这条 claim 没跑过全检"，
    会把已跑完全检的 claim 错降为保留（过度克制同样是错）。需要文档级严格化时显式开阈值。
    """
    if not isinstance(coverage, Mapping):
        return "coverage_missing"
    if "full_checks_ran" not in coverage:
        return "full_checks_ran_missing"
    if not coverage.get("full_checks_ran"):
        return "full_checks_ran_false"
    if min_sampling_rate is not None:
        rate = coverage.get("sampling_rate")
        if rate is None or float(rate) < float(min_sampling_rate):
            return "sampling_rate_below_threshold"
    return None


def register_of(result: EnforcementResult, *,
                min_sampling_rate: Optional[float] = None) -> tuple[str, str]:
    """返回 (register, variant)。纯函数，不经过模型。

    §4.1 格序：`emitted_register = min(register(verdict), register(coverage))`——coverage
    不完整时即使 verdict 是 verified 也压到 `hedged/pending`；其余判定本就 ≤ hedged，
    不受影响（**只降不升**）。`min_sampling_rate` 是 §3.1 的 opt-in 文档级阈值。
    """
    if result.verdict == "verified":
        base = ("fact", "plain")
    elif result.verdict == "degraded":
        base = ("hedged", "degraded")
    else:  # rejected
        if result.rejected_cause in _UNVERIFIABLE_CAUSES:
            base = ("unknown", "unverifiable")
        else:
            base = ("unknown", "gap")

    if coverage_incomplete(result.coverage, min_sampling_rate=min_sampling_rate) is not None:
        # coverage 不完整 ⇒ 语域上限压到 hedged（§4.1 格序）
        if RANK.get(base[0], 0) > RANK[COVERAGE_CAP]:
            base = ("hedged", "pending")
    return base


def render(result: EnforcementResult, text: str, *, missing: str = "限定条件") -> Rendered:
    register, variant = register_of(result)
    tpl = TEMPLATES[(register, variant)]
    rendered = tpl.format(text=text, missing=missing, ref="ref:experience/…")
    return Rendered(register=register, variant=variant, text=rendered, reason=result.rejected_cause)

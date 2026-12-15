# SPDX-License-Identifier: Apache-2.0
"""SPEC §4.3 输出层硬规则：负证据 / 联想命名空间 / 经验注册表 / 参数知识标签 / U10。

契约：`docs/EMISSION-CONTRACT.md` §4.3（方案版本 `association-v1`，**追加式、默认关闭**）。
本模块是 §4.3 的**单点实现**，`emit.py` / `cite_set.py` / `registers.py` 只做接入：

| SPEC §4.3 | 实现 |
|---|---|
| 第 2 条 `memory_gap` 必须携带负证据 | `NegativeEvidence` / `make_negative_evidence()`（audit 只落摘要，不回显 query 原文） |
| 第 3 条 `ref:anchor/…` 与 `ref:experience/…` 分离 | `RefKind` / `Ref` / `parse_ref()` / `AssociationClaim` / `zero_anchor_refs()` |
| 第 4 条 经验联想必须给 precision + Wilson CI + 适用范围 | `Scope` / `ExperienceEntry` / `ExperienceRegistry.expand()` / `expand_association()`（超范围降级 `model_knowledge`） |
| 第 5 条 参数知识置信度不得模型自评 | `CalibrationRecord` / `parametric_confidence_label()` / `NO_MEMORY_BASIS` |
| U10（待裁决）组合断言语域上限 | `CombinedAssertionPolicy` / `combined_assertion_cap()`（opt-in，默认关） |

硬边界（不可违反，`tests/test_associations.py` 有 AST 断言）
────────────────────────────────────────────────────────────────────────────
* **纯函数**：无 I/O、无文件、无网络、无时钟、无随机、不调用模型（公理 B 的同一口径）。
* **不猜**：解析失败 → `None`；数字缺失 → `unmeasured`（绝不编 precision）；未声明深度 → 保守压制。
* **只降不升**：本模块产出的上限原因串只用于把语域往下压，永远不能把语域升到 `fact`。
* **零变化**：所有能力都由调用方显式注入；不注入时 `emit_answer` 的输出与 §4.3 之前逐字节一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence

from . import canon
from .audit import wilson_ci

__all__ = [
    "ANCHOR_PREFIX",
    "EXPERIENCE_PREFIX",
    "KNOWN_EMPTY_REASONS",
    "NO_MEMORY_BASIS",
    "REGISTER_CAP",
    "TIERS",
    "U10_POLICY_VERSION",
    "AnchorRefForbidden",
    "AssociationClaim",
    "AssociationExpansion",
    "CalibrationRecord",
    "CombinedAssertionPolicy",
    "ExperienceEntry",
    "ExperienceRegistry",
    "Expansion",
    "NegativeEvidence",
    "ParametricLabel",
    "Ref",
    "RefKind",
    "Scope",
    "combined_assertion_cap",
    "expand_association",
    "make_negative_evidence",
    "parametric_confidence_label",
    "parse_ref",
    "zero_anchor_refs",
]

#: 方案版本（与 `emission-lock-v1` 同一种做法：方案级版本，不动父契约版本）。
ASSOCIATION_SCHEME = "association-v1"
#: U10 策略版本（**待裁决**：裁决前不得默认生效）。
U10_POLICY_VERSION = "u10-combined-assertion-v1"

#: 两个引用命名空间的前缀（SPEC §4.3 第 3 条；严格区分大小写）。
ANCHOR_PREFIX = "ref:anchor/"
EXPERIENCE_PREFIX = "ref:experience/"

#: 负证据的规范"为空原因"（**不封闭**：允许自由串，但空串不合法）。
KNOWN_EMPTY_REASONS: tuple[str, ...] = (
    "no_candidates",     # 检索一条都没返回
    "below_threshold",   # 有候选但都低于相关性阈值
    "filtered_out",      # 被阶段一的三级过滤全部剔除
    "out_of_scope",      # 有候选但都不在当前作用域/会话内
)

#: 参数知识分档（校准表给出的档位，不是模型自评分数）。
TIERS: tuple[str, ...] = ("high", "medium", "low")

#: 语域上限 = "保留"（`registers.COVERAGE_CAP` 的同值副本）。
#: 为什么是副本：`associations` 被 `cite_set` 依赖，而 `registers -> enforce -> cite_set`
#: 已成环，直接 import `registers` 会制造循环导入。两处一致性由测试
#: `test_register_cap_matches_registers` 钉住（数值一旦漂移即失败）。
REGISTER_CAP = "hedged"

# 域分隔标签：负证据的 query 摘要与候选集摘要各用一个域（跨用途复用域会让
# "把候选集摘要冒充 query 摘要"这类重放无法检出）。**已迁入 `canon.py`**（internal-task 收尾）：
# 名字与值必须保持逐字节不变——已产生的 `query_digest` / `candidate_digest` 由它们决定。
from .canon import DOMAIN_CANDIDATES, DOMAIN_QUERY  # noqa: E402  (常量再导出，保持本模块旧名可用)

_HEX = set("0123456789abcdef")


class AnchorRefForbidden(ValueError):
    """association 带了 `ref:anchor/…`：命名空间违规（不是可降级的软错误）。"""


def _is_hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(ch in _HEX for ch in value))


def _is_plain_key(value) -> bool:
    """严格键：非空 `str`、无空白、无 `/`（不吃 `ref:experience/a/b` 这种含糊形态）。"""
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and not any(ch.isspace() for ch in value) and "/" not in value)


# --------------------------------------------------------------------------- #
# 第 3 条：双命名空间（anchor / experience）
# --------------------------------------------------------------------------- #
class RefKind(str, Enum):
    """引用命名空间。`str` 混入 ⇒ 可 JSON 化、可与字符串比较。"""

    ANCHOR = "anchor"
    EXPERIENCE = "experience"


@dataclass(frozen=True)
class Ref:
    """一条结构化引用（`ref:<kind>/<key>`）。

    `key` 只允许"简单键"（非空、无空白、无 `/`）——严格解析是本节的目的：
    含糊形态一律 `None`，不在解析层做"看起来像"的兜底。
    """

    kind: RefKind
    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RefKind):
            raise TypeError(f"kind must be RefKind, got {type(self.kind)!r}")
        if not _is_plain_key(self.key):
            raise ValueError(
                f"ref key must be a non-empty str without whitespace or '/', got {self.key!r}"
            )

    @property
    def text(self) -> str:
        return f"{ANCHOR_PREFIX if self.kind is RefKind.ANCHOR else EXPERIENCE_PREFIX}{self.key}"

    def __str__(self) -> str:  # pragma: no cover - 便于日志/审计
        return self.text


def parse_ref(text) -> Optional[Ref]:
    """严格解析 `ref:anchor/<id>` / `ref:experience/<key>`；其余一律 `None`（不猜）。

    接受：前缀逐字符匹配（区分大小写）、键非空、无空白、无 `/`、无首尾空格。
    拒绝（返回 `None`）：非 `str`、`ref:foo/x`、`ref:anchor/`（空键）、`Ref:anchor/x`、
    `ref:anchor/x/y`、` ref:anchor/x`（首空格）、`ref:anchor/x `（尾空格）。
    """
    if not isinstance(text, str):
        return None
    for prefix, kind in ((ANCHOR_PREFIX, RefKind.ANCHOR),
                         (EXPERIENCE_PREFIX, RefKind.EXPERIENCE)):
        if text.startswith(prefix):
            key = text[len(prefix):]
            return Ref(kind, key) if _is_plain_key(key) else None
    return None


# --------------------------------------------------------------------------- #
# 第 2 条：负证据（memory_gap 必须可证伪）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NegativeEvidence:
    """`memory_gap` 的负证据（frozen，5 字段，顺序固定）。

    `query` 是产生这次空检索的查询原文——它**只存在这个对象里**，进 audit 的只有摘要
    （`audit_summary()` 的 `query_digest`）：回显明文会把用户输入复制进审计留存面，
    而可证伪性来自"同一 query + 同一检索版本必须复现同一候选集摘要"，不来自回显。
    """

    query: str
    candidate_count: int
    candidate_digest: str
    empty_reason: str
    retrieval_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("negative evidence requires a non-empty query")
        if not isinstance(self.empty_reason, str) or not self.empty_reason.strip():
            raise ValueError("negative evidence requires a non-empty empty_reason")
        if not isinstance(self.retrieval_version, str) or not self.retrieval_version.strip():
            raise ValueError(
                "negative evidence requires a non-empty retrieval_version "
                "(不知道是哪一版检索的空结果，负证据不可重放)"
            )
        if isinstance(self.candidate_count, bool) or not isinstance(self.candidate_count, int):
            raise TypeError(
                f"candidate_count must be int, got {type(self.candidate_count)!r}"
            )
        if self.candidate_count < 0:
            raise ValueError(f"candidate_count must be >= 0, got {self.candidate_count!r}")
        if not _is_hex64(self.candidate_digest):
            raise ValueError(
                "candidate_digest must be a 64-char lowercase hex string "
                f"(canon.digest output), got {self.candidate_digest!r}"
            )

    @property
    def query_digest(self) -> str:
        """query 的 64-hex 摘要（audit 只落这个，不落原文）。"""
        return canon.digest(DOMAIN_QUERY, self.query)

    def audit_summary(self) -> dict:
        """进 audit 的摘要块（**不含 query 原文、不含候选原文**）。"""
        return {
            "scheme": ASSOCIATION_SCHEME,
            "query_digest": self.query_digest,
            "candidate_count": int(self.candidate_count),
            "candidate_digest": self.candidate_digest,
            "empty_reason": self.empty_reason,
            "retrieval_version": self.retrieval_version,
        }


def _candidate_ids(candidate_ids: Iterable) -> tuple[str, ...]:
    """候选 id 规范化：转 `str`、去重、**排序**（候选集是集合，顺序不参与语义）。"""
    return tuple(sorted({str(c) for c in candidate_ids}))


def make_negative_evidence(
    *,
    query: str,
    empty_reason: str,
    retrieval_version: str,
    candidate_ids: Optional[Sequence] = None,
    candidate_count: Optional[int] = None,
    candidate_digest: Optional[str] = None,
) -> NegativeEvidence:
    """构造负证据（校验 + 候选集摘要的计算单点）。

    规则（不猜，但"空候选集"是**合法**的负证据——它正是 `no_candidates` 的证据）：

      * `candidate_ids` 给 `None`（未提供）且 `candidate_digest` 也没给 → `ValueError`
        （既没有候选集也没有摘要 = 不可证伪）；
      * `candidate_ids=()`（**显式空集**）→ 摘要 = `canon.digest(DOMAIN_CANDIDATES)`（空集摘要），
        `candidate_count` 缺省 = 0；这代表"检索一条都没返回"；
      * 给 `candidate_ids` 不给 `candidate_digest` → 摘要 =
        `canon.digest(DOMAIN_CANDIDATES, *排序去重后的 id)`；`candidate_count` 缺省 = 去重后条数，
        给了且**与去重后条数不一致** → `ValueError`；
      * 给 `candidate_digest` 不给 `candidate_ids` → `candidate_count` 必须显式给（否则不知道有多少条）。
    """
    if candidate_digest is None:
        if candidate_ids is None:
            raise ValueError(
                "make_negative_evidence needs candidate_ids or candidate_digest: "
                "a gap report with neither the candidate set nor its digest "
                "is not falsifiable"
            )
        ids = _candidate_ids(candidate_ids)
        digest = canon.digest(DOMAIN_CANDIDATES, *ids)  # 空集也合法（digest of no parts）
        count = len(ids) if candidate_count is None else candidate_count
        if int(count) != len(ids):
            raise ValueError(
                f"candidate_count={count!r} does not match the number of distinct "
                f"candidate ids ({len(ids)}); refusing to guess"
            )
    else:
        ids = () if candidate_ids is None else _candidate_ids(candidate_ids)
        if candidate_count is None:
            if candidate_ids is None:
                raise ValueError(
                    "candidate_digest given without candidate_ids requires an explicit "
                    "candidate_count"
                )
            count = len(ids)
        else:
            count = candidate_count
        digest = candidate_digest
    return NegativeEvidence(
        query=query,
        candidate_count=count,
        candidate_digest=digest,
        empty_reason=empty_reason,
        retrieval_version=retrieval_version,
    )


# --------------------------------------------------------------------------- #
# 第 4 条：经验适用范围 + 注册表 + 降级
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Scope:
    """适用范围：**声明式键值约束**（确定性匹配，不做语义推断）。

    `matches(context)`：`domain` 相等 **且** 每条 constraint 在 context 里取到**相等**的值；
    context 缺该属性 ⇒ 不匹配（fail-closed：没有证据说明它成立，就不算在范围内）。
    """

    domain: str = "general"
    constraints: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not _is_plain_key(self.domain):
            raise ValueError(f"scope domain must be a non-empty plain str, got {self.domain!r}")
        seen: set[str] = set()
        pairs = []
        for pair in self.constraints:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(f"scope constraint must be a (key, value) tuple, got {pair!r}")
            key, value = pair
            if not _is_plain_key(key):
                raise ValueError(f"scope constraint key invalid: {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"scope constraint value must be str, got {type(value)!r}")
            if key in seen:
                raise ValueError(f"duplicate scope constraint key {key!r}")
            seen.add(key)
            pairs.append((key, value))
        object.__setattr__(self, "constraints", tuple(sorted(pairs)))

    def matches(self, context) -> bool:
        """`context` 可为 `Scope` / `Mapping[str, str]` / `None`（= 没有上下文）。"""
        if context is None:
            other_domain, ctx = "general", {}
        elif isinstance(context, Scope):
            other_domain, ctx = context.domain, dict(context.constraints)
        elif isinstance(context, Mapping):
            other_domain = str(context.get("domain", "general"))
            ctx = {str(k): str(v) for k, v in context.items() if k != "domain"}
        else:
            raise TypeError(
                f"scope context must be Scope, Mapping or None, got {type(context)!r}"
            )
        if other_domain != self.domain:
            return False
        return all(ctx.get(key) == value for key, value in self.constraints)

    def as_dict(self) -> dict:
        return {"domain": self.domain, "constraints": dict(self.constraints)}


@dataclass(frozen=True)
class ExperienceEntry:
    """一条经验联想（+ 它的校准统计与适用范围）。

    **不得编数字**：`is_measured` = `hits`/`n` 齐全 **且** `calibration_set` 非空。
    缺任一项 ⇒ `precision` / `wilson_ci` 为 `None`、`is_measured=False`；`emit` 侧对此
    只说"无记忆依据"，绝不把未校准的样本量当置信度展示。
    """

    key: str
    scope: Scope = Scope()
    calibration_set: str = ""
    hits: Optional[int] = None
    n: Optional[int] = None

    def __post_init__(self) -> None:
        if not _is_plain_key(self.key):
            raise ValueError(
                f"experience key must be a non-empty plain str, got {self.key!r}"
            )
        if not isinstance(self.scope, Scope):
            raise TypeError(f"scope must be Scope, got {type(self.scope)!r}")
        if not isinstance(self.calibration_set, str):
            raise TypeError("calibration_set must be str")
        if (self.hits is None) != (self.n is None):
            raise ValueError(
                "hits and n must be given together (or both omitted = unmeasured); "
                f"got hits={self.hits!r}, n={self.n!r}"
            )
        if self.hits is not None:
            for name, value in (("hits", self.hits), ("n", self.n)):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{name} must be int, got {type(value)!r}")
            if self.n < 1:
                raise ValueError(f"n must be >= 1, got {self.n!r}")
            if not 0 <= self.hits <= self.n:
                raise ValueError(f"hits must satisfy 0 <= hits <= n, got {self.hits}/{self.n}")

    @property
    def is_measured(self) -> bool:
        """有样本量 **且** 有校准集说明才算"已校准"。"""
        return self.hits is not None and self.n is not None and bool(self.calibration_set.strip())

    @property
    def precision(self) -> Optional[float]:
        """校准后 precision（= hits / n）；`unmeasured` 时 `None`。"""
        if not self.is_measured:
            return None
        return self.hits / self.n

    @property
    def wilson_ci(self) -> Optional[tuple[float, float]]:
        """Wilson 95% CI（复用 `audit.wilson_ci`，不另写一套）；`unmeasured` 时 `None`。"""
        if not self.is_measured:
            return None
        return wilson_ci(self.hits, self.n)

    @property
    def unmeasured_reason(self) -> Optional[str]:
        """为什么不可引用：`None`（已校准）/ `missing_calibration_set` / `no_calibration`。"""
        if self.is_measured:
            return None
        if self.hits is not None and self.n is not None:
            return "missing_calibration_set"
        return "no_calibration"

    def audit_fields(self, *, applied: bool) -> dict:
        """audit 里的 `experience` 块（`applied=False` 时数字照实给出，但标不适用）。"""
        ci = self.wilson_ci
        return {
            "key": self.key,
            "applied": bool(applied),
            "precision": self.precision,
            "n": self.n,
            "wilson_ci": [ci[0], ci[1]] if ci is not None else None,
            "calibration_set": self.calibration_set or None,
            "scope": self.scope.as_dict(),
            "unmeasured": not self.is_measured,
            "unmeasured_reason": self.unmeasured_reason,
        }


@dataclass(frozen=True)
class Expansion:
    """`ExperienceRegistry.expand()` 的结果（只读、可判定）。"""

    entry: Optional[ExperienceEntry]
    degrade_to_model_knowledge: bool
    reason: str
    ref: Optional[Ref] = None


@dataclass(frozen=True)
class ExperienceRegistry:
    """append-only 的经验注册表（**不可变**：`append()` 返回新实例，不修改旧实例）。

    重复 `key` → `ValueError`（查找必须唯一，不猜"哪一条是真的"）。
    """

    entries: tuple[ExperienceEntry, ...] = ()

    def __post_init__(self) -> None:
        keys: set[str] = set()
        for entry in self.entries:
            if not isinstance(entry, ExperienceEntry):
                raise TypeError(
                    f"entries must be ExperienceEntry, got {type(entry)!r}"
                )
            if entry.key in keys:
                raise ValueError(
                    f"duplicate experience key {entry.key!r}: the registry is append-only "
                    "and lookups must be unambiguous"
                )
            keys.add(entry.key)

    def append(self, entry: ExperienceEntry) -> "ExperienceRegistry":
        if not isinstance(entry, ExperienceEntry):
            raise TypeError(f"entry must be ExperienceEntry, got {type(entry)!r}")
        return ExperienceRegistry(self.entries + (entry,))

    def get(self, key: str) -> Optional[ExperienceEntry]:
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    def extend(self, entries: Iterable[ExperienceEntry]) -> "ExperienceRegistry":
        out = self
        for entry in entries:
            out = out.append(entry)
        return out

    def expand(self, ref, *, scope=None) -> Expansion:
        """把一个 experience 引用展开成"可引用 / 降级"的判定。

        * `ref` 可为 `Ref` 或 `ref:experience/…` 字符串；
        * `RefKind.ANCHOR` → `ValueError`（命名空间违规，不静默降级）；
        * `scope=None` = 没有上下文 ⇒ 只有**无约束**条目算在范围内（fail-closed）；
        * 已测量且在范围内 → `degrade_to_model_knowledge=False`；其余全部降级并给原因。
        """
        parsed = parse_ref(ref) if isinstance(ref, str) else ref
        if parsed is None:
            raise ValueError(f"expand() needs a Ref or a ref:... string, got {ref!r}")
        if not isinstance(parsed, Ref):
            raise TypeError(f"ref must be Ref or str, got {type(parsed)!r}")
        if parsed.kind is not RefKind.EXPERIENCE:
            raise ValueError(
                f"{parsed.text} is an anchor ref: anchor refs belong to the L0 ledger "
                "namespace and are never expanded by the experience registry "
                "(SPEC §4.3 rule 3: associations carry zero anchor refs)"
            )
        entry = self.get(parsed.key)
        if entry is None:
            return Expansion(None, True, "no_entries", parsed)
        if not entry.is_measured:
            return Expansion(entry, True, entry.unmeasured_reason or "unmeasured", parsed)
        if not entry.scope.matches(scope):
            return Expansion(entry, True, "out_of_scope", parsed)
        return Expansion(entry, False, "measured_in_scope", parsed)


# --------------------------------------------------------------------------- #
# 第 3 条：association claim（零 anchor 引用）
# --------------------------------------------------------------------------- #
def zero_anchor_refs(claim) -> None:
    """校验"association 零 anchor 引用"（SPEC §4.3 第 3 条）。

    命中任一 `RefKind.ANCHOR` → `AnchorRefForbidden`（**不是**降级：联想一旦能引用 anchor，
    就等于绕过 L0/L1 执法直接产事实断言）。也接受任何带 `.refs` 的对象。
    """
    refs = tuple(getattr(claim, "refs", ()) or ())
    bad = [r.text for r in refs if isinstance(r, Ref) and r.kind is RefKind.ANCHOR]
    if bad:
        raise AnchorRefForbidden(
            "association claims must carry zero anchor refs (SPEC §4.3 rule 3): "
            f"got {bad}; anchor assertions go through enforce(), not associations"
        )


@dataclass(frozen=True)
class AssociationClaim:
    """一条联想断言：**零 anchor 引用**、可带 experience 引用、有适用范围。

    `refs` / `scope` 接受宽松输入（`ref:…` 字符串、`Mapping`），构造时规范化成
    `tuple[Ref, ...]` / `Scope`；无法严格解析的引用 → `ValueError`（不猜）。
    """

    text: str
    refs: tuple = ()
    scope: Scope = Scope()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"association text must be str, got {type(self.text)!r}")
        refs = []
        for raw in tuple(self.refs or ()):
            ref = parse_ref(raw) if isinstance(raw, str) else raw
            if not isinstance(ref, Ref):
                raise ValueError(
                    f"association ref must be a Ref or a strict ref:... string, got {raw!r}"
                )
            refs.append(ref)
        object.__setattr__(self, "refs", tuple(refs))
        if isinstance(self.scope, Mapping):
            pairs = tuple(
                (str(k), str(v)) for k, v in self.scope.items() if k != "domain"
            )
            object.__setattr__(
                self, "scope",
                Scope(domain=str(self.scope.get("domain", "general")), constraints=pairs),
            )
        if not isinstance(self.scope, Scope):
            raise TypeError(f"scope must be Scope or Mapping, got {type(self.scope)!r}")
        zero_anchor_refs(self)

    @property
    def experience_refs(self) -> tuple[Ref, ...]:
        return tuple(r for r in self.refs if r.kind is RefKind.EXPERIENCE)


@dataclass(frozen=True)
class AssociationExpansion:
    """一次 association 的展开结果（多引用已按声明顺序聚合）。"""

    ref: Optional[Ref]
    entry: Optional[ExperienceEntry]
    degraded: bool
    reason: str


def expand_association(claim: AssociationClaim, registry: Optional[ExperienceRegistry],
                       ) -> AssociationExpansion:
    """按 `refs` **声明顺序**取第一条"已测量且在适用范围内"的条目；否则降级。

    降级原因取**第一条**引用的原因（确定性，不挑"最好看"的那条；参数 `reason` 在同一
    文档里可追溯）。零引用 → 直接 `no_experience_ref`（= SPEC §4 第 7 行：纯模型知识）。
    """
    if not isinstance(claim, AssociationClaim):
        raise TypeError(f"claim must be AssociationClaim, got {type(claim)!r}")
    zero_anchor_refs(claim)
    refs = claim.experience_refs
    if not refs:
        return AssociationExpansion(None, None, True, "no_experience_ref")
    if registry is None:
        raise ValueError(
            "association carries experience refs but no experience_registry was supplied: "
            "expansion is required (experience refs never go through L0/L1 enforcement)"
        )
    if not isinstance(registry, ExperienceRegistry):
        raise TypeError(f"registry must be ExperienceRegistry, got {type(registry)!r}")
    first: Optional[Expansion] = None
    for ref in refs:
        expansion = registry.expand(ref, scope=claim.scope)
        if not expansion.degrade_to_model_knowledge:
            return AssociationExpansion(expansion.ref, expansion.entry, False,
                                        expansion.reason)
        if first is None:
            first = expansion
    assert first is not None  # refs 非空 ⇒ 至少一次 expand
    return AssociationExpansion(first.ref, first.entry, True, first.reason)


# --------------------------------------------------------------------------- #
# 第 5 条：参数知识标签（不得模型自评）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParametricLabel:
    """参数知识的置信度标签：**要么**校准分档 + Wilson CI + 校准集，**要么**无记忆依据。"""

    tier: Optional[str] = None
    precision: Optional[float] = None
    wilson_ci: Optional[tuple] = None
    calibration_set: Optional[str] = None
    n: Optional[int] = None
    measured: bool = False

    def audit_fields(self) -> dict:
        ci = self.wilson_ci
        return {
            "tier": self.tier,
            "precision": self.precision,
            "n": self.n,
            "wilson_ci": [ci[0], ci[1]] if ci is not None else None,
            "calibration_set": self.calibration_set,
            "measured": bool(self.measured),
        }

    def display(self) -> str:
        """用户可见的一句：未校准只标「无记忆依据」（**不标数字**）。"""
        if not self.measured:
            return "无记忆依据"
        lo, hi = self.wilson_ci
        return f"{self.tier}（校准集 n={self.n}，95% CI {lo:.2f}–{hi:.2f}）"


#: 「不标数字」的唯一合法出口（SPEC §4.3 第 5 条）。
NO_MEMORY_BASIS = ParametricLabel()


@dataclass(frozen=True)
class CalibrationRecord:
    """参数知识的校准记录：分档 + 命中数/样本量 + **校准集说明**。

    四个字段缺一不可：只给档位不给样本量与校准集，就不是"校准过"，而是换了个说法的自评。
    """

    tier: str
    hits: int
    n: int
    calibration_set: str

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")
        for name, value in (("hits", self.hits), ("n", self.n)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value)!r}")
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n!r}")
        if not 0 <= self.hits <= self.n:
            raise ValueError(f"hits must satisfy 0 <= hits <= n, got {self.hits}/{self.n}")
        if not isinstance(self.calibration_set, str) or not self.calibration_set.strip():
            raise ValueError("calibration_set must be a non-empty str (校准集说明)")

    @property
    def precision(self) -> float:
        return self.hits / self.n

    @property
    def wilson_ci(self) -> tuple[float, float]:
        return wilson_ci(self.hits, self.n)


def parametric_confidence_label(record: Optional[CalibrationRecord] = None) -> ParametricLabel:
    """参数知识置信度标签：给校准记录 → 分档 + CI；不给 → `NO_MEMORY_BASIS`。

    **模型自评数字/档位一律 `TypeError`**：`float` / `int` / `bool` / `str` 都不是校准记录，
    类型层面就拒绝，不做"看着像 0.87 就收下"的宽松。
    """
    if record is None:
        return NO_MEMORY_BASIS
    if isinstance(record, bool) or isinstance(record, (int, float, str)):
        raise TypeError(
            "parametric confidence must not be a model-reported number/tier: "
            "pass a CalibrationRecord(tier, hits, n, calibration_set) or None "
            f"(got {type(record)!r})"
        )
    if not isinstance(record, CalibrationRecord):
        raise TypeError(
            f"record must be CalibrationRecord or None, got {type(record)!r}"
        )
    return ParametricLabel(
        tier=record.tier,
        precision=record.precision,
        wilson_ci=record.wilson_ci,
        calibration_set=record.calibration_set,
        n=record.n,
        measured=True,
    )


# --------------------------------------------------------------------------- #
# U10（待裁决）：组合断言语域上限 —— opt-in，默认关
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CombinedAssertionPolicy:
    """U10 策略（**待裁决**）：组合断言（骨架深度 > 1）语域上限压到"保留"。

    与 `RegisterPolicy` / `SnapshotPolicy` 同风格：frozen dataclass + 版本号 + **默认关闭**。
    默认 `enabled=False` ⇒ `emit_answer` 的输出与 §4.3 之前逐字节一致。
    """

    version: str = U10_POLICY_VERSION
    enabled: bool = False

    @classmethod
    def v1(cls, **overrides) -> "CombinedAssertionPolicy":
        opts = dict(enabled=True)
        opts.update(overrides)
        return cls(**opts)


def combined_assertion_cap(skeleton_depth, *, enabled: bool = False) -> Optional[str]:
    """U10 语域上限原因串（`None` = 不压）。

    * `enabled=False`（默认）→ 恒 `None`（零变化）；
    * `skeleton_depth > 1` → `combined_assertion_depth_gt1`；
    * `skeleton_depth` 为 `0`/`1` → `None`（单段摘录，不是组合断言）；
    * `skeleton_depth is None`（调用方未声明）→ `skeleton_depth_undeclared`：
      **保守压制**（fail-closed）。开启规则却不给深度，就没有证据说明它是摘录，
      而"压到保留"只降不升，代价是克制、不是撒谎。
    """
    if not enabled:
        return None
    if skeleton_depth is None:
        return "skeleton_depth_undeclared"
    if isinstance(skeleton_depth, bool) or not isinstance(skeleton_depth, int):
        raise TypeError(
            f"skeleton_depth must be None or int, got {type(skeleton_depth)!r}"
        )
    if skeleton_depth < 0:
        raise ValueError(f"skeleton_depth must be >= 0, got {skeleton_depth!r}")
    return "combined_assertion_depth_gt1" if skeleton_depth > 1 else None

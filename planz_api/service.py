# SPDX-License-Identifier: Apache-2.0
"""Plan Z 产品面 service 层（internal-task）：确定性检索 + 门控回答 + forget 级联 + 状态。

边界（必须一起读）
──────────────────
* **不改 core**：本包只调用 `memory_kernel` 的公开 API（`AnchorLedger` / `emit_answer` /
  `enforce` / `EngineCache` / `ScenarioContext` / `SkeletonPolicy`）。core 不 import 本包。
* **门控是唯一回答路径**：`answer()` 必须走 `emit_answer()`（A/B/C/D 重写 + audit），
  绝不把未门控文本直接返回给调用方。
* **修复链（SPEC §3.4，默认启用）**：首轮门控出现硬失败（`state="rejected"` 且 cause 可核验）时，
  先走 `memory_kernel.repair.run_repair()`（重生成 → 收窄 → 每个候选重走完整 `enforce()`），
  只有修复也失败才进入终态渲染；**禁止静默删句**。core 的 `RepairPolicy.enabled` 默认仍为
  `False`（core 纪律），本层显式 `RepairPolicy.v1()`（`ApiConfig.repair_enabled` 默认 `True`，
  可用 env `PLANZ_API_REPAIR_ENABLED=0` 或 `repair_policy=RepairPolicy()` 关闭）。
  修复只改 segments，最终 `text`/`audit` 仍由本层 `emit_answer()`（同 policy/context/resolver/cache）
  重新产出；`repair_attempts`/`tokens_spent`/`narrowed_from` 进响应 `repair` 审计块（不新建存储）。
* **检索是 demo 基线**：默认 `LexicalSearcher` 是词面重合排序（确定性、无模型），
  只用于把"证据 + 引用 + 状态"端到端跑通；**不是**生产检索（生产检索有独立评测线，
  见 `docs/internal-doc-RETRIEVAL.md`）。可通过 `searcher=` 注入真实检索器。
* **forget 是"访问层遗忘 + 槽级联"**：L0 账本是只追加结构（公理 1），本层**不做 L0 物理删除**；
  它做三件事：① 调注入的槽存储 `forget(l0_id)` 级联失效/销毁槽（crypto-shred 在槽层）；
  ② 在只追加 tombstone 日志里记"已遗忘"（只记 id/时点/原因/计数，零内容）；
  ③ 访问层拒绝把已遗忘 L0 当证据（检索排除、回答返回 `state="blocked"`）。
  物理删除权是独立未决路径（SPEC §2.5.3 / U14），不在本批。
* 无鉴权先内网：token 校验是 server 层开关（`ApiConfig.token`，默认 None = 不校验）。
* **读取审计（A 模式留痕，`docs/MEMORY-FORGET-CONTRACT.md` §6）**：每次**真正读盘**
  （service 启动时账本已加载的一次 + `RefreshingLedger` 每次真的读入新字节）向
  `<state_dir>/ledger_audit.jsonl` 追加一行审计（谁/何时/读了哪些 seq/多少字节）。
  审计是**独立文件**（不写进 `ledger.jsonl`，不进检索）；写入失败只 `warning`，
  **绝不影响**账本读取。`reason` 由调用场景决定（`service_start` / `search` / `answer` /
  `forget`；未知 → `unspecified`）；调用方可传 `correlation_id` 便于跨日志关联。
* **WP17 能力接线（internal-task，2026-11-16）**：把已实现、此前"未通电"的六项能力接到
  生产 answer 路径——确定性审计抽样、N5 发射锁定快照（+ append-only L2 JSONL sink）、
  U2 未锚定窗口、§4.3 负证据/联想/经验注册表、U10 组合断言语域上限。**全部默认关闭**：
  默认配置下 `answer()` 的 text/audit/summary 与接线前逐字节一致
  （`tests/test_pipeline_integration.py`）。开关/默认值/失败语义/回滚见
  `docs/PRODUCT-SURFACE.md` §9；本层**唯一新增 I/O** 是 `L2SnapshotSink`（回答路径 append-only 写盘）
  与构造期读入的经验注册表 JSONL。
* **internal-task（2026-11-16，用户批准的行为变更）**：① 未知锚点在 resolver 处由
  `RecordVerificationError` 改为 `EvidenceUnavailable("missing")` → 走 D-PZ-3 的 degrade
  （`ApiConfig.resolver_missing`，默认 `"degrade"`；`"strict"` 保留旧错误路径）；
  ② HTTP answer 请求新增**可选**字段 `retrieval_trace`（契约 §9.3），服务层用
  `make_negative_evidence()` 归一化为 `NegativeEvidence` 送进门控，审计在 `memory_gap`
  上落 `gap_evidence`（只落摘要，不回显 query 原文）。两者都只在显式请求/显式配置时生效：
  旧请求（无 `retrieval_trace`）的输出与旧配置（未设 env）的行为，除"未知锚点错误→降级"
  这一条已批准的变更外，保持不变。
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from memory_kernel import (
    AnchorLedger,
    AnchorWindowState,
    AssociationClaim,
    CombinedAssertionPolicy,
    EngineCache,
    EvidenceUnavailable,
    ExperienceEntry,
    ExperienceRegistry,
    NegativeEvidence,
    RecordVerificationError,
    SamplingConfig,
    ScenarioContext,
    SkeletonPolicy,
    SnapshotPolicy,
    content_tokens,
)
# 「可能已被更正」映射复用 core 已校准的确定性判据（不新写启发式）：
# `superseded_map_for_episode` 与 `detect_superseded_anchors` 是同一套规则。
from memory_kernel.context_filter import superseded_map_for_episode
# 经验注册表的 `Scope`（适用范围）与 `memory_kernel.Scope`（principal 作用域）不是同一个类：
# 必须从 associations 取，避免静默传错类型（`ExperienceEntry` 会 TypeError）。
from memory_kernel.associations import Scope as ExperienceScope
from memory_kernel.associations import make_negative_evidence
from memory_kernel.emit import emit_answer
from memory_kernel.repair import (
    RepairPolicy,
    RepairRequest,
    RepairResponse,
    decide_repair,
    run_repair,
)
from .audit import LedgerAudit
from .audit import UNSPECIFIED as AUDIT_UNSPECIFIED
from .ledger_view import LedgerRefreshError
from .view import VIEW_STATE_CANONICAL, FactView

__all__ = [
    "API_CONTRACT_VERSION",
    "COMBINED_ASSERTION_ENABLED_ENV",
    "EXPERIENCE_REGISTRY_PATH_ENV",
    "FORGOTTEN_TEXT",
    "GAP_DEGRADE_REASONS",
    "GAP_REJECTED_CAUSES",
    "L2SnapshotSink",
    "L2_SINK_PATH_ENV",
    "NEGATIVE_EVIDENCE_ENABLED_ENV",
    "REPAIR_ENABLED_ENV",
    "RESOLVER_MISSING_DEFAULT",
    "RESOLVER_MISSING_ENV",
    "RESOLVER_MISSING_MODES",
    "SEARCHER_MODE_DEFAULT",
    "SEARCHER_MODE_ENV",
    "SEARCHER_MODES",
    "SUPERSEDE_HINT_ENV",
    "SUPERSEDED_HINT_FIELD",
    "SUPERSEDED_HINT_REASON",
    "DEMO_SEARCHER_NOTE",
    "RETRIEVAL_TRACE_KEYS",
    "FACT_VIEW_ENV",
    "FACT_VIEW_DECISIONS_ENV",
    "FactView",
    "SAMPLING_ENABLED_ENV",
    "SNAPSHOT_ENABLED_ENV",
    "TRACE_CONTRACT_VERSION",
    "TRACE_UNSPECIFIED",
    "ApiConfig",
    "ApiError",
    "EngineCacheLike",
    "ForgetRegistry",
    "L0NotFound",
    "LexicalSearcher",
    "MemoryService",
    "NullSlotStore",
    "PolicyPresets",
    "SlotStoreLike",
    "SupersedeHintIndex",
    "build_policy",
    "normalize_retrieval_trace",
]

API_CONTRACT_VERSION = "planz-api-v0.1"

logger = logging.getLogger("planz_api.service")

#: 修复链开关的 env 名（SPEC §3.4；默认开，`0/false/no/off` 关，非法值 fail-closed）
REPAIR_ENABLED_ENV = "PLANZ_API_REPAIR_ENABLED"
#: WP17（internal-task）六项能力的 env 名；**全部默认关**，非法值 fail-closed（ValueError → 退出码 2）
SAMPLING_ENABLED_ENV = "PLANZ_API_SAMPLING_ENABLED"
SNAPSHOT_ENABLED_ENV = "PLANZ_API_SNAPSHOT_ENABLED"
L2_SINK_PATH_ENV = "PLANZ_API_L2_SINK_PATH"
NEGATIVE_EVIDENCE_ENABLED_ENV = "PLANZ_API_NEGATIVE_EVIDENCE_ENABLED"
EXPERIENCE_REGISTRY_PATH_ENV = "PLANZ_API_EXPERIENCE_REGISTRY_PATH"
COMBINED_ASSERTION_ENABLED_ENV = "PLANZ_API_COMBINED_ASSERTION_ENABLED"
#: internal-task：检索器选型（`bm25` = 生产 bigram BM25，`demo` = 词面重合基线，`hybrid` = 生产 hybrid）
#: **默认 bm25**：`demo` 只保留作对照（响应 `note` 自证 demo，不冒充生产）。
SEARCHER_MODE_ENV = "PLANZ_API_SEARCHER"
SEARCHER_MODES: tuple[str, ...] = ("bm25", "demo", "hybrid")
SEARCHER_MODE_DEFAULT = "bm25"
#: demo 词面检索基线的自证文案（响应 `note`；生产模式必须为空或换成生产说明）
DEMO_SEARCHER_NOTE = "demo 词面检索基线；生产检索须注入已校准实现"
#: internal-task：未知锚点解析模式（`degrade` = 门控降级，`strict` = 旧错误路径）；非法值 fail-closed
RESOLVER_MISSING_ENV = "PLANZ_API_RESOLVER_MISSING"
RESOLVER_MISSING_MODES: tuple[str, ...] = ("degrade", "strict")
#: **默认 = 新行为**（degrade，用户已批准的行为变更）：未知锚点不再 500，而是 degraded + 可审计原因
RESOLVER_MISSING_DEFAULT = "degrade"
#: 「可能已被更正」提示开关（**默认关**，`0/false/no/off` 关；非法值 fail-closed）。
#: 只给 `search()` 的**命中结果**追加一个 `superseded_hint` 字段；不改 `state`、
#: 不改 `answer_cited` 的核验语义、不构成任何时效保证（口径见 `docs/ALGO-CEILING.md` §10）。
SUPERSEDE_HINT_ENV = "PLANZ_SUPERSEDE_HINT"
#: 开关打开时 `results[i]` 追加的字段名（对象形态；`state` 字段仍然不变）
SUPERSEDED_HINT_FIELD = "superseded_hint"
#: `superseded_hint.reason` 的固定短标签（封闭词表只有这一个值：只是提示，不做语义判定）
SUPERSEDED_HINT_REASON = "later_user_correction"
#: 事实视图层（V）开关（**默认关**，`0/false/no/off` 关；非法值 fail-closed）。
#: 打开时 `search()` 隐藏已被取代的记录（并按同样的回填规则补满 top_k），
#: 每条结果带 `view.state`，响应顶层多一个 `view` 块；
#: **`answer_cited` 语义完全不变**——被取代的记录照样可被逐字引用核验。
FACT_VIEW_ENV = "PLANZ_FACT_VIEW"
#: 视图的输入：`planz_dedup.DecisionLog` 的 append-only JSONL 路径（只读）。
FACT_VIEW_DECISIONS_ENV = "PLANZ_FACT_VIEW_DECISIONS"
_TRUE_WORDS: tuple[str, ...] = ("1", "true", "yes", "on")
_FALSE_WORDS: tuple[str, ...] = ("0", "false", "no", "off")

#: internal-task：请求层 `retrieval_trace` 契约版本（`docs/PRODUCT-SURFACE.md` §9.3）
TRACE_CONTRACT_VERSION = "v1"
#: 请求字段白名单：**未知字段一律 400**（拼写错误静默忽略 = 埋一个不可证伪的空）；
#: 顺序即文档表序。
RETRIEVAL_TRACE_KEYS: tuple[str, ...] = ("query", "candidate_count", "candidate_digest",
                                         "empty_reason", "retrieval_version")
#: 调用方未声明时写进审计的**显式哨兵**：不是推断出来的值，也不冒充真实检索版本。
TRACE_UNSPECIFIED = "unspecified"
_TRACE_QUERY_MAX = 1024
_TRACE_EMPTY_REASON_MAX = 128
_TRACE_VERSION_MAX = 64
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

#: 产品层的 `memory_gap` 判定（§4.3 第 2 条：gap 必须携带负证据，否则不可证伪）。
#: core 的 `emit_answer()` 只在 `rejected_cause="search_empty"`（无 resolver 的路径）落
#: `gap_evidence`；API 路径**始终**注入 resolver，未知锚点是
#: `degraded` + `degrade_reason="evidence_missing"`——同样是"记忆里没有这条证据"，
#: 所以产品层把这两种状态都当 gap（`_attach_gap_evidence`）。
#: **不含** `evidence_destroyed`（删除权已销毁 ≠ 检索缺失）、`invalid_anchor`
#: （生成器/校验故障，不是记忆缺失——把故障伪装成记忆缺失会污染负证据）。
GAP_DEGRADE_REASONS: tuple[str, ...] = ("evidence_missing",)
GAP_REJECTED_CAUSES: tuple[str, ...] = ("search_empty",)

#: 已遗忘证据的不可用提示（回答层拒绝；不是"未找到"，是"已按删除请求销毁"）
FORGOTTEN_TEXT = "这段记忆已按删除请求销毁，无法作为依据。"

#: 允许的回答策略预设（名字 → 工厂）；`default` = v2 默认（无 v4 能力层）
PolicyPresets: dict[str, Callable[[], SkeletonPolicy]] = {
    "default": SkeletonPolicy,
    "v2": SkeletonPolicy,
    "v3": SkeletonPolicy.v3,
    "v3_c3": SkeletonPolicy.v3_c3,
    "v4": SkeletonPolicy.v4,
}

#: 允许的 claim_mode（与 core 一致；本层不推断）
_ALLOWED_CLAIM_MODES = ("unspecified", "current_basis", "historical_recall")
#: 允许的 context 字段（多余字段 400，不静默忽略）
_ALLOWED_CONTEXT_KEYS = ("context_session_id", "context_time", "asserted_scope",
                         "record_times", "claim_mode")
_ALLOWED_SEGMENT_TYPES = ("claim", "narrative")

#: 检索回填上限（见 `MemoryService.search`）：首轮之外最多再追加这么多轮检索。
#: 为什么必须有：top-k 里的候选若几乎全是已遗忘记录，"凑满 k 条有效结果"会让请求量
#: 一轮轮放大。正常情况是 0 轮（无遗忘）或 1 轮（少量遗忘），这个上限只兜住病态分布。
#: 每轮请求量最多翻倍且不超过账本记录总数，所以轮数 × 请求量都是有限的。
_SEARCH_BACKFILL_MAX_ROUNDS = 8


class ApiError(Exception):
    """带 HTTP 语义的错误（server 层翻译成 JSON 错误体）。"""

    def __init__(self, status: int, error_type: str, message: str = "") -> None:
        super().__init__(f"{error_type}: {message}" if message else error_type)
        self.status = int(status)
        self.error_type = error_type
        self.message = message


class L0NotFound(ApiError):
    def __init__(self, l0_id: str) -> None:
        super().__init__(404, "l0_not_found", f"L0 record {l0_id!r} not found")


def build_policy(name: str) -> SkeletonPolicy:
    if not isinstance(name, str) or name not in PolicyPresets:
        raise ApiError(400, "invalid_policy",
                       f"policy must be one of {sorted(PolicyPresets)}, got {name!r}")
    return PolicyPresets[name]()


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    """布尔 env：空 = 默认；只认封闭词表，**非法值直接报错**（不静默取默认）。"""
    raw = (env.get(key) or "").strip().lower()
    if not raw:
        return bool(default)
    if raw in _TRUE_WORDS:
        return True
    if raw in _FALSE_WORDS:
        return False
    raise ValueError(
        f"{key} must be one of {list(_TRUE_WORDS + _FALSE_WORDS)} (empty = default), got {raw!r}"
    )


def _env_choice(env: Mapping[str, str], key: str, default: str,
                allowed: tuple[str, ...]) -> str:
    """封闭词表 env（非布尔）：空 = 默认；只认 `allowed`，**非法值直接报错**。

    大小写不敏感（`DEGRADE` 等价于 `degrade`）；不做前缀匹配、不猜意图。
    """
    raw = (env.get(key) or "").strip().lower()
    if not raw:
        return str(default)
    if raw not in allowed:
        raise ValueError(f"{key} must be one of {list(allowed)} (empty = default), got {raw!r}")
    return raw


@dataclass(frozen=True)
class ApiConfig:
    """产品面配置（服务端 + CLI 共用；全部有默认值，env 可覆盖）。

    WP17（internal-task）新增的六项能力开关**全部默认关闭**，且默认值下的 `answer()` 输出与
    接线前逐字节一致（`tests/test_pipeline_integration.py` 的 golden 对照）。
    `anchor_state` 无 env（无法用字符串表达一个窗口状态对象），只能代码注入。
    """

    contract_version: str = API_CONTRACT_VERSION
    state_dir: str = "data/planz-api"
    token: Optional[str] = None          # None = 不校验（内网）；设置后 /v1/* 需要 Bearer
    max_body_bytes: int = 1_048_576      # 1 MiB
    default_top_k: int = 5
    max_top_k: int = 20
    # SPEC §3.4 修复链：API 层默认**开**（生产能力）；core 的 RepairPolicy 默认仍 False。
    repair_enabled: bool = True
    # ---- WP17（internal-task）：六项能力的配置位（全部默认关 / 不改变旧行为） ------------- #
    #: 确定性审计抽样（internal-task）：只改 coverage 元数据，不改判定/文本。
    sampling_enabled: bool = False
    #: `None` + `sampling_enabled=True` → 用 core 的默认 `SamplingConfig()`（5–10% 对照组带内）。
    sampling_config: Optional[SamplingConfig] = None
    #: N5 发射锁定快照（SPEC §3.3）：需要同时给 `l2_sink_path`，否则构造期失败（不造空壳能力）。
    snapshot_enabled: bool = False
    #: append-only JSONL L2 sink 路径（一行一个 `LockedSnapshot.as_dict()`）。
    l2_sink_path: Optional[str] = None
    #: U2 未锚定窗口（SPEC §2.3）：状态是不可变值，对账推进后由调用方换新对象。
    anchor_state: Optional[AnchorWindowState] = None
    #: §4.3 负证据：**默认关**——上游尚未提供 retrieval trace，请求层契约未定（见文档 §9）。
    negative_evidence_enabled: bool = False
    #: §4.3 经验注册表（JSONL，构造期读入；格式非法 → 构造期失败，不静默跳过）。
    experience_registry_path: Optional[str] = None
    #: U10 组合断言语域上限（**待裁决**）：默认关；开启时未声明 depth 按 fail-closed 压制。
    combined_assertion_enabled: bool = False
    # ---- internal-task：未知锚点解析模式（**默认 degrade = 新行为**，用户已批准的行为变更） --- #
    #: `degrade`：未知锚点 → `EvidenceUnavailable("missing")` → 门控降级（`evidence_missing`）；
    #: `strict`：未知锚点 → `RecordVerificationError`（旧错误路径，HTTP 500）。
    #: 两种模式都**不吞异常**、不静默放过；已遗忘锚点始终是 `destroyed`（删除权语义不变）。
    resolver_missing: str = RESOLVER_MISSING_DEFAULT
    #: internal-task：检索器选型（封闭词表；默认 bm25 = 生产 bigram BM25，不是 demo 基线）
    searcher_mode: str = SEARCHER_MODE_DEFAULT
    #: 「可能已被更正」提示（**默认关**）：打开时 `search()` 命中结果追加 `superseded_hint`；
    #: 关闭时 `search()` payload 与接线前**逐字节一致**（该分支一次都不进）。
    supersede_hint: bool = False
    #: 事实视图层（V，**默认关**）：打开时 `search()` 隐藏已取代记录并标注 `view.state`；
    #: 关闭时 `search()` payload 与接线前**逐字节一致**（该分支一次都不进）。
    fact_view: bool = False
    #: 视图输入：决策事件 JSONL（`planz_dedup.DecisionLog` 产出）；`fact_view=True` 时必填。
    fact_view_decisions: Optional[str] = None

    def __post_init__(self) -> None:
        """只校验 WP17 新字段的类型（旧字段保持原样，避免改变既有构造行为）。"""
        for name in ("sampling_enabled", "snapshot_enabled", "negative_evidence_enabled",
                     "combined_assertion_enabled", "repair_enabled", "supersede_hint",
                     "fact_view"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be bool, got {type(value).__name__}")
        # 启用视图却没给决策日志 = 造一个永远空的视图 → 构造期失败（不静默当无事）
        if self.fact_view and not (isinstance(self.fact_view_decisions, str)
                                   and self.fact_view_decisions.strip()):
            raise ValueError("fact_view requires fact_view_decisions (decision log path)")
        if self.fact_view_decisions is not None and (
                not isinstance(self.fact_view_decisions, str)
                or not self.fact_view_decisions.strip()):
            raise ValueError("fact_view_decisions must be a non-empty str, or None")
        # internal-task：模式是封闭词表，构造期就拒绝（不把这个错推迟到第一个未知锚点）
        if not isinstance(self.resolver_missing, str) or \
                self.resolver_missing not in RESOLVER_MISSING_MODES:
            raise ValueError(
                f"resolver_missing must be one of {list(RESOLVER_MISSING_MODES)}, "
                f"got {self.resolver_missing!r}"
            )
        # internal-task：检索器选型同样是封闭词表，构造期拒绝拼写错误（不猜、不静默退回 demo）
        if not isinstance(self.searcher_mode, str) or self.searcher_mode not in SEARCHER_MODES:
            raise ValueError(
                f"searcher_mode must be one of {list(SEARCHER_MODES)}, "
                f"got {self.searcher_mode!r}"
            )
        if self.sampling_config is not None and not isinstance(self.sampling_config,
                                                               SamplingConfig):
            raise TypeError("sampling_config must be memory_kernel.audit.SamplingConfig, or None")
        if self.anchor_state is not None and not isinstance(self.anchor_state, AnchorWindowState):
            raise TypeError("anchor_state must be memory_kernel.unanchored.AnchorWindowState, "
                            "or None")
        for name in ("l2_sink_path", "experience_registry_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty str, or None")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ApiConfig":
        e = os.environ if env is None else env
        token = (e.get("PLANZ_API_TOKEN") or "").strip() or None
        return cls(
            state_dir=(e.get("PLANZ_API_STATE_DIR") or cls.state_dir),
            token=token,
            max_body_bytes=int(e.get("PLANZ_API_MAX_BODY_BYTES") or cls.max_body_bytes),
            default_top_k=int(e.get("PLANZ_API_TOP_K") or cls.default_top_k),
            max_top_k=int(e.get("PLANZ_API_MAX_TOP_K") or cls.max_top_k),
            repair_enabled=_env_bool(e, REPAIR_ENABLED_ENV, cls.repair_enabled),
            # WP17：全部默认关；非法布尔值 → ValueError（fail-closed，serve 退出码 2）
            sampling_enabled=_env_bool(e, SAMPLING_ENABLED_ENV, False),
            snapshot_enabled=_env_bool(e, SNAPSHOT_ENABLED_ENV, False),
            l2_sink_path=((e.get(L2_SINK_PATH_ENV) or "").strip() or None),
            negative_evidence_enabled=_env_bool(e, NEGATIVE_EVIDENCE_ENABLED_ENV, False),
            experience_registry_path=((e.get(EXPERIENCE_REGISTRY_PATH_ENV) or "").strip() or None),
            combined_assertion_enabled=_env_bool(e, COMBINED_ASSERTION_ENABLED_ENV, False),
            # internal-task：未知锚点模式（默认 degrade）；非法值 → ValueError（serve 退出码 2）
            resolver_missing=_env_choice(e, RESOLVER_MISSING_ENV, RESOLVER_MISSING_DEFAULT,
                                         RESOLVER_MISSING_MODES),
            # internal-task：检索器选型（默认 bm25 = 生产 bigram BM25）；非法值 → 退出码 2
            searcher_mode=_env_choice(e, SEARCHER_MODE_ENV, SEARCHER_MODE_DEFAULT,
                                      SEARCHER_MODES),
            # 「可能已被更正」提示：**默认关**；非法布尔值 → ValueError（fail-closed，退出码 2）
            supersede_hint=_env_bool(e, SUPERSEDE_HINT_ENV, False),
            # 事实视图层：**默认关**；开关与决策日志必须同时给出（构造期校验）
            fact_view=_env_bool(e, FACT_VIEW_ENV, False),
            fact_view_decisions=((e.get(FACT_VIEW_DECISIONS_ENV) or "").strip() or None),
        )


# --------------------------------------------------------------------------- #
# forget 级联：只追加 tombstone（零内容）
# --------------------------------------------------------------------------- #
class ForgetRegistry:
    """`l0_id -> 已遗忘` 的只追加 tombstone 日志（JSONL，**不含任何内容**）。

    * 只追加：每次 forget 追加一行；重复 forget 幂等（已存在则不再追加）；
    * 只记 id/时点/原因/槽计数：用于回答层/检索层拒绝已遗忘证据与审计；
    * 可注入文件路径（`state_dir/forgotten.jsonl`），进程内加锁。
    """

    FILENAME = "forgotten.jsonl"

    def __init__(self, path: os.PathLike | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._forgotten: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                l0_id = str(obj.get("l0_id") or "")
                if l0_id:
                    self._forgotten[l0_id] = obj

    @property
    def path(self) -> Path:
        return self._path

    def is_forgotten(self, l0_id: str) -> bool:
        with self._lock:
            return l0_id in self._forgotten

    def record(self, l0_id: str, *, emitted_at: str, reason: str,
               slot_receipt: Optional[Mapping[str, Any]] = None) -> dict:
        with self._lock:
            if l0_id in self._forgotten:
                return dict(self._forgotten[l0_id])
            entry = {
                "l0_id": l0_id,
                "emitted_at": emitted_at,
                "reason": reason,
                "slot_ids": list((slot_receipt or {}).get("slot_ids") or []),
                "invalidated": len((slot_receipt or {}).get("invalidated") or []),
                "shredded": len((slot_receipt or {}).get("shredded") or []),
            }
            line = json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            self._forgotten[l0_id] = entry
            return dict(entry)

    def forgotten_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._forgotten))

    def count(self) -> int:
        with self._lock:
            return len(self._forgotten)

    def resolver(self, anchor_id: str, *, missing: str = RESOLVER_MISSING_DEFAULT):
        """证据解析器（`enforce(resolver=...)` 契约）：已遗忘 → `EvidenceUnavailable('destroyed')`。

        注意：L0 只追加，已遗忘记录仍在账本里；本层的"遗忘"是访问层拒绝 + 槽级联销毁。
        该 resolver 用于**账本里已不可达**的锚点（未来 L0 物理删除路径接上时，
        遗忘记录会落在这里 → 门控 degrade `evidence_destroyed`，不静默放过）。

        `missing`（internal-task，未知锚点的解析模式，默认取 `RESOLVER_MISSING_DEFAULT`）：

        * `"degrade"`（默认，新行为）：`EvidenceUnavailable("missing")` → 门控按 D-PZ-3 降级
          （audit `degrade_reason="evidence_missing"`），请求不再 500；
        * `"strict"`（旧行为）：`RecordVerificationError(anchor_id, "not found")` → 错误路径。

        两种模式都**不吞异常、不静默放过**（一个降级可审计、一个直接失败，都有痕迹）；
        非法模式值 → `ValueError`（不猜）。
        """
        if missing not in RESOLVER_MISSING_MODES:
            raise ValueError(
                f"missing must be one of {list(RESOLVER_MISSING_MODES)}, got {missing!r}"
            )
        if self.is_forgotten(anchor_id):
            raise EvidenceUnavailable("destroyed", f"L0 record {anchor_id!r} was forgotten")
        if missing == "strict":
            raise RecordVerificationError(anchor_id, "not found")
        raise EvidenceUnavailable("missing", f"L0 record {anchor_id!r} not found")



# --------------------------------------------------------------------------- #
# 槽存储 / 缓存 / 检索：全部可注入（默认实现是显式降级，不冒充能力）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SlotStoreSummary:
    configured: bool
    total: int = 0
    verified: int = 0
    proposed: int = 0
    rejected: int = 0
    invalidated: int = 0
    unknown: int = 0
    forgotten_l0: int = 0
    error: Optional[str] = None

    def as_dict(self) -> dict:
        coverage = None
        if self.total > 0:
            coverage = round(self.verified / self.total, 4)
        return {
            "configured": self.configured,
            "total": self.total,
            "verified": self.verified,
            "proposed": self.proposed,
            "rejected": self.rejected,
            "invalidated": self.invalidated,
            "unknown": self.unknown,
            "forgotten_l0": self.forgotten_l0,
            # 覆盖率定义写死：verified 槽 / 全部槽（分母为 0 时 None = 不可判，不是 0）
            "coverage": {"metric": "verified_slots / total_slots", "verified_ratio": coverage},
            "error": self.error,
        }


class NullSlotStore:
    """未配置槽存储时的显式空实现（`configured=False`，不是静默成功）。"""

    configured = False

    def slot_ids(self) -> tuple[str, ...]:
        return ()

    def state(self, slot_id: str) -> dict:  # pragma: no cover - 空实现
        return {"slot_id": slot_id, "status": "none"}

    def is_forgotten(self, l0_id: str) -> bool:
        return False

    def forget(self, l0_id: str, *, emitted_at: str, reason: str = "forget") -> dict:
        return {"l0_id": l0_id, "slot_ids": [], "invalidated": [], "shredded": [],
                "already_forgotten": False}


class SlotStoreLike:
    """槽存储的鸭子类型契约（生产注入 `planz_slotstore.SlotStore`）。

    只需要 4 个方法：`slot_ids()` / `state(slot_id)` / `is_forgotten(l0_id)` /
    `forget(l0_id, emitted_at=..., reason=...) -> 带 slot_ids/invalidated/shredded/
    already_forgotten 的对象或 mapping`。
    """

    configured = True


EngineCacheLike = EngineCache


class LexicalSearcher:
    """demo 基线检索器：词面重合（英文词 + 中文 bigram，`content_tokens(..., zh=True)`）。

    **不是生产检索**：无语义、无向量、无阈值校准；只保证确定性（同输入同输出）。
    生产必须通过 `MemoryService(searcher=...)` 注入已校准的检索器（独立评测线）。
    """

    def __init__(self, ledger: AnchorLedger) -> None:
        self._ledger = ledger

    def __call__(self, query: str, top_k: int) -> list[dict]:
        q_tokens = content_tokens(query or "", zh=True)
        scored: list[tuple[float, str, Any]] = []
        for rec in self._ledger:
            toks = content_tokens(rec.content, zh=True)
            if not q_tokens or not toks:
                continue
            shared = len(q_tokens & toks)
            if shared <= 0:
                continue
            score = shared / len(q_tokens)
            scored.append((score, rec.id, rec))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"anchor": rec.id, "score": round(score, 6), "record": rec}
            for score, _aid, rec in scored[:top_k]
        ]


# --------------------------------------------------------------------------- #
# WP17（internal-task）：L2 快照 sink + 经验注册表加载（本层新增的**唯一**落盘/读盘 I/O）
# --------------------------------------------------------------------------- #
class L2SnapshotSink:
    """append-only JSONL 快照 sink：**一行一个** `LockedSnapshot.as_dict()`。

    契约（`docs/PRODUCT-SURFACE.md` §9）：

    * 只追加：`open("ab")` + 显式 `b"\\n"`（二进制写，Windows 下不会被改成 CRLF）；
    * 不轮转、不改写、不重试、不批量缓冲；每行 `flush()` + `os.fsync()` 后才算写入成功；
    * 父目录不存在 → 构造期创建；创建/写入失败 → **OSError 直接上抛**（`emit_answer` 不吞 sink
      异常 → HTTP 500 `internal_error`），**绝不静默丢快照**；
    * 本类不读时钟：`locked_at` 由调用方给（服务层用进程内单调序号，见 `MemoryService`）。
    """

    def __init__(self, path: os.PathLike | str) -> None:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"l2_sink_path must be str/PathLike, got {type(path).__name__}")
        if not str(path).strip():
            raise ValueError("l2_sink_path must be a non-empty path")
        self._path = Path(path)
        # 父目录不存在则创建（失败 → OSError 上抛：服务起不来，好过静默丢快照）
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._written = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def written(self) -> int:
        """本进程写入的行数（可观测；不扫描文件、不猜已有行数）。"""
        with self._lock:
            return self._written

    def __call__(self, snapshot) -> None:
        self.write(snapshot)

    def write(self, snapshot) -> int:
        """追加一行；返回写入字节数。失败（OSError）上抛，不吞。"""
        as_dict = getattr(snapshot, "as_dict", None)
        if not callable(as_dict):
            raise TypeError(
                "L2 snapshot sink expects emission_lock.LockedSnapshot (needs as_dict()), got "
                f"{type(snapshot).__name__}"
            )
        # 不 sort_keys：`as_dict()` 的键序就是契约 §3.3.2 的表序，落库直接用
        line = json.dumps(as_dict(), ensure_ascii=False) + "\n"
        data = line.encode("utf-8")
        with self._lock:
            with self._path.open("ab") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            self._written += 1
        return len(data)


#: 经验注册表 JSONL 每行允许的键（多余键 → 报错，不静默忽略）
_EXPERIENCE_ENTRY_KEYS = ("key", "scope", "calibration_set", "hits", "n")


def _load_experience_registry(path: Optional[str]) -> Optional[ExperienceRegistry]:
    """从 JSONL 读经验注册表（构造期一次；格式非法 → `ValueError`，**不静默跳过**）。

    一行一个 `ExperienceEntry`：`{"key","scope":{"domain","constraints"},"calibration_set",
    "hits","n"}`。`hits`/`n` 必须成对出现（缺 = `unmeasured`，与 core 同口径）；
    重复 `key` → `ExperienceRegistry` 直接 `ValueError`（查找必须唯一）。
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise ValueError(f"experience registry file not found: {p}")
    entries: list[ExperienceEntry] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid experience registry JSON at {p}:{lineno}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"experience registry line {p}:{lineno} must be a JSON object")
            unknown = set(obj) - set(_EXPERIENCE_ENTRY_KEYS)
            if unknown:
                raise ValueError(
                    f"experience registry line {p}:{lineno} has unknown keys {sorted(unknown)}"
                )
            try:
                scope_raw = obj.get("scope") or {}
                if not isinstance(scope_raw, Mapping):
                    raise TypeError("scope must be an object")
                constraints = scope_raw.get("constraints") or {}
                if not isinstance(constraints, Mapping):
                    raise TypeError("scope.constraints must be an object")
                scope = ExperienceScope(
                    domain=str(scope_raw.get("domain") or "general"),
                    constraints=tuple((str(k), str(v)) for k, v in constraints.items()),
                )
                entries.append(ExperienceEntry(
                    key=obj.get("key"),
                    scope=scope,
                    calibration_set=obj.get("calibration_set") or "",
                    hits=obj.get("hits"),
                    n=obj.get("n"),
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid experience entry at {p}:{lineno}: {exc}"
                ) from exc
    return ExperienceRegistry(tuple(entries))


# --------------------------------------------------------------------------- #
# 「可能已被更正」提示索引（默认关闭；开关 `PLANZ_SUPERSEDE_HINT`）
# --------------------------------------------------------------------------- #
class SupersedeHintIndex:
    """`search()` 结果用的「可能已被更正」索引（**默认关**，只在开关打开时被调用）。

    三个约束（对应任务要求，别把这里当成新判据）：

    1. **判据不重写**：映射完全由 `memory_kernel.context_filter.superseded_map_for_episode`
       给出（与 `detect_superseded_anchors` 同一套确定性规则：同 source+episode、
       `turn_index` 更后、`speaker=="user"`、`zh_corrected`、内容词交集 >=
       `SUPERSEDED_MIN_SHARED_TOKENS`）。本类只做缓存与作用域，不做语义推断。
    2. **不每次请求全库扫**：按账本 `(len, tip_hash)` 版本号判断，账本追加时**只处理新增
       记录**（O(新增)）；只有账本被替换/重写（append-only 合同异常）才全量重建。
       索引按 `(source_id, episode_id)` 分桶（判据本身就是 episode 内判据），更正映射只在
       **本次结果集命中的 episode** 上按需计算；一个 episode 的新记录只让自己那个桶失效，
       其它桶的映射原样保留（惰性失效）。
    3. **只是提示**：返回值只用于给命中结果加 `superseded_hint`；调用方不得据此改
       `state`/判定/核验。

    线程安全：一把锁（service 在 `ThreadingHTTPServer` 下会被并发调用）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_episode: dict[tuple[str, str], list[Any]] = {}
        self._maps: dict[tuple[str, str], dict[str, str]] = {}
        self._records_seen = 0
        self._tip: Optional[str] = None
        self._hints_lookups = 0
        self._records_indexed = 0
        self._episodes_computed = 0
        self._full_rebuilds = 0

    def hints_for(self, ledger: AnchorLedger,
                  episodes: Sequence[tuple[str, str]]) -> dict[str, str]:
        """返回本次结果集 episode 内的 `{被更正 anchor: 更正消息 anchor}`（只算一次）。"""
        requested = set(episodes)
        with self._lock:
            self._sync(ledger)
            self._hints_lookups += 1
            out: dict[str, str] = {}
            for key in requested:
                mapping = self._maps.get(key)
                if mapping is None:
                    mapping = superseded_map_for_episode(self._by_episode.get(key, ()))
                    self._maps[key] = mapping
                    self._episodes_computed += 1
                out.update(mapping)
            return out

    def _sync(self, ledger: AnchorLedger) -> None:
        size = len(ledger)
        tip = ledger.tip_hash
        if size == self._records_seen and tip == self._tip:
            return
        records = ledger.records
        # 追加路径的判定：已索引前缀的最后一个 record_hash 必须还等于缓存的 tip。
        # 不成立 = 账本被替换/重写（不是追加），旧桶不能复用 → 全量重建（不静默沿用旧索引）。
        prefix_ok = (self._records_seen == 0
                     or (size >= self._records_seen
                         and records[self._records_seen - 1].record_hash == self._tip))
        if not prefix_ok:
            self._by_episode.clear()
            self._maps.clear()
            self._records_seen = 0
            self._full_rebuilds += 1
        added = records[self._records_seen:]
        for rec in added:
            key = (rec.source_id, rec.episode_id)
            self._by_episode.setdefault(key, []).append(rec)
            # 新增记录只可能改变**自己 episode** 的映射；别的桶不动（惰性失效）。
            self._maps.pop(key, None)
        self._records_indexed += len(added)
        self._records_seen = size
        self._tip = tip

    def stats(self) -> dict[str, int]:
        """只读计数（性能/测试观测；不含任何记录内容）。"""
        with self._lock:
            return {
                "hints_lookups": self._hints_lookups,
                "records_indexed": self._records_indexed,
                "episodes_computed": self._episodes_computed,
                "full_rebuilds": self._full_rebuilds,
                "episodes_indexed": len(self._by_episode),
                "episode_maps_cached": len(self._maps),
                "records_seen": self._records_seen,
            }


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
class MemoryService:
    """产品面 service：检索 / 门控回答 / forget 级联 / 状态。

    不持网络；所有依赖注入（ledger / searcher / slot_store / engine_cache / registry）。
    """

    def __init__(
        self,
        ledger: AnchorLedger,
        *,
        searcher: Optional[Callable[[str, int], Sequence[Mapping[str, Any]]]] = None,
        searcher_factory: Optional[
            Callable[[AnchorLedger], Callable[[str, int], Sequence[Mapping[str, Any]]]]
        ] = None,
        slot_store: Optional[Any] = None,
        engine_cache: Optional[EngineCache] = None,
        registry: Optional[ForgetRegistry] = None,
        config: Optional[ApiConfig] = None,
        policy: Optional[SkeletonPolicy] = None,
        repair_policy: Optional[RepairPolicy] = None,
        repair_regenerator: Optional[Callable[[RepairRequest], RepairResponse]] = None,
    ) -> None:
        if not isinstance(ledger, AnchorLedger):
            raise TypeError("ledger must be a memory_kernel.AnchorLedger")
        self._ledger = ledger
        #: internal-task：账本刷新后按新快照重建检索器（`bm25`/`hybrid` 走这里；`demo` 为 None）。
        if searcher_factory is not None and not callable(searcher_factory):
            raise TypeError("searcher_factory must be callable, or None")
        self._searcher_factory = searcher_factory
        self._searcher_lock = threading.Lock()
        if searcher is None and searcher_factory is not None:
            # 构造期就把检索器建出来：配置/模型缺失在启动时报错，不推迟到第一句查询
            searcher = searcher_factory(ledger)
        self._searcher = searcher or LexicalSearcher(ledger)
        self._slot_store = slot_store if slot_store is not None else NullSlotStore()
        self._cache = engine_cache or EngineCache()
        self._config = config or ApiConfig()
        self._policy = policy or SkeletonPolicy.v4()
        # 修复链（SPEC §3.4）：显式 repair_policy 优先；否则由 config.repair_enabled 派生。
        # 注意 core 的 `RepairPolicy()` 默认仍是 enabled=False —— 启用是本层（产品面）的决定。
        if repair_policy is not None and not isinstance(repair_policy, RepairPolicy):
            raise TypeError("repair_policy must be a memory_kernel.repair.RepairPolicy, or None")
        if repair_policy is None:
            repair_policy = (RepairPolicy.v1() if self._config.repair_enabled
                             else RepairPolicy())
        if repair_regenerator is not None and not callable(repair_regenerator):
            raise TypeError("repair_regenerator must be callable, or None")
        self._repair_policy = repair_policy
        self._repair_regenerator = repair_regenerator
        if registry is None:
            registry = ForgetRegistry(Path(self._config.state_dir) / ForgetRegistry.FILENAME)
        self._registry = registry
        # ---- WP17（internal-task）：六项能力接线（全部默认关 ⇒ answer 输出逐字节零变化） ---- #
        cfg = self._config
        if cfg.snapshot_enabled and not cfg.l2_sink_path:
            # 启用快照却没有落点 = 造一个谁也读不到的能力 → 构造期失败（不静默当无事）
            raise ValueError(
                "snapshot_enabled requires l2_sink_path: an enabled snapshot policy without a "
                "sink would build snapshots that nothing persists"
            )
        #: 抽样配置（None = 未启用）。启用但没给 config → core 的默认 `SamplingConfig()`
        #: （5%–10% 对照组带内、target 7.5%）；具体 rate/tenant 只能代码级配置（env 不解析）。
        self._sampling = ((cfg.sampling_config or SamplingConfig())
                          if cfg.sampling_enabled else None)
        self._anchor_state = cfg.anchor_state
        self._snapshot_policy = SnapshotPolicy.v1() if cfg.snapshot_enabled else None
        self._l2_sink = L2SnapshotSink(cfg.l2_sink_path) if cfg.snapshot_enabled else None
        #: 经验注册表（None = 未配置）。构造期读入 + 校验，坏文件 → 服务起不来（fail-closed）。
        self._experience_registry = _load_experience_registry(cfg.experience_registry_path)
        self._combined_assertion = (CombinedAssertionPolicy.v1()
                                    if cfg.combined_assertion_enabled else None)
        #: internal-task：未知锚点解析模式（构造期已由 `ApiConfig` 校验过词表）
        self._resolver_missing = cfg.resolver_missing
        #: 「可能已被更正」提示索引（`None` = 开关关闭 = 默认；关闭时 search() 不进该分支，
        #: 也不创建索引，payload 与接线前逐字节一致）。
        self._supersede_hint_index = SupersedeHintIndex() if cfg.supersede_hint else None
        #: 事实视图层（V，默认 `None` = 关闭）。启用时**构造期**读入决策日志；
        #: 文件缺失 / JSON 坏 / 决策词表外 → 构造期失败（fail-closed，绝不退回
        #: "当作没有视图"继续跑——那会把去重失效伪装成正常）。
        self._fact_view: Optional[FactView] = None
        if cfg.fact_view:
            try:
                self._fact_view = FactView.from_jsonl(cfg.fact_view_decisions)
            except (OSError, ValueError) as exc:
                raise ValueError(f"fact_view_decisions unreadable: {exc}") from exc
        #: 视图输入的 `(mtime_ns, size)` 指纹：变了就重算（缺口 2：更正刚落盘即可生效）。
        self._view_stamp: Optional[tuple[int, int]] = (
            self._stamp_of(cfg.fact_view_decisions) if self._fact_view is not None else None
        )
        #: 运行期重算失败次数（文件正被追加时的半行等）；只计数，不静默当成功。
        self._view_reload_errors = 0
        #: 发射锁定快照的逻辑时钟：进程内单调序号（见 `_next_locked_at`）
        self._snapshot_seq = 0
        self._snapshot_seq_lock = threading.Lock()
        # ---- 读取审计（A 模式：不删不加密，但要留痕；MEMORY-FORGET-CONTRACT §6） ----- #
        # 审计是**独立文件** `<state_dir>/ledger_audit.jsonl`（与 forgotten.jsonl 同级），
        # 只追加；写入失败只 warning，绝不影响账本读取（见 `planz_api.audit`）。
        # 绑定 core 的读盘回调：账本之后再自己读盘（`_load`）时也会被审计；
        # 构造前的加载用 `_emit_startup_read_audit()` 补一条 `service_start`（不重复读盘）。
        self._audit = LedgerAudit(self._config.state_dir)
        self._audit_ctx = threading.local()   # 当前线程的 reason/correlation_id（回调补全用）
        self._ledger.set_audit(self._on_ledger_read_audit)
        self._emit_startup_read_audit()

    # ---- 属性（测试/运维可观测；不暴露可变内部） ------------------------ #
    @property
    def config(self) -> ApiConfig:
        return self._config

    @property
    def ledger(self) -> AnchorLedger:
        return self._ledger

    @property
    def registry(self) -> ForgetRegistry:
        return self._registry

    @property
    def slot_store(self) -> Any:
        return self._slot_store

    @property
    def policy(self) -> SkeletonPolicy:
        return self._policy

    @property
    def repair_policy(self) -> RepairPolicy:
        return self._repair_policy

    @property
    def repair_regenerator(self) -> Optional[Callable[[RepairRequest], RepairResponse]]:
        return self._repair_regenerator

    @property
    def sampling_config(self) -> Optional[SamplingConfig]:
        """生效的抽样配置（`None` = 未启用；只读，改配置请重建 service）。"""
        return self._sampling

    @property
    def l2_sink(self) -> Optional[L2SnapshotSink]:
        return self._l2_sink

    @property
    def fact_view(self) -> Optional[FactView]:
        """生效的事实视图层（`None` = 关闭；只读，改配置请重建 service）。"""
        return self._fact_view

    # ---- 事实视图：运行期重算 / 更正落地 -------------------------------- #
    @staticmethod
    def _stamp_of(path: Optional[str]) -> Optional[tuple[int, int]]:
        if not path:
            return None
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return (int(stat.st_mtime_ns), int(stat.st_size))

    def _refresh_fact_view(self) -> Optional[FactView]:
        """决策日志变了就重算视图（缺口 2：更正刚落盘就能生效，不必重启服务）。

        fail-soft：**运行期**重算失败（文件正被追加时的半行等）保留上一份可用视图并计数，
        不把整次检索打成 503。与构造期 fail-closed 是两种场景：
        构造时给了坏文件 = 配置错误；运行期文件在增长 = 正常并发。
        """
        view = self._fact_view
        if view is None:
            return None
        stamp = self._stamp_of(self._config.fact_view_decisions)
        if stamp is None or stamp == self._view_stamp:
            return view
        try:
            refreshed = FactView.from_jsonl(self._config.fact_view_decisions)
        except (OSError, ValueError):
            self._view_reload_errors += 1
            return view
        self._fact_view = refreshed
        self._view_stamp = stamp
        return refreshed

    def materialize_user_corrections(self, *, log_path: Optional[str] = None,
                                     emitted_at: Optional[str] = None) -> dict:
        """把「用户自我更正」的确定性识别结果写进决策日志（缺口 2 · 方案 A）。

        只追加事件、不碰 L0；同一决策幂等（重复调用不会写第二遍）。
        `emitted_at` 缺省取当前 UTC（服务层允许有钟；判据本身无钟）。
        返回 `{decisions, appended, log_path, emitted_at}`；`appended` 是**真正新增**的条数。
        """
        from .corrections import corrections_from_ledger  # noqa: PLC0415 - 旁路层，按需导入

        path = log_path or self._config.fact_view_decisions
        if not path:
            raise ValueError("materialize_user_corrections 需要决策日志路径")
        stamp = emitted_at
        if stamp is None:
            import datetime  # noqa: PLC0415 - 只在需要默认时间时导入

            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            from planz_dedup.log import DecisionLog  # noqa: PLC0415 - 旁路层，按需导入
        except ImportError as exc:  # pragma: no cover - 本仓内必然可用
            raise RuntimeError("materialize_user_corrections 需要 planz_dedup（决策层）") from exc
        log = DecisionLog(path)
        before = len(log)
        decisions = corrections_from_ledger(self._ledger)
        for decision in decisions:
            log.append(decision, emitted_at=stamp, note="materialized:user_correction")
        appended = len(log) - before
        self._refresh_fact_view()
        return {"decisions": len(decisions), "appended": appended,
                "log_path": path, "emitted_at": stamp}

    @property
    def experience_registry(self) -> Optional[ExperienceRegistry]:
        return self._experience_registry

    @property
    def resolver_missing(self) -> str:
        """未知锚点解析模式（`degrade` / `strict`；只读，改配置请重建 service）。"""
        return self._resolver_missing

    @property
    def supersede_hint_index(self) -> Optional["SupersedeHintIndex"]:
        """「可能已被更正」提示索引（`None` = 开关关闭）。只读观测用（测试/运维）。"""
        return self._supersede_hint_index

    @property
    def searcher(self) -> Callable[[str, int], Sequence[Mapping[str, Any]]]:
        """当前生效的检索器（账本刷新后会被替换；只读用途）。"""
        return self._searcher

    @property
    def audit(self) -> LedgerAudit:
        """读取审计写入器（`<state_dir>/ledger_audit.jsonl`；只读观测用）。"""
        return self._audit

    # ---- 读取审计（A 模式留痕） ------------------------------------------ #
    def _on_ledger_read_audit(self, event: Mapping[str, Any]) -> None:
        """core 回调：账本**自己**读盘时（`AnchorLedger._load`）补 reason 后落审计。

        `reason`/`correlation_id` 来自当前线程最近一次 `_refresh_ledger()` 的调用场景；
        没有场景（例如构造期之外的自发读盘）→ `unspecified`（不猜）。
        调用方（core）已兜底：这里抛异常也不会让账本读取失败。
        """
        self._audit.emit(
            event,
            reason=getattr(self._audit_ctx, "reason", AUDIT_UNSPECIFIED),
            correlation_id=getattr(self._audit_ctx, "correlation_id", None),
        )

    def _startup_read_report(self) -> Optional[dict]:
        """service 启动时"账本是怎么读进来的"的读盘事实（无可报读盘 → `None`）。

        两条路径：

        * 普通 `AnchorLedger`：构造期 `_load` 已记下 `last_read_report()`（含真实字节数）；
        * `RefreshingLedger`（CLI/生产路径）：它自己读盘、不经过 core `_load`，但公开的
          `offset` = 已消费字节数——**构造期的值正是初始加载实际读掉的字节数**，
          `records`/`seq_range` 来自内存快照，`verify_chain` 取实际生效开关。
        """
        ledger = self._ledger
        if ledger.audit_reported:
            return None
        report = ledger.last_read_report()
        if report is not None:
            return report
        offset = getattr(ledger, "offset", None)
        path = ledger.path
        if path is None or offset is None:
            return None
        # 子类自读盘（RefreshingLedger）：`stats()["reloads"] > 0` 才算构造期真的读过盘；
        # 构造时文件还不存在（reloads=0）→ 没有读盘事实可报（不能凭现在的记录数倒推）。
        stats_fn = getattr(ledger, "stats", None)
        if callable(stats_fn):
            try:
                reloads = int((stats_fn() or {}).get("reloads") or 0)
            except (TypeError, ValueError, AttributeError):  # pragma: no cover - 注入的怪实现
                reloads = 0
            if reloads <= 0:
                return None
        records = len(ledger)
        report: dict = {"path": str(path), "records": records, "bytes": int(offset),
                        "verify_chain": ledger.verify_chain_enabled}
        if records > 0:
            report["seq_range"] = [0, records - 1]
        return report

    def _emit_startup_read_audit(self) -> None:
        """补一条 `service_start` 审计（构造期读盘早于 service 时的唯一留痕点）。"""
        report = self._startup_read_report()
        if report is None:
            return
        self._audit.emit(report, reason="service_start")
        # 无论写入成败都标记：审计文件写不了时不能靠"下个请求再补"反复刷 warning
        self._ledger.mark_read_audited()

    def _emit_refresh_read_audit(
        self, *, reason: str, correlation_id: Optional[str],
        offset_before: int, offset_after: int,
    ) -> None:
        """`refresh()` 真的读了盘 → 落一行审计（没读字节就不报，避免刷屏）。

        `seq_range` = 本次实际读到的 seq 区间：增量 = 新增记录区间；全量重载 = `[0, n-1]`。
        `bytes` = 本次实际消费字节数（增量 = 偏移差；全量 = 重载后偏移 = 文件大小）。
        """
        ledger = self._ledger
        path = ledger.path
        if path is None:  # pragma: no cover - refresh 只存在于落盘账本
            return
        added = tuple(getattr(ledger, "last_added", ()) or ())
        records = len(ledger)
        if added:
            seq_range: Optional[list[int]] = [added[0].seq, added[-1].seq]
            bytes_read = max(0, int(offset_after) - int(offset_before))
        else:
            # 全量重载（轮转/同长度改写）：本次读了整本文件
            seq_range = [0, records - 1] if records > 0 else None
            bytes_read = int(offset_after)
        report: dict = {"path": str(path), "records": records,
                        "bytes": bytes_read, "verify_chain": ledger.verify_chain_enabled}
        if seq_range is not None:
            report["seq_range"] = seq_range
        self._audit.emit(report, reason=reason, correlation_id=correlation_id)

    def _refresh_ledger(self, *, reason: str = AUDIT_UNSPECIFIED,
                        correlation_id: Optional[str] = None) -> bool:
        """把账本刷到最新（`RefreshingLedger` 才具备该能力）并更新依赖它的检索器。

        增量优先：账本返回 `last_added` → 直接 `searcher.add_records()`（O(新增)）；
        检索器不支持增量（hybrid 的 dense 向量与语料绑定）→ 退回整库重建。

        fail-closed：刷新失败（变短 / 链断 / 尾部半行）→ 503 `ledger_refresh_failed`，
        **不**退回"启动时的旧快照"继续答题——那等于把陈旧数据当事实，比报错更危险。

        `reason`/`correlation_id` 只用于读取审计：**真正读入新字节**才落一行
        （指纹未变时只是一次 stat，不算读盘，不写审计）。
        """
        refresh = getattr(self._ledger, "refresh", None)
        if refresh is None:
            return False
        offset_before = getattr(self._ledger, "offset", None)
        self._audit_ctx.reason = reason
        self._audit_ctx.correlation_id = correlation_id
        try:
            changed = bool(refresh())
        except LedgerRefreshError as exc:
            raise ApiError(503, "ledger_refresh_failed", str(exc)) from exc
        offset_after = getattr(self._ledger, "offset", None)
        if offset_before is not None and offset_after is not None:
            added_now = tuple(getattr(self._ledger, "last_added", ()) or ())
            # 增量读新字节（偏移增长）或全量重载（changed 但没有"新增记录"）都算真读盘；
            # 指纹未变（refresh 只做了一次 stat）→ 不写审计，避免每个请求刷一行。
            if int(offset_after) != int(offset_before) or (changed and not added_now):
                self._emit_refresh_read_audit(
                    reason=reason, correlation_id=correlation_id,
                    offset_before=int(offset_before), offset_after=int(offset_after))
        if not changed or self._searcher_factory is None:
            return changed
        added = tuple(getattr(self._ledger, "last_added", ()) or ())
        with self._searcher_lock:
            adder = getattr(self._searcher, "add_records", None)
            if added and adder is not None:
                try:
                    adder(list(added))
                    return True
                except NotImplementedError:
                    pass      # 明确不支持增量 → 重建（不静默）
            self._searcher = self._searcher_factory(self._ledger)
        return True

    def _searcher_note(self) -> str:
        """检索器自证：生产检索器必须自己给说明；demo 基线保留原有提示。"""
        note = getattr(self._searcher, "note", None)
        if isinstance(note, str) and note:
            return note
        if isinstance(self._searcher, LexicalSearcher):
            return DEMO_SEARCHER_NOTE
        describe = getattr(self._searcher, "describe", None)
        if callable(describe):
            info = describe() or {}
            if info.get("searcher") == "bm25":
                return ("生产检索：bigram BM25（corpus=%s；账本变化增量更新索引，dense 未启用）"
                        % info.get("corpus_size"))
        return ""

    def _anchor_resolver(self, anchor_id: str):
        """把 `config.resolver_missing` 绑到 registry 的 resolver 上（门控与修复链共用一处）。"""
        return self._registry.resolver(anchor_id, missing=self._resolver_missing)

    # ---- 检索 ------------------------------------------------------------ #
    def search(self, query: str, top_k: Optional[int] = None, *,
               correlation_id: Optional[str] = None) -> dict:
        """检索：返回至多 `top_k` 条**未被遗忘**的证据（已遗忘记录永不返回）。

        遗忘过滤在检索之后做（L0 只追加，"遗忘" = 访问层拒绝）：若剔除后不足 k 条，
        按已剔除数量扩大请求重取，直到凑满 k 条或没有更多候选；上限见
        `_SEARCH_BACKFILL_MAX_ROUNDS`。没有遗忘时只请求一轮，输出与改动前逐字节一致。

        `excluded_forgotten` = 本次检索**遇到并剔除的已遗忘候选数**（按记录去重；
        发生回填时包含扩大窗口中新看到的那些）。

        `correlation_id`（可选）：只写进读取审计（`ledger_audit.jsonl`），便于跨日志关联；
        不影响检索结果。
        """
        if not isinstance(query, str) or not query.strip():
            raise ApiError(400, "invalid_query", "query must be a non-empty string")
        k = self._config.default_top_k if top_k is None else int(top_k)
        if k < 1 or k > self._config.max_top_k:
            raise ApiError(400, "invalid_top_k",
                           f"top_k must be in [1, {self._config.max_top_k}], got {k}")
        self._refresh_ledger(reason="search", correlation_id=correlation_id)
        # 检索器只捕获一次：回填可能连打多轮，避免中途被刷新线程换掉实例。
        searcher = self._searcher
        text = query.strip()
        # 事实视图层（V）：关闭时 hidden_ids 为空集，下面的分支一次都不进（逐字节不变）。
        view = self._refresh_fact_view()
        hidden_ids: frozenset[str] = view.hidden if view is not None else frozenset()
        # ---- 首轮：与改动前完全一致（只请求 k 条；无遗忘/无视图时本轮就是全部） --- #
        requested = k
        raw = list(searcher(text, requested) or ())
        #: (searcher 项, AnchorRecord, 是否已遗忘, 是否被视图隐藏)，按**首见顺序**跨轮累加：
        #: 后续轮只追加新候选，绝不丢弃已见候选（searcher 不保证单调返回时也是单向的）。
        candidates: list[tuple[Mapping[str, Any], Any, bool, bool]] = []
        seen_ids: set[str] = set()
        excluded_forgotten = 0
        hidden_seen = 0
        valid_count = 0
        for item in raw:
            rec = item.get("record")
            if rec is None:  # 允许注入的 searcher 直接返回 AnchorRecord 或 dict
                raise ApiError(500, "invalid_searcher_result", "searcher item needs 'record'")
            forgotten = self._registry.is_forgotten(rec.id)
            hidden = bool(hidden_ids) and not forgotten and rec.id in hidden_ids
            candidates.append((item, rec, forgotten, hidden))
            seen_ids.add(rec.id)
            if forgotten:
                excluded_forgotten += 1
            elif hidden:
                hidden_seen += 1
            else:
                valid_count += 1
        # ---- 回填：剔除后不足 k 时扩大请求重取，直到凑满 k 或没有更多候选 ----- #
        # 只有"遗忘剔除"造成的缺口才回填：没有遗忘时一次都不多要（响应与调用次数不变）。
        # 边界：① 账本总量 < k → 请求量已到上限，收尾；② searcher 返回不足 / 给不出新候选
        # → `added == 0` 收尾；③ 全部被遗忘 → 请求量到账本总量后收尾；④ 轮数上限兜底。
        request_cap = max(k, len(self._ledger))
        backfill_rounds = 0
        while (valid_count < k and (excluded_forgotten + hidden_seen) > 0
               and backfill_rounds < _SEARCH_BACKFILL_MAX_ROUNDS):
            # 至少覆盖"已剔除数量"；仍不足则翻倍——让"候选前缀几乎全被遗忘/取代"对数收敛，
            # 同时保证请求量单调增、有限（≤ 账本记录总数）。
            next_requested = min(
                request_cap,
                max(k + excluded_forgotten + hidden_seen, requested * 2),
            )
            if next_requested <= requested:      # 已到上限：没有更多可要的候选
                break
            requested = next_requested
            backfill_rounds += 1
            added = 0
            for item in list(searcher(text, requested) or ()):
                rec = item.get("record")
                if rec is None:
                    raise ApiError(500, "invalid_searcher_result",
                                   "searcher item needs 'record'")
                if rec.id in seen_ids:
                    # 跨轮去重：重复候选不重复返回、不漏算遗忘计数（只在首见时计一次）
                    continue
                seen_ids.add(rec.id)
                added += 1
                forgotten = self._registry.is_forgotten(rec.id)
                hidden = bool(hidden_ids) and not forgotten and rec.id in hidden_ids
                candidates.append((item, rec, forgotten, hidden))
                if forgotten:
                    excluded_forgotten += 1
                elif hidden:
                    hidden_seen += 1
                else:
                    valid_count += 1
            if added == 0:                       # searcher 已给不出新候选
                break
        # ---- 视图替换计划（缺口 1 · 方案 A） ----------------------------------- #
        # 被隐藏的记录**不直接丢弃**，而是用它的规范形顶上原位置：
        #   ① 规范形已经在候选里（或已被计划顶入）→ 这条纯冗余，丢弃；
        #   ② 规范形不在账本 / 已遗忘 → 丢弃，如实计数（不假装替换成功）；
        #   ③ 否则 → 用被隐藏项的位次与分数渲染规范形，标 `view.replaced`。
        # 这样「问什么都能看到当前正确的那条」，而不是"旧值藏了、新值也没来"。
        substituted: dict[int, tuple[Any, str]] = {}
        excluded_superseded = 0
        if view is not None:
            # 按**渲染顺序**模拟一遍：只有真正会进前 k 条的候选才算"已在场"，
            # 否则"规范形排在 k 名之后"会被误判成已出现，等于没修。
            scheduled: set[str] = set()
            planned = 0
            for idx, (_item, rec, forgotten, hidden) in enumerate(candidates):
                if forgotten:
                    continue
                if hidden:
                    canonical_id = view.canonical(rec.id)
                    if canonical_id == rec.id or canonical_id in scheduled:
                        excluded_superseded += 1
                        continue
                    replacement = self._ledger.try_get(canonical_id)
                    if replacement is None or self._registry.is_forgotten(canonical_id):
                        excluded_superseded += 1
                        continue
                    scheduled.add(canonical_id)     # 同一规范形只顶一次
                    substituted[idx] = (replacement, rec.id)
                else:
                    scheduled.add(rec.id)
                planned += 1
                if planned >= k:                   # 只规划真正会渲染的前 k 条
                    break

        # ---- 输出：已遗忘记录永不出现；回填后截到 k 条 ---------------------- #
        # 首轮 searcher 按契约返回 ≤ k 条，所以"无遗忘"路径上截断不生效、逐字节不变。
        results: list[dict] = []
        rendered_ids: set[str] = set()
        for idx, (item, rec, forgotten, hidden) in enumerate(candidates):
            if forgotten:
                continue
            replaced_from: Optional[str] = None
            if hidden:
                planned = substituted.get(idx)
                if planned is None:
                    continue          # 纯冗余 / 规范形不可用 → 丢弃（已计数）
                rec, replaced_from = planned
            if rec.id in rendered_ids:
                continue              # 规范形可能自己也命中了：只渲染一次
            rendered_ids.add(rec.id)
            result = {
                "anchor": rec.id,
                "quote": rec.content,
                "content": rec.content,
                "content_hash": rec.content_hash,
                "source_id": rec.source_id,
                "episode_id": rec.episode_id,
                "turn_index": rec.turn_index,
                "speaker": rec.speaker,
                "modality": rec.modality,
                "is_complete": rec.is_complete,
                "finish_reason": rec.finish_reason,
                "occurred_at": getattr(rec, "occurred_at", None),
                "score": float(item.get("score", 0.0)),
                # UI 状态（见 docs/PRODUCT-SURFACE.md §3）：完整性证据优先，其次"无证据"
                "state": _record_state(rec),
            }
            # 会话归属（第 3 步）：只在记录真的带归属时原样带出；旧记录不写该键
            # （响应形状与改动前逐字节一致，调用方按"有无字段"区分来源未知）。
            session_id = getattr(rec, "session_id", None)
            if session_id is not None:
                result["session_id"] = session_id
            if view is not None:
                if replaced_from is not None:
                    # 这条不是检索命中，是"被隐藏项的规范形"顶进来的（分数借用原位置）。
                    result["view"] = {"state": VIEW_STATE_CANONICAL,
                                      "replaced": replaced_from}
                else:
                    # `superseded` 已在上面被处理掉，这里只会是冲突/歧义。
                    state = view.state_of(rec.id)
                    if state is not None:
                        result["view"] = {"state": state, "canonical": rec.id}
            results.append(result)
            if len(results) >= k:      # top_k 语义：最多 k 条（回填后可能多取到候选）
                break
        # ---- 「可能已被更正」提示（**默认关**：开关关闭时本段一次都不执行） -------- #
        # 只给**命中结果**追加 `superseded_hint`（对象：corrected_by = 那条更正消息的
        # anchor id、reason = 固定短标签）；`state` 字段与 `answer_cited` 的核验语义都**不变**。
        # 这只是提示，不是时效保证（口径与已知限制见 docs/ALGO-CEILING.md §10）。
        if self._supersede_hint_index is not None and results:
            episodes = sorted({(r["source_id"], r["episode_id"]) for r in results})
            hints = self._supersede_hint_index.hints_for(self._ledger, episodes)
            for result in results:
                corrected_by = hints.get(result["anchor"])
                if corrected_by is not None:
                    result[SUPERSEDED_HINT_FIELD] = {
                        "corrected_by": corrected_by,
                        "reason": SUPERSEDED_HINT_REASON,
                    }
        payload: dict = {
            "contract_version": API_CONTRACT_VERSION,
            "query": query,
            "top_k": k,
            "results": results,
            "excluded_forgotten": excluded_forgotten,
            "searcher": type(searcher).__name__,
            "note": self._searcher_note(),
        }
        if view is not None:
            # 只在视图启用时新增键（关闭时 payload 与接线前逐字节一致）。
            # `excluded_superseded` = 被取代且**没能**用规范形顶替的条数；
            # `replaced_superseded` = 成功用规范形顶替的条数（两者不重叠）。
            payload["excluded_superseded"] = excluded_superseded
            payload["replaced_superseded"] = len(substituted)
            payload["view"] = dict(view.summary(), applied=True)
        return payload

    # ---- 最小回答契约：只核验引用（2026-11-20） -------------------------- #
    def answer_cited(self, text: str, cites: Sequence[Mapping[str, Any]], *,
                     correlation_id: Optional[str] = None) -> dict:
        """最小契约：**文本原样返回，不判措辞、不改写；只核验引用**。

        规则（用户裁决：不要规则判定，只要引用对）：
        * 每条引用：`anchor` 必须存在且未被遗忘，`quote` 必须是该记录原文的**逐字子串**；
        * 全对 → `state="verified"`；部分对 → `"partial"`；全错 → `"unverifiable"`；
        * 没有引用 → `"uncited"`（不拦，但标明"没有可核验引用"）；
        * 文本一个字都不改（不删句、不加前缀）；时间/说话人只作为信息带回，不参与判定。
        """
        # 铁律 B（`docs/AGENT-APP-MEMORY-LAYERS-CONTRACT.md` §4）：本方法**永不消费事实视图**。
        # 被取代的记录照样按 L0 原文逐字核验——视图只改变「检索到哪些候选」，不改变裁决。
        if not isinstance(text, str) or not text.strip():
            raise ApiError(400, "invalid_text", "text must be a non-empty string")
        if not isinstance(cites, Sequence) or isinstance(cites, (str, bytes)):
            raise ApiError(400, "invalid_cites", "cites must be an array")
        self._refresh_ledger(reason="answer", correlation_id=correlation_id)
        checked: list[dict] = []
        valid = 0
        for idx, cite in enumerate(cites):
            if not isinstance(cite, Mapping):
                raise ApiError(400, "invalid_cites", f"cites[{idx}] must be an object")
            anchor = cite.get("anchor")
            quote = cite.get("quote")
            if not isinstance(anchor, str) or not anchor:
                raise ApiError(400, "invalid_cites", f"cites[{idx}].anchor must be a string")
            if not isinstance(quote, str):
                raise ApiError(400, "invalid_cites", f"cites[{idx}].quote must be a string")
            rec = self._ledger.try_get(anchor)
            if rec is None:
                checked.append({"anchor": anchor, "ok": False, "reason": "anchor_unavailable"})
                continue
            if self._registry.is_forgotten(anchor):
                checked.append({"anchor": anchor, "ok": False, "reason": "forgotten"})
                continue
            if quote not in rec.content:
                cite_result = {"anchor": anchor, "ok": False, "reason": "quote_not_verbatim",
                               "speaker": rec.speaker,
                               "occurred_at": getattr(rec, "occurred_at", None)}
                session_id = getattr(rec, "session_id", None)
                if session_id is not None:
                    cite_result["session_id"] = session_id
                checked.append(cite_result)
                continue
            cite_result = {"anchor": anchor, "ok": True, "reason": None,
                           "speaker": rec.speaker,
                           "occurred_at": getattr(rec, "occurred_at", None)}
            # 会话归属（第 3 步）：只在记录带归属时带出（旧记录不写该键，形状不变）。
            session_id = getattr(rec, "session_id", None)
            if session_id is not None:
                cite_result["session_id"] = session_id
            checked.append(cite_result)
            valid += 1
        invalid = len(checked) - valid
        if not checked:
            state = "uncited"
        elif invalid == 0:
            state = "citations_verified"
        elif valid:
            state = "citations_partial"
        else:
            state = "citations_unverifiable"
        return {
            "contract_version": API_CONTRACT_VERSION,
            "state": state,
            "text": text,                     # 原样返回，不改写
            "citations": checked,
            "valid": valid,
            "invalid": invalid,
            "note": "只核验引用：quote 必须是被引记录原文的逐字子串；文本不改写。",
        }

    # ---- 门控回答 -------------------------------------------------------- #
    def answer(
        self,
        segments: Sequence[Mapping[str, Any]],
        *,
        context: Optional[Mapping[str, Any]] = None,
        policy: Optional[str] = None,
        claim_mode: Optional[str] = None,
        question: Optional[str] = None,
        negative_evidence: Optional[NegativeEvidence] = None,
        association: Optional[AssociationClaim] = None,
        retrieval_trace: Optional[Mapping[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> dict:
        """门控回答 + （默认开启的）修复链。

        `question` 只用于修复链的**重生成请求**（`RepairRequest.question`；content 寻址，不重检索），
        不在 HTTP 契约里（`planz_api` 层 embedding 使用者可用；HTTP 路径传 `None`）。

        `negative_evidence`（WP17/internal-task，**进程内参数**）：只在
        `ApiConfig.negative_evidence_enabled=True` 时才允许传入（开关关闭却传 = 显式 `ValueError`，
        不静默丢弃）。

        `retrieval_trace`（internal-task，**请求层契约**，`docs/PRODUCT-SURFACE.md` §9.3）：
        可选、JSON object，字段见 `RETRIEVAL_TRACE_KEYS`；服务层用 `make_negative_evidence()`
        归一化成 `NegativeEvidence`（**唯一的摘要计算点仍在 core**），再走同一条门控参数。
        规则：① 与 `negative_evidence` 同时给 → `ValueError`（不猜优先级）；
        ② 开关 `negative_evidence_enabled=False` 时给 → `ApiError(400, negative_evidence_disabled)`
        （fail-closed：拒绝收一个注定被丢掉的 trace）；③ 字段非法 → `ApiError(400,
        invalid_retrieval_trace)`（消息只点字段名，不回显原文）。
        本次没有 `memory_gap` 时 trace 只是**未使用**（不报错）。

        `correlation_id`（可选）：只写进读取审计，不改变门控输出。
        """
        segs = _validate_segments(segments)
        # internal-task 裁决（2026-11-20 修订）：**不做话术推断、不做规则判定**。
        # 归属由模型在 segment 里显式声明（`asserted_speaker`：user / assistant），
        # core 的 `preserve_speaker` 只做**结构对账**：声明 ≠ 被引记录 speaker → 拒绝。
        # 不声明 → 不判（把"谁说的"交还给模型，规则不再参与）。
        ctx = _build_context(context, claim_mode=claim_mode)
        pol = build_policy(policy) if policy is not None else self._policy
        # internal-task：trace 归一化放在门控之前——非法 trace 任何情况下都 400（含 blocked 路径），
        # 不让"引用了已遗忘证据"把契约错误盖住。
        evidence = self._normalise_negative_evidence(
            negative_evidence=negative_evidence, retrieval_trace=retrieval_trace)
        forgotten = sorted({c["anchor"] for seg in segs for c in (seg.get("cites") or ())
                            if self._registry.is_forgotten(c["anchor"])})
        if forgotten:
            # 产品层拒绝（L0 只追加，遗忘是访问层拒绝）：不把已遗忘证据送回调用方。
            # 未进入执法 → 不跑修复，响应里显式说"未跑"（不是静默）。
            return {
                "contract_version": API_CONTRACT_VERSION,
                "state": "blocked",
                "blocked": True,
                "text": FORGOTTEN_TEXT,
                "audit": [{"type": "blocked", "reason": "forgotten_anchor",
                           "anchors": forgotten}],
                "summary": {"verified": 0, "degraded": 0, "rejected": 0,
                            "uncited": 0, "speculation": 0, "blocked": 1},
                "policy": getattr(pol, "version", None),
                "claim_mode": getattr(ctx, "claim_mode", "unspecified"),
                "repair": _repair_view(
                    policy=self._repair_policy, state="not_run",
                    reason="blocked_forgotten_anchor",
                    injected=self._repair_regenerator is not None,
                ),
            }
        self._refresh_ledger(reason="answer", correlation_id=correlation_id)
        gate = self._gate_kwargs(negative_evidence=evidence, association=association)
        snapshot_args = self._snapshot_kwargs()
        emitted = emit_answer(
            segs, self._ledger, policy=pol, context=ctx,
            resolver=self._anchor_resolver, claim_mode=claim_mode, cache=self._cache,
            **gate, **snapshot_args,
        )
        emitted, repair = self._repair_stage(
            segs, emitted=emitted, pol=pol, context=ctx,
            claim_mode=claim_mode, question=question,
            gate=gate, snapshot_args=snapshot_args,
        )
        # SPEC §3.3：快照锁的是**最终发射**的判定。修复链可能重执法（上面的 `emitted`
        # 已被替换），所以只在所有发射完成后落**一条**：不为一句话落两条，也不落一条
        # 从未发射过的判定。写入失败（OSError）上抛 → 500，不静默丢快照。
        if emitted.snapshot is not None:
            if self._l2_sink is None:  # pragma: no cover - 构造期保证 policy 与 sink 同生
                raise RuntimeError("snapshot produced without an L2 sink: wiring bug")
            self._l2_sink.write(emitted.snapshot)
        # internal-task：负证据只在 audit **对外发出**时挂（修复链重执法后仍是同一条最终 audit）。
        audit = _attach_gap_evidence(emitted.audit, evidence)
        return {
            "contract_version": API_CONTRACT_VERSION,
            "state": "gated",
            "blocked": False,
            "text": emitted.text,
            "audit": audit,
            "summary": _audit_summary(audit),
            "policy": getattr(pol, "version", None),
            "claim_mode": getattr(ctx, "claim_mode", "unspecified"),
            "repair": repair,
        }

    def _normalise_negative_evidence(
            self, *, negative_evidence: Optional[NegativeEvidence],
            retrieval_trace: Optional[Mapping[str, Any]]) -> Optional[NegativeEvidence]:
        """把请求层 `retrieval_trace` 归一化成 `NegativeEvidence`（internal-task 契约 §9.3）。

        顺序即语义：
        1. 两者同时给 → `ValueError`（**不猜优先级**，也不静默丢一个）；
        2. 开关 `negative_evidence_enabled=False`（默认）→ `ApiError(400,
           negative_evidence_disabled)`。fail-closed：收下一个注定被门控丢掉的 trace，
           等于让调用方以为负证据生效了；
        3. 字段非法 → `ApiError(400, invalid_retrieval_trace)`（`normalize_retrieval_trace`）。
        """
        if retrieval_trace is None:
            return negative_evidence
        if negative_evidence is not None:
            raise ValueError(
                "answer() got both retrieval_trace and negative_evidence: pass exactly one "
                "(the request-layer trace is normalised into NegativeEvidence internally; "
                "refusing to guess which one wins)"
            )
        if not isinstance(retrieval_trace, Mapping):
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace must be a JSON object")
        if not self._config.negative_evidence_enabled:
            raise ApiError(
                400, "negative_evidence_disabled",
                "retrieval_trace is rejected while negative evidence is disabled: enable it "
                f"with {NEGATIVE_EVIDENCE_ENABLED_ENV}=1 (fail-closed: a trace that the answer "
                "path would drop must not be accepted silently)",
            )
        return normalize_retrieval_trace(retrieval_trace)

    def _gate_kwargs(self, *, negative_evidence: Optional[NegativeEvidence] = None,
                     association: Optional[AssociationClaim] = None) -> dict:
        """把配置翻译成 `emit_answer()` 的门控参数（**默认返回空 dict** ⇒ 与接线前一致）。

        只翻译"有配置位"的能力；`snapshot_*` 单独由 `_snapshot_kwargs()` 给出（带逻辑时钟）。
        """
        kwargs: dict = {}
        if self._sampling is not None:
            kwargs["sampling"] = self._sampling
        if self._anchor_state is not None:
            kwargs["anchor_state"] = self._anchor_state
        if negative_evidence is not None:
            if not isinstance(negative_evidence, NegativeEvidence):
                raise TypeError("negative_evidence must be "
                                "memory_kernel.associations.NegativeEvidence, or None")
            if not self._config.negative_evidence_enabled:
                # 开关关着却传负证据：拒绝静默丢弃（审计面会少一块可证伪信息而没人知道）
                raise ValueError(
                    "negative_evidence supplied but ApiConfig.negative_evidence_enabled is "
                    "False: refusing to drop it silently (enable the capability first)"
                )
            kwargs["negative_evidence"] = negative_evidence
        if association is not None:
            if not isinstance(association, AssociationClaim):
                raise TypeError("association must be "
                                "memory_kernel.associations.AssociationClaim, or None")
            kwargs["association"] = association
        if self._experience_registry is not None:
            # 只在有 association 时才有意义（core 只在 association 存在时展开注册表）；
            # 但没有 association 时传它也完全惰性，所以这里统一透传，避免两套分支。
            kwargs["experience_registry"] = self._experience_registry
        if self._combined_assertion is not None:
            kwargs["combined_assertion_policy"] = self._combined_assertion
        return kwargs

    def _snapshot_kwargs(self) -> dict:
        """快照参数（未启用 → 空 dict）。`locked_at` 用进程内单调序号，不读墙钟。"""
        if self._snapshot_policy is None:
            return {}
        return {"snapshot_policy": self._snapshot_policy,
                "locked_at": self._next_locked_at()}

    def _next_locked_at(self) -> int:
        """发射锁定快照的逻辑时钟：**进程内单调序号**（1, 2, 3, …），不是墙钟。

        为什么不是 `time.time()`：core 不读时钟（`locked_at` 必须调用方提供），而序号使
        "第几次发射"可回放、可比较、不受系统时间跳变影响。边界如实说明：该序号**不跨进程、
        不跨重启**（重启归零），也**不**保证多实例间唯一；需要全局排序时调用方应自行提供
        逻辑时钟（例如账本 checkpoint 序号）。
        """
        with self._snapshot_seq_lock:
            self._snapshot_seq += 1
            return self._snapshot_seq

    def _repair_stage(self, segs: Sequence[dict], *, emitted, pol: SkeletonPolicy,
                      context, claim_mode: Optional[str],
                      question: Optional[str], gate: Optional[dict] = None,
                      snapshot_args: Optional[dict] = None) -> tuple[Any, dict]:
        """SPEC §3.4：硬失败 → 重生成 → 收窄 → 重走执法；只有修复也失败才进终态渲染。

        返回 `(emit_result, repair_view)`。返回的 `emit_result` 的 `text/audit` **始终**由本层
        `emit_answer()`（同一 policy/context/resolver/cache）产出——修复只替换 segments。

        `gate` / `snapshot_args`（WP17）：重执法必须带**同一套**能力参数，否则修复后的最终
        发射会丢抽样/锚定/负证据/快照（静默降级）。两者沿用首轮的 `locked_at`：修复链重执法
        产生的快照若被替换，落盘的永远是最后一条（`answer()` 只写一次）。
        """
        extras = dict(gate or {})
        extras.update(snapshot_args or {})
        rp = self._repair_policy
        if not rp.enabled:
            return emitted, _repair_view(policy=rp, state="disabled",
                                         reason="api_repair_disabled",
                                         injected=self._repair_regenerator is not None)
        decision = decide_repair(emitted.audit, rp)
        if decision["state"] != "pending":
            return emitted, _repair_view(
                policy=rp, state=str(decision["state"]),
                reason=str(decision.get("reason") or ""),
                injected=self._repair_regenerator is not None,
                rejected_count=int(decision.get("rejected_count") or 0),
                truncated_targets=int(decision.get("truncated") or 0),
            )
        try:
            report = run_repair(
                list(segs), ledger=self._ledger, policy=pol, context=context,
                repair_policy=rp, regenerator=self._repair_regenerator,
                question=question or "",
            )
        except Exception as exc:  # 修复链内部错误 = 失败关闭：回落首轮门控结果 + 可见记录
            logger.exception("repair chain failed; falling back to first-round gating")
            return emitted, _repair_view(
                policy=rp, state="error",
                reason=f"repair_error:{type(exc).__name__}",
                injected=self._repair_regenerator is not None,
            )
        repaired = list(report.segments)
        if repaired != list(segs):
            # 修复产物重新过 API 的门控路径（不另开渲染路径；P5：同一 policy 重执法）
            emitted = emit_answer(
                repaired, self._ledger, policy=pol, context=context,
                resolver=self._anchor_resolver, claim_mode=claim_mode, cache=self._cache,
                **extras,
            )
        return emitted, _repair_view(policy=rp, report_audit=report.audit,
                                     injected=self._repair_regenerator is not None)

    # ---- forget 级联 ------------------------------------------------------ #
    def forget(self, l0_id: str, *, emitted_at: str, reason: str = "user_request",
               correlation_id: Optional[str] = None) -> dict:
        if not isinstance(l0_id, str) or not l0_id.strip():
            raise ApiError(400, "invalid_l0_id", "l0_id must be a non-empty string")
        if not isinstance(emitted_at, str) or not emitted_at.strip():
            raise ApiError(400, "invalid_emitted_at",
                           "emitted_at is required (ISO-8601 / yyyyMMddHHMM; caller owns the clock)")
        self._refresh_ledger(reason="forget", correlation_id=correlation_id)
        try:
            self._ledger.get(l0_id)              # 存在性 + 完整性校验（不存在 → 404）
        except RecordVerificationError as exc:
            if "not found" in exc.reason:
                raise L0NotFound(l0_id) from exc
            raise ApiError(409, "l0_invalid", exc.reason) from exc
        already = self._registry.is_forgotten(l0_id)
        slot_receipt = _slot_forget(self._slot_store, l0_id, emitted_at=emitted_at, reason=reason)
        entry = self._registry.record(l0_id, emitted_at=emitted_at, reason=reason,
                                      slot_receipt=slot_receipt)
        return {
            "contract_version": API_CONTRACT_VERSION,
            "l0_id": l0_id,
            "forgotten": True,
            "already_forgotten": already,
            "emitted_at": emitted_at,
            "reason": reason,
            "slots": {
                "configured": bool(getattr(self._slot_store, "configured", True)),
                **(slot_receipt or {}),
            },
            "l0": {
                "tombstoned": True,
                # 诚实口径：账本只追加，物理删除是独立未决路径（SPEC §2.5.3 / U14）
                "physically_deleted": False,
                "note": "L0 只追加：本接口做访问层遗忘 + 槽级联销毁；物理删除权未实现",
            },
            "receipt": entry,
        }

    # ---- 状态 ------------------------------------------------------------ #
    def state(self) -> dict:
        self._refresh_ledger()
        slot_summary = _slot_summary(self._slot_store)
        cache_stats = None
        try:
            cache_stats = self._cache.stats().as_dict()
        except AttributeError:  # pragma: no cover - 注入的缓存可能只实现部分协议
            cache_stats = None
        rp = self._repair_policy
        notes = [
            "槽未接入 enforce 硬判定（D-PZ-12 冻结）；槽只是召回/提示级 soft signal",
            "coverage = verified_slots / total_slots；分母为 0 时 null（不可判）",
        ]
        if rp.enabled and self._repair_regenerator is None:
            notes.append(
                "修复链已启用但未注入重生成器：只走收窄腿（只删不改）；"
                "真实模型重生成未接线（docs/REPAIR-CHAIN-IMPL.md §6.1）"
            )
        capabilities = self._capability_view()
        notes.extend(capabilities.pop("notes"))
        return {
            "contract_version": API_CONTRACT_VERSION,
            "l0": {
                "records": len(self._ledger),
                "forgotten": self._registry.count(),
                "sources": len({r.source_id for r in self._ledger}),
            },
            "slots": slot_summary.as_dict(),
            "forgotten_ids": list(self._registry.forgotten_ids()),
            "engine_cache": cache_stats,
            "policy_default": self._policy.version,
            "repair": {
                "enabled": bool(rp.enabled),
                "policy_version": str(rp.version),
                "generator_injected": self._repair_regenerator is not None,
                "config_env": REPAIR_ENABLED_ENV,
                "config_value": bool(self._config.repair_enabled),
                "budget": _repair_budget(rp),
            },
            # WP17（internal-task）：六项能力的**当前生效值**（纯新增键，既有键一个不动）。
            "config": capabilities,
            "notes": notes,
        }

    def _capability_view(self) -> dict:
        """把六项能力的生效值与"为什么没生效"压成 `state().config`（只读、不含内容）。

        返回体里的 `notes`（列表）由 `state()` 取出并拼进顶层 `notes`（失败可见、不静默）。
        """
        cfg = self._config
        notes: list[str] = []
        sampling = self._sampling
        anchor = self._anchor_state
        registry = self._experience_registry
        sink = self._l2_sink
        if cfg.sampling_config is not None and sampling is None:
            notes.append("sampling_config 已给出但 sampling_enabled=false：抽样未生效（配置被忽略）")
        if cfg.l2_sink_path and not cfg.snapshot_enabled:
            notes.append("l2_sink_path 已给出但 snapshot_enabled=false：L2 sink 未启用（不会写盘）")
        if cfg.negative_evidence_enabled:
            notes.append(
                "负证据已启用：HTTP answer 接受可选 retrieval_trace（契约 docs/PRODUCT-SURFACE.md "
                "§9.3，字段缺失/多余/非法一律 400）；gap_evidence 落在 "
                f"degraded/{list(GAP_DEGRADE_REASONS)} 与 rejected/{list(GAP_REJECTED_CAUSES)}"
            )
        if cfg.combined_assertion_enabled:
            notes.append("U10 组合断言语域上限已启用（**待裁决**能力，默认应关）")
        if self._resolver_missing == "strict":
            notes.append(
                "resolver_missing=strict：未知锚点仍抛 RecordVerificationError（旧错误路径，"
                "HTTP 500）；degrade（默认）会降级为 evidence_missing"
            )
        if cfg.supersede_hint:
            notes.append(
                "supersede_hint=on：search() 的命中结果额外带 superseded_hint"
                f"（{SUPERSEDED_HINT_FIELD}.corrected_by / .reason）；这只是「可能已被更正」的"
                "提示，不构成时效保证；state 字段与 answer_cited 核验语义不变"
            )
        return {
            "sampling": {
                "enabled": sampling is not None,
                "config_env": SAMPLING_ENABLED_ENV,
                "config_value": bool(cfg.sampling_enabled),
                "tenant_id": None if sampling is None else sampling.tenant_id,
                "target_rate": None if sampling is None else float(sampling.target_rate),
                "min_rate": None if sampling is None else float(sampling.min_rate),
                "max_rate": None if sampling is None else float(sampling.max_rate),
                "salt": None if sampling is None else sampling.salt,
            },
            "snapshot": {
                "enabled": self._snapshot_policy is not None,
                "config_env": SNAPSHOT_ENABLED_ENV,
                "config_value": bool(cfg.snapshot_enabled),
                "policy_version": None if self._snapshot_policy is None
                                  else str(self._snapshot_policy.predicate_version or ""),
                "l2_sink_path": None if sink is None else str(sink.path),
                "l2_sink_lines_written": None if sink is None else sink.written,
                "locked_at_source": "process_monotonic_seq",
            },
            "anchor_state": {
                "configured": anchor is not None,
                "anchored_seq_end": None if anchor is None else anchor.anchored_seq_end,
                "pending_from": None if anchor is None else anchor.pending_from,
                "terminal": None if anchor is None else bool(anchor.is_terminal),
                "ttl_seconds": None if anchor is None else float(anchor.ttl_seconds),
                "config_env": None,  # 无法用字符串表达窗口状态：只能代码注入
            },
            "negative_evidence": {
                "enabled": bool(cfg.negative_evidence_enabled),
                "config_env": NEGATIVE_EVIDENCE_ENABLED_ENV,
                # internal-task：请求层契约已定（§9.3）——不再是 "pending"
                "request_contract": TRACE_CONTRACT_VERSION,
                "request_field": "retrieval_trace",
                "request_fields": list(RETRIEVAL_TRACE_KEYS),
                "gap_evidence_degrade_reasons": list(GAP_DEGRADE_REASONS),
                "gap_evidence_rejected_causes": list(GAP_REJECTED_CAUSES),
            },
            "experience_registry": {
                "loaded": registry is not None,
                "path": cfg.experience_registry_path,
                "entries": None if registry is None else len(registry.entries),
                "config_env": EXPERIENCE_REGISTRY_PATH_ENV,
            },
            "combined_assertion": {
                "enabled": self._combined_assertion is not None,
                "config_env": COMBINED_ASSERTION_ENABLED_ENV,
                "config_value": bool(cfg.combined_assertion_enabled),
                "status": "pending_adjudication",  # U10 待裁决
            },
            # 「可能已被更正」提示（**默认关**；打开只给 search 命中结果加 superseded_hint）
            "supersede_hint": {
                "enabled": self._supersede_hint_index is not None,
                "config_env": SUPERSEDE_HINT_ENV,
                "config_value": bool(cfg.supersede_hint),
                "field": SUPERSEDED_HINT_FIELD,
                "reason": SUPERSEDED_HINT_REASON,
                # 口径写死在配置回报里：这是提示，不是时效保证，不改 state/核验语义
                "affects": ["search.results"],
                "state_field": "unchanged",
                "answer_cited": "unchanged",
            },
            # 事实视图层（**默认关**；打开只改 search 的候选集，不改 answer_cited）
            "fact_view": {
                "enabled": self._fact_view is not None,
                "config_env": FACT_VIEW_ENV,
                "config_value": bool(cfg.fact_view),
                "decisions_env": FACT_VIEW_DECISIONS_ENV,
                "contract_version": (self._fact_view.contract_version
                                     if self._fact_view is not None else None),
                "summary": (self._fact_view.summary()
                            if self._fact_view is not None else None),
                # 口径写死在配置回报里：隐藏只是「检索呈现」，不删 L0、不改裁决
                "affects": ["search.results"],
                "ledger_deletion": "none",
                "answer_cited": "unchanged",
                # 运行期重算：决策日志变了自动重算；失败次数如实暴露（不静默当成功）
                "log_watch": self._fact_view is not None,
                "reload_errors": self._view_reload_errors,
            },
            # internal-task：未知锚点解析模式（默认 degrade = 门控降级）
            "resolver": {
                "mode": self._resolver_missing,
                "config_env": RESOLVER_MISSING_ENV,
                "config_value": self._resolver_missing,
                "allowed": list(RESOLVER_MISSING_MODES),
                "on_missing_anchor": ("degrade_evidence_missing"
                                      if self._resolver_missing == "degrade"
                                      else "record_verification_error"),
            },
            "notes": notes,
        }


# --------------------------------------------------------------------------- #
# 纯辅助
# --------------------------------------------------------------------------- #
def normalize_retrieval_trace(trace: Mapping[str, Any]) -> NegativeEvidence:
    """把请求层 `retrieval_trace` 校验并归一化成 `NegativeEvidence`（internal-task，契约 §9.3）。

    字段（`RETRIEVAL_TRACE_KEYS`）：`query`（必填，1..1024 非空）、
    `candidate_count`（int ≥ 0 或 null）、`candidate_digest`（64 位小写 hex 或 null）、
    `empty_reason`（1..128 非空 或 null）、`retrieval_version`（1..64 非空 或 null）。

    校验规则（全部失败都是 `ApiError(400, "invalid_retrieval_trace")`，消息**只点字段名**，
    不回显 query 原文）：

      * 必须是 object；**未知字段一律拒绝**（拼写错误静默忽略 = 埋一个不可证伪的空）；
      * `candidate_count` 与 `candidate_digest` **两个都必须给**：`NegativeEvidence` 的两个字段
        都是必填，且缺任何一个都无法从另一个推出（只有计数推不出候选集摘要，只有摘要推不出条数）
        —— 编一个出来就是造假负证据，所以这里 fail-closed；
      * `candidate_count` 拒绝 `bool`（`True` 也是 `int`）、负数；`candidate_digest` 只认
        小写 64-hex（大写会被拒：摘要口径唯一，不做大小写归一）；
      * `empty_reason` / `retrieval_version` 未给（null）时写**显式哨兵**
        `TRACE_UNSPECIFIED`（不是推断值：core 的 `NegativeEvidence` 要求两者非空，
        而契约允许缺省——哨兵如实表达"调用方未声明"）。

    摘要计算仍**只在 core**（`make_negative_evidence`）：本函数不自己算 digest。
    """
    if not isinstance(trace, Mapping):
        raise ApiError(400, "invalid_retrieval_trace", "retrieval_trace must be a JSON object")
    unknown = sorted(set(trace) - set(RETRIEVAL_TRACE_KEYS))
    if unknown:
        raise ApiError(
            400, "invalid_retrieval_trace",
            f"retrieval_trace has unknown keys {unknown} (allowed: {list(RETRIEVAL_TRACE_KEYS)})",
        )
    query = trace.get("query")
    if not isinstance(query, str):
        raise ApiError(400, "invalid_retrieval_trace",
                       "retrieval_trace.query must be a string")
    if not query.strip():
        raise ApiError(400, "invalid_retrieval_trace",
                       "retrieval_trace.query must be non-empty")
    if len(query) > _TRACE_QUERY_MAX:
        raise ApiError(400, "invalid_retrieval_trace",
                       f"retrieval_trace.query must be at most {_TRACE_QUERY_MAX} characters "
                       f"(got {len(query)})")
    count = trace.get("candidate_count")
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.candidate_count must be an integer >= 0, or null")
        if count < 0:
            raise ApiError(400, "invalid_retrieval_trace",
                           f"retrieval_trace.candidate_count must be >= 0 (got {count})")
    digest = trace.get("candidate_digest")
    if digest is not None:
        if not isinstance(digest, str) or _HEX64.fullmatch(digest) is None:
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.candidate_digest must be a 64-char lowercase hex "
                           "string, or null")
    if count is None:
        raise ApiError(400, "invalid_retrieval_trace",
                       "retrieval_trace.candidate_count is required: the candidate count cannot "
                       "be inferred from candidate_digest (guessing it would fabricate a gap)")
    if digest is None:
        raise ApiError(400, "invalid_retrieval_trace",
                       "retrieval_trace.candidate_digest is required: the candidate-set digest "
                       "cannot be inferred from candidate_count (fabricating a digest would make "
                       "the gap non-falsifiable)")
    empty_reason = trace.get("empty_reason")
    if empty_reason is not None:
        if not isinstance(empty_reason, str) or not empty_reason.strip():
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.empty_reason must be a non-empty string, or null")
        if len(empty_reason) > _TRACE_EMPTY_REASON_MAX:
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.empty_reason must be at most "
                           f"{_TRACE_EMPTY_REASON_MAX} characters (got {len(empty_reason)})")
    version = trace.get("retrieval_version")
    if version is not None:
        if not isinstance(version, str) or not version.strip():
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.retrieval_version must be a non-empty string, or null")
        if len(version) > _TRACE_VERSION_MAX:
            raise ApiError(400, "invalid_retrieval_trace",
                           "retrieval_trace.retrieval_version must be at most "
                           f"{_TRACE_VERSION_MAX} characters (got {len(version)})")
    try:
        return make_negative_evidence(
            query=query,
            empty_reason=TRACE_UNSPECIFIED if empty_reason is None else empty_reason,
            retrieval_version=TRACE_UNSPECIFIED if version is None else version,
            candidate_count=count,
            candidate_digest=digest,
        )
    except (TypeError, ValueError) as exc:  # pragma: no cover - 上面的校验与 core 规则同构
        # 走到这里 = 本层校验与 core 的 NegativeEvidence 规则不同步（接线错），
        # 不能当成 400 把问题推给调用方：如实 500。
        raise ApiError(500, "internal_error",
                       f"retrieval_trace normalisation is out of sync with core: {exc}") from exc


def _attach_gap_evidence(audit: Sequence[Mapping[str, Any]],
                         negative_evidence: Optional[NegativeEvidence]) -> list[dict]:
    """给 `memory_gap` 的 audit 条目补 `gap_evidence`（§4.3 第 2 条：gap 必须可证伪）。

    `negative_evidence=None`（默认 / 旧请求）⇒ **原样返回**，不新增键（零变化）。

    为什么产品层也要挂（不只靠 core 的 `emit_answer()`）：

      * core 只在 `rejected_cause="search_empty"` 上挂 `gap_evidence`，而那条分支只在
        **没有 resolver** 时出现；
      * `planz_api` 的 answer 路径**始终**注入 resolver（遗忘语义需要它）。internal-task 之后，
        未知锚点在 resolver 处是 `EvidenceUnavailable("missing")` → 门控 `degraded` +
        `degrade_reason="evidence_missing"`。这同样是"记忆里没有这条证据"，
        若不在这里挂，§4.3 负证据在**生产路径上永远不可达**（契约形同虚设）。
      * 只挂**两种** gap：`degraded`/`GAP_DEGRADE_REASONS` 与 `rejected`/`GAP_REJECTED_CAUSES`；
        `evidence_destroyed`（删除权销毁）与 `invalid_anchor`（校验/生成器故障）**不挂**——
        把故障或"用户要求删除"伪装成记忆缺失会污染负证据。

    只写 `NegativeEvidence.audit_summary()`（core 的唯一摘要口径：不含 query 原文、不含候选原文）。
    """
    if negative_evidence is None:
        return [dict(entry) for entry in audit or ()]
    summary = negative_evidence.audit_summary()
    out: list[dict] = []
    for entry in audit or ():
        item = dict(entry)
        state = item.get("state")
        if ((state == "degraded" and item.get("degrade_reason") in GAP_DEGRADE_REASONS)
                or (state == "rejected" and item.get("rejected_cause") in GAP_REJECTED_CAUSES)):
            item["gap_evidence"] = dict(summary)
        out.append(item)
    return out


def _record_state(rec) -> str:
    """记录级 UI 状态（只回答"完整性证据"这一件事，不冒充语义状态）。

    显式证据优先；**无证据时按说话人补默认**：

    * user 记录默认完整（`current`）——用户消息是提交完成才落账的，不存在"流式被截断"；
      C1 完整性三元组只对 assistant 流式输出有意义（`docs/PLANZ-C1-C6-DECISIONS.md`）。
      2026-11-19 用户裁决 A：不加这条，`state=="current"` 对用户自己的话永远不成立，
      外挂插件（资格=current）就永远召不回"我亲口说的事实"。core 的场景谓词本来也把
      user 记录当 pass（`docs/PLANZ-CORE-IMPLEMENTATION.md`），这里只是把同一口径补到产品面。
    * assistant 无证据 → `completeness_unknown`（旧账本不追溯判死，也不冒充完整）。
    """
    if rec.is_complete is True:
        return "current"
    if rec.is_complete is False:
        return "incomplete"
    if rec.speaker == "user":
        return "current"
    return "completeness_unknown"


def _validate_segments(segments: Any) -> list[dict]:
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        raise ApiError(400, "invalid_segments", "segments must be an array")
    out: list[dict] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, Mapping):
            raise ApiError(400, "invalid_segments", f"segments[{idx}] must be an object")
        stype = seg.get("type", "claim")
        if stype not in _ALLOWED_SEGMENT_TYPES:
            raise ApiError(400, "invalid_segments",
                           f"segments[{idx}].type must be one of {_ALLOWED_SEGMENT_TYPES}")
        text = seg.get("text")
        if not isinstance(text, str):
            raise ApiError(400, "invalid_segments", f"segments[{idx}].text must be a string")
        cites = seg.get("cites") or []
        if stype == "claim":
            if not isinstance(cites, Sequence) or isinstance(cites, (str, bytes)):
                raise ApiError(400, "invalid_segments", f"segments[{idx}].cites must be an array")
            clean_cites = []
            for cidx, cite in enumerate(cites):
                if not isinstance(cite, Mapping):
                    raise ApiError(400, "invalid_segments",
                                   f"segments[{idx}].cites[{cidx}] must be an object")
                anchor = cite.get("anchor")
                quote = cite.get("quote")
                if not isinstance(anchor, str) or not anchor:
                    raise ApiError(400, "invalid_segments",
                                   f"segments[{idx}].cites[{cidx}].anchor must be a string")
                if not isinstance(quote, str):
                    raise ApiError(400, "invalid_segments",
                                   f"segments[{idx}].cites[{cidx}].quote must be a string")
                clean = {"anchor": anchor, "quote": quote}
                if cite.get("offset") is not None:
                    try:
                        clean["offset"] = int(cite["offset"])
                    except (TypeError, ValueError) as exc:
                        raise ApiError(400, "invalid_segments",
                                       f"segments[{idx}].cites[{cidx}].offset must be int") from exc
                clean_cites.append(clean)
            clean_seg = {"type": "claim", "text": text, "cites": clean_cites}
            if seg.get("asserted_speaker") is not None:
                speaker = seg["asserted_speaker"]
                if speaker not in ("user", "assistant"):
                    raise ApiError(
                        400, "invalid_segments",
                        f"segments[{idx}].asserted_speaker must be 'user' or 'assistant'")
                clean_seg["asserted_speaker"] = speaker
            # U10（待裁决，默认不生效）：调用方声明的骨架深度。此前这里会**静默丢掉**该字段，
            # 等于让 §4.3.5 在 API 层永远看不到 depth（能力形同虚设）。只在给出时透传。
            if seg.get("skeleton_depth") is not None:
                try:
                    depth = int(seg["skeleton_depth"])
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, "invalid_segments",
                                   f"segments[{idx}].skeleton_depth must be int") from exc
                if isinstance(seg["skeleton_depth"], bool) or depth < 1:
                    raise ApiError(400, "invalid_segments",
                                   f"segments[{idx}].skeleton_depth must be int >= 1")
                clean_seg["skeleton_depth"] = depth
            out.append(clean_seg)
        else:
            out.append({"type": "narrative", "text": text, "cites": []})
    return out


def _build_context(context: Optional[Mapping[str, Any]], *, claim_mode: Optional[str]):
    if context is None and claim_mode is None:
        return None
    ctx = dict(context or {})
    unknown = set(ctx) - set(_ALLOWED_CONTEXT_KEYS)
    if unknown:
        raise ApiError(400, "invalid_context", f"unknown context keys: {sorted(unknown)}")
    if claim_mode is not None:
        ctx["claim_mode"] = claim_mode
    if "claim_mode" in ctx and ctx["claim_mode"] not in _ALLOWED_CLAIM_MODES:
        raise ApiError(400, "invalid_context",
                       f"claim_mode must be one of {_ALLOWED_CLAIM_MODES}")
    if "asserted_scope" in ctx and not isinstance(ctx["asserted_scope"], str):
        raise ApiError(400, "invalid_context", "asserted_scope must be a string")
    try:
        return ScenarioContext(**ctx)
    except (TypeError, ValueError) as exc:
        raise ApiError(400, "invalid_context", str(exc)) from exc


def _audit_summary(audit: Sequence[Mapping[str, Any]]) -> dict:
    """把 emit audit 压成 UI 需要的计数（verified/degraded/rejected/uncited/speculation）。"""
    summary = {"verified": 0, "degraded": 0, "rejected": 0,
               "uncited": 0, "speculation": 0, "blocked": 0}
    for entry in audit or ():
        state = str(entry.get("state") or "")
        if state in summary:
            summary[state] += 1
        elif entry.get("type") == "claim" and entry.get("action") == "speculation":
            summary["speculation"] += 1
    return summary


def _repair_budget(policy: RepairPolicy) -> dict:
    return {
        "max_claims": policy.max_claims,
        "max_attempts_per_claim": policy.max_attempts_per_claim,
        "max_narrow_ops": policy.max_narrow_ops,
        "max_total_tokens": policy.max_total_tokens,
        "max_total_ms": policy.max_total_ms,
    }


def _repair_view(*, policy: RepairPolicy, state: str = "", reason: str = "",
                 report_audit: Optional[Mapping[str, Any]] = None,
                 injected: bool = False,
                 rejected_count: Optional[int] = None,
                 truncated_targets: int = 0) -> dict:
    """把 `run_repair` 的 audit（或未运行时的状态）压成 API 响应里的 `repair` 块。

    P6（SPEC §5）：`repair_attempts` / `tokens_spent` 必填（未尝试 = `null`，不是 0）；
    `narrowed_from` 在 `claims[i]` 内逐条给出（收窄前指纹 + 原引用锚点）。
    """
    audit = report_audit or {}
    document = dict(audit.get("document") or {})
    used = dict(audit.get("used") or {})
    final_state = state or str(document.get("repair_state") or "")
    final_reason = reason or str(document.get("reason") or "")
    claims = [dict(c) for c in (audit.get("claims") or ())]
    return {
        "enabled": bool(policy.enabled),
        "policy_version": str(policy.version),
        "state": final_state,
        "reason": final_reason,
        # 未尝试修复时写 null（不是 0）：区分"没修"与"修了 0 次模型调用"
        "repair_attempts": used.get("attempts"),
        "tokens_spent": used.get("tokens"),
        "generator": dict(audit.get("generator") or {
            "injected": bool(injected), "model": None,
        }),
        "budget": dict(audit.get("budget") or _repair_budget(policy)),
        "rejected_count": (document.get("rejected_count")
                           if rejected_count is None else int(rejected_count)),
        "truncated_targets": int(truncated_targets or document.get("truncated_targets") or 0),
        "claims": claims,
        "document": {
            "repaired_claims": int(document.get("repaired_claims") or 0),
            "recovered": int(document.get("recovered") or 0),
            "degraded_claims": int(document.get("degraded_claims") or 0),
            "dropped_claims": int(document.get("dropped_claims") or 0),
            "registers": dict(document.get("registers") or {}),
            "fallback_used": bool(document.get("fallback_used") or False),
            "repair_state": final_state,
            "reason": final_reason,
        },
    }


def _slot_forget(slot_store: Any, l0_id: str, *, emitted_at: str, reason: str) -> dict:
    result = slot_store.forget(l0_id, emitted_at=emitted_at, reason=reason)
    if isinstance(result, Mapping):
        return dict(result)
    return {
        "slot_ids": list(getattr(result, "slot_ids", ()) or ()),
        "invalidated": list(getattr(result, "invalidated", ()) or ()),
        "shredded": list(getattr(result, "shredded", ()) or ()),
        "already_forgotten": bool(getattr(result, "already_forgotten", False)),
    }


def _slot_summary(slot_store: Any) -> SlotStoreSummary:
    configured = bool(getattr(slot_store, "configured", True))
    if not configured:
        return SlotStoreSummary(configured=False)
    try:
        slot_ids = tuple(slot_store.slot_ids())
    except Exception as exc:  # 显式错误，不静默当 0
        return SlotStoreSummary(configured=True, error=f"{type(exc).__name__}: {exc}")
    counts = {"proposed": 0, "verified": 0, "rejected": 0, "invalidated": 0, "unknown": 0}
    for sid in slot_ids:
        try:
            status = str(slot_store.state(sid).get("status") or "unknown")
        except Exception:  # pragma: no cover - 单槽损坏不拖垮整体状态
            status = "unknown"
        counts[status if status in counts else "unknown"] += 1
    try:
        forgotten_l0 = sum(1 for l0 in slot_store.l0_ids()
                           if slot_store.is_forgotten(l0))
    except Exception:  # pragma: no cover - 部分实现无 l0_ids
        forgotten_l0 = 0
    return SlotStoreSummary(configured=True, total=len(slot_ids),
                            proposed=counts["proposed"], verified=counts["verified"],
                            rejected=counts["rejected"], invalidated=counts["invalidated"],
                            unknown=counts["unknown"], forgotten_l0=forgotten_l0)

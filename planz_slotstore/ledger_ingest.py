# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：把代理看到的**实际送达**内容按 L0 语义写入账本。

职责边界（D-PZ-13 / C6）
────────────────────────────────────────────────────────────────────────────
* 本模块属于代理层；`memory_kernel.AnchorLedger` 只负责存储/哈希/签名，
  **"已送达"的判定在本层**：`is_complete=True` 仅当上游正常结束且全部 SSE 增量写成功；
  `delivered_sha256 = sha256(拼接后的原始字节)`（NFC 归一前），与账本 `content_hash`
  （对 NFC 后 content）用途不同、不得混用。
* 用户轮按**幂等键**去重：客户端重试同一请求不会写出两条 user L0。
* 工具轮（internal-task，2026-11-22）：`role=tool` 的**工具输出**以 `speaker="tool"`、
  `modality="tool_result"` 入账（口径见 `docs/OPENCLAW-LIVE-TEST.md` §6）：
  - 工具输出是**机器产生**的，`memory_kernel.obligations.SPEAKER_SOURCE_TYPE` 把它归为
    `source_type="tool"`（非用户来源），**不能作为"用户断言"的作证**；
  - 空 assistant 工具轮（`finish_reason ∈ {tool_calls, function_call}` 且正文为空）
    **不落空记录**（`record_assistant()` 返回 `None`）；
  - 幂等：有 `tool_call_id` 按 call id（跨 episode 也幂等），否则按正文；
  - 默认上限不截断；`tool_output_max_chars>0` 时超长截断并追加**可见**标记（不静默删）。
* 代理**不做记忆抽取**：抽槽在 `extract_queue` 里异步做，L0 写入路径永不等待模型。

记账门槛（docs/LEDGER-AUDIT-2026-11-24.md R1–R6，2026-11-24）
────────────────────────────────────────────────────────────────────────────
审计结论：628 条 L0 里只有 25% 值得留（42% 流式片段、19% 运行时脚手架、11% 工具全文、
1% 空记录）。本模块只对新记录生效，**不迁移、不删历史**（见 `docs/MEMORY-FORGET-CONTRACT.md`）：

* R1 流式片段：`record_stream_fragment()` 严格模式**直接 no-op**（不写账本、不消耗 turn/id）；
* R2 脚手架剥离：`clean_user_content()` 去掉时间戳前缀 / `Conversation info:` /
  `⟦openclaw:ctx⟧` 块 / `Runtime:` 行 / 任务信封（`【问题】`、`【长任务续跑`…），
  清洗后为空或仍有无法确定归属的系统内容 → `None`（整条不记）；
* R3 空/寒暄：空、纯空白、≤8 字且命中寒暄词 → 不记；
* R4 工具输出：严格模式只写**指针 + ≤200 字摘要**，全文不入账；拿不到指针时 `ref=` 为空。
  **R4.1（2026-12-01，internal-task/internal-task）**：指针改成**纯文本**（首行 `[tool_pointer/2]`），并把
  执行类事实抽成 `facts:` 行（`path=…` / `exit_code=0`，封闭键表 + 确定性抽取，见
  :func:`tool_output_facts`）——路径在记录里是裸文本，可直接逐字引用，不必复制 JSON 转义；
  旧 JSON 记录不迁移、不改写（公理 1）；
* R5 assistant 最终答复：严格模式写入 `evidence_eligible=False`（默认不可作证据；
  本步只加字段与默认值，不改检索算法）；
* R6 去重：同一 `content_hash` 已在账本出现 → 不重复追加（user/tool 记录）。

总开关 `PLANZ_LEDGER_INGEST_STRICT`（默认 **开**；`0` = 精确恢复旧行为；非法值报错，
不静默兜底）。被门槛拦下/改写的记录按原因计数（`stream/scaffold/empty/chitchat/dup/tool_full`），
经只读函数 `ingest_stats()`（以及代理 `/health`）暴露。
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from memory_kernel.canon import digest, normalize, sha256_hex

from .tenant import DEFAULT_TENANT, validate_tenant_id

__all__ = [
    "CHITCHAT_MAX_CHARS",
    "CHITCHAT_WORDS",
    "DOMAIN_IDEM",
    "ENV_LEDGER_INGEST_STRICT",
    "INGEST_INDEX_FILE",
    "IngestResult",
    "LedgerIngestor",
    "MODALITY_STREAM",
    "MODALITY_TEXT",
    "MODALITY_TOOL",
    "SUPPRESS_REASONS",
    "TOOL_CALL_FINISH_REASONS",
    "TOOL_FACT_KEYS",
    "TOOL_FACT_MAX",
    "TOOL_FACT_NESTED_PATH_KEYS",
    "TOOL_FACT_TOTAL_MAX_CHARS",
    "TOOL_FACT_VALUE_MAX_CHARS",
    "TOOL_POINTER_KIND",
    "TOOL_POINTER_FORMAT_VERSION",
    "TOOL_POINTER_MARKER",
    "TOOL_SUMMARY_MAX_CHARS",
    "TOOL_TRUNCATED_MARKER",
    "clean_user_content",
    "clean_user_content_with_reason",
    "idempotency_key",
    "tool_idempotency_key",
    "tool_output_facts",
    "tool_output_summary",
]

#: 幂等索引文件（append-only；与账本同目录）
INGEST_INDEX_FILE = "ingest_index.jsonl"

#: 域分隔
DOMAIN_IDEM = b"MEM/SLOTSTORE/IDEM/v1"

#: 代理写入的 assistant 轮 modality（与参考实现一致）
MODALITY_STREAM = "assistant_stream"
MODALITY_TEXT = "text"
#: 工具输出轮 modality（`speaker="tool"`；source_type 派生见 memory_kernel.obligations）
MODALITY_TOOL = "tool_result"

#: 视为"工具轮"的 finish_reason（只用于"空 assistant 不落空记录"判定；C6 视为正常结束）
TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "function_call"})

#: 工具输出超长截断时追加的**可见**标记（不静默删内容；0 上限 = 不截断）
TOOL_TRUNCATED_MARKER = "\n[plan-z: tool output truncated at {kept} of {total} chars]"

# --------------------------------------------------------------------------- #
# 记账门槛（R1–R6）常量
# --------------------------------------------------------------------------- #
#: 记账门槛总开关：默认开（审计结论明确）；`0` = 精确恢复旧行为；非法值显式报错。
ENV_LEDGER_INGEST_STRICT = "PLANZ_LEDGER_INGEST_STRICT"

#: R3：寒暄词（大小写不敏感；只对 ≤ CHITCHAT_MAX_CHARS 的短文本生效）
CHITCHAT_WORDS: tuple[str, ...] = ("收到", "好", "嗯", "你好", "谢谢", "ok")
#: R3：寒暄判定的最大字符数（含标点；超长的一律当正文）
CHITCHAT_MAX_CHARS = 8

#: R4：工具摘要上限（字符数，含截断省略号）
TOOL_SUMMARY_MAX_CHARS = 200
#: R4：工具指针记录的 `kind` 取值（**旧 JSON 形态**用；R4.1 起新记录改用文本标记）
TOOL_POINTER_KIND = "tool_pointer"

#: R4.1：纯文本指针的版本标记（新记录首行；旧 JSON 记录没有它，审计据此区分）。
TOOL_POINTER_MARKER = "[tool_pointer/2]"
TOOL_POINTER_FORMAT_VERSION = 2

# --------------------------------------------------------------------------- #
# internal-task：执行类事实的结构化抽取（R4 的增量；只认 JSON 对象，不猜自然语言）
# --------------------------------------------------------------------------- #
#: 顶层封闭键表（按此顺序抽；只收 str/int/float/bool 标量）。
TOOL_FACT_KEYS: tuple[str, ...] = (
    "ok",
    "path",
    "target",
    "dir",
    "file",
    "artifact_id",
    "exit_code",
    "job_id",
    "url",
    "trash_id",
    "batch_id",
    "count",
    "dry_run",
)

#: 嵌套里再找路径的键（清单型结果 `{"items":[{"path":…}]}`）。
TOOL_FACT_NESTED_PATH_KEYS: frozenset[str] = frozenset({"path", "file", "target", "dir"})

#: facts 上限（条数 / 单值字符 / 总字符）：防止把工具全文换个形状搬进账本。
TOOL_FACT_MAX = 8
TOOL_FACT_VALUE_MAX_CHARS = 240
TOOL_FACT_TOTAL_MAX_CHARS = 900

_TOOL_FACT_MAX_DEPTH = 4
_TOOL_FACT_MAX_NODES = 200


def _tool_fact_value(value: Any) -> Optional[str]:
    """标量 → 事实文本；布尔写成 true/false，其它类型/超长值一律 None（不截半条路径）。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or len(text) > TOOL_FACT_VALUE_MAX_CHARS:
            return None
        if "\n" in text or "\r" in text:
            # 纯文本指针一行一条事实：带换行的值会伪造行，直接跳过。
            return None
        return text
    return None


def _collect_nested_path_facts(obj: Any, depth: int, state: dict) -> None:
    """有界遍历（深度/节点数封顶），收集嵌套的 path/file/target/dir。"""
    if depth > _TOOL_FACT_MAX_DEPTH or state["nodes"] >= _TOOL_FACT_MAX_NODES:
        return
    state["nodes"] += 1
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and key in TOOL_FACT_NESTED_PATH_KEYS:
                text = _tool_fact_value(value)
                if text is not None:
                    state["candidates"].append(f"{key}={text}")
            elif isinstance(value, (dict, list)):
                _collect_nested_path_facts(value, depth + 1, state)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _collect_nested_path_facts(item, depth + 1, state)


def tool_output_facts(content: str) -> list[str]:
    """internal-task：从工具输出里抽**执行类事实**（确定性；只认 JSON 对象）。

    * 顶层 ``TOOL_FACT_KEYS`` → ``key=value``（布尔/数字/短字符串）；
    * 嵌套的 ``path``/``file``/``target``/``dir``（清单型结果）→ 依次补到上限；
    * 不是 JSON 对象、值不是标量/超长、或一条都没有 → 返回 ``[]``；
      调用方据此**不加 ``facts`` 键**，非 JSON 输出的旧形状逐字节不变。

    纪律：不解析自然语言、不调模型、不做模糊匹配——只做字段搬运。
    """
    if not isinstance(content, str):
        raise TypeError(f"content must be str, got {type(content).__name__}")
    text = content.strip()
    if not text or text[0] not in "{[":
        return []
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, dict):
        return []

    facts: list[str] = []
    seen: set[str] = set()
    for key in TOOL_FACT_KEYS:
        if key not in parsed:
            continue
        value = _tool_fact_value(parsed[key])
        if value is None:
            continue
        fact = f"{key}={value}"
        if fact not in seen:
            facts.append(fact)
            seen.add(fact)

    if len(facts) < TOOL_FACT_MAX:
        state: dict = {"nodes": 0, "candidates": []}
        _collect_nested_path_facts(parsed, 0, state)
        for candidate in state["candidates"]:
            if candidate in seen:
                continue
            facts.append(candidate)
            seen.add(candidate)
            if len(facts) >= TOOL_FACT_MAX:
                break

    capped: list[str] = []
    total = 0
    for fact in facts:
        if total + len(fact) > TOOL_FACT_TOTAL_MAX_CHARS:
            break
        capped.append(fact)
        total += len(fact)
    return capped

#: 被记账门槛拦下/改写的原因（封闭词表；`ingest_stats()["suppressed"]` 的键）
SUPPRESS_REASONS: tuple[str, ...] = (
    "stream",      # R1 流式片段
    "scaffold",    # R2 纯脚手架 / 无法确定人类正文
    "empty",       # R3 空 / 纯空白
    "chitchat",    # R3 短寒暄
    "dup",         # R6 内容哈希已存在
    "tool_full",   # R4 工具全文未入账（只留指针+摘要）
)

# R2：宿主注入的载体信封标记（OpenClaw：时间戳 + Conversation info + ctx 块 + Runtime 尾巴）
_CARRIER_MARKERS: tuple[str, ...] = ("⟦openclaw:ctx⟧", "Conversation info:")
#: 信封尾部行（从行首匹配，整行剥掉）
_RUNTIME_LINE_PREFIX = "Runtime:"
#: 单行时间戳前缀（`[Wed 2026-11-18 17:22 GMT+8]` 之类；可连续多段）
_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\s*\["
    r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|星期[一二三四五六日天])?[a-z]*\s*"
    r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?"
    r"(?:\s*(?:GMT|UTC)?[+-]?\d{1,2}(?::?\d{2})?)?"
    r"\s*\]\s*",
    re.IGNORECASE,
)
#: R2：任务信封标记；出现且无法确定"人类可读请求正文" → 整条不记
_TASK_MARKERS: tuple[str, ...] = (
    "【问题】", "【证据】", "【上传资料", "【交付", "【资料", "【长任务续跑",
)
#: R2：长任务续跑信封里承载用户目标的行前缀（目标以 JSON 字符串字面量给出）
_LONG_TASK_MARKER = "【长任务续跑"
_OBJECTIVE_MARKER = "目标（JSON 字符串）："
#: R2：`【问题】` 之后"下一个指令块"的开头（任意 `【…】`，同一行内）；同处配
#: `_BLOCK_OPEN_RE` 做正文截断。工作台真实形态：
#: `【上传资料…】【问题】用户原话\n【交付】直接回答\n【资料】…`——
#: 只取 `【问题】` 与下一个指令块之间的正文，指令块本身剥掉不记。
_BLOCK_OPEN_RE = re.compile(r"【[^】\n]+】")
#: 已知指令块标签前缀：即使与正文同一行紧贴（`正文【交付】…`）也认定为指令块。
#: 未知标签只有在**行首/空白之后**才当指令块——避免把用户自己写的 `【重点】` 误当注入。
_DIRECTIVE_LABELS: tuple[str, ...] = (
    "问题", "交付", "资料", "证据", "上传资料", "长任务续跑",
)


def _find_next_directive_block(text: str) -> int:
    """`【问题】` 之后下一个**指令块**的起始下标；没有 → -1（纯函数，确定性）。"""
    for match in _BLOCK_OPEN_RE.finditer(text):
        label = match.group(0)[1:-1].strip()
        if any(label.startswith(prefix) for prefix in _DIRECTIVE_LABELS):
            return match.start()
        start = match.start()
        if start == 0 or text[start - 1] in " \t\r\n":
            return start
    return -1


def tool_output_summary(content: str, limit: int = TOOL_SUMMARY_MAX_CHARS) -> str:
    """R4：工具输出摘要（确定性、纯函数；空白折叠后取前 ``limit`` 字，超长留 `…`）。"""
    if not isinstance(content, str):
        raise TypeError(f"content must be str, got {type(content).__name__}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive int, got {limit!r}")
    text = " ".join(content.split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _strip_runtime_and_timestamps(text: str) -> tuple[str, bool]:
    """剥掉行首时间戳前缀与 `Runtime:` 整行；返回 (剩余文本, 是否剥过东西)。"""
    touched = False
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line
        while True:
            match = _TIMESTAMP_PREFIX_RE.match(stripped)
            if match is None:
                break
            stripped = stripped[match.end():]
            touched = True
        if stripped.lstrip().startswith(_RUNTIME_LINE_PREFIX):
            touched = True
            continue
        lines.append(stripped)
    return "\n".join(lines), touched


def _strip_carrier_envelope(text: str) -> tuple[Optional[str], bool]:
    """R2：保守剥离载体信封（`Conversation info:` / `⟦openclaw:ctx⟧` + 围栏块 + Runtime 尾巴）。

    返回 ``(人类文本 | None, 是否命中信封)``：

    * 没命中标记 → 原样返回、``False``；
    * 命中但**无法可靠定位围栏块边界** → ``None``（宁可整条不记，也不把系统内容当用户发言）；
    * 命中且能定位 → 取围栏块之后、`Runtime:` 之前的正文；为空 → ``None``。

    与 `protocols.strip_carrier_envelope()` 的区别（刻意如此）：
    后者剥完为空会**回退原文**（宁可留噪音也不丢人话）；记账门槛要求相反——
    回退原文会把整段系统上下文当用户发言记下来，所以这里返回 ``None``。
    """
    positions = [text.find(marker) for marker in _CARRIER_MARKERS if marker in text]
    if not positions:
        return text, False
    marker_pos = min(positions)
    fence_open = text.find("```", marker_pos)
    if fence_open == -1:
        return None, True
    fence_close = text.find("```", fence_open + 3)
    if fence_close == -1:
        return None, True
    body = text[fence_close + 3:]
    body, _ = _strip_runtime_and_timestamps(body)
    # 信封之后不该再有信封标记（有 = 形状不认识 → 不记）
    if any(marker in body for marker in _CARRIER_MARKERS):
        return None, True
    body = body.strip()
    return (body or None), True


def _extract_long_task_request(text: str) -> Optional[str]:
    """从 `【长任务续跑 …】` 信封里取"人类可读的请求正文"（`目标（JSON 字符串）：`）。

    拿不到可解析的目标字符串 → ``None``（整条不记，不猜）。
    """
    marker_pos = text.find(_OBJECTIVE_MARKER)
    if marker_pos == -1:
        return None
    rest = text[marker_pos + len(_OBJECTIVE_MARKER):]
    line = rest.splitlines()[0].strip() if rest.splitlines() else ""
    if not line:
        return None
    try:
        objective = json.loads(line)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(objective, str) or not objective.strip():
        return None
    return objective.strip()


def _strip_task_envelope(text: str) -> tuple[Optional[str], bool]:
    """R2：剥任务信封；返回 (人类可读正文 | None, 是否命中任务标记)。

    规则（2026-11-24 修正"过度抑制"后，工作台真实形态）::

        【上传资料 · a.txt · 片段 1】
        引用片段

        【问题】用 list_files 看 workspace 里有什么
        【交付】直接回答
        【资料】…

    * `【长任务续跑 …】`（整条以它开头）：只保留 `目标（JSON 字符串）：` 里的请求正文；
      解析失败 → None；
    * 含 `【问题】`：取**最后一处** `【问题】` 之后、到下一个 `【…】` 指令块**之前**的正文
      （指令块本身剥掉）；正文为空 → None；
    * 没有 `【问题】`、但整条**以指令块开头**（纯 `【交付】…` / `【证据】…` 等）：None；
    * 其余情况（标记只是出现在正文里，例如用户问"本轮【证据】是什么"）→ 原样返回、不改，
      不把正常用户发言判成脚手架。

    关键修正：旧实现一旦在 `【问题】` 之后看到任何任务标记就整条判 scaffold，
    导致**所有带【交付】指令块的工作台用户消息都不入账**（真用户陈述丢失）。
    """
    stripped = text.strip()
    if stripped.startswith(_LONG_TASK_MARKER):
        objective = _extract_long_task_request(stripped)
        return (objective, True) if objective is not None else (None, True)
    question_pos = stripped.rfind("【问题】")
    if question_pos != -1:
        body = stripped[question_pos + len("【问题】"):]
        block_pos = _find_next_directive_block(body)
        if block_pos != -1:
            body = body[:block_pos]
        body = body.strip()
        return (body or None), True
    if any(stripped.startswith(marker) for marker in _TASK_MARKERS):
        # 纯指令块（整条只有【交付】… / 【证据】… / 【上传资料…】）：没有人类正文 → 不记
        return None, True
    if any(marker in stripped for marker in _TASK_MARKERS):
        # 标记只是出现在正文里：这是用户发言，不是注入信封（不误杀）
        return text, False
    return text, False


def _clean_user_content_r2(text: str) -> tuple[Optional[str], Optional[str]]:
    """R2 清洗的纯函数实现：``(人类正文 | None, 拦截原因 empty/scaffold | None)``。

    三种剥离（载体信封 / 任务信封 / 时间戳+Runtime 行）会互相改变形状
    （例如 `"[时间戳] 【交付】…"`：先剥时间戳才看得出整条是纯指令块），
    因此**迭代到收敛**（最多 4 轮，确定性；正常输入 1–2 轮即稳定）。
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text.strip():
        return None, "empty"
    cleaned = text.strip()
    touched_scaffold = False
    for _pass in range(4):
        changed = False
        next_text, hit = _strip_carrier_envelope(cleaned)
        touched_scaffold = touched_scaffold or hit
        if next_text is None:
            return None, "scaffold" if touched_scaffold else "empty"
        if next_text != cleaned:
            cleaned, changed = next_text, True
        next_text, hit = _strip_task_envelope(cleaned)
        touched_scaffold = touched_scaffold or hit
        if next_text is None:
            return None, "scaffold" if touched_scaffold else "empty"
        if next_text != cleaned:
            cleaned, changed = next_text, True
        next_text, hit = _strip_runtime_and_timestamps(cleaned)
        touched_scaffold = touched_scaffold or hit
        if next_text != cleaned:
            cleaned, changed = next_text, True
        if not changed:
            break
    cleaned = cleaned.strip()
    if cleaned and any(marker in cleaned for marker in _CARRIER_MARKERS):
        # 剥过一轮后仍有信封标记 = 形状不认识（多段注入等）→ 不猜
        return None, "scaffold"
    if not cleaned:
        return None, "scaffold" if touched_scaffold else "empty"
    return cleaned, None


def _clean_user_content_with_reason(text: str) -> tuple[Optional[str], Optional[str]]:
    """R2 清洗 + R3 准入的完整实现：``(可记账的人类正文 | None, 拦截原因 | None)``。"""
    cleaned, reason = _clean_user_content_r2(text)
    if cleaned is None:
        return None, reason
    if _is_chitchat(cleaned):
        return None, "chitchat"
    return cleaned, None


def _is_chitchat(text: str) -> bool:
    """R3：≤8 字且命中寒暄词（去掉首尾标点后判定）。"""
    candidate = text.strip().strip("。！？!?，,、；;：:…~～.· \t\r\n")
    if not candidate or len(candidate) > CHITCHAT_MAX_CHARS:
        return False
    lowered = candidate.lower()
    for word in CHITCHAT_WORDS:
        if word == "ok":
            if "ok" in lowered:
                return True
        elif word in candidate:
            return True
    return False


def clean_user_content(text: str) -> Optional[str]:
    """R2 用户内容**清洗**（纯函数、确定性、无 I/O）：返回人类正文或 ``None``。

    ``None`` 只会出现在 R2 层：输入为空 / 纯脚手架 / 信封无法可靠拆出人类正文；
    此时**不该记**（实现保守优先：宁可少记，不可把系统内容当用户发言记）。

    分层说明：R3（空/寒暄）是**入账准入**规则、不属于清洗，由
    `clean_user_content_with_reason()`（`record_user()` 使用）在其后叠加。
    因此 ``clean_user_content("你好") == "你好"``（清洗没弄丢人话），而整条入账仍会被
    R3 拦下；`None` 的单向契约始终成立（返回 None → 绝不入账）。
    """
    cleaned, _reason = _clean_user_content_r2(text)
    return cleaned


def clean_user_content_with_reason(text: str) -> tuple[Optional[str], Optional[str]]:
    """R2 清洗 + R3 准入的完整用户内容门槛：``(可记账正文 | None, 拦截原因 | None)``。

    原因词表是封闭的：``scaffold`` / ``empty`` / ``chitchat``（`record_user()` 用它分类计数，
    并经 `ingest_stats()` 暴露）。
    """
    return _clean_user_content_with_reason(text)


@dataclass(frozen=True)
class IngestResult:
    """一次入账结果。`record is None` 只出现在"幂等命中但账本里查不到"的异常路径。

    记账门槛（R1–R6）下新增两种"没有写账本"的结果：
    * `suppressed` 非空 + `record is None`：整条被门槛拦下（`stream/scaffold/empty/chitchat/dup`），
      `duplicate=True` 表示"没有追加"（不是幂等命中，幂等命中另有 `l0_id`）；
    * `suppressed == "tool_full"` + `record` 非空：记录已写，但只写了指针+摘要
      （全文按 R4 未入账）。
    """

    record: Any
    duplicate: bool
    idem_key: str
    role: str
    l0_id: Optional[str]
    #: 工具输出是否被上限截断（默认 False；截断时内容末尾有 `TOOL_TRUNCATED_MARKER`）
    truncated: bool = False
    #: 被记账门槛拦下/改写的原因（`SUPPRESS_REASONS` 之一；默认 None = 未被门槛处理）
    suppressed: Optional[str] = None

    @property
    def appended(self) -> bool:
        return not self.duplicate


def idempotency_key(
    *,
    source_id: str,
    episode_id: str,
    role: str,
    raw_text: str,
    request_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> str:
    """user 轮的幂等键（含租户命名空间；`local` 与引入租户前的键**逐字节一致**）。

    * 有显式 `request_id`（客户端重试复用）→ 按请求 id 去重；
    * 否则按 `(source, episode, role, 原始字节文本)` 去重；
    * 非 local 租户：在摘要域里加入 tenant_id，避免不同租户相同文本互相去重/串键。

    已知限制（v0）：没有 turn 语义时，同一会话里**逐字相同**的两句话会被当成重试。
    需要区分时由客户端提供 `X-PlanZ-Request-Id`（见 `docs/PLANZ-SLOTSTORE.md`）。
    """
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be str, got {type(raw_text).__name__}")
    tenant = validate_tenant_id(tenant_id)
    if request_id:
        if tenant == DEFAULT_TENANT:
            return digest(DOMAIN_IDEM, "request", str(request_id), role)
        return digest(DOMAIN_IDEM, "tenant", tenant, "request", str(request_id), role)
    if tenant == DEFAULT_TENANT:
        return digest(DOMAIN_IDEM, "content", str(source_id), str(episode_id), str(role), raw_text)
    return digest(
        DOMAIN_IDEM, "tenant", tenant, "content",
        str(source_id), str(episode_id), str(role), raw_text,
    )


def tool_idempotency_key(
    *,
    raw_text: str,
    tool_call_id: Optional[str] = None,
    source_id: str = "",
    episode_id: str = "",
    tenant_id: Optional[str] = None,
) -> str:
    """工具输出的幂等键（internal-task）。

    * **有 `tool_call_id`** → 只按 `(tenant, tool_call_id)` 去重，**不掺 source/episode**：
      真实产品会把整段历史（含旧工具结果）在后续每个请求里重发，而 episode 推断在长会话
      compaction 时可能变（`docs/PLANZ-SLOTSTORE.md` §3.4 已知限制）——掺进 episode 会让
      同一条工具输出换一个键、重复入账。代价：客户端复用 call id（违反协议）会被当成重试。
    * 没有 `tool_call_id` → 退回 `(tenant, source, episode, 正文)`，与 user 轮同一套语义。
    """
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be str, got {type(raw_text).__name__}")
    tenant = validate_tenant_id(tenant_id)
    if tool_call_id:
        if tenant == DEFAULT_TENANT:
            return digest(DOMAIN_IDEM, "tool", "call", str(tool_call_id))
        return digest(DOMAIN_IDEM, "tenant", tenant, "tool", "call", str(tool_call_id))
    if tenant == DEFAULT_TENANT:
        return digest(
            DOMAIN_IDEM, "tool", "content", str(source_id), str(episode_id), raw_text,
        )
    return digest(
        DOMAIN_IDEM, "tenant", tenant, "tool", "content",
        str(source_id), str(episode_id), raw_text,
    )


class LedgerIngestor:
    """账本写入器：串行化 append + 幂等索引（进程内线程安全）。

    索引是 append-only JSONL（`ingest_index.jsonl`），只存 `idem_key → l0_id` 映射；
    重启后重新加载，因此代理重启不会把同一请求写两遍。

    工具轮（internal-task）：`tool_ingest=True` 时 `record_tool_output()` 可用，
    且空 assistant 工具轮由 `record_assistant()` 抑制（返回 `None`，不写空记录）；
    `tool_ingest=False` = 精确恢复 v0 行为（工具输出不入账、空 assistant 照旧写）。

    记账门槛（R1–R6）：`strict=True`（默认，`PLANZ_LEDGER_INGEST_STRICT` 缺省开）时
    执行流式片段拦截 / 脚手架清洗 / 空与寒暄拦截 / 工具指针化 / assistant
    `evidence_eligible=False` / 内容哈希去重；`strict=False` = 精确恢复旧行为。
    """

    def __init__(
        self,
        ledger,
        *,
        index_path: os.PathLike | str | None = None,
        clock: Optional[Callable[[], str]] = None,
        tenant_id: Optional[str] = None,
        tool_ingest: bool = True,
        tool_output_max_chars: int = 0,
        strict: bool = True,
    ) -> None:
        if not isinstance(strict, bool):
            raise ValueError(f"strict must be a bool, got {strict!r}")
        self._ledger = ledger
        self._tenant_id = validate_tenant_id(tenant_id)
        self._index_path = Path(index_path) if index_path is not None else None
        self._clock = clock
        self._lock = threading.RLock()
        self._index: dict[str, str] = {}
        self._hits = 0
        self._tool_ingest = bool(tool_ingest)
        if isinstance(tool_output_max_chars, bool) or not isinstance(tool_output_max_chars, int):
            raise ValueError(
                "tool_output_max_chars must be an int (0 = unlimited), "
                f"got {tool_output_max_chars!r}"
            )
        if tool_output_max_chars < 0:
            raise ValueError(
                f"tool_output_max_chars must be >= 0, got {tool_output_max_chars!r}"
            )
        self._tool_output_max_chars = int(tool_output_max_chars)
        self._suppressed_empty_rounds = 0
        self._strict = strict
        #: R6：账本里已出现的 content_hash → l0_id（进程启动时只读一次；不迁移历史）
        self._content_hashes: dict[str, str] = {}
        self._suppressed: dict[str, int] = {reason: 0 for reason in SUPPRESS_REASONS}
        #: 门槛之前就被丢弃的用户轮（代理层 `extract_user_text()` 返回 None 之类）：
        #: 不是 clean 门槛拦的，所以单独计数——保证"用户消息没入账"永远可观测、不静默。
        self._pre_ingest_skips: dict[str, int] = {}
        self._load_index()
        if self._strict:
            self._index_content_hashes()

    # ------------------------------------------------------------------ 属性
    @property
    def ledger(self):
        return self._ledger

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def is_local_tenant(self) -> bool:
        return self._tenant_id == DEFAULT_TENANT

    def index_entries(self) -> dict[str, str]:
        return dict(self._index)

    def idempotency_hits(self) -> int:
        return self._hits

    @property
    def tool_ingest(self) -> bool:
        """工具轮入账开关（`PLANZ_TOOL_INGEST`；False = v0 行为）。"""
        return self._tool_ingest

    @property
    def tool_output_max_chars(self) -> int:
        return self._tool_output_max_chars

    def suppressed_empty_rounds(self) -> int:
        """被"空 assistant 工具轮不落空记录"口径抑制的条数（进程内计数，供测试/观测）。"""
        return self._suppressed_empty_rounds

    @property
    def strict(self) -> bool:
        """记账门槛总开关（`PLANZ_LEDGER_INGEST_STRICT`；False = 旧的宽松行为）。"""
        return self._strict

    def ingest_stats(self) -> dict:
        """只读统计：严格开关 + 各原因累计拦截/改写计数（供测试与 `/health` 观测）。

        口径：
        * `stream`/`scaffold`/`empty`/`chitchat`：整条**未写账本**；
        * `dup`：未写账本，因为**内容已在账本**——含 R6 的 `content_hash` 命中与
          既有幂等索引命中（同请求重试 / 同一 call id 重发）；
        * `tool_full`：记录已写（指针+摘要），但工具**全文未入账**（R4 改写）。
        * `assistant_empty_tool_round`：空 assistant 工具轮被抑制（internal-task，独立口径）；
        * `pre_ingest_skipped`：**还没到 clean 门槛就被代理层丢弃**的用户轮
          （`note_pre_ingest_skip()` 记账，例如 `extract_user_text()` 返回 None）——
          这类丢弃以前完全静默，现在与门槛内抑制一样可观测。
        计数是进程内累计值（重启归零），不落盘、不影响账本链。
        """
        with self._lock:
            suppressed = dict(self._suppressed)
            pre_ingest = dict(self._pre_ingest_skips)
            return {
                "strict": self._strict,
                "suppressed": suppressed,
                "total_suppressed": int(sum(suppressed.values())),
                "assistant_empty_tool_round": int(self._suppressed_empty_rounds),
                "pre_ingest_skipped": pre_ingest,
                "pre_ingest_skipped_total": int(sum(pre_ingest.values())),
                **suppressed,
            }

    def note_pre_ingest_skip(self, reason: str = "extract_none") -> None:
        """记账一次"用户轮还没到门槛就被丢弃"（代理层调用；**可观测，不静默**）。

        典型场景：`protocols.extract_user_text()` 返回 None（没有可解析的 user 文本 /
        全部候选消息都被 `PLANZ_USER_SKIP_PREFIXES` 跳过）。这类丢弃不经过
        `clean_user_content_*`，所以必须单独累计，否则"用户消息没入账"查不出原因。
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("pre-ingest skip reason must be a non-empty str")
        key = reason.strip()
        with self._lock:
            self._pre_ingest_skips[key] = self._pre_ingest_skips.get(key, 0) + 1

    def _now(self) -> str:
        if self._clock is not None:
            return str(self._clock())
        from .slot_store import utc_now_iso

        return utc_now_iso()

    # ------------------------------------------------------------------ 写入
    def next_turn_index(self, *, source_id: str, episode_id: str) -> int:
        """`(source, episode)` 下一条轮的序号（确定性：按账本已存记录的最大值 + 1）。"""
        highest = -1
        for record in getattr(self._ledger, "records", ()):
            if str(getattr(record, "source_id", "")) != str(source_id):
                continue
            if str(getattr(record, "episode_id", "")) != str(episode_id):
                continue
            try:
                highest = max(highest, int(getattr(record, "turn_index", 0)))
            except (TypeError, ValueError):
                continue
        return highest + 1

    def record_user(
        self,
        content: str,
        *,
        source_id: str,
        episode_id: str,
        turn_index: Optional[int] = None,
        request_id: Optional[str] = None,
        emitted_at: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> IngestResult:
        """用户轮入账（幂等）。`content` 必须是**原始字节文本**（NFC 前，由账本归一）。

        `strict=True` 时先过 R2（脚手架剥离）+ R3（空/寒暄）门槛：
        拦下 → `IngestResult(record=None, duplicate=True, suppressed=<原因>)`，**不写账本**、
        **不消耗 turn 序号**；通过 → 用**清洗后**的正文入账与计算幂等键（R2 的目的就是
        不把元数据写进 L0）。`strict=False` 时与旧行为逐字节一致（原文入账）。

        `session_id`（第 3 步来源标注）：代理从请求头 `X-Agent-Session` 读到的**工作台会话 id**；
        省略（None）时不写该字段（旧记录逐字节不变）。
        """
        if self._strict:
            cleaned, reason = clean_user_content_with_reason(content)
            if cleaned is None:
                self._count_suppressed(reason)
                return IngestResult(
                    record=None, duplicate=True, idem_key="", role="user",
                    l0_id=None, suppressed=reason,
                )
            content = cleaned
        key = idempotency_key(
            source_id=source_id, episode_id=episode_id, role="user",
            raw_text=content, request_id=request_id, tenant_id=self._tenant_id,
        )
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                record = self._try_get(existing)
                self._hits += 1
                if self._strict:
                    # R6 口径的"重复"包含既有幂等索引命中（同请求重试/同内容重发）
                    self._suppressed["dup"] += 1
                return IngestResult(
                    record=record, duplicate=True, idem_key=key, role="user",
                    l0_id=existing,
                )
            if self._strict:
                # R6：同一 content_hash 已在账本出现 → 不重复追加（读历史一次，见 __init__）
                existing_id = self._content_hashes.get(
                    sha256_hex(normalize(content).encode("utf-8"))
                )
                if existing_id is not None:
                    self._suppressed["dup"] += 1
                    return IngestResult(
                        record=None, duplicate=True, idem_key=key, role="user",
                        l0_id=existing_id, suppressed="dup",
                    )
            if turn_index is None:
                turn_index = self.next_turn_index(source_id=source_id, episode_id=episode_id)
            occurred_at = emitted_at or self._now()
            record = self._ledger.append(
                content,
                source_id=source_id,
                episode_id=episode_id,
                turn_index=int(turn_index),
                speaker="user",
                modality=MODALITY_TEXT,
                occurred_at=occurred_at,
                session_id=session_id,
            )
            self._record_index(key, record.id, occurred_at, role="user")
            if self._strict:
                self._content_hashes[record.content_hash] = record.id
            return IngestResult(
                record=record, duplicate=False, idem_key=key, role="user", l0_id=record.id,
            )

    def record_assistant(
        self,
        delivered_text: str,
        *,
        source_id: str,
        episode_id: str,
        turn_index: int,
        is_complete: bool,
        finish_reason: str,
        delivered_sha256: str,
        modality: str = MODALITY_TEXT,
        emitted_at: Optional[str] = None,
        tool_round: bool = False,
        session_id: Optional[str] = None,
    ) -> Optional[Any]:
        """assistant 轮入账（C6 三元组原子写入）。`delivered_text` 是实际送达的原始文本。

        账本会做 NFC 后再算 `content_hash`；`delivered_sha256` 覆盖 NFC 前的原始字节。

        **空工具轮不落空记录**（internal-task）：`tool_ingest=True` 且
        `delivered_text == ""` 且 `is_complete is True` 且本轮是工具轮
        （`tool_round=True` 或 `finish_reason ∈ TOOL_CALL_FINISH_REASONS`）→ 返回 `None`，
        不写任何记录。`tool_round` 是响应里**观测到工具调用增量**（`finish_reason` 缺失的
        非规范上游也能识别）；它不改变 `finish_reason`（C6 口径冻结，不发明结束原因）。
        理由：这条"记录"只有空正文，没有任何可引用内容，却会占用 turn 序号、干扰采纳邻接解析
        （`verify.resolve_adoption_target` 会把它当成"最后一个 assistant"而拒绝合法提案）。
        **失败/断流的空 assistant 不受影响**（`is_complete=False` 仍照旧入账，那是审计证据）。

        **记账门槛（R5，`strict=True`）**：所有 assistant 记录写入 `evidence_eligible=False`
        （最终答复**默认不作为检索证据**，只作为会话历史；本步不改检索算法）。
        `strict=True` 且空正文的**正常完成**轮 → 按 R3 不落空记录（返回 `None`）；
        失败/断流的空 assistant 仍保留（C6 审计证据，同上）。

        `session_id`（第 3 步来源标注）：工作台会话 id，省略（None）时不写该字段。
        """
        if not isinstance(is_complete, bool):
            raise ValueError(f"is_complete must be bool, got {type(is_complete).__name__}")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise ValueError("finish_reason must be a non-empty str")
        if (
            self._tool_ingest
            and is_complete
            and not delivered_text
            and (bool(tool_round) or finish_reason in TOOL_CALL_FINISH_REASONS)
        ):
            with self._lock:
                self._suppressed_empty_rounds += 1
            return None
        if (
            self._strict
            and is_complete
            and isinstance(delivered_text, str)
            and not delivered_text.strip()
        ):
            # R3：正常完成但正文为空白 → 不落空记录（失败/断流的空记录不在此列）
            self._count_suppressed("empty")
            return None
        with self._lock:
            append_kwargs: dict[str, Any] = {}
            if self._strict:
                append_kwargs["evidence_eligible"] = False
            record = self._ledger.append(
                delivered_text,
                source_id=source_id,
                episode_id=episode_id,
                turn_index=int(turn_index),
                speaker="assistant",
                modality=modality,
                is_complete=is_complete,
                finish_reason=finish_reason,
                delivered_sha256=str(delivered_sha256),
                occurred_at=emitted_at or self._now(),
                session_id=session_id,
                **append_kwargs,
            )
        return record

    def record_tool_output(
        self,
        content: str,
        *,
        source_id: str,
        episode_id: str,
        turn_index: Optional[int] = None,
        tool_call_id: Optional[str] = None,
        emitted_at: Optional[str] = None,
        tool_name: Optional[str] = None,
        ref: Optional[str] = None,
        tool: Optional[str] = None,
        pointer: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> IngestResult:
        """工具输出入账（internal-task；幂等）。

        口径（`docs/OPENCLAW-LIVE-TEST.md` §6，`strict=False` 的旧行为）：
        * `speaker="tool"` + `modality="tool_result"` → 派生 `source_type="tool"`（非用户来源）；
        * 正文**逐字**入账（不做载荷级改写；`tool_output_max_chars>0` 时超长截断并追加
          `TOOL_TRUNCATED_MARKER` 可见标记，`IngestResult.truncated=True`）；
        * 空正文 → `ValueError`：**工具轮不产生空记录**（调用方应先过滤）；
        * `tool_call_id` 存在时跨请求/跨 episode 幂等；否则按正文+源+会话幂等。

        **记账门槛（R4.1，`strict=True`，默认）**：全文**不入账**，只写纯文本指针：
        ```
        [tool_pointer/2]
        tool=<名>
        ref=<指针>
        facts:
          path=<...>
        summary: ≤200字
        ```
        * `tool_name`：工具名（`extract_tool_names()` 从请求的 tool_calls/tool_use 取）；
        * `ref`：产物/作业/账本指针；缺省用 `tool_call_id`（可按它在会话历史里回查）；
          两者都没有 → 值为空（只留摘要，不假装有指针）；
        * `facts`：执行类事实（见 :func:`tool_output_facts`），没有就不出这一段；
        * 兼容别名：`tool=`（等价 `tool_name=`）、`pointer=`（等价 `ref=`）。
        * 空/纯空白工具输出 → 不记（`suppressed="empty"`），不是空记录。
        派生的 `speaker/modality` 不变（`source_type="tool"` 语义不变）。

        `session_id`（第 3 步来源标注）：工作台会话 id，省略（None）时不写该字段。
        """
        if not isinstance(content, str):
            raise TypeError(f"content must be str, got {type(content).__name__}")
        if not content:
            raise ValueError(
                "tool output must be non-empty: empty tool turns never produce an L0 record"
            )
        if not self._tool_ingest:
            raise RuntimeError(
                "tool ingest is disabled (PLANZ_TOOL_INGEST=0); refusing to write tool L0"
            )
        # 兼容别名：指针记录的 JSON 契约键就是 `tool` / `ref`，两种叫法都收（冲突显式报错）
        if tool is not None:
            if tool_name is not None and tool_name != tool:
                raise ValueError("tool/tool_name conflict: give only one value")
            tool_name = tool
        if pointer is not None:
            if ref is not None and ref != pointer:
                raise ValueError("pointer/ref conflict: give only one value")
            ref = pointer
        if tool_name is not None and not isinstance(tool_name, str):
            raise TypeError(f"tool_name must be str or None, got {type(tool_name).__name__}")
        if ref is not None and not isinstance(ref, str):
            raise TypeError(f"ref must be str or None, got {type(ref).__name__}")
        if self._strict and not content.strip():
            self._count_suppressed("empty")
            return IngestResult(
                record=None, duplicate=True, idem_key="", role="tool",
                l0_id=None, suppressed="empty",
            )
        key = tool_idempotency_key(
            raw_text=content,
            tool_call_id=tool_call_id,
            source_id=source_id,
            episode_id=episode_id,
            tenant_id=self._tenant_id,
        )
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                record = self._try_get(existing)
                self._hits += 1
                if self._strict:
                    # R6 口径的"重复"包含既有幂等索引命中（同一 call id 重发）
                    self._suppressed["dup"] += 1
                return IngestResult(
                    record=record, duplicate=True, idem_key=key, role="tool",
                    l0_id=existing,
                )
            if self._strict:
                stored = self._render_tool_pointer(
                    content, tool_name=tool_name,
                    pointer=ref if ref is not None else tool_call_id,
                )
                truncated = False
            else:
                stored, truncated = self._apply_tool_output_cap(content)
            if self._strict:
                existing_id = self._content_hashes.get(
                    sha256_hex(normalize(stored).encode("utf-8"))
                )
                if existing_id is not None:
                    self._suppressed["dup"] += 1
                    return IngestResult(
                        record=None, duplicate=True, idem_key=key, role="tool",
                        l0_id=existing_id, suppressed="dup",
                    )
            if turn_index is None:
                turn_index = self.next_turn_index(
                    source_id=source_id, episode_id=episode_id,
                )
            occurred_at = emitted_at or self._now()
            record = self._ledger.append(
                stored,
                source_id=source_id,
                episode_id=episode_id,
                turn_index=int(turn_index),
                speaker="tool",
                modality=MODALITY_TOOL,
                occurred_at=occurred_at,
                session_id=session_id,
            )
            self._record_index(
                key, record.id, occurred_at, role="tool", tool_call_id=tool_call_id,
            )
            if self._strict:
                self._content_hashes[record.content_hash] = record.id
                self._suppressed["tool_full"] += 1
                return IngestResult(
                    record=record, duplicate=False, idem_key=key, role="tool",
                    l0_id=record.id, suppressed="tool_full",
                )
            return IngestResult(
                record=record, duplicate=False, idem_key=key, role="tool",
                l0_id=record.id, truncated=truncated,
            )

    def record_stream_fragment(
        self,
        fragment: str,
        *,
        source_id: str,
        episode_id: str,
        turn_index: int = 0,
        modality: str = MODALITY_STREAM,
        emitted_at: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Any]:
        """流式片段入账入口（R1）。

        严格模式（默认）：**直接 no-op** —— 不写账本、不消耗 turn/id、返回 `None`，
        只累计 `ingest_stats()["stream"]`。函数签名与返回契约保留，便于回滚：
        `strict=False` 时按旧的宽松行为把每个片段写一条 assistant 记录（审计里 42% 的
        污染正是这样产生的），此时返回该记录。`session_id` 语义同其它记录写入方法。
        """
        if not isinstance(fragment, str):
            raise TypeError(f"fragment must be str, got {type(fragment).__name__}")
        if self._strict:
            self._count_suppressed("stream")
            return None
        with self._lock:
            return self._ledger.append(
                fragment,
                source_id=source_id,
                episode_id=episode_id,
                turn_index=int(turn_index),
                speaker="assistant",
                modality=modality,
                occurred_at=emitted_at or self._now(),
                session_id=session_id,
            )

    def _render_tool_pointer(
        self,
        content: str,
        *,
        tool_name: Optional[str],
        pointer: Optional[str],
    ) -> str:
        """R4.1：把工具输出渲染成**纯文本指针**（版本标记 + tool/ref + facts + 单行摘要）。

        为什么不用 JSON：路径在 JSON 里是转义形态（`<local-path>`），模型要原样复制
        转义符才能通过逐字核验。纯文本让 `path=<local-path>` 直接是记录的子串。

        形状固定（可 grep、可肉眼审）：

        ```
        [tool_pointer/2]
        tool=local_exec
        ref=call_1
        facts:
          ok=true
          path=<local-path>
        summary: <折叠后前 200 字>
        ```

        * ``tool``/``ref`` 缺失时键保留、值为空（形状不变，不猜）；
        * 没有 facts 时**不出现** ``facts:`` 段（形状只随事实有无变化）；
        * ``summary`` 一定单行（:func:`tool_output_summary` 折叠空白）；
        * 全文仍不入账。
        """
        facts = tool_output_facts(content)
        lines = [
            TOOL_POINTER_MARKER,
            "tool=" + (tool_name or ""),
            "ref=" + (pointer or ""),
        ]
        if facts:
            lines.append("facts:")
            lines.extend("  " + fact for fact in facts)
        lines.append("summary: " + tool_output_summary(content))
        return "\n".join(lines)

    def _count_suppressed(self, reason: Optional[str]) -> None:
        """按原因累计拦截计数（原因词表封闭；未知原因直接报错，不静默丢数）。"""
        if reason is None:
            raise ValueError("suppressed reason must not be None")
        if reason not in self._suppressed:
            raise ValueError(f"unknown suppressed reason: {reason!r}")
        with self._lock:
            self._suppressed[reason] += 1

    def _index_content_hashes(self) -> None:
        """R6：进程启动时只读一次历史账本，建 `content_hash → l0_id` 索引（不迁移、不改写）。"""
        for record in getattr(self._ledger, "records", ()):
            content_hash = getattr(record, "content_hash", None)
            anchor_id = getattr(record, "id", None)
            if isinstance(content_hash, str) and content_hash and anchor_id:
                self._content_hashes.setdefault(content_hash, str(anchor_id))

    def _apply_tool_output_cap(self, content: str) -> tuple[str, bool]:
        """按 `tool_output_max_chars` 截断（0 = 不限）；截断必留可见标记 + 计数。"""
        limit = self._tool_output_max_chars
        if limit <= 0 or len(content) <= limit:
            return content, False
        marker = TOOL_TRUNCATED_MARKER.format(kept=limit, total=len(content))
        return content[:limit] + marker, True

    # ------------------------------------------------------------------ 索引
    def _load_index(self) -> None:
        if self._index_path is None or not self._index_path.exists():
            return
        with self._index_path.open("rb") as fh:
            for idx, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise ValueError(f"corrupt idempotency index at {self._index_path} line {idx}")
                key = obj.get("idem_key")
                l0_id = obj.get("l0_id")
                if isinstance(key, str) and key and isinstance(l0_id, str) and l0_id:
                    self._index[key] = l0_id

    def _record_index(
        self,
        key: str,
        l0_id: str,
        emitted_at: str,
        *,
        role: str,
        tool_call_id: Optional[str] = None,
    ) -> None:
        self._index[key] = l0_id
        if self._index_path is None:
            return
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"idem_key": key, "l0_id": l0_id, "emitted_at": emitted_at, "role": role}
        if not self.is_local_tenant:
            # 租户命名空间（local 索引行与旧版逐字节一致）
            entry["tenant"] = self._tenant_id
        if role == "tool" and tool_call_id:
            # 只在工具轮出现（旧索引行逐字节不变）；便于排查"同一条工具输出为什么只入账一次"
            entry["tool_call_id"] = str(tool_call_id)
        line = json.dumps(
            entry, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        with self._index_path.open("ab") as fh:
            fh.write(line + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _try_get(self, anchor_id: str):
        try:
            return self._ledger.try_get(anchor_id)
        except Exception:
            return None

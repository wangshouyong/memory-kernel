# SPDX-License-Identifier: Apache-2.0
"""PlanZ-side handler for the OpenClaw plugin's turn-end / pre-compaction flush.

internal-task（S1 完整性接缝）。职责边界：
* **只补工具输出**（`role="tool"` → `speaker="tool"` / `modality="tool_result"`），
  复用 `planz_slotstore.LedgerIngestor.record_tool_output()` 的既有幂等键
  `(tenant, tool_call_id)`（`tools/tool_idempotency_key`）——与 S1 代理此前/此后写入的
  同一条工具输出天然去重，重复上报零新增 L0。
* **不写 user / assistant**：user 幂等键掺 `(source, episode)`（episode 由 S1 在请求体上推断，
  插件拿不到同一值，重报会重复）；assistant 在 S1 流结束即写且**没有幂等键**，重报必然重复。
* **不做任何判定**、不改写正文（L0 逐字），不产槽、不进抽取队列。

⚠️ 挂载位置（硬要求）：必须挂在 **S1 代理进程内**，用代理**同一个** `LedgerIngestor` 实例。
不要把它跑成独立进程/独立服务——`memory_kernel.AnchorLedger` 是单写者内存链，
第二个进程写同一 ledger.jsonl 会让链尖/seq 与代理内存状态分叉。

推荐挂载（由 `planz_slotstore/` 的 owner 落，本文件不改那个包）：

1. 把本文件复制到 `planz_slotstore/flush_sink.py`（或按 path 用 importlib 加载）；
2. 在 `planz_slotstore/proxy.py` 的 `do_POST` 里、协议识别**之前**加一段：

    ```python
    if path == "/v1/memory/flush":  # = flush_sink.FLUSH_PATH
        body = self._read_body()
        if body is None:
            self._finish(ctx, error_code="invalid_request_envelope")
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"ok": False, "error": {"type": "invalid_json_request"}})
            self._finish(ctx, error_code="invalid_json_request")
            return
        status, out = handle_flush(self.deps.ingestor, payload)
        self._send_json(status, out)
        self._finish(ctx, outcome={"status": status})
        return
    ```

契约正文见 `FLUSH-SINK-CONTRACT.md`（同一目录）。
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

__all__ = [
    "FLUSH_CONTRACT",
    "FLUSH_PATH",
    "MAX_MESSAGES",
    "handle_flush",
]

#: 上报契约版本（插件 `flush.mjs` 的 `FLUSH_CONTRACT` 必须一致）。
FLUSH_CONTRACT = "planz-flush-v1"
#: S1 代理上的挂载路径（与插件 `flush.url` 对应）。
FLUSH_PATH = "/v1/memory/flush"
#: 单批消息上限（与插件 `flush.maxMessages` 默认 200/上限 1000 对齐）。
MAX_MESSAGES = 1000
#: 响应里最多回报多少条错误摘要（只给类型，不给正文）。
MAX_ERRORS = 20


def _reject(message: str) -> tuple[int, dict]:
    return 400, {"ok": False, "contract": FLUSH_CONTRACT, "error": {"type": "invalid_flush_request", "message": message}}


def _text_of(content: Any) -> Optional[str]:
    """工具输出正文：只要文本（与 S1 的 `_message_text` 同口径；非文本块不入账）。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(str(part["text"]))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return None


def handle_flush(ingestor: Any, payload: Any) -> tuple[int, dict]:
    """把插件补报的工具输出幂等写入账本。

    Args:
        ingestor: 代理进程内**同一个** `LedgerIngestor`（只用 `record_tool_output` / `tool_ingest`）。
        payload: 插件 POST 的 JSON body。

    Returns:
        `(http_status, body)`。200 表示请求本身被处理（逐条结果用 accepted/duplicates/rejected
        表达，插件据此 ack）；4xx/5xx 表示整批失败（插件保留 pending 下次重试）。
    """
    if not isinstance(payload, Mapping):
        return _reject("payload must be a JSON object")
    contract = payload.get("contract")
    if contract != FLUSH_CONTRACT:
        return _reject(f"contract must be {FLUSH_CONTRACT!r}, got {contract!r}")
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return _reject("messages must be an array")
    if not messages:
        return _reject("messages must not be empty")
    if len(messages) > MAX_MESSAGES:
        return _reject(f"too many messages: {len(messages)} > {MAX_MESSAGES}")
    if not getattr(ingestor, "tool_ingest", True):
        # fail-closed：与服务端开关保持一致（PLANZ_TOOL_INGEST=0 时不补写工具 L0，不假装成功）。
        return 409, {
            "ok": False,
            "contract": FLUSH_CONTRACT,
            "error": {"type": "tool_ingest_disabled"},
        }
    source_id = payload.get("source_id")
    source_id = source_id.strip() if isinstance(source_id, str) and source_id.strip() else "openclaw"
    episode_id = payload.get("episode_id")
    episode_id = episode_id.strip() if isinstance(episode_id, str) and episode_id.strip() else "unknown"

    accepted = 0
    duplicates = 0
    rejected = 0
    errors: list[dict] = []
    l0_ids: list[str] = []
    try:
        record_tool_output = ingestor.record_tool_output
    except AttributeError:  # pragma: no cover - 配置错误，显式报错而不是静默
        return 500, {
            "ok": False,
            "contract": FLUSH_CONTRACT,
            "error": {"type": "ingestor_not_capable", "message": "ingestor has no record_tool_output()"},
        }
    for item in messages:
        if not isinstance(item, Mapping):
            rejected += 1
            if len(errors) < MAX_ERRORS:
                errors.append({"type": "not_an_object"})
            continue
        role = item.get("role")
        tool_call_id = item.get("tool_call_id")
        text = _text_of(item.get("content"))
        if role != "tool":
            rejected += 1
            if len(errors) < MAX_ERRORS:
                errors.append({"type": "role_not_tool", "role": str(role)[:32]})
            continue
        if not isinstance(tool_call_id, str) or not tool_call_id.strip():
            # 没有工具调用 id 就没有与代理共享的幂等键；宁可拒收（可见）也不冒重复入账风险。
            rejected += 1
            if len(errors) < MAX_ERRORS:
                errors.append({"type": "missing_tool_call_id"})
            continue
        if text is None or text == "":
            # 与 S1 口径一致：空工具输出不落 L0（record_tool_output("") 会 ValueError）。
            rejected += 1
            if len(errors) < MAX_ERRORS:
                errors.append({"type": "empty_content"})
            continue
        try:
            result = record_tool_output(
                text,
                source_id=source_id,
                episode_id=episode_id,
                tool_call_id=str(tool_call_id),
            )
        except Exception as exc:  # 单条失败不拖垮整批；只回错误类型（不回正文/不回异常文本）
            rejected += 1
            if len(errors) < MAX_ERRORS:
                errors.append({"type": "ingest_failed", "error": type(exc).__name__})
            continue
        if getattr(result, "duplicate", False):
            duplicates += 1
        else:
            accepted += 1
        l0_id = getattr(result, "l0_id", None)
        if isinstance(l0_id, str) and l0_id:
            l0_ids.append(l0_id)
    return 200, {
        "ok": True,
        "contract": FLUSH_CONTRACT,
        "source_id": source_id,
        "episode_id": episode_id,
        "accepted": accepted,
        "duplicates": duplicates,
        "rejected": rejected,
        "errors": errors,
        "l0_ids": l0_ids,
    }

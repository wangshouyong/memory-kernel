# SPDX-License-Identifier: Apache-2.0
"""协议适配层：OpenAI 与 Anthropic 两种线格式的记账解析（provider-plugin-v1 §0.1）。

只做**同协议透传**：入口协议必须等于上游协议，跨协议在路由层直接 502。
本模块不含任何裁决逻辑，只回答"这段字节里，用户说了什么 / 模型说了什么 / 工具返回了什么 /
结束原因是什么"。

两种协议的差异都收敛在这里：
* 条目结构：OpenAI `choices[0]`（delta/message）vs Anthropic `content[]` / 流式事件 `type`；
* 结束原因：`finish_reason` vs `stop_reason`（本模块归一，见 `_ANTHROPIC_FINISH`）；
* 鉴权头：`Authorization: Bearer` vs `x-api-key` + `anthropic-version`；
* 工具输出（internal-task）：OpenAI `role="tool"` vs Anthropic `user` 消息里的 `tool_result` 块
  （见 `extract_tool_outputs()`；口径见 `docs/OPENCLAW-LIVE-TEST.md` §6）。
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional

OPENAI = "openai"
ANTHROPIC = "anthropic"
PROTOCOLS: tuple[str, ...] = (OPENAI, ANTHROPIC)

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
MESSAGES_PATH = "/v1/messages"

#: Anthropic `stop_reason` → 代理层统一的 finish_reason（与 OpenAI 语义对齐）。
_ANTHROPIC_FINISH: Mapping[str, str] = {
    "end_turn": "end_turn",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "pause_turn": "stop",
    "refusal": "content_filter",
}

#: Anthropic 必须带的版本头（上游缺失会 400）；入口侧没带时补默认。
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


def protocol_for_path(path: str) -> Optional[str]:
    """入口路径 → 协议；不认识返回 None（调用方回 404）。"""
    normalized = (path or "").rstrip("/")
    if normalized == CHAT_COMPLETIONS_PATH:
        return OPENAI
    if normalized == MESSAGES_PATH:
        return ANTHROPIC
    return None


def upstream_url(base_url: str, protocol: str) -> str:
    """把厂商 base URL 归一成该协议的调用端点。"""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("upstream base url must be non-empty")
    for suffix in (CHAT_COMPLETIONS_PATH, MESSAGES_PATH, "/v1", "/chat/completions"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base + (MESSAGES_PATH if protocol == ANTHROPIC else CHAT_COMPLETIONS_PATH)


def auth_headers(protocol: str, api_key: Optional[str]) -> dict[str, str]:
    """上游鉴权头；`api_key` 为空返回空 dict（由调用方决定是否透传客户端自己的头）。"""
    if not api_key:
        return {}
    if protocol == ANTHROPIC:
        return {"x-api-key": api_key, "anthropic-version": DEFAULT_ANTHROPIC_VERSION}
    return {"Authorization": f"Bearer {api_key}"}


def _message_text(message: Mapping[str, Any]) -> Optional[str]:
    """一条消息的纯文本（OpenAI 的 content-parts 与 Anthropic 的 blocks 都兼容）。"""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                if isinstance(part.get("text"), str):
                    parts.append(str(part["text"]))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return "" if content is None else None


#: OpenClaw 把每一轮用户输入包进一个"载体信封"：时间戳 + Conversation info + JSON 块 + 人类文本 + Runtime 尾巴。
#: 这个信封是宿主注入的产品噪音，不是用户说的话——入账前必须剥掉，否则账本里存的是一坨元数据。
CARRIER_MARKERS: tuple[str, ...] = ("⟦openclaw:ctx⟧",)

#: 信封尾部那行（`Runtime: agent=main | session=...`）从行首匹配。
_CARRIER_TAIL_PREFIX = "Runtime:"


def strip_carrier_envelope(text: str) -> tuple[str, bool]:
    """把宿主注入的载体信封剥掉，返回 (人类文本, 是否命中了信封)。

    形状（实测）::

        [Wed 2026-11-18 17:22 GMT+8] Conversation info: ⟦openclaw:ctx⟧
        ```json
        {"sender":{"id":"gateway-owner"}}
        ```

        你好

        Runtime: agent=main | session=... | ...

    规则（确定性、可复算）：
    1. 不含任何 `CARRIER_MARKERS` → 原样返回（不猜，不动）；
    2. 找到 marker 之后**第一个**围栏块，取它结束后的内容；
    3. 截掉第一行以 `Runtime:` 开头的尾巴；
    4. 剥出来是空 → **回退原文**（宁可留噪音，也不能把用户的话弄丢）。
    """
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else "", False
    if not any(marker in text for marker in CARRIER_MARKERS):
        return text, False

    marker_pos = min(text.find(marker) for marker in CARRIER_MARKERS if marker in text)
    fence_open = text.find("```", marker_pos)
    if fence_open == -1:
        return text, False
    fence_close = text.find("```", fence_open + 3)
    if fence_close == -1:
        return text, False

    body = text[fence_close + 3:]
    lines: list[str] = []
    for line in body.splitlines():
        if line.lstrip().startswith(_CARRIER_TAIL_PREFIX):
            break
        lines.append(line)
    extracted = "\n".join(lines).strip()
    if not extracted:
        # 空结果说明形状不对（或这一轮本来就没有人类文本）：回退原文，绝不返回空。
        return text, False
    return extracted, True


# --------------------------------------------------------------------------- #
# 工具轮（internal-task，2026-11-22）：请求里"上一轮工具调用的输出"
# --------------------------------------------------------------------------- #
#: OpenAI 工具输出消息的 role（Anthropic 把 `tool_result` 放在 `user` 消息的 content 块里）
TOOL_ROLE = "tool"


def has_tool_result_block(message: Mapping[str, Any]) -> bool:
    """Anthropic：这条消息是否携带 `tool_result` 块（工具结果载体，不是 human turn）。"""
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, Mapping) and block.get("type") == "tool_result"
        for block in content
    )


def _anthropic_text_blocks(message: Mapping[str, Any]) -> Optional[str]:
    """Anthropic 消息里**普通 text 块**的拼接（不含 tool_result / thinking / 图片）。

    形态不认识 → `None`（调用方据此放弃这条消息，而不是猜）。
    没有 text 块 → `""`（调用方据此继续往前找 human turn）。
    """
    content = message.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for block in content:
        if isinstance(block, Mapping):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(str(block["text"]))
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def _tool_result_text(value: Any) -> Optional[str]:
    """Anthropic `tool_result.content`（字符串 / text 块数组）→ 纯文本；不认识 → `None`。

    只取文本：图片等二进制块**不入账**（账本是文本账本；已知限制，见
    `docs/OPENCLAW-LIVE-TEST.md` 的口径节）。
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if value is None:
        return ""
    return None


def extract_tool_outputs(
    payload: Mapping[str, Any], protocol: str
) -> list[dict]:
    """请求消息里**所有**工具输出（按出现顺序、同一请求内按幂等口径去重）。

    返回 `[{"tool_call_id": str | None, "content": str}]`：

    * OpenAI：`role="tool"` 消息（`tool_call_id` + `content`）；
    * Anthropic：`role="user"` 消息里的 `tool_result` 块（`tool_use_id` + `content`）。

    口径（与 `ledger_ingest` 一致）：
    * **只收纯文本、且非空**：空工具输出不产生任何记录（与"空 assistant 不落空记录"同一条）；
    * 同一请求内 `tool_call_id` 相同 → 只收第一条（跨请求的幂等由 `ledger_ingest` 负责）；
    * 没有 `tool_call_id` 时按正文去重（同一条请求里逐字相同的工具输出只收一条）；
    * **不改写正文**：返回的就是消息里的原文（NFC 归一由账本做）。
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return []
    outputs: list[dict] = []
    seen_ids: set[str] = set()
    seen_text: set[str] = set()

    def _add(call_id: Optional[str], text: Optional[str]) -> None:
        if not text:
            return
        if call_id:
            if call_id in seen_ids:
                return
            seen_ids.add(call_id)
        else:
            if text in seen_text:
                return
            seen_text.add(text)
        outputs.append({"tool_call_id": call_id, "content": text})

    for message in messages:
        if not isinstance(message, Mapping):
            continue
        if protocol == ANTHROPIC:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, Mapping) or block.get("type") != "tool_result":
                    continue
                raw_id = block.get("tool_use_id")
                call_id = raw_id if isinstance(raw_id, str) and raw_id else None
                _add(call_id, _tool_result_text(block.get("content")))
        else:
            if message.get("role") != TOOL_ROLE:
                continue
            raw_id = message.get("tool_call_id")
            call_id = raw_id if isinstance(raw_id, str) and raw_id else None
            _add(call_id, _message_text(message))
    return outputs


def extract_tool_names(
    payload: Mapping[str, Any], protocol: str
) -> dict[str, str]:
    """请求里 `tool_call_id → 工具名` 的映射（R4 指针记录里的 ``tool`` 字段用）。

    只读请求体，不改写任何东西；同一 call id 出现多次取**最后一次**（重发历史时以最新声明为准）。
    不认识的形状直接忽略——拿不到名字时由 `ledger_ingest` 如实写 ``tool: null``，不猜。
    """
    names: dict[str, str] = {}
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return names
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        if protocol == ANTHROPIC:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                    continue
                call_id = block.get("id")
                name = block.get("name")
                if isinstance(call_id, str) and call_id and isinstance(name, str) and name:
                    names[call_id] = name
        else:
            calls = message.get("tool_calls")
            if not isinstance(calls, list):
                continue
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                call_id = call.get("id")
                function = call.get("function")
                name = function.get("name") if isinstance(function, Mapping) else None
                if isinstance(call_id, str) and call_id and isinstance(name, str) and name:
                    names[call_id] = name
    return names


def extract_user_text(payload: Mapping[str, Any], protocol: str,
                      skip_prefixes: tuple[str, ...] = ()) -> Optional[str]:
    """取最后一条 user 消息的文本；剥掉宿主信封后，再按 `skip_prefixes` 跳过注入消息。

    Anthropic 把 `tool_result` 放在 **user** 消息的 content 块里（internal-task）：这种消息
    是工具结果载体，**不是 human turn**。若它同时没有普通 text 块 → 继续往前找，
    绝不落一条空 user L0（`_message_text()` 对纯 tool_result 载体返回 `""`，旧路径会写出空记录）。
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        if protocol == ANTHROPIC and has_tool_result_block(message):
            text = _anthropic_text_blocks(message)
            if not text:
                continue
        else:
            text = _message_text(message)
            if text is None:
                return None
        stripped, matched = strip_carrier_envelope(text)
        if matched:
            # 信封里剥出了人类文本：这就是这一轮用户说的话。
            return stripped
        if skip_prefixes and text and any(
            text.lstrip().startswith(prefix) for prefix in skip_prefixes
        ):
            continue
        return text
    return None


def normalize_finish_reason(protocol: str, raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    if protocol == ANTHROPIC:
        return _ANTHROPIC_FINISH.get(str(raw), str(raw))
    return str(raw)


def non_stream_result(payload: Mapping[str, Any], protocol: str) -> tuple[str, Optional[str]]:
    """非流式响应 → (assistant 文本, 统一后的 finish_reason)。"""
    if protocol == ANTHROPIC:
        blocks = payload.get("content")
        text = ""
        if isinstance(blocks, list):
            pieces: list[str] = []
            for block in blocks:
                if isinstance(block, Mapping) and block.get("type") == "text":
                    piece = block.get("text")
                    if isinstance(piece, str):
                        pieces.append(piece)
            text = "".join(pieces)
        return text, normalize_finish_reason(ANTHROPIC, payload.get("stop_reason"))

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return "", None
    choice = choices[0]
    message = choice.get("message")
    text = ""
    if isinstance(message, Mapping):
        piece = message.get("content")
        if isinstance(piece, str):
            text = piece
    reason = normalize_finish_reason(OPENAI, choice.get("finish_reason"))
    return text, reason


def response_has_tool_calls(payload: Mapping[str, Any], protocol: str) -> bool:
    """响应里是否出现工具调用（非流式）。用于识别"工具轮"（`PLANZ_TOOL_INGEST` 空轮抑制）。

    * OpenAI：`choices[0].message.tool_calls` 非空数组；
    * Anthropic：`content[]` 里有 `type="tool_use"` 块。

    单侧判据：只回答"有没有工具调用"，**不改变** `non_stream_result()` 的两元组返回
    （C6 口径冻结：不发明 finish_reason）。
    """
    if protocol == ANTHROPIC:
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            return False
        return any(
            isinstance(block, Mapping) and block.get("type") == "tool_use"
            for block in blocks
        )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return False
    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        return False
    calls = message.get("tool_calls")
    return isinstance(calls, list) and bool(calls)


class SseParser:
    """逐行喂 SSE，产出 `{delta, finish_reason, done, tool_calls}`（与代理层原接口同形）。

    只解析 `data:` 行；`event:` 行对记账无意义（Anthropic 的事件类型在 data 的 `type` 里）。

    `tool_calls`（internal-task）：本行出现了**工具调用增量** → `True`。只作为"这是工具轮"的
    识别信号（空轮抑制用）；**不**用它当 content，也不发明 finish_reason（C6 冻结）。
    """

    def __init__(self, protocol: str) -> None:
        self._protocol = protocol

    def feed(self, line: bytes) -> Optional[dict]:
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            return None
        payload = stripped[len(b"data:"):].strip()
        if payload in (b"[DONE]", b"[done]"):
            return {"done": True}
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(obj, Mapping):
            return None
        if self._protocol == ANTHROPIC:
            return self._feed_anthropic(obj)
        return self._feed_openai(obj)

    @staticmethod
    def _feed_openai(obj: Mapping[str, Any]) -> dict:
        parsed: dict[str, Any] = {}
        choices = obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            choice = choices[0]
            if choice.get("finish_reason"):
                parsed["finish_reason"] = str(choice["finish_reason"])
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                if isinstance(delta.get("content"), str):
                    parsed["delta"] = delta["content"]
                calls = delta.get("tool_calls")
                if isinstance(calls, list) and calls:
                    parsed["tool_calls"] = True
            message = choice.get("message")
            if isinstance(message, Mapping) and isinstance(message.get("content"), str):
                parsed["delta"] = message["content"]
        return parsed

    @staticmethod
    def _feed_anthropic(obj: Mapping[str, Any]) -> dict:
        event_type = obj.get("type")
        parsed: dict[str, Any] = {}
        if event_type == "content_block_delta":
            delta = obj.get("delta")
            if isinstance(delta, Mapping) and isinstance(delta.get("text"), str):
                parsed["delta"] = delta["text"]
        elif event_type == "content_block_start":
            block = obj.get("content_block")
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    parsed["delta"] = text
            elif isinstance(block, Mapping) and block.get("type") == "tool_use":
                # Anthropic 流式工具调用：tool_use 块的入参走后续 input_json_delta。
                parsed["tool_calls"] = True
        elif event_type == "message_delta":
            delta = obj.get("delta")
            if isinstance(delta, Mapping) and delta.get("stop_reason"):
                parsed["finish_reason"] = normalize_finish_reason(
                    ANTHROPIC, str(delta["stop_reason"])
                )
        elif event_type == "message_stop":
            parsed["finish_reason"] = parsed.get("finish_reason") or "end_turn"
        elif event_type == "error":
            error = obj.get("error")
            message = error.get("message") if isinstance(error, Mapping) else None
            parsed["finish_reason"] = "content_filter" if message else "error"
        return parsed

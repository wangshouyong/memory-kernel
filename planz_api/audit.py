# SPDX-License-Identifier: Apache-2.0
"""账本**读取审计**（A 模式：不删不加密，但要留痕）。

落实 `docs/MEMORY-FORGET-CONTRACT.md` §6 的第 2 条运维建议：

> 对"读取账本文件"留操作审计（谁、何时、读了哪些 seq）。

设计边界（与遗忘契约一起读）
──────────────────────────
* **独立文件**：`<state_dir>/ledger_audit.jsonl`（`state_dir` 与 `forgotten.jsonl` 同级；
  `planz_api` 用 `PLANZ_API_STATE_DIR`）。审计日志**不写进** `ledger.jsonl`：账本是签名哈希链，
  往里写任何非记录行都会破坏链校验，而且审计不属于"记忆事实"，不进检索。
* **只追加**：每次真正读盘写一行；不轮转、不改写、不重试。并发写用
  `O_APPEND` + 单次 `os.write()` + `fsync()`（与 `ForgetRegistry.record()` / `L2SnapshotSink`
  同一风格），多线程不会串行写、不会粘连成半行；同进程内另有一把写锁串行化
  （Windows 的 `O_APPEND` 不保证原子 seek+write，POSIX 由内核保证）。
* **绝不拖累读取**：`append_audit_entry()` 捕获所有写入异常，只 `logging.warning` 后返回
  `False`。审计是观测面，读账本不能因为"审计盘满/权限不足"而失败（`memory_kernel.ledger`
  的回调调用处同样有兜底：回调抛异常只 warning）。
* **拿不到就不写**：`uid` / `exe` / `cwd` / `correlation_id` 拿不到时键直接不出现
  （不写 `null` 占位——`null` 会被读成"读到了空值"，而事实是"没有这个事实"）。
* **单行 ≤ 2 KiB**：超限时按固定顺序降级（丢 `correlation_id` → 丢 `cwd` → 丢 `exe` →
  截断 `path` 尾部），保证每行都是**合法 JSON** 且不超过硬上限。

事件字段（顺序即落盘顺序）
──────────────────────────
`ts`（ISO-8601 UTC）、`actor{uid?,pid,exe?,cwd?}`、`reason`、`path`、`seq_range?`（本次实际
读到的 seq 闭区间）、`records`（读取后账本总记录数）、`bytes`（本次实际读的字节数）、
`verify_chain`（本次读是否做整链校验）、`correlation_id?`（调用方传入）。

`reason` 是封闭词表：`service_start` / `search` / `answer` / `forget` / `cli` / `explicit`；
未知或缺失 → `"unspecified"`（不猜、不丢弃事实，只如实标"未说明"）。

读取审计（查询用）
──────────────────
`read_audit_entries(state_dir, limit=100)`：按时间倒序（文件尾部反向）返回最近的审计条目，
坏行（非 JSON / 非对象）跳过；`limit` 是**有效条目**上限，不是行数上限。
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

__all__ = [
    "AUDIT_FILENAME",
    "MAX_LINE_BYTES",
    "REASONS",
    "UNSPECIFIED",
    "LedgerAudit",
    "actor_snapshot",
    "append_audit_entry",
    "audit_path",
    "build_event",
    "make_audit_callback",
    "normalize_reason",
    "read_audit_entries",
    "utc_now_iso",
]

logger = logging.getLogger("planz_api.audit")

#: 审计文件名（与 `forgotten.jsonl` 同级，同属 `state_dir`）
AUDIT_FILENAME = "ledger_audit.jsonl"
#: 单行硬上限（字节，含换行前）
MAX_LINE_BYTES = 2048
#: `reason` 封闭词表（未知值一律落到 `unspecified`，不静默编造场景）
REASONS: tuple[str, ...] = ("service_start", "search", "answer", "forget", "cli", "explicit")
UNSPECIFIED = "unspecified"
_REASON_SET = frozenset(REASONS)

_TRUNCATION_MARK = "…"  # U+2026，3 字节（保证截断后仍是合法 JSON）

#: 同进程内多线程写串行化（**不是**全局文件锁）：POSIX 上 `O_APPEND` 单次 write 本身对
#: 并发写是原子的；Windows 上没有这种保证（`_write` 的"seek 到 EOF + 写"不是原子操作），
#: 所以这里加一把进程内锁，保证测试/服务多线程下不丢行、不粘连。
#: 跨进程：POSIX 仍由 O_APPEND 保证原子；Windows 跨进程写入是 best-effort（见模块文档）。
_WRITE_LOCK = threading.Lock()


def audit_path(state_dir: os.PathLike | str) -> Path:
    """`<state_dir>/ledger_audit.jsonl`。"""
    return Path(state_dir) / AUDIT_FILENAME


def normalize_reason(reason: Any) -> str:
    """把调用方给的原因收进封闭词表；未知/缺失 → `"unspecified"`（不猜）。"""
    if isinstance(reason, str) and reason in _REASON_SET:
        return reason
    return UNSPECIFIED


def utc_now_iso() -> str:
    """ISO-8601 UTC 时间戳（毫秒精度、带时区；审计读取方不需要本地时区推断）。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def actor_snapshot() -> dict:
    """读账本的动作主体：`uid`（仅 POSIX）/`pid`/`exe`/`cwd`。

    拿不到的键**不出现**（不是 `null`）：Windows 没有 `os.getuid`；`sys.executable` 在
    嵌入式解释器里可能是空串；`cwd` 可能已被删除。这些都不该让审计写入失败。
    """
    actor: dict = {}
    getuid = getattr(os, "getuid", None)
    if callable(getuid):
        try:
            actor["uid"] = int(getuid())
        except (OSError, TypeError):  # pragma: no cover - 极端环境
            pass
    actor["pid"] = int(os.getpid())
    exe = sys.executable
    if isinstance(exe, str) and exe:
        actor["exe"] = exe
    try:
        cwd = os.getcwd()
    except OSError:  # pragma: no cover - cwd 被删除
        cwd = ""
    if cwd:
        actor["cwd"] = cwd
    return actor


def build_event(
    *,
    reason: Any,
    path: os.PathLike | str | None = None,
    records: Optional[int],
    seq_range: Optional[tuple[int, int] | list[int]] = None,
    bytes_read: Optional[int] = None,
    verify_chain: Optional[bool] = None,
    correlation_id: Optional[str] = None,
    actor: Optional[Mapping[str, Any]] = None,
    ts: Optional[str] = None,
) -> dict:
    """构造一条审计事件（**只写拿得到的字段**；键序即落盘顺序）。

    `seq_range` 是"本次实际读到的 seq 闭区间"：全量加载 = `[0, records-1]`；
    增量刷新 = 本次新增记录的区间。空账本读盘没有 seq 可报 → 不写该键（但 `records=0`
    仍然留痕：确实发生了一次读盘）。
    """
    event: dict = {"ts": ts or utc_now_iso(),
                   "actor": dict(actor) if actor is not None else actor_snapshot()}
    event["reason"] = normalize_reason(reason)
    if path is not None:
        event["path"] = str(path)
    if seq_range is not None:
        event["seq_range"] = [int(seq_range[0]), int(seq_range[1])]
    if records is not None:
        event["records"] = int(records)
    if bytes_read is not None:
        event["bytes"] = int(bytes_read)
    if verify_chain is not None:
        event["verify_chain"] = bool(verify_chain)
    if correlation_id is not None:
        event["correlation_id"] = str(correlation_id)
    return event


def _dumps(event: Mapping[str, Any]) -> bytes:
    # 不 sort_keys：字段顺序就是本模块文档里写死的契约；紧凑分隔符保证单行。
    return json.dumps(dict(event), ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")


def _encode_event(event: Mapping[str, Any]) -> bytes:
    """编码为单行（≤ `MAX_LINE_BYTES`）；超限按固定顺序降级，结果仍是合法 JSON。

    降级顺序：`correlation_id` → `actor.cwd` → `actor.exe` → 截断 `path` 尾部。
    连这些都不要了还放不下（调用方往事件里塞了超长标量）→ `ValueError`：
    **宁可少写一条审计，也不写一行超过上限/不合法的 JSON**（写失败只 warning）。
    """
    data = _dumps(event)
    if len(data) <= MAX_LINE_BYTES:
        return data
    trimmed = dict(event)
    # ① 可选关联号最先丢（它只是调用方追踪用的糖）
    trimmed.pop("correlation_id", None)
    data = _dumps(trimmed)
    if len(data) <= MAX_LINE_BYTES:
        return data
    # ② 主体里的 cwd/exe 只是"从哪读的"的补充信息
    actor = dict(trimmed.get("actor") or {})
    for key in ("cwd", "exe"):
        if key in actor:
            actor.pop(key)
            trimmed["actor"] = actor
            data = _dumps(trimmed)
            if len(data) <= MAX_LINE_BYTES:
                return data
    # ③ 最后手段：截断 path（保留尾部——文件名/末段目录通常才是定位关键）
    if "path" in trimmed:
        raw_path = str(trimmed["path"])
        trimmed["path"] = ""
        budget = MAX_LINE_BYTES - len(_dumps(trimmed)) - len(_TRUNCATION_MARK.encode("utf-8"))
        while budget > 1:
            trimmed["path"] = _TRUNCATION_MARK + raw_path[-(budget - 1):]
            data = _dumps(trimmed)
            if len(data) <= MAX_LINE_BYTES:
                return data
            budget -= max(1, len(data) - MAX_LINE_BYTES)
        trimmed["path"] = ""
        data = _dumps(trimmed)
        if len(data) <= MAX_LINE_BYTES:
            return data
    raise ValueError(
        f"audit event cannot be encoded within {MAX_LINE_BYTES} bytes after dropping "
        "optional fields (refusing to write a malformed/oversized audit line)"
    )


def _append_bytes(path: Path, data: bytes) -> None:
    """`O_APPEND` 打开 + 单次 `os.write` + `fsync`（并发写不串行、不粘连）。

    单独成函数是给测试一个**明确的失败注入点**（monkeypatch 本函数抛 `OSError`），
    不必去 patch 全局 `os.write`（那会污染同进程其它写者）。
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    # Windows：不加 O_BINARY 会按文本模式把 "\n" 写成 "\r\n"（JSONL 行尾保持单字节 LF）
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        written = os.write(fd, data)
        if written != len(data):  # pragma: no cover - 磁盘满等极端情况
            raise OSError(f"short write: {written}/{len(data)} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)


def append_audit_entry(state_dir: os.PathLike | str, event: Mapping[str, Any]) -> bool:
    """追加一条审计（成功 `True`）；**任何写入失败都只 warning，绝不抛出**。

    返回 `False` 表示"这次读取没有留痕"——调用方可以选择观测/告警，但读取路径不得失败。
    """
    path = audit_path(state_dir)
    try:
        data = _encode_event(event) + b"\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK:
            _append_bytes(path, data)
        return True
    except Exception as exc:  # 审计失败绝不影响账本读取：只 warning
        logger.warning("ledger audit write failed (%s): %s: %s",
                       path, type(exc).__name__, exc)
        return False


def make_audit_callback(
    state_dir: os.PathLike | str,
    *,
    reason: Any,
    correlation_id: Optional[str] = None,
) -> Callable[[Mapping[str, Any]], None]:
    """给 `AnchorLedger(audit=...)` 用的回调工厂：把 core 的"读盘事实"补成完整审计行。

    core 只提供它知道的事实（`path/records/seq_range/bytes/verify_chain`），
    `reason`/`actor`/`ts` 由调用方（本包）补——core 不 import 产品面，也不读时钟。
    """

    def _callback(event: Mapping[str, Any]) -> None:
        append_audit_entry(state_dir, build_event(
            reason=reason,
            path=event.get("path"),
            records=event.get("records"),
            seq_range=event.get("seq_range"),
            bytes_read=event.get("bytes"),
            verify_chain=event.get("verify_chain"),
            correlation_id=correlation_id,
        ))

    return _callback


class LedgerAudit:
    """一个 `state_dir` 的审计写入器（`planz_api` service 用；无状态、线程安全）。

    * `emit(event, reason=...)`：把 core 读盘事实补成审计行并落盘（失败只 warning）；
    * `callback(reason=...)`：给 `AnchorLedger(audit=...)`/`set_audit()` 的回调；
    * `path`：审计文件路径（观测/测试用）。

    为什么不是单例/全局：`state_dir` 是配置项，测试会并行构造多个 service；
    写入器不持有文件句柄（每次 `O_APPEND` 打开），所以天然多进程/多线程安全。
    """

    def __init__(self, state_dir: os.PathLike | str) -> None:
        self._state_dir = Path(state_dir)

    @property
    def state_dir(self) -> Path:
        return self._state_dir

    @property
    def path(self) -> Path:
        return audit_path(self._state_dir)

    def emit(
        self,
        event: Mapping[str, Any],
        *,
        reason: Any = UNSPECIFIED,
        correlation_id: Optional[str] = None,
    ) -> bool:
        """把 `event`（core 的读盘事实）写成一行审计；返回是否写入成功。"""
        if not isinstance(event, Mapping):
            raise TypeError(f"audit event must be a mapping, got {type(event).__name__}")
        entry = build_event(
            reason=reason,
            path=event.get("path"),
            records=event.get("records"),
            seq_range=event.get("seq_range"),
            bytes_read=event.get("bytes"),
            verify_chain=event.get("verify_chain"),
            correlation_id=correlation_id,
        )
        return append_audit_entry(self._state_dir, entry)

    def callback(
        self,
        *,
        reason: Any = UNSPECIFIED,
        correlation_id: Optional[str] = None,
    ) -> Callable[[Mapping[str, Any]], None]:
        """固定 `reason` 的回调（给 core 的 `audit` 参数直连）。"""
        return lambda event: self.emit(event, reason=reason,
                                       correlation_id=correlation_id)


# --------------------------------------------------------------------------- #
# 读取审计（查询用）
# --------------------------------------------------------------------------- #
def _iter_lines_reversed(path: Path, *, chunk_size: int = 8192) -> Iterator[bytes]:
    """从文件尾部反向逐行产出（不把整个审计文件读进内存）。"""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        pos = fh.tell()
        tail = b""
        while pos > 0:
            step = min(chunk_size, pos)
            pos -= step
            fh.seek(pos)
            chunk = fh.read(step)
            data = chunk + tail
            parts = data.split(b"\n")
            tail = parts[0]
            for line in reversed(parts[1:]):
                yield line
        if tail:
            yield tail


def read_audit_entries(state_dir: os.PathLike | str, limit: int = 100) -> list[dict]:
    """按时间**倒序**返回最近的审计条目（最新在前），坏行跳过。

    * `limit` 是**有效条目**上限（坏行/空行不占额度），`limit<=0` → 空列表；
    * 文件不存在 → 空列表（审计文件只在第一次读盘后出现，不是配置错误）；
    * 只读，不创建文件、不改权限；不把整文件载入内存（尾部反向读）。
    """
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError(f"limit must be int, got {type(limit).__name__}")
    if limit <= 0:
        return []
    path = audit_path(state_dir)
    if not path.exists():
        return []
    entries: list[dict] = []
    for raw in _iter_lines_reversed(path):
        line = raw.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue  # 坏行跳过（并发写/历史残留都不能让查询整体失败）
        if not isinstance(entry, dict):
            continue
        entries.append(entry)
        if len(entries) >= limit:
            break
    return entries

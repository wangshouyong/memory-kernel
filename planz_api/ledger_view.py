# SPDX-License-Identifier: Apache-2.0
"""账本实时视图（read-only）：让 `planz_api` 看见 proxy 之后追加的记录。

背景（internal-task 缺陷 D1）：`AnchorLedger` 构造时一次性 `_load`，之后不再读盘；`planz_api`
与 `planz_slotstore` 分进程运行，于是 API 只记得自己启动那一刻的账本——2026-11-19 实测：
VPS 上的 API 自 11-18 16:35 起未重启，对之后追加的 79 条记录全盲（`"爸爸"`/`"roundtable"`
查询全部 0 命中，只有启动前就存在的 `a_000000` 还能命中）。

本模块给只读服务一个**增量刷新**的账本视图：

* `refresh()` 比较文件指纹（inode / size / mtime_ns）；未变 → 一次 `stat` 后返回 False；
* 变长（正常追加）→ **只读新增字节**，逐行解析并校验（content_hash / 全载荷签名 / record_hash
  + seq 连续 + prev_hash 接得上），**不重载旧记录**（8,000 条实测：全量重载 443ms → 增量 <5ms）；
* 同长度但 mtime 变了（同长度改写 = 篡改）→ 全量重载以发现链断；
* 文件被替换（inode 变化）→ 全量重载（轮转/重装后的正常路径）；
* 文件变短 → `LedgerRefreshError("ledger_shrank")`：append-only 合同被破坏，**绝不静默丢记录**；
* 校验失败（链断 / JSON 坏）→ `LedgerRefreshError(...)`，**本次新增一条都不提交**（原子提交），
  视图保留旧快照，由服务层转 503，不降级成"看起来正常的空结果"；
* 尾部半行（写者正在 append）→ 短暂重试后仍不完整则报 `ledger_tail_incomplete`（fail-closed）。

解析字段**镜像** `memory_kernel.ledger.AnchorLedger._load`（core 是账本格式的权威）；为避免两边
口径漂移，`tests/test_api_live_ledger.py` 有一条"drift"测试：同一条账本分别用 core 与本类加载，
逐字段比对必须相等。

并发：`refresh()` 与快照替换共用一把 `RLock`；提交是 list.extend（读方看到的要么旧、要么新）。
**本类只读**：写路径仍然只有 `AnchorLedger.append()/append_batch()`。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

from memory_kernel import AnchorLedger, AnchorRecord, RecordVerificationError

ZERO_HASH = "0" * 64

#: 尾部半行重试：写者 append 是一条 `write()+fsync`，读侧撞上未完成行的窗口极小。
_TAIL_RETRIES = 2
_TAIL_RETRY_SLEEP_S = 0.05


class LedgerRefreshError(RuntimeError):
    """刷新失败（fail-closed）：`reason` 是稳定机读原因；消息不含任何记录内容。"""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason if not detail else f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _record_from_json(obj: dict) -> AnchorRecord:
    """镜像 core `_load` 的字段映射（core 是权威；drift 由测试兜住）。"""
    try:
        return AnchorRecord(
            seq=int(obj["seq"]),
            id=str(obj["id"]),
            content=str(obj["content"]),
            content_hash=str(obj["content_hash"]),
            char_span=(int(obj["char_span"][0]), int(obj["char_span"][1])),
            source_id=str(obj["source_id"]),
            episode_id=str(obj["episode_id"]),
            turn_index=int(obj["turn_index"]),
            speaker=obj.get("speaker"),
            modality=str(obj["modality"]),
            record_hash=str(obj["record_hash"]),
            prev_hash=str(obj["prev_hash"]),
            signature=str(obj["signature"]),
            writer_id=obj.get("writer_id"),
            key_epoch=int(obj.get("key_epoch", 0)),
            writer_seq=obj.get("writer_seq"),
            submission_hash=obj.get("submission_hash"),
            is_complete=obj.get("is_complete"),
            finish_reason=obj.get("finish_reason"),
            delivered_sha256=obj.get("delivered_sha256"),
            occurred_at=obj.get("occurred_at"),
            # v0.36 记账门槛 R5：core 已把该字段纳入 payload 哈希/签名；镜像必须同步映射，
            # 否则重载时重建出的记录缺字段 → 签名不匹配 → ledger_refresh_failed（实测踩过）。
            evidence_eligible=obj.get("evidence_eligible"),
            # 第 3 步会话归属：同样必须与 core `_load` 逐字段同步映射——漏掉这个键，
            # 带 `session_id` 的新记录重载就会 payload_hash 不匹配 → `ledger_refresh_failed`
            # 502（与上一条 evidence_eligible 完全同一个坑）。缺键 = 旧记录 → None。
            session_id=obj.get("session_id"),
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise LedgerRefreshError("ledger_invalid_json", f"bad record: {exc}") from exc


def _ends_with_newline(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) == b"\n"
    except OSError:
        return False


class RefreshingLedger(AnchorLedger):
    """`AnchorLedger` + `refresh()`：只读服务（planz_api）用的**增量**实时视图。"""

    def __init__(self, path: os.PathLike | str, key: bytes, *, verify_chain: bool = True) -> None:
        if path is None:
            raise ValueError(
                "RefreshingLedger requires a ledger path (in-memory ledger has nothing to refresh)"
            )
        # 不走基类的 `_load`：本类自己读盘以便记录字节偏移（增量刷新靠它）。
        AnchorLedger.__init__(self, None, key)
        self._path = Path(path)
        self._lock = threading.RLock()
        self._verify_chain = bool(verify_chain)
        self._offset = 0
        self._checks = 0
        self._reloads = 0
        self._appends = 0
        self._last_reload_ms: Optional[float] = None
        self._last_error: Optional[str] = None
        self.last_added: tuple[AnchorRecord, ...] = ()
        if self._path.exists():
            self._reload_locked(kind="initial")
        self._version = self._fingerprint()

    # ---- 版本 / 观测 ---------------------------------------------------- #
    @property
    def version(self) -> Optional[tuple[int, int, int]]:
        """账本版本 = (inode, size, mtime_ns)；追加必然改变它，未变即内容未变。"""
        return self._version

    @property
    def offset(self) -> int:
        """已消费的字节数（下一次刷新从这里往后读）。"""
        return self._offset

    def stats(self) -> dict:
        """只读计数（给诊断/运维用；不含任何记录内容）。"""
        with self._lock:
            version = self._version
            return {
                "checks": self._checks,
                "reloads": self._reloads,
                "appends": self._appends,
                "last_reload_ms": self._last_reload_ms,
                "last_error": self._last_error,
                "records": len(self._records),
                "offset": self._offset,
                "version": None if version is None else {
                    "inode": version[0], "size": version[1], "mtime_ns": version[2]},
            }

    def _fingerprint(self) -> Optional[tuple[int, int, int]]:
        try:
            st = os.stat(self._path)
        except FileNotFoundError:
            return None
        return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))

    # ---- 读盘（全量 / 增量共用同一套校验） ------------------------------- #
    def _read_new_locked(self) -> list[AnchorRecord]:
        """从 `_offset` 往后读完整行并校验；半行不消费。返回新增记录（未提交）。"""
        with self._path.open("rb") as fh:
            fh.seek(self._offset)
            data = fh.read()
        if not data:
            return []
        if not data.endswith(b"\n"):
            # 半行：可能是写者正在 append。重试窗口内仍不完整 → fail-closed。
            for _ in range(_TAIL_RETRIES):
                time.sleep(_TAIL_RETRY_SLEEP_S)
                with self._path.open("rb") as fh:
                    fh.seek(self._offset)
                    data = fh.read()
                if data.endswith(b"\n"):
                    break
            else:
                raise LedgerRefreshError("ledger_tail_incomplete",
                                         f"incomplete last line at offset {self._offset}")
        lines = data.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()

        added: list[AnchorRecord] = []
        consumed = 0
        prev = self._records[-1].record_hash if self._records else ZERO_HASH
        seq0 = len(self._records)
        for raw in lines:
            if not raw.strip():
                consumed += len(raw) + 1
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LedgerRefreshError("ledger_invalid_json", str(exc)) from exc
            rec = _record_from_json(obj)
            if self._verify_chain:
                if rec.seq != seq0 + len(added):
                    raise LedgerRefreshError("ledger_chain_broken",
                                             f"non-contiguous seq at {rec.id}")
                if rec.prev_hash != prev:
                    raise LedgerRefreshError("ledger_chain_broken",
                                             f"prev_hash mismatch at {rec.id}")
                try:
                    self.verify(rec)
                except RecordVerificationError as exc:
                    raise LedgerRefreshError("ledger_chain_broken", str(exc)) from exc
            added.append(rec)
            prev = rec.record_hash
            consumed += len(raw) + 1
        # 全部通过才提交（原子）：任何一行失败都不改内存、不推进 offset。
        if added:
            self._records.extend(added)
            for rec in added:
                self._by_id[rec.id] = rec
            self._offset += consumed
        elif consumed:
            self._offset += consumed
        return added

    def _reload_locked(self, *, kind: str) -> None:
        """全量重载（启动 / 轮转 / 同长度改写）：先在临时状态上读完，成功才换上。

        失败（链断/JSON 坏）→ 旧快照原样保留，由上层转 503；绝不出现"读到一半变空"。
        """
        started = time.perf_counter()
        saved = (self._records, self._by_id, self._offset)
        self._records = []
        self._by_id = {}
        self._offset = 0
        try:
            self._read_new_locked()
        except Exception:
            self._records, self._by_id, self._offset = saved
            raise
        self._reloads += 1
        self._last_reload_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._last_error = None

    # ---- 刷新 ------------------------------------------------------------ #
    def refresh(self) -> bool:
        """文件变了就增量（或全量）追上；返回是否发生了可见变化。失败抛 `LedgerRefreshError`。"""
        with self._lock:
            self._checks += 1
            self.last_added = ()
            current = self._fingerprint()
            if current is None:
                if self._version is not None or self._records:
                    self._last_error = "ledger_missing"
                    raise LedgerRefreshError("ledger_missing", "ledger file disappeared")
                return False
            if current == self._version:
                return False
            started = time.perf_counter()
            prev = self._version
            try:
                inode, size, _mtime = current
                if prev is not None and size < self._offset:
                    # append-only 合同被破坏（截断）——不重载、不丢记录，直接 fail-closed。
                    self._last_error = "ledger_shrank"
                    raise LedgerRefreshError(
                        "ledger_shrank",
                        f"{self._offset} -> {size} bytes (append-only contract broken)",
                    )
                if prev is not None and (inode != prev[0] or size == self._offset):
                    # inode 变化 = 轮转/替换；同长度但 mtime 变了 = 同长度改写（篡改）。
                    # 两种都必须全量验链。
                    self._reload_locked(kind="rotated" if inode != prev[0] else "rewritten")
                    changed = True
                else:
                    added = self._read_new_locked()
                    self.last_added = tuple(added)
                    if added:
                        self._appends += 1
                    changed = bool(added)
                self._version = current
            except LedgerRefreshError as exc:
                self._last_error = str(exc)
                raise
            if changed:
                self._last_reload_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._last_error = None
            return changed

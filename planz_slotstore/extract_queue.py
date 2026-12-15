# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：异步抽取队列（永不阻塞响应）。

定位（D-PZ-8 / C6 附注）
────────────────────────────────────────────────────────────────────────────
* 抽取是**永久离线异步**的：代理把 assistant 轮写进 L0 后，只把 `l0_id` 入队就返回；
  抽取慢/失败/没配模型都**不影响**当前对话，也**不会丢 L0**（L0 已经在账本里）。
* 真实模型不在本批：`extractor` 是注入的纯 callable（默认 `None` = 只记 `skipped`），
  测试用 fake extractor；以后接真模型只需换注入实现。
* worker 线程可配置并发与限速；每次抽取的结果逐条走 `SlotStore.propose()`
  （→ `proposed` + `verified`/`rejected` 事件）。
* 抽取失败 → 写**错误事件**到 `extract_jobs.jsonl`（`kind="failed"`），**不重试到阻塞**、
  不动 L0、不删已有槽。
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

__all__ = [
    "EXTRACT_JOBS_FILE",
    "ExtractJob",
    "ExtractQueue",
    "Extractor",
    "SENTINEL",
]

#: 抽取作业日志（append-only；错误事件也写在这里）
EXTRACT_JOBS_FILE = "extract_jobs.jsonl"

#: 抽取器签名：L0 原文 → 提案 dict 列表（模型只提议，不判定）
Extractor = Callable[[str], list[dict]]

#: 停止哨兵
SENTINEL = None


@dataclass(frozen=True)
class ExtractJob:
    job_id: str
    l0_id: str
    enqueued_at: str
    text: str


class ExtractQueue:
    """线程安全的后台抽取队列（单机 v0；`workers` 可配置）。"""

    def __init__(
        self,
        *,
        store,
        ledger,
        extractor: Optional[Extractor] = None,
        workers: int = 1,
        min_interval_s: float = 0.0,
        jobs_path: os.PathLike | str | None = None,
        clock: Optional[Callable[[], str]] = None,
        sleep: Callable[[float], None] = time.sleep,
        autostart: bool = True,
    ) -> None:
        if int(workers) < 1:
            raise ValueError(f"workers must be >= 1, got {workers!r}")
        if float(min_interval_s) < 0:
            raise ValueError(f"min_interval_s must be >= 0, got {min_interval_s!r}")
        self._store = store
        self._ledger = ledger
        self._extractor = extractor
        self._workers = int(workers)
        self._min_interval_s = float(min_interval_s)
        self._jobs_path = Path(jobs_path) if jobs_path is not None else None
        self._clock = clock
        self._sleep = sleep
        self._autostart = bool(autostart)

        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.RLock()
        self._drained = threading.Condition(self._lock)
        self._threads: list[threading.Thread] = []
        self._running = False
        self._in_flight = 0
        self._job_counter = 0
        self._stats = {
            "enqueued": 0, "started": 0, "done": 0,
            "failed": 0, "skipped": 0, "slots_verified": 0, "slots_rejected": 0,
        }
        self._log_cache: list[dict] = []

    # ------------------------------------------------------------------ 属性
    @property
    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    @property
    def jobs(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(self._log_cache)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def depth(self) -> int:
        """队列中待处理作业数（可观测性用；不含正在执行的作业）。"""
        return int(self._queue.qsize())

    @property
    def in_flight(self) -> int:
        """已出队但尚未完成的作业数。"""
        with self._lock:
            return int(self._in_flight)

    def _now(self) -> str:
        if self._clock is not None:
            return str(self._clock())
        from .slot_store import utc_now_iso

        return utc_now_iso()

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> "ExtractQueue":
        with self._lock:
            if self._running:
                return self
            self._running = True
            for idx in range(self._workers):
                thread = threading.Thread(
                    target=self._worker, name=f"planz-extract-{idx}", daemon=True,
                )
                self._threads.append(thread)
                thread.start()
        return self

    def stop(self, *, timeout: float = 5.0, drain: bool = False) -> bool:
        """停止 worker。`drain=True` 先把已入队作业做完（测试/优雅退出用）。"""
        if drain:
            self.drain(timeout=timeout)
        with self._lock:
            if not self._running:
                return True
            self._running = False
            threads = list(self._threads)
            self._threads.clear()
            for _ in threads:
                self._queue.put(SENTINEL)
        for thread in threads:
            thread.join(timeout=timeout)
        stopped = all(not thread.is_alive() for thread in threads)
        return stopped

    # ------------------------------------------------------------------ 入队
    def enqueue(self, l0_id: str, *, emitted_at: Optional[str] = None) -> str:
        """把一条 L0 入队（**立即返回**，不调模型）。返回 job_id（也用于对账日志）。"""
        if not isinstance(l0_id, str) or not l0_id:
            raise ValueError(f"l0_id must be a non-empty str, got {l0_id!r}")
        record = self._try_get(l0_id)
        with self._lock:
            self._job_counter += 1
            job_id = f"job_{self._job_counter:06d}"
            text = str(getattr(record, "content", "")) if record is not None else ""
            job = ExtractJob(
                job_id=job_id, l0_id=l0_id,
                enqueued_at=emitted_at or self._now(), text=text,
            )
            self._stats["enqueued"] += 1
        self._log("enqueued", job, {})
        if record is None:
            # L0 不存在：显式错误事件（不是静默丢弃），也不会阻塞响应
            self._log("failed", job, {"error": "L0_MISSING"})
            with self._lock:
                self._stats["failed"] += 1
            return job_id
        if self._extractor is None:
            self._log("skipped", job, {"reason": "no_extractor_configured"})
            with self._lock:
                self._stats["skipped"] += 1
            return job_id
        if self._autostart and not self._running:
            self.start()
        with self._lock:
            self._in_flight += 1
            self._drained.notify_all()
        self._queue.put(job)
        return job_id

    # ------------------------------------------------------------------ 等待
    def drain(self, *, timeout: float = 5.0) -> bool:
        """等全部已入队作业处理完（`timeout` 内）；返回是否清空。"""
        deadline = time.monotonic() + float(timeout)
        with self._drained:
            while self._queue.qsize() > 0 or self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._drained.wait(timeout=min(remaining, 0.05))
        return True

    # ------------------------------------------------------------------ worker
    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is SENTINEL:
                    return
                job: ExtractJob = item
                with self._lock:
                    self._stats["started"] += 1
                self._log("started", job, {})
                self._handle(job)
            finally:
                with self._lock:
                    if item is not SENTINEL:
                        self._in_flight = max(0, self._in_flight - 1)
                    self._drained.notify_all()
                self._queue.task_done()
                if self._min_interval_s and item is not SENTINEL:
                    self._sleep(self._min_interval_s)

    def _handle(self, job: ExtractJob) -> None:
        extractor = self._extractor
        if extractor is None:  # pragma: no cover - enqueue 已拦截
            self._log("skipped", job, {"reason": "no_extractor_configured"})
            return
        try:
            proposals = extractor(job.text)
        except Exception as exc:  # 抽取失败：记录错误事件，worker 不死
            self._log("failed", job, {
                "error": "EXTRACTOR_RAISED",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
            })
            with self._lock:
                self._stats["failed"] += 1
            return
        if not isinstance(proposals, (list, tuple)):
            self._log("failed", job, {
                "error": "EXTRACTOR_INVALID_OUTPUT",
                "error_type": type(proposals).__name__,
            })
            with self._lock:
                self._stats["failed"] += 1
            return
        written: list[dict] = []
        try:
            for raw in proposals:
                if not isinstance(raw, Mapping):
                    self._log("failed", job, {
                        "error": "PROPOSAL_NOT_A_MAPPING",
                        "error_type": type(raw).__name__,
                    })
                    with self._lock:
                        self._stats["failed"] += 1
                    continue
                proposal = dict(raw)
                proposal.setdefault("l0_id", job.l0_id)
                result = self._store.propose(
                    proposal, emitted_at=job.enqueued_at, ledger=self._ledger,
                )
                written.append({
                    "slot_id": result.slot_id,
                    "status": result.status,
                    "reason": result.reason,
                    "duplicate": result.duplicate,
                    "events": list(result.event_kinds),
                })
                with self._lock:
                    if result.status == "OK":
                        self._stats["slots_verified"] += 1
                    else:
                        self._stats["slots_rejected"] += 1
        except Exception as exc:  # 写槽失败：错误事件，已写入的事件保留（append-only）
            self._log("failed", job, {
                "error": "PROPOSE_RAISED",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "slots": written,
            })
            with self._lock:
                self._stats["failed"] += 1
            return
        self._log("done", job, {"slots": written})
        with self._lock:
            self._stats["done"] += 1

    # ------------------------------------------------------------------ 日志
    def _log(self, kind: str, job: ExtractJob, detail: Mapping[str, Any]) -> None:
        entry = {
            "job_id": job.job_id,
            "l0_id": job.l0_id,
            "kind": kind,
            "at": job.enqueued_at,
            "detail": dict(detail),
        }
        with self._lock:
            self._log_cache.append(entry)
        if self._jobs_path is None:
            return
        self._jobs_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with self._jobs_path.open("ab") as fh:
            fh.write(line + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _try_get(self, anchor_id: str):
        try:
            return self._ledger.try_get(anchor_id)
        except Exception:
            return None

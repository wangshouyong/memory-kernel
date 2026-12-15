# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：可观测性（进程内指标 / 结构化请求日志 / SLO 计算）。

范围（internal-task，限 `planz_slotstore/` 代理层，不碰 core）
────────────────────────────────────────────────────────────────────────────
* `Metrics`：线程安全的进程内计数器/仪表 + Prometheus 文本渲染（零外部依赖）；
  `GET /metrics` 直接输出。
* `RequestLogger`：请求级 **JSONL**（request_id / model / stream / 耗时 / status /
  is_complete / error_code …）——**零明文**：字段白名单 + 长度上限，任何疑似内容字段
  一律拒绝写入；写盘失败（磁盘满/权限）只记错误计数，不影响代理响应。
* SLO 计算：纯函数（可用性 / 延迟分位 / 抽取成功率），输入是计数/样本，输出
  `ok | breached | insufficient`，便于单测与告警判定；**不做采样承诺**。
* 本模块不读时钟做业务判定：时点由调用方传入（`started_monotonic` 仅用于耗时）。

设计要点
────────
* 指标名统一 `planz_` 前缀；label 基数受控（error_code / status / kind 为封闭或低基数集）。
* `render()` 输出确定性顺序（按指标名排序），便于测试与 diff。
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

__all__ = [
    "ALLOWED_REQUEST_LOG_FIELDS",
    "DEFAULT_SLO_THRESHOLDS",
    "LatencyTracker",
    "Metrics",
    "Observability",
    "RequestLogger",
    "SloThresholds",
    "availability_slo",
    "compute_slo_report",
    "extract_success_slo",
    "latency_slo",
    "quantile",
]

#: 请求日志字段白名单（**只允许这些键**；任何内容字段都不在白名单里）
ALLOWED_REQUEST_LOG_FIELDS = frozenset({
    "at",
    "request_id",
    "model",
    "stream",
    "duration_ms",
    "status",
    "is_complete",
    "finish_reason",
    "error_code",
    "source_id",
    "episode_id",
    "user_l0",
    "assistant_l0",
    "bytes_delivered",
    # internal-task：本次请求里携带的工具输出**条数**（只计数；工具正文永不进请求日志）
    "tool_l0_count",
    # 多租户：非 local 租户的请求日志带 tenant（local 日志与旧版逐字节一致）
    "tenant",
})

#: 字符串字段最大长度（超过即视为疑似明文，拒绝）
_MAX_LOG_STR = 128

_LABEL_ESCAPE = str.maketrans({"\\": "\\\\", "\n": "\\n", '"': '\\"'})


def _escape_label(value: str) -> str:
    return str(value).translate(_LABEL_ESCAPE)


def _format_value(value: float) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _key(name: str, labels: Mapping[str, str]) -> tuple[str, tuple[tuple[str, str], ...]]:
    return name, tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _render_name(name: str, labels: Mapping[str, str]) -> str:
    if not labels:
        return name
    body = ",".join(f'{key}="{_escape_label(value)}"' for key, value in sorted(labels.items()))
    return f"{name}{{{body}}}"


# --------------------------------------------------------------------------- #
# 指标注册表
# --------------------------------------------------------------------------- #
class Metrics:
    """进程内指标（计数器 / 仪表 / 仪表函数 / info 标签）。

    * 线程安全；`render()` 输出 Prometheus 文本格式（`# HELP` / `# TYPE` + samples）。
    * 仪表函数在渲染时求值；求值失败 → 输出 NaN（不因监控故障打断 /metrics）。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._help: dict[str, str] = {}
        self._types: dict[str, str] = {}
        self._gauge_funcs: list[tuple[str, tuple[tuple[str, str], ...], Callable[[], float]]] = []
        self._info: list[tuple[str, dict[str, str]]] = []
        self._started_monotonic = time.monotonic()

    # ---- 注册 ----
    def _declare(self, name: str, kind: str, help_text: Optional[str]) -> None:
        self._help.setdefault(name, help_text or name)
        self._types.setdefault(name, kind)

    def inc(self, name: str, value: float = 1, *, labels: Optional[Mapping[str, str]] = None,
            help_text: Optional[str] = None) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("metric name must be a non-empty str")
        with self._lock:
            self._declare(name, "counter", help_text)
            key = _key(name, labels or {})
            self._counters[key] = float(self._counters.get(key, 0.0)) + float(value)

    def set(self, name: str, value: float, *, labels: Optional[Mapping[str, str]] = None,
            help_text: Optional[str] = None) -> None:
        with self._lock:
            self._declare(name, "gauge", help_text)
            self._gauges[_key(name, labels or {})] = float(value)

    def add_gauge(self, name: str, func: Callable[[], float], *,
                   help_text: Optional[str] = None) -> None:
        with self._lock:
            self._declare(name, "gauge", help_text)
            self._gauge_funcs.append((name, (), func))

    def add_labeled_gauge(self, name: str, labels: Mapping[str, str],
                          func: Callable[[], float], *, help_text: Optional[str] = None) -> None:
        with self._lock:
            self._declare(name, "gauge", help_text)
            self._gauge_funcs.append((name, tuple(sorted((str(k), str(v)) for k, v in labels.items())), func))

    def info(self, name: str, labels: Mapping[str, str], *, help_text: Optional[str] = None) -> None:
        with self._lock:
            self._declare(name, "gauge", help_text)
            self._info.append((name, {str(k): str(v) for k, v in labels.items()}))

    # ---- 读取 ----
    def get(self, name: str, *, labels: Optional[Mapping[str, str]] = None) -> float:
        key = _key(name, labels or {})
        with self._lock:
            if key in self._counters:
                return self._counters[key]
            return self._gauges.get(key, 0.0)

    def total(self, name: str) -> float:
        """同名指标（所有 label 组合）求和。"""
        with self._lock:
            return float(sum(
                value for (key_name, _labels), value in self._counters.items() if key_name == name
            ) + sum(
                value for (key_name, _labels), value in self._gauges.items() if key_name == name
            ) + sum(
                value for key_name, _labels, func in self._gauge_funcs if key_name == name
                for value in [self._safe(func)]
            ))

    def snapshot(self) -> dict[str, float]:
        """扁平化快照：`name` 或 `name{k="v"}` → 数值（测试/SLO 用）。"""
        with self._lock:
            out: dict[str, float] = {}
            for (name, labels), value in self._counters.items():
                out[_render_name(name, dict(labels))] = value
            for (name, labels), value in self._gauges.items():
                out[_render_name(name, dict(labels))] = value
            for name, labels, func in self._gauge_funcs:
                out[_render_name(name, dict(labels))] = self._safe(func)
            for name, labels in self._info:
                out[_render_name(name, labels)] = 1.0
            out["planz_uptime_seconds"] = time.monotonic() - self._started_monotonic
            return out

    @staticmethod
    def _safe(func: Callable[[], float]) -> float:
        try:
            return float(func())
        except Exception:
            return math.nan

    def render(self) -> str:
        """Prometheus 文本格式（确定性顺序）。"""
        snapshot = self.snapshot()
        grouped: dict[str, list[tuple[dict[str, str], float]]] = {}
        with self._lock:
            for (name, labels), value in self._counters.items():
                grouped.setdefault(name, []).append((dict(labels), value))
            for (name, labels), value in self._gauges.items():
                grouped.setdefault(name, []).append((dict(labels), value))
            for name, labels, func in self._gauge_funcs:
                grouped.setdefault(name, []).append((dict(labels), self._safe(func)))
            for name, labels in self._info:
                grouped.setdefault(name, []).append((labels, 1.0))
            helps = dict(self._help)
            types = dict(self._types)
        lines: list[str] = []
        for name in sorted(grouped):
            lines.append(f"# HELP {name} {helps.get(name, name)}")
            lines.append(f"# TYPE {name} {types.get(name, 'gauge')}")
            for labels, value in sorted(grouped[name], key=lambda item: sorted(item[0].items())):
                lines.append(f"{_render_name(name, labels)} {_format_value(value)}")
        lines.append("# HELP planz_uptime_seconds process metrics uptime in seconds")
        lines.append("# TYPE planz_uptime_seconds gauge")
        lines.append(f"planz_uptime_seconds {_format_value(snapshot['planz_uptime_seconds'])}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 请求级结构化日志（零明文）
# --------------------------------------------------------------------------- #
class RequestLogger:
    """请求级 JSONL 日志：字段白名单 + 长度上限 + 写失败降级（不打断代理）。

    **零明文保证**：只允许 `ALLOWED_REQUEST_LOG_FIELDS`；字符串字段 >128 字符或
    出现未知键 → `ValueError`（调用方 bug 应显式失败，而不是悄悄写内容）。
    """

    def __init__(
        self,
        path: os.PathLike | str | None = None,
        *,
        clock: Optional[Callable[[], str]] = None,
        id_factory: Optional[Callable[[], str]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self._clock = clock
        self._id_factory = id_factory
        self._on_error = on_error
        self._lock = threading.RLock()
        self._records: list[dict] = []
        self._errors = 0

    # ---- 属性 ----
    @property
    def path(self) -> Optional[Path]:
        return self._path

    @property
    def write_errors(self) -> int:
        return self._errors

    def records(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(self._records)

    # ---- 生成 / 校验 ----
    def new_request_id(self) -> str:
        if self._id_factory is not None:
            return str(self._id_factory())
        return "req_" + os.urandom(8).hex()

    def _validate(self, record: Mapping[str, Any]) -> dict:
        if not isinstance(record, Mapping):
            raise ValueError(f"request log record must be a mapping, got {type(record).__name__}")
        clean: dict[str, Any] = {}
        for key, value in record.items():
            if key not in ALLOWED_REQUEST_LOG_FIELDS:
                raise ValueError(
                    f"request log field {key!r} is not allowed; "
                    "request logs must never contain plaintext/content fields"
                )
            if isinstance(value, str):
                if len(value) > _MAX_LOG_STR:
                    raise ValueError(
                        f"request log field {key!r} looks like plaintext (len={len(value)})"
                    )
                clean[key] = value
            elif isinstance(value, bool) or isinstance(value, (int, float)) or value is None:
                clean[key] = value
            else:
                raise ValueError(f"request log field {key!r} has unsupported type {type(value).__name__}")
        return clean

    # ---- 写入 ----
    def log(self, record: Mapping[str, Any]) -> Optional[dict]:
        """校验并写一行 JSONL；写盘失败 → 记错误计数并返回 None（绝不抛出到请求路径）。"""
        clean = self._validate(record)  # 非法字段：显式失败（调用方 bug）
        clean.setdefault("at", self._now())
        with self._lock:
            self._records.append(clean)
        if self._path is None:
            return clean
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            with self._path.open("ab") as fh:
                fh.write(line.encode("utf-8") + b"\n")
                fh.flush()
                os.fsync(fh.fileno())
            return clean
        except OSError:
            with self._lock:
                self._errors += 1
            if self._on_error is not None:
                self._on_error("request_log_write_failed")
            return None

    def _now(self) -> str:
        if self._clock is not None:
            return str(self._clock())
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------- #
# 延迟样本（有界内存；只用于指标/SLO，不落盘）
# --------------------------------------------------------------------------- #
class LatencyTracker:
    """固定容量延迟样本（毫秒），提供 p50/p95/p99（最近 N 个请求）。"""

    def __init__(self, maxlen: int = 1024) -> None:
        if int(maxlen) < 1:
            raise ValueError("maxlen must be >= 1")
        self._samples: deque[float] = deque(maxlen=int(maxlen))
        self._lock = threading.Lock()

    def add(self, duration_ms: float) -> None:
        with self._lock:
            self._samples.append(max(0.0, float(duration_ms)))

    def samples(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._samples)

    def quantile(self, q: float) -> Optional[float]:
        values = sorted(self.samples())
        if not values:
            return None
        return quantile(values, q)


def quantile(sorted_values: Iterable[float], q: float) -> Optional[float]:
    """线性插值分位（输入需已排序）；空集返回 None。确定性、纯函数。"""
    values = list(sorted_values)
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must be within [0,1], got {q!r}")
    position = (len(values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return float(values[lower]) * (1.0 - weight) + float(values[upper]) * weight


# --------------------------------------------------------------------------- #
# SLO（纯函数）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SloThresholds:
    availability: float = 0.995          # 非 5xx / 总请求
    latency_p95_ms: float = 2000.0        # 代理额外延迟 p95
    latency_p99_ms: float = 5000.0
    extract_success: float = 0.98         # 抽取作业成功 / (成功+失败)
    min_samples: int = 20                 # 低于此样本量 → insufficient（禁止点估计）

    def describe(self) -> dict:
        return {
            "availability": self.availability,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_p99_ms": self.latency_p99_ms,
            "extract_success": self.extract_success,
            "min_samples": self.min_samples,
        }


DEFAULT_SLO_THRESHOLDS = SloThresholds()


def _status(value: float, threshold: float, *, lower_is_better: bool, samples: int, min_samples: int) -> str:
    if samples <= 0 or samples < min_samples:
        return "insufficient"
    if lower_is_better:
        return "ok" if value <= threshold else "breached"
    return "ok" if value >= threshold else "breached"


def availability_slo(total: int, failed: int, *, thresholds: SloThresholds = DEFAULT_SLO_THRESHOLDS) -> dict:
    total = int(total)
    failed = max(0, min(int(failed), total))
    if total <= 0:
        return {"name": "availability", "status": "insufficient", "value": None,
                "threshold": thresholds.availability, "samples": 0}
    value = (total - failed) / total
    return {
        "name": "availability",
        "status": _status(value, thresholds.availability, lower_is_better=False,
                          samples=total, min_samples=thresholds.min_samples),
        "value": value,
        "threshold": thresholds.availability,
        "samples": total,
        "failed": failed,
    }


def latency_slo(durations_ms: Iterable[float], *, thresholds: SloThresholds = DEFAULT_SLO_THRESHOLDS) -> dict:
    values = sorted(float(value) for value in durations_ms)
    p95 = quantile(values, 0.95)
    p99 = quantile(values, 0.99)
    samples = len(values)
    p95_status = _status(p95 or 0.0, thresholds.latency_p95_ms, lower_is_better=True,
                         samples=samples, min_samples=thresholds.min_samples)
    p99_status = _status(p99 or 0.0, thresholds.latency_p99_ms, lower_is_better=True,
                         samples=samples, min_samples=thresholds.min_samples)
    status = p95_status
    if p99_status == "breached":
        status = "breached"
    return {
        "name": "latency",
        "status": status,
        "p50_ms": quantile(values, 0.50),
        "p95_ms": p95,
        "p99_ms": p99,
        "threshold_p95_ms": thresholds.latency_p95_ms,
        "threshold_p99_ms": thresholds.latency_p99_ms,
        "samples": samples,
    }


def extract_success_slo(done: int, failed: int, *, thresholds: SloThresholds = DEFAULT_SLO_THRESHOLDS) -> dict:
    done, failed = int(done), int(failed)
    samples = done + failed
    if samples <= 0:
        return {"name": "extract_success", "status": "insufficient", "value": None,
                "threshold": thresholds.extract_success, "samples": 0}
    value = done / samples
    return {
        "name": "extract_success",
        "status": _status(value, thresholds.extract_success, lower_is_better=False,
                          samples=samples, min_samples=thresholds.min_samples),
        "value": value,
        "threshold": thresholds.extract_success,
        "samples": samples,
    }


def compute_slo_report(
    snapshot: Mapping[str, float],
    *,
    latency_samples: Iterable[float] = (),
    thresholds: SloThresholds = DEFAULT_SLO_THRESHOLDS,
) -> dict:
    """从指标快照 + 延迟样本算 SLO 报告（确定性；供告警/巡检使用）。"""
    def _sum(prefix: str) -> int:
        return int(sum(
            value for key, value in snapshot.items()
            if key == prefix or key.startswith(prefix + "{")
        ))

    total = _sum("planz_proxy_requests_total")
    server_errors = _sum("planz_proxy_errors_total")
    extract_done = _sum("planz_extract_jobs_total")
    checks = [
        availability_slo(total, server_errors, thresholds=thresholds),
        latency_slo(latency_samples, thresholds=thresholds),
        extract_success_slo(
            _sum("planz_extract_slots_verified_total"),
            _sum("planz_extract_slots_rejected_total") + _sum("planz_extract_jobs_failed_total"),
            thresholds=thresholds,
        ),
    ]
    statuses = [check["status"] for check in checks]
    overall = "breached" if "breached" in statuses else (
        "insufficient" if "insufficient" in statuses else "ok"
    )
    return {
        "overall": overall,
        "thresholds": thresholds.describe(),
        "checks": checks,
        "extract_jobs_done": extract_done,
    }


# --------------------------------------------------------------------------- #
# 组合容器：代理层注入用
# --------------------------------------------------------------------------- #
@dataclass
class Observability:
    """代理层可观测性容器（指标 + 请求日志 + 延迟样本 + 运行时注册）。"""

    metrics: Metrics = field(default_factory=Metrics)
    request_logger: Optional[RequestLogger] = None
    latency: LatencyTracker = field(default_factory=LatencyTracker)
    started_monotonic: float = field(default_factory=time.monotonic)
    slo_thresholds: SloThresholds = DEFAULT_SLO_THRESHOLDS
    _in_flight: int = field(default=0, init=False, repr=False)

    # ---- 生命周期 ----
    def begin_request(self) -> dict:
        request_id = (
            self.request_logger.new_request_id() if self.request_logger is not None
            else "req_" + os.urandom(8).hex()
        )
        with self.metrics._lock:  # noqa: SLF001 - 同模块内部，gauge 需原子自增
            self._in_flight += 1
            self.metrics.inc("planz_proxy_requests_total", help_text="proxy requests handled")
            self.metrics.set("planz_proxy_requests_in_flight", self._in_flight,
                             help_text="proxy requests currently in flight")
        return {"request_id": request_id, "started": time.monotonic()}

    def finish_request(
        self,
        ctx: Mapping[str, Any],
        *,
        status: int,
        error_code: Optional[str] = None,
        model: Optional[str] = None,
        stream: bool = False,
        is_complete: Optional[bool] = None,
        finish_reason: Optional[str] = None,
        bytes_delivered: int = 0,
        user_l0: Optional[str] = None,
        assistant_l0: Optional[str] = None,
        source_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        tenant: Optional[str] = None,
        tool_l0_count: int = 0,
        log: bool = True,
    ) -> Optional[dict]:
        duration_ms = max(0.0, (time.monotonic() - float(ctx.get("started", time.monotonic()))) * 1000.0)
        with self.metrics._lock:  # noqa: SLF001
            self._in_flight = max(0, self._in_flight - 1)
            self.metrics.set("planz_proxy_requests_in_flight", self._in_flight)
            self.metrics.inc("planz_proxy_status_total", labels={"status": str(int(status))},
                             help_text="proxy responses by HTTP status")
            if error_code:
                self.metrics.inc("planz_proxy_errors_total", labels={"code": str(error_code)},
                                 help_text="proxy errors by code (bounded label set)")
            self.metrics.inc("planz_proxy_request_duration_ms_sum", duration_ms,
                             help_text="sum of proxy request durations (ms)")
            self.metrics.inc("planz_proxy_request_duration_ms_count", 1,
                             help_text="count of proxy request durations")
        self.latency.add(duration_ms)
        record: Optional[dict] = None
        if log and self.request_logger is not None:
            payload: dict[str, Any] = {
                "request_id": str(ctx.get("request_id", "")),
                "stream": bool(stream),
                "duration_ms": round(duration_ms, 3),
                "status": int(status),
            }
            if model:
                payload["model"] = str(model)[:_MAX_LOG_STR]
            if is_complete is not None:
                payload["is_complete"] = bool(is_complete)
            if finish_reason:
                payload["finish_reason"] = str(finish_reason)[:_MAX_LOG_STR]
            if error_code:
                payload["error_code"] = str(error_code)[:_MAX_LOG_STR]
            if bytes_delivered:
                payload["bytes_delivered"] = int(bytes_delivered)
            if user_l0:
                payload["user_l0"] = str(user_l0)
            if assistant_l0:
                payload["assistant_l0"] = str(assistant_l0)
            if tool_l0_count:
                # internal-task：只写条数（工具正文永不进请求日志）
                payload["tool_l0_count"] = int(tool_l0_count)
            if source_id:
                payload["source_id"] = str(source_id)
            if episode_id:
                payload["episode_id"] = str(episode_id)
            if tenant and str(tenant) != "local":
                # 非 local 租户：请求日志带 tenant（local 日志与旧版逐字节一致）
                payload["tenant"] = str(tenant)[:_MAX_LOG_STR]
            record = self.request_logger.log(payload)
        return record

    # ---- 指标注册（运行时对象；duck typing，不 import 业务类） ----
    def register_runtime(self, *, store=None, ledger=None, extract_queue=None) -> None:
        metrics = self.metrics
        if store is not None:
            for kind in ("proposed", "verified", "rejected", "invalidated"):
                metrics.add_labeled_gauge(
                    "planz_slot_events", {"kind": kind},
                    (lambda slot_kind=kind, _store=store: float(sum(
                        1 for header in _store.event_headers() if header["event"] == slot_kind
                    ))),
                    help_text="slot events by kind (replayed from append-only log)",
                )
            metrics.add_gauge(
                "planz_slot_key_generation",
                lambda _store=store: float(len(_store.key_ring.kids())),
                help_text="number of slot key generations known to the key ring",
            )
            info = store.crypto_info()
            metrics.info(
                "planz_crypto_backend_info",
                {"backend": str(info["backend"]), "standard_aead": str(bool(info["standard_aead"])).lower()},
                help_text="active slot payload crypto backend (standard_aead=false means NON-STANDARD)",
            )
            metrics.add_gauge(
                "planz_slot_deletions_total",
                lambda _store=store: float(sum(
                    1 for event in _store.audit_events() if event.get("event") == "deletion_receipt"
                )),
                help_text="verified deletion receipts recorded",
            )
            metrics.add_gauge(
                "planz_slot_ttl_swept_total",
                lambda _store=store: float(sum(
                    1 for header in _store.event_headers()
                    if header["event"] == "invalidated" and header.get("reason") == "ttl_expired"
                )),
                help_text="slots invalidated by TTL sweep",
            )
        if ledger is not None:
            metrics.add_gauge(
                "planz_ledger_records_total",
                lambda _ledger=ledger: float(len(_ledger)),
                help_text="L0 ledger records",
            )
            metrics.add_gauge(
                "planz_ledger_incomplete_assistant_total",
                lambda _ledger=ledger: float(sum(
                    1 for record in _ledger.records
                    if getattr(record, "speaker", None) == "assistant"
                    and getattr(record, "is_complete", None) is False
                )),
                help_text="assistant L0 records with is_complete=False (truncated/cancelled)",
            )
        if extract_queue is not None:
            metrics.add_gauge(
                "planz_extract_queue_depth",
                lambda _queue=extract_queue: float(_queue.depth),
                help_text="pending extraction jobs in the queue",
            )
            metrics.add_gauge(
                "planz_extract_jobs_total",
                lambda _queue=extract_queue: float(_queue.stats.get("enqueued", 0)),
                help_text="extraction jobs enqueued (see jobs_failed_total for errors)",
            )
            metrics.add_gauge(
                "planz_extract_jobs_failed_total",
                lambda _queue=extract_queue: float(_queue.stats.get("failed", 0)),
                help_text="extraction jobs failed",
            )
            metrics.add_gauge(
                "planz_extract_slots_verified_total",
                lambda _queue=extract_queue: float(_queue.stats.get("slots_verified", 0)),
                help_text="slots verified from extraction jobs",
            )
            metrics.add_gauge(
                "planz_extract_slots_rejected_total",
                lambda _queue=extract_queue: float(_queue.stats.get("slots_rejected", 0)),
                help_text="slots rejected from extraction jobs",
            )

    # ---- 便捷 ----
    def predeclare(self) -> None:
        """启动时把已知计数器置 0（让 `/metrics` 在首个事件前就能被 scrape/告警）。"""
        metrics = self.metrics
        metrics.inc("planz_proxy_requests_total", 0,
                    help_text="proxy requests handled")
        metrics.inc("planz_sse_chunks_total", 0,
                    help_text="SSE chunks successfully written to clients")
        metrics.inc("planz_sse_disconnects_total", 0,
                    help_text="SSE writes aborted by client disconnect / socket error")
        metrics.inc("planz_metrics_scrapes_total", 0, help_text="number of /metrics scrapes")
        metrics.inc("planz_proxy_request_duration_ms_sum", 0,
                    help_text="sum of proxy request durations (ms)")
        metrics.inc("planz_proxy_request_duration_ms_count", 0,
                    help_text="count of proxy request durations")
        # internal-task：工具轮入账（口径见 docs/OPENCLAW-LIVE-TEST.md §6）
        metrics.inc("planz_tool_output_ingested_total", 0,
                    help_text="tool outputs written to L0 (speaker=tool)")
        metrics.inc("planz_tool_output_duplicate_total", 0,
                    help_text="tool outputs skipped by idempotency (already in L0)")
        metrics.inc("planz_tool_output_errors_total", 0,
                    help_text="tool outputs that could not be parsed/ingested")
        metrics.inc("planz_tool_output_truncated_total", 0,
                    help_text="tool outputs truncated by PLANZ_TOOL_OUTPUT_MAX_CHARS")
        metrics.inc("planz_empty_tool_round_skipped_total", 0,
                    help_text="empty assistant tool-call rounds not written to L0 (by design)")
        metrics.inc("planz_assistant_ingest_errors_total", 0,
                    help_text="assistant L0 ingest failures (ledger write errors)")

    def render_metrics(self) -> str:
        self.metrics.inc("planz_metrics_scrapes_total", help_text="number of /metrics scrapes")
        return self.metrics.render()

    def slo_report(self) -> dict:
        return compute_slo_report(
            self.metrics.snapshot(),
            latency_samples=self.latency.samples(),
            thresholds=self.slo_thresholds,
        )

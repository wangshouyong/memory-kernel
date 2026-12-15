# SPDX-License-Identifier: Apache-2.0
"""产品面 HTTP 层（internal-task）：stdlib `http.server`，无 web 框架、无外网调用。

路由（契约 `docs/PRODUCT-SURFACE.md` / `planz_api/openapi.json`）：

    GET  /                       极简静态 demo（单文件 HTML，同源调 API）
    GET  /demo                   同上
    GET  /openapi.json           OpenAPI 契约
    GET  /health                 健康检查（crypto/依赖无关）
    GET  /v1/memory/state        槽状态 / 覆盖率 / 遗忘计数
    POST /v1/memory/search       证据检索（证据 + 引用 + 状态）
    POST /v1/memory/answer       门控回答（emit_answer A/B/C/D + audit）
    POST /v1/memory/forget       forget 级联（L0 访问层遗忘 + 槽 crypto-shred）

鉴权：默认**不校验**（内网）；`ApiConfig.token` 非空时 `/v1/*` 需要
`Authorization: Bearer <token>` 或 `X-PlanZ-Token: <token>`（其它请求 401）。
本模块不 import 任何第三方库、不发起外网请求；只做 HTTP ↔ service 的翻译。
"""

from __future__ import annotations

import hmac
import json
import logging
import socket
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional

from .service import ApiConfig, ApiError, MemoryService

__all__ = ["MEMORY_STATE_PATH", "create_server", "make_handler"]

MEMORY_STATE_PATH = "/v1/memory/state"
MEMORY_SEARCH_PATH = "/v1/memory/search"
MEMORY_ANSWER_PATH = "/v1/memory/answer"
MEMORY_FORGET_PATH = "/v1/memory/forget"

_PACKAGE_DIR = Path(__file__).resolve().parent
_DEMO_NAME = "demo.html"
_OPENAPI_NAME = "openapi.json"
_AUTH_HEADERS = ("Authorization", "X-PlanZ-Token")


def _read_asset(name: str) -> bytes:
    return (_PACKAGE_DIR / name).read_bytes()


def make_handler(service: MemoryService, config: ApiConfig) -> type[BaseHTTPRequestHandler]:
    """构造绑定 `service` 的 handler 类（每个 server 一个；测试直接调用 service 也可）。"""

    class PlanZMemoryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PlanZ-API/0.1"
        sys_version = ""
        logger = logging.getLogger("planz_api.server")

        # ---------------------------------------------------------- 基础设施
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401 - 标准钩子
            self.logger.debug("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, status: int, obj: Mapping[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        def _send_error_json(self, status: int, error_type: str, message: str = "") -> None:
            self._send_json(status, {"error": {"type": error_type, "message": message}})

        def _reject_before_body(self, status: int, error_type: str, message: str = "") -> None:
            self._send_error_json(status, error_type, message)
            if self.command != "POST":
                return
            # Closing with unread TCP data can reset the connection and lose the
            # response. Send FIN first, then discard only a bounded amount of
            # in-flight data. Bytes already buffered by rfile need no draining.
            # Never parse a rejected body or wait for its declared length.
            try:
                self.connection.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + 0.1
                remaining = 64 * 1024
                while remaining:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0:
                        break
                    self.connection.settimeout(timeout)
                    chunk = self.connection.recv(min(8192, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except OSError:
                # The peer has closed or the drain time budget has expired.
                return

        def _send_html(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        def _send_bytes(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        def _authorised(self) -> bool:
            if not config.token:
                return True
            for header in _AUTH_HEADERS:
                raw = (self.headers.get(header) or "").strip()
                if not raw:
                    continue
                candidate = raw[len("Bearer "):].strip() if raw.lower().startswith("bearer ") else raw
                if hmac.compare_digest(candidate, config.token):
                    return True
            return False

        def _guard_v1(self) -> bool:
            if self._authorised():
                return True
            self._reject_before_body(401, "unauthorized", "missing or invalid token")
            return False

        def _read_json(self) -> Optional[dict]:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._reject_before_body(411, "missing_content_length")
                return None
            try:
                length = int(raw_length)
            except ValueError:
                self._reject_before_body(400, "invalid_content_length")
                return None
            if length < 0 or length > config.max_body_bytes:
                self._reject_before_body(413, "payload_too_large",
                                         f"max body is {config.max_body_bytes} bytes")
                return None
            raw = self.rfile.read(length)
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_error_json(400, "invalid_json", str(exc))
                return None
            if not isinstance(obj, dict):
                self._send_error_json(400, "invalid_json", "body must be a JSON object")
                return None
            return obj

        def _handle_service(self, call, *args, **kwargs) -> None:
            try:
                result = call(*args, **kwargs)
            except ApiError as exc:
                self._send_error_json(exc.status, exc.error_type, exc.message)
                return
            except Exception as exc:  # 显式 500，不静默吞
                self.logger.exception("unhandled service error")
                self._send_error_json(500, "internal_error", f"{type(exc).__name__}: {exc}")
                return
            self._send_json(200, result)

        # ---------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802 - 标准钩子
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path in ("/", "/demo"):
                try:
                    self._send_html(_read_asset(_DEMO_NAME))
                except OSError as exc:
                    self._send_error_json(500, "demo_unavailable", str(exc))
                return
            if path == "/openapi.json":
                try:
                    self._send_bytes(_read_asset(_OPENAPI_NAME), "application/json; charset=utf-8")
                except OSError as exc:
                    self._send_error_json(500, "openapi_unavailable", str(exc))
                return
            if path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "service": "planz_api",
                    "contract_version": service.config.contract_version,
                })
                return
            if path == MEMORY_STATE_PATH:
                if not self._guard_v1():
                    return
                self._handle_service(service.state)
                return
            self._send_error_json(404, "not_found", f"unknown path {path!r}")

        # ---------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802 - 标准钩子
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path not in (MEMORY_SEARCH_PATH, MEMORY_ANSWER_PATH, MEMORY_FORGET_PATH):
                if path in ("/", "/demo", "/openapi.json", "/health", MEMORY_STATE_PATH):
                    self._reject_before_body(405, "method_not_allowed", f"GET only: {path}")
                else:
                    self._reject_before_body(404, "not_found", f"unknown path {path!r}")
                return
            if not self._guard_v1():
                return
            body = self._read_json()
            if body is None:
                return
            if path == MEMORY_SEARCH_PATH:
                self._handle_service(service.search, body.get("query"),
                                     body.get("top_k"))
            elif path == MEMORY_ANSWER_PATH:
                if body.get("segments") is None and isinstance(body.get("text"), str):
                    # 最小契约（2026-11-20）：只核验引用，不改写文本、不判措辞。
                    self._handle_service(service.answer_cited, body.get("text"),
                                         body.get("cites") or [])
                else:
                    self._handle_service(service.answer, body.get("segments") or [],
                                         context=body.get("context"),
                                         policy=body.get("policy"),
                                         claim_mode=body.get("claim_mode"),
                                         # internal-task：可选请求字段（校验/归一化在 service 层：
                                         # 未知字段/非 hex 摘要/缺候选数 → 400 invalid_retrieval_trace；
                                         # 开关关 → 400 negative_evidence_disabled）
                                         retrieval_trace=body.get("retrieval_trace"))
            else:
                self._handle_service(service.forget, body.get("l0_id"),
                                     emitted_at=body.get("emitted_at"),
                                     reason=str(body.get("reason") or "user_request"))

        def _method_not_allowed(self) -> None:
            self._send_error_json(405, "method_not_allowed",
                                  f"{self.command} not allowed on {self.path}")

        do_PUT = _method_not_allowed  # noqa: N815 - 标准钩子
        do_DELETE = _method_not_allowed  # noqa: N815
        do_PATCH = _method_not_allowed  # noqa: N815

    return PlanZMemoryHandler


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(
    config: ApiConfig,
    *,
    service: Optional[MemoryService] = None,
    host: str = "127.0.0.1",
    port: int = 3460,
) -> "_DaemonThreadingHTTPServer":
    """创建（未启动的）HTTP server；`port=0` 由系统分配（测试用）。

    `service` 必须有；生产入口 `planz_api.server_from_env()` / `python -m planz_api serve`
    会按 env 构建（账本密钥缺失时 fail-closed）。
    """
    if service is None:
        raise TypeError("create_server requires an explicit MemoryService")
    handler = make_handler(service, config)
    server = _DaemonThreadingHTTPServer((host, int(port)), handler)
    server.service = service  # type: ignore[attr-defined]
    server.config = config  # type: ignore[attr-defined]
    return server

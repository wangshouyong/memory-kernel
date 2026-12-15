# SPDX-License-Identifier: Apache-2.0
"""Python SDK（internal-task）：薄客户端，只做 HTTP ↔ dict；覆盖 4 个记忆端点。

用法：

```python
from planz_api import PlanzClient
cli = PlanzClient("http://127.0.0.1:3460")
print(cli.health())
cli.search("用户的设备偏好", top_k=5)
cli.answer([{"type": "claim", "text": "...", "cites": [{"anchor": "a_000000", "quote": "..."}]}])
cli.forget("a_000000", emitted_at="2026-11-14T02:00:00+08:00")
cli.state()
```

只依赖 stdlib（`urllib`）；无第三方 HTTP 库。错误统一抛 `PlanzApiError`
（`status` / `error_type` / `payload`），不做静默重试。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Mapping, Optional, Sequence

__all__ = ["DEFAULT_BASE_URL", "PlanzApiError", "PlanzClient"]

DEFAULT_BASE_URL = "http://127.0.0.1:3460"


class PlanzApiError(Exception):
    """API 调用失败（非 2xx 或网络错误）。坚持显式失败，不静默重试/降级。"""

    def __init__(self, status: int, error_type: str, message: str = "",
                 payload: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(f"{status} {error_type}: {message}" if message else f"{status} {error_type}")
        self.status = int(status)
        self.error_type = error_type
        self.message = message
        self.payload = dict(payload or {})


class PlanzClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, *, token: Optional[str] = None,
                 timeout: float = 10.0) -> None:
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url must be a non-empty string")
        self._base = base_url.rstrip("/")
        self._token = token
        self._timeout = float(timeout)

    # ---- 基础设施 -------------------------------------------------------- #
    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "PlanzClient":
        e = os.environ if env is None else env
        return cls(e.get("PLANZ_API_BASE_URL") or DEFAULT_BASE_URL,
                   token=(e.get("PLANZ_API_TOKEN") or "").strip() or None,
                   timeout=float(e.get("PLANZ_API_TIMEOUT_S") or 10.0))

    @property
    def base_url(self) -> str:
        return self._base

    def _request(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None) -> dict:
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        req = urllib.request.Request(self._base + path, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = {"raw": raw.decode("utf-8", errors="replace")}
            err = payload.get("error") or {}
            raise PlanzApiError(exc.code, str(err.get("type") or "http_error"),
                                str(err.get("message") or ""), payload) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise PlanzApiError(0, "network_error", str(exc)) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PlanzApiError(0, "invalid_response", str(exc)) from exc

    # ---- 端点 ------------------------------------------------------------ #
    def health(self) -> dict:
        return self._request("GET", "/health")

    def search(self, query: str, *, top_k: Optional[int] = None) -> dict:
        body: dict[str, Any] = {"query": query}
        if top_k is not None:
            body["top_k"] = int(top_k)
        return self._request("POST", "/v1/memory/search", body)

    def answer(self, segments: Sequence[Mapping[str, Any]], *,
               context: Optional[Mapping[str, Any]] = None,
               policy: Optional[str] = None,
               claim_mode: Optional[str] = None) -> dict:
        body: dict[str, Any] = {"segments": list(segments)}
        if context is not None:
            body["context"] = dict(context)
        if policy is not None:
            body["policy"] = policy
        if claim_mode is not None:
            body["claim_mode"] = claim_mode
        return self._request("POST", "/v1/memory/answer", body)

    def forget(self, l0_id: str, *, emitted_at: str, reason: str = "user_request") -> dict:
        return self._request("POST", "/v1/memory/forget",
                             {"l0_id": l0_id, "emitted_at": emitted_at, "reason": reason})

    def state(self) -> dict:
        return self._request("GET", "/v1/memory/state")

    def openapi(self) -> dict:
        return self._request("GET", "/openapi.json")

# SPDX-License-Identifier: Apache-2.0
"""路径路由（BYOK）：`/r/<vendor>/v1/...` → 白名单里的厂商地址。

设计要点（见 COMPONENT-CONTRACT / PROVIDER-PLUGIN-CONTRACT）：
* 白名单**只存厂商名与 base_url，永不存密钥**；key 由调用方（宿主的 provider 配置）自带，
  代理原样透传 `Authorization` / `x-api-key`，不读、不存、不打印。
* 路径里的厂商名是唯一路由依据，确定性、可复算；不在白名单 → 404（不猜、不回退）。
* 协议由内层路径决定（`/v1/chat/completions` = openai，`/v1/messages` = anthropic）。

所以"加一家厂商"= 白名单加一行（不含密钥），"换模型/换厂商"对终端用户 = 改自己宿主的 baseUrl。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

ENV_VENDOR_ROUTES = "PLANZ_VENDOR_ROUTES"

_VENDOR_PREFIX = "/r/"


class VendorRoutesError(Exception):
    """白名单不可用（文件坏了/格式错）。fail-closed。"""


@dataclass(frozen=True)
class VendorRoute:
    vendor: str
    base_url: str


def parse_vendor_path(path: str) -> Optional[tuple[str, str]]:
    """`/r/deepseek/v1/chat/completions` → (`deepseek`, `/v1/chat/completions`)。

    不是本路由形态返回 None；形态对但缺内层路径也返回 None（由调用方 404）。
    """
    normalized = (path or "").rstrip("/")
    if not normalized.startswith(_VENDOR_PREFIX):
        return None
    rest = normalized[len(_VENDOR_PREFIX):]
    if "/" not in rest:
        return None
    vendor, inner = rest.split("/", 1)
    vendor = vendor.strip()
    if not vendor or not inner.strip():
        return None
    return vendor, "/" + inner.lstrip("/")


class VendorRoutes:
    """`PLANZ_VENDOR_ROUTES` 指向的 JSON 白名单；按 mtime 热加载。"""

    def __init__(self, path: Optional[str]) -> None:
        self._path = (path or "").strip() or None
        self._routes: dict[str, str] = {}
        self._stamp: Optional[tuple[int, int]] = None
        self._error: Optional[str] = None
        if self._path is not None:
            self.refresh()

    @property
    def enabled(self) -> bool:
        return bool(self._routes)

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "file": self._path,
            "vendors": sorted(self._routes),
            "error": self._error,
        }

    def _file_stamp(self) -> Optional[tuple[int, int]]:
        if self._path is None:
            return None
        try:
            info = os.stat(self._path)
        except OSError:
            return None
        return (info.st_mtime_ns, info.st_size)

    def refresh(self) -> bool:
        stamp = self._file_stamp()
        if stamp is None:
            if self._path is not None:
                self._error = f"vendor routes file not found: {self._path}"
            return False
        if stamp == self._stamp:
            return False
        try:
            with open(self._path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            # 坏文件保留上一份可用白名单，错误可见（不静默清空）。
            self._error = f"{self._path}: {type(exc).__name__}: {exc}"
            self._stamp = stamp
            return True
        if not isinstance(raw, dict):
            self._error = f"{self._path}: expected an object {{vendor: baseUrl}}"
            self._stamp = stamp
            return True
        routes: dict[str, str] = {}
        for key, value in raw.items():
            vendor = str(key).strip().lower()
            if not vendor or not isinstance(value, str) or not value.strip():
                self._error = f"{self._path}: invalid entry {key!r} (want non-empty string)"
                self._stamp = stamp
                return True
            routes[vendor] = value.strip().rstrip("/")
        self._routes = routes
        self._error = None
        self._stamp = stamp
        return True

    def lookup(self, vendor: str) -> Optional[VendorRoute]:
        name = (vendor or "").strip().lower()
        if not name:
            return None
        base = self._routes.get(name)
        if base is None:
            return None
        return VendorRoute(vendor=name, base_url=base)

# SPDX-License-Identifier: Apache-2.0
"""上游厂商可插拔（provider-plugin-v1）。

契约：`docs/PROVIDER-PLUGIN-CONTRACT.md`。本模块只做三件事：
1. 读 `providers.d/*.json` 并做严格校验（未知字段/缺字段/文件坏了 → 抛错，不静默跳过）；
2. 按 `model` 字符串做**确定性路由**（精确 > 最长前缀 > id 字典序）；
3. 聚合 `/v1/models`。

零模型、零时钟、零网络（路由是纯函数）。热加载由调用方按 mtime 触发。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .protocols import PROTOCOLS

ENV_PROVIDERS_DIR = "PLANZ_PROVIDERS_DIR"

PROVIDER_CONTRACT_VERSION = "provider-plugin-v1"

_ALLOWED_FIELDS = frozenset({
    "id", "baseUrl", "apiKey", "apiKeyEnv", "models", "modelPrefixes",
    "timeoutSeconds", "protocol",
})


class ProviderConfigError(Exception):
    """配置不可用（语法/校验/环境变量缺失）。一律 fail-closed。"""


class ProtocolMismatch(Exception):
    """同一个 model 只被另一协议的厂商认领。禁止跨协议翻译，直接拒绝。"""

    def __init__(self, model: str, provider_id: str, provider_protocol: str,
                 request_protocol: str) -> None:
        self.model = model
        self.provider_id = provider_id
        self.provider_protocol = provider_protocol
        self.request_protocol = request_protocol
        super().__init__(
            f"model {model!r} is served by provider {provider_id!r} over "
            f"{provider_protocol!r}, but this request arrived as {request_protocol!r}"
        )


class UnknownModelRoute(Exception):
    """没有厂商认领这个 model。绝不猜一个最像的。"""

    def __init__(self, model: str, known: list[str]) -> None:
        self.model = model
        self.known = tuple(known)
        super().__init__(f"no provider claims model {model!r}; registered: {', '.join(known) or '(none)'}")


@dataclass(frozen=True)
class ProviderSpec:
    """一家上游厂商的不可变描述。"""

    id: str
    base_url: str
    api_key: Optional[str] = None
    models: tuple[str, ...] = ()
    model_prefixes: tuple[str, ...] = ()
    timeout_s: Optional[float] = None
    source_path: Optional[str] = None
    #: 该厂商说的线格式；入口协议必须与它一致（同协议透传，绝不翻译）。
    protocol: str = "openai"

    @property
    def chat_url(self) -> str:
        # 复用代理层已冻结的归一规则，避免两套 URL 语义。
        from .proxy import upstream_chat_completions_url

        return upstream_chat_completions_url(self.base_url)

    @property
    def models_url(self) -> str:
        from .proxy import upstream_models_url

        return upstream_models_url(self.base_url)


def _require_str(raw: Mapping[str, Any], key: str, *, path: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ProviderConfigError(f"{path}: '{key}' must be a non-empty string")
    return value.strip()


def _str_list(raw: Mapping[str, Any], key: str, *, path: str) -> tuple[str, ...]:
    value = raw.get(key)
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ProviderConfigError(f"{path}: '{key}' must be an array of strings")
    cleaned = tuple(item.strip() for item in value if item.strip())
    if len(cleaned) != len(value):
        raise ProviderConfigError(f"{path}: '{key}' contains an empty entry")
    return cleaned


def parse_provider_spec(raw: Mapping[str, Any], *, path: str,
                        env: Optional[Mapping[str, str]] = None) -> ProviderSpec:
    """把一份 JSON 解析成 ProviderSpec；任何可疑之处都抛错（不猜、不补默认）。"""
    if not isinstance(raw, Mapping):
        raise ProviderConfigError(f"{path}: provider file must contain a JSON object")

    unknown = set(raw) - _ALLOWED_FIELDS
    if unknown:
        raise ProviderConfigError(
            f"{path}: unknown field(s) {sorted(unknown)}; allowed: {sorted(_ALLOWED_FIELDS)}"
        )

    provider_id = _require_str(raw, "id", path=path)
    base_url = _require_str(raw, "baseUrl", path=path)

    models = _str_list(raw, "models", path=path)
    prefixes = _str_list(raw, "modelPrefixes", path=path)
    if not models and not prefixes:
        raise ProviderConfigError(
            f"{path}: provider {provider_id!r} claims nothing "
            "(give 'models' and/or 'modelPrefixes'); a dead route is a config bug"
        )

    inline_key = raw.get("apiKey")
    key_env = raw.get("apiKeyEnv")
    if inline_key is not None and key_env is not None:
        raise ProviderConfigError(f"{path}: give either 'apiKey' or 'apiKeyEnv', not both")
    api_key: Optional[str] = None
    if inline_key is not None:
        if not isinstance(inline_key, str) or not inline_key.strip():
            raise ProviderConfigError(f"{path}: 'apiKey' must be a non-empty string")
        api_key = inline_key.strip()
    elif key_env is not None:
        if not isinstance(key_env, str) or not key_env.strip():
            raise ProviderConfigError(f"{path}: 'apiKeyEnv' must be a non-empty string")
        source = os.environ if env is None else env
        resolved = (source.get(key_env.strip()) or "").strip()
        if not resolved:
            # fail-closed：key 环境变量没配好，这家厂商直接不可用，而不是"匿名请求"。
            raise ProviderConfigError(
                f"{path}: 'apiKeyEnv' points at {key_env!r}, but that variable is empty/unset"
            )
        api_key = resolved

    timeout_raw = raw.get("timeoutSeconds")
    timeout_s: Optional[float] = None
    if timeout_raw is not None:
        if not isinstance(timeout_raw, (int, float)) or isinstance(timeout_raw, bool) or timeout_raw <= 0:
            raise ProviderConfigError(f"{path}: 'timeoutSeconds' must be a positive number")
        timeout_s = float(timeout_raw)

    protocol = raw.get("protocol", "openai")
    if protocol not in PROTOCOLS:
        raise ProviderConfigError(
            f"{path}: 'protocol' must be one of {list(PROTOCOLS)}, got {protocol!r}"
        )

    return ProviderSpec(
        id=provider_id,
        base_url=base_url,
        api_key=api_key,
        models=models,
        model_prefixes=prefixes,
        timeout_s=timeout_s,
        source_path=path,
        protocol=str(protocol),
    )


@dataclass
class _Snapshot:
    specs: tuple[ProviderSpec, ...]
    stamp: tuple[Any, ...]
    error: Optional[str] = None


class ProviderRegistry:
    """`providers.d` 的只读视图；调用方在每次请求前 `refresh()`。

    * 目录未配置 / 不存在 / 为空 → `enabled=False`，调用方退回单上游行为。
    * 重载失败 → **保留上一份可用配置**，同时把错误暴露到 `status()`（fail-closed：
      错误可见，但不会让整个代理因为一个坏文件停摆）。
    """

    def __init__(self, directory: Optional[str], *, env: Optional[Mapping[str, str]] = None) -> None:
        self._dir = (directory or "").strip() or None
        self._env = env
        self._snapshot = _Snapshot(specs=(), stamp=())
        self._last_error: Optional[str] = None
        if self._dir is not None:
            self._snapshot = self._load()

    # ---- 状态 ----
    @property
    def enabled(self) -> bool:
        return bool(self._snapshot.specs)

    @property
    def specs(self) -> tuple[ProviderSpec, ...]:
        return self._snapshot.specs

    def status(self) -> dict:
        return {
            "contract_version": PROVIDER_CONTRACT_VERSION,
            "enabled": self.enabled,
            "directory": self._dir,
            "providers": [spec.id for spec in self._snapshot.specs],
            "error": self._last_error,
        }

    # ---- 加载 ----
    def _stamp(self) -> tuple[Any, ...]:
        if self._dir is None or not os.path.isdir(self._dir):
            return ()
        entries: list[Any] = []
        try:
            dir_mtime = os.stat(self._dir).st_mtime_ns
            for name in sorted(os.listdir(self._dir)):
                if not name.endswith(".json"):
                    continue
                full = os.path.join(self._dir, name)
                try:
                    entries.append((name, os.stat(full).st_mtime_ns, os.path.getsize(full)))
                except OSError:
                    continue
        except OSError:
            return ()
        return (dir_mtime, *entries)

    def _load(self) -> _Snapshot:
        stamp = self._stamp()
        if self._dir is None or not os.path.isdir(self._dir):
            self._last_error = None if self._dir is None else f"providers dir not found: {self._dir}"
            return _Snapshot(specs=(), stamp=stamp)

        specs: list[ProviderSpec] = []
        seen: dict[str, str] = {}
        for name in sorted(os.listdir(self._dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(self._dir, name)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                # 原子重载：坏文件 → 整份保留旧配置并报错，绝不"跳过继续"。
                self._last_error = f"{path}: {type(exc).__name__}: {exc}"
                return self._snapshot
            try:
                spec = parse_provider_spec(raw, path=path, env=self._env)
            except ProviderConfigError as exc:
                self._last_error = str(exc)
                return self._snapshot
            if spec.id in seen:
                self._last_error = f"{path}: duplicate provider id {spec.id!r} (also in {seen[spec.id]})"
                return self._snapshot
            seen[spec.id] = path
            specs.append(spec)

        self._last_error = None
        return _Snapshot(specs=tuple(sorted(specs, key=lambda s: s.id)), stamp=stamp)

    def refresh(self) -> bool:
        """mtime 变了才重载；返回是否真的重载。"""
        if self._dir is None:
            return False
        stamp = self._stamp()
        if stamp == self._snapshot.stamp and self._snapshot.specs:
            return False
        new_snapshot = self._load()
        if self._last_error is not None and self._snapshot.specs:
            # 保留旧配置，只更新错误信息与 stamp，避免每个请求都重试同一个坏文件。
            self._snapshot = _Snapshot(
                specs=self._snapshot.specs, stamp=new_snapshot.stamp, error=self._last_error
            )
            return True
        self._snapshot = new_snapshot
        return True

    # ---- 路由 ----
    def resolve(self, model: str, protocol: Optional[str] = None) -> ProviderSpec:
        """确定性路由：精确 > 最长前缀 > id 字典序；`protocol` 给定时只在同协议内选。"""
        target = (model or "").strip()
        specs = self._snapshot.specs
        if not specs:
            raise ProviderConfigError("provider registry is empty; cannot route any model")

        def _match(pool: tuple[ProviderSpec, ...]) -> Optional[ProviderSpec]:
            for spec in pool:
                if target in spec.models:
                    return spec
            best: Optional[ProviderSpec] = None
            best_len = -1
            for spec in pool:
                for prefix in spec.model_prefixes:
                    if target.startswith(prefix):
                        if len(prefix) > best_len or (
                            len(prefix) == best_len and best is not None and spec.id < best.id
                        ):
                            best, best_len = spec, len(prefix)
            return best

        pool = specs if protocol is None else tuple(s for s in specs if s.protocol == protocol)
        matched = _match(pool)
        if matched is not None:
            return matched
        if protocol is not None:
            # 有厂商认领这个 model，只是协议不同 → 明确拒绝，绝不偷偷翻译。
            other = _match(specs)
            if other is not None:
                raise ProtocolMismatch(target, other.id, other.protocol, protocol)
        raise UnknownModelRoute(target, [spec.id for spec in specs])

    def models_payload(self) -> dict:
        """聚合各家声明的模型；未声明模型的厂商不出现在列表里（不猜）。"""
        data = []
        for spec in self._snapshot.specs:
            for model_id in spec.models:
                data.append({"id": model_id, "object": "model", "owned_by": spec.id})
        return {"object": "list", "data": data}

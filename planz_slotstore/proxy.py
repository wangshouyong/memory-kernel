# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：OpenAI 兼容的 `POST /v1/chat/completions` 代理。

它只做四件事（D-PZ-13 契约）
────────────────────────────────────────────────────────────────────────────
1. **转发**：请求体逐字节转给可配置上游（`PLANZ_UPSTREAM_BASE_URL`，默认
   `http://127.0.0.1:3425`），不解析/不改写请求内容；
2. **SSE 逐块透传**：`stream:true` 时按行读取上游、**立即写回并 flush**，不缓冲整段、
   不改内容；同时按 delivered 内容累计"用户实际看到了什么"；
3. **L0 入账**：响应结束后把 assistant 实际送达文本写进账本，带 C6 三元组
   （`is_complete / finish_reason / delivered_sha256`）；请求里最后一条 user 消息按幂等键
   去重入账；**工具轮**（internal-task）：请求里的 `role=tool` 工具输出按 `speaker="tool"` 入账，
   空 assistant 工具轮不写空记录（口径见 `docs/OPENCLAW-LIVE-TEST.md` §6）；
4. **异步排队**：把 user L0 入队给 `ExtractQueue`（不阻塞响应）；**代理不做记忆抽取**。
   工具 L0 **不入队**（工具输出不产槽、不进断言池；它只是可引用的原文证据）。

判定口径（C6，冻结）
────────────────────
* `is_complete=True` 当且仅当：上游正常结束（`[DONE]` / 正常 `finish_reason`）
  **且** 全部 SSE 增量写成功；
* 客户端断连 / 写失败 → `is_complete=False`、`finish_reason="cancel"`，
  L0 保留"用户实际看到的部分"；
* `delivered_sha256 = sha256(拼接后的原始字节)`（NFC 归一前）；账本 `content_hash`
  仍是对 NFC 后 content 的哈希——两者用途不同。
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Optional

from memory_kernel.canon import sha256_hex
from memory_kernel.ledger import AnchorLedger

from . import crypto
from .extract_queue import EXTRACT_JOBS_FILE, ExtractQueue
from .ledger_ingest import (
    ENV_LEDGER_INGEST_STRICT,
    INGEST_INDEX_FILE,
    MODALITY_STREAM,
    MODALITY_TEXT,
    LedgerIngestor,
)
from .security import ENV_PII_ATTRIBUTES, ENV_SLOT_KEY_PREVIOUS, RetentionPolicy, parse_key_list
from .tenant import DEFAULT_TENANT, validate_tenant_id
from .namespace import parse_namespace, validate_principal_id
from .observability import Observability, RequestLogger
from .providers import (
    ENV_PROVIDERS_DIR,
    ProtocolMismatch,
    ProviderConfigError,
    ProviderRegistry,
    UnknownModelRoute,
)
from . import protocols, routes
from . import flush_sink
from .slot_store import SlotStore, utc_now_iso

__all__ = [
    "CHAT_COMPLETIONS_PATH",
    "DEFAULT_UPSTREAM_BASE_URL",
    "ENV_LEDGER_KEY",
    "ENV_LEDGER_INGEST_STRICT",
    "ENV_SLOT_KEY",
    "ENV_STATE_DIR",
    "ENV_TOOL_INGEST",
    "ENV_TOOL_OUTPUT_MAX_CHARS",
    "ENV_UPSTREAM_API_KEY",
    "ENV_UPSTREAM_BASE_URL",
    "HEADER_AGENT_SESSION",
    "NORMAL_FINISH_REASONS",
    "ProxyConfig",
    "ProxyDeps",
    "build_dependencies",
    "create_server",
    "parse_agent_session",
    "upstream_chat_completions_url",
]

# --------------------------------------------------------------------------- #
# 常量 / env 名
# --------------------------------------------------------------------------- #
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
MODELS_PATH = "/v1/models"
DEFAULT_UPSTREAM_BASE_URL = "http://127.0.0.1:3425"
DEFAULT_PROXY_HOST = "127.0.0.1"
DEFAULT_PROXY_PORT = 3450
DEFAULT_STATE_DIR = os.path.join("data", "planz-v0")
DEFAULT_UPSTREAM_TIMEOUT_S = 120.0

ENV_UPSTREAM_BASE_URL = "PLANZ_UPSTREAM_BASE_URL"
ENV_UPSTREAM_API_KEY = "PLANZ_UPSTREAM_API_KEY"
ENV_PROXY_HOST = "PLANZ_PROXY_HOST"
ENV_PROXY_PORT = "PLANZ_PROXY_PORT"
ENV_STATE_DIR = "PLANZ_STATE_DIR"
ENV_LEDGER_KEY = "PLANZ_LEDGER_KEY"
ENV_SLOT_KEY = "PLANZ_SLOT_KEY"
ENV_TENANT_ID = "PLANZ_TENANT_ID"
ENV_AGENT_ID = "PLANZ_AGENT_ID"
ENV_NAMESPACE = "PLANZ_NAMESPACE"
ENV_EXTRACT_WORKERS = "PLANZ_EXTRACT_WORKERS"
ENV_EXTRACT_MIN_INTERVAL_MS = "PLANZ_EXTRACT_MIN_INTERVAL_MS"
ENV_UPSTREAM_TIMEOUT_S = "PLANZ_UPSTREAM_TIMEOUT_S"
#: 无头直连的真实产品（不认 `X-PlanZ-*` 头）时，从请求体确定性推断 source/episode；
#: 默认关 = 保持 v0 行为（落到 `planz-proxy` / `default`）。
ENV_IDENTITY_INFER = "PLANZ_IDENTITY_INFER"
#: 允许浏览器直连：答复 OPTIONS 预检并给响应加 CORS 头；默认关（本地代理不默认放开）。
ENV_PROXY_CORS = "PLANZ_PROXY_CORS"
#: 实机排查用：把最后一次请求体原样落到 `<state_dir>/last_request.json`（默认关，含用户内容）。
ENV_DEBUG_DUMP_BODY = "PLANZ_DEBUG_DUMP_BODY"
#: 真实产品会把"运行时上下文"当成额外 user 消息追加在人类消息之后（OpenClaw 就是这样）。
#: 以这些前缀开头的 user 消息不当 human turn；逗号/分号分隔，默认空 = v0 行为。
ENV_USER_SKIP_PREFIXES = "PLANZ_USER_SKIP_PREFIXES"
#: 工具轮入账（internal-task）：`role=tool` 输出以 `speaker="tool"` 入 L0 且空 assistant 工具轮
#: 不落空记录。默认 **1（开）**；`0` = 精确恢复 v0 行为（工具输出不入账 / 空记录照旧写）。
ENV_TOOL_INGEST = "PLANZ_TOOL_INGEST"
#: 单条工具输出最大字符数；默认 `0` = 不截断。>0 时超长截断并追加**可见**标记 + 计数。
ENV_TOOL_OUTPUT_MAX_CHARS = "PLANZ_TOOL_OUTPUT_MAX_CHARS"
#: 注入 L0 的 episode 前缀；`infer-` 开头的 id 表示"由请求体推断、不是调用方显式声明"。
INFERRED_EPISODE_PREFIX = "infer-"

#: 视为"上游正常结束"的 finish_reason（C6）
NORMAL_FINISH_REASONS = frozenset({
    "stop", "length", "end_turn", "tool_calls", "function_call", "content_filter",
})

#: 从客户端透传到上游的请求头白名单（其余一律不转发）
_FORWARD_HEADERS = (
    "content-type", "accept", "openai-beta", "x-request-id",
    # Anthropic 协议：版本与 beta 头必须透传，否则上游 400。
    "anthropic-version", "anthropic-beta",
)

#: 客户端 → 代理的自定义头（会话标识 / 幂等 / 轮次）
HEADER_SOURCE_ID = "X-PlanZ-Source-Id"
HEADER_EPISODE_ID = "X-PlanZ-Episode-Id"
HEADER_TURN_INDEX = "X-PlanZ-Turn-Index"
HEADER_REQUEST_ID = "X-PlanZ-Request-Id"
#: 工作台会话归属（第 3 步：检索分层 + 来源标注，2026-11-24）。
#: 宿主 每次调模型都带 `<工作台 session_id>`（`s_<16 hex>`）；代理据此在 L0 记录上
#: 写可选字段 `AnchorRecord.session_id`。**没有这个头 = 旧行为**（不写字段，字节不变）。
HEADER_AGENT_SESSION = "X-Agent-Session"

#: 合法的会话 id 形状（与 宿主 `SessionStore` 的生成规则一致：`s_` + 16 位小写 hex）。
#: 非法头 → 忽略并 warning（不报错：旧客户端/畸形头不该让对话 4xx）。
_AGENT_SESSION_RE = re.compile(r"\As_[0-9a-f]{16}\Z")

DEFAULT_SOURCE_ID = "planz-proxy"
DEFAULT_EPISODE_ID = "default"

#: 模块级 logger（`parse_agent_session()` 等模块函数用；handler 内部用自己的 logger）。
_LOG = logging.getLogger("planz_slotstore.proxy")


class ProxyError(Exception):
    """代理层显式失败（配置/上游/解析）。"""


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def _env_get(env: Optional[Mapping[str, str]], key: str) -> Optional[str]:
    source = os.environ if env is None else env
    value = source.get(key)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _env_int(env: Optional[Mapping[str, str]], key: str, default: int) -> int:
    raw = _env_get(env, key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ProxyError(f"{key} must be an integer, got {raw!r}") from exc


def _env_float(env: Optional[Mapping[str, str]], key: str, default: float) -> float:
    raw = _env_get(env, key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ProxyError(f"{key} must be a number, got {raw!r}") from exc


def _split_list(raw: Optional[str]) -> tuple[str, ...]:
    """把 `a,b;c` 拆成元组（去空白、丢空项）。"""
    if not raw:
        return ()
    items = raw.replace(";", ",").split(",")
    return tuple(item.strip() for item in items if item.strip())


def _env_flag(env: Optional[Mapping[str, str]], key: str, default: bool) -> bool:
    """布尔开关：只接受 1/0/true/false/yes/no/on/off；其它值显式报错（不猜）。"""
    raw = _env_get(env, key)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ProxyError(
        f"{key} must be a boolean flag (1/0/true/false/yes/no/on/off), got {raw!r}"
    )


def upstream_chat_completions_url(base_url: str) -> str:
    """把上游 base URL 归一成 `/v1/chat/completions` 端点（确定性，不猜别的路径）。"""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ProxyError("upstream base url must be a non-empty str")
    base = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProxyError(f"upstream base url must be http(s)://host[:port], got {base_url!r}")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + CHAT_COMPLETIONS_PATH


def upstream_models_url(base_url: str) -> str:
    """把上游 base URL 归一成 `GET /v1/models` 端点（真实产品保存连接时会先拉模型列表）。

    与 `upstream_chat_completions_url()` 同一套归一规则：接受 `...`、`.../v1`、
    `.../v1/chat/completions`、`.../v1/models` 四种写法。
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ProxyError("upstream base url must be a non-empty str")
    base = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProxyError(f"upstream base url must be http(s)://host[:port], got {base_url!r}")
    for suffix in ("/v1/chat/completions", "/v1/models", "/chat/completions", "/v1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base + "/v1/models"


@dataclass(frozen=True)
class ProxyConfig:
    """代理配置（全部来自 env / 显式传入；**没有内置密钥**）。"""

    upstream_base_url: str = DEFAULT_UPSTREAM_BASE_URL
    upstream_api_key: Optional[str] = None
    host: str = DEFAULT_PROXY_HOST
    port: int = DEFAULT_PROXY_PORT
    state_dir: str = DEFAULT_STATE_DIR
    ledger_key: bytes = b""
    slot_key: bytes = b""
    #: 前代槽密钥（轮换后用于解密旧数据；每项 >= 16 字节，来源 `PLANZ_SLOT_KEY_PREVIOUS`）
    slot_previous_keys: tuple[bytes, ...] = ()
    #: PII 属性集（覆盖默认集；来源 `PLANZ_PII_ATTRIBUTES`，值为空表示用默认）
    pii_attributes: tuple[str, ...] = ()
    #: 多租户隔离：该代理实例服务的租户（默认 `local`；来源 `PLANZ_TENANT_ID`）
    tenant_id: str = DEFAULT_TENANT
    #: 多 Agent：写入方 agent（默认 None = 旧行为；来源 `PLANZ_AGENT_ID`）
    agent_id: Optional[str] = None
    #: 命名空间（默认 private；共享须显式 `shared:<id>` 且 ACL 已配置；来源 `PLANZ_NAMESPACE`）
    namespace: str = "private"
    extract_workers: int = 1
    extract_min_interval_ms: int = 0
    slot_ttl_days: Optional[float] = None
    crypto_backend: Optional[str] = None
    upstream_timeout_s: float = DEFAULT_UPSTREAM_TIMEOUT_S
    #: 真实产品接入：从请求体推断 episode（默认关 = v0 行为，落 `default`）。
    identity_infer: bool = False
    #: 浏览器直连：OPTIONS 预检 + CORS 响应头（默认关）。
    cors_enabled: bool = False
    #: 实机排查：把最后一次请求体落盘到 `<state_dir>/last_request.json`（默认关）。
    debug_dump_body: bool = False
    #: 以这些前缀开头的 user 消息来自产品注入的运行时上下文，不算 human turn（默认空）。
    user_skip_prefixes: tuple[str, ...] = ()
    #: 工具轮入账（internal-task）：`role=tool` 输出入 L0 + 空 assistant 工具轮不落空记录。
    #: 默认 **True**（缺陷修复默认生效）；`ENV_TOOL_INGEST=0` 精确恢复 v0 行为。
    tool_ingest: bool = True
    #: 单条工具输出最大字符数（0 = 不截断，默认）。>0 时截断并追加可见标记。
    tool_output_max_chars: int = 0
    #: 记账门槛（docs/LEDGER-AUDIT-2026-11-24.md R1–R6）：默认 **True（开）**；
    #: `PLANZ_LEDGER_INGEST_STRICT=0` 精确恢复旧行为（流式片段/脚手架/工具全文照旧入账）。
    ledger_ingest_strict: bool = True
    #: 上游厂商可插拔目录（`providers.d/*.json`）。空 = 退回 v0 单上游行为。
    providers_dir: Optional[str] = None
    #: BYOK 路径路由白名单（`/r/<vendor>/v1/...`）。只存厂商名与 base_url，不存密钥。
    vendor_routes_file: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.ledger_key, (bytes, bytearray)) or len(self.ledger_key) < 16:
            raise crypto.MissingKeyError(
                f"{ENV_LEDGER_KEY} is required: ledger store key must be >= 16 bytes"
            )
        if not isinstance(self.slot_key, (bytes, bytearray)) or len(self.slot_key) < 16:
            raise crypto.MissingKeyError(
                f"{ENV_SLOT_KEY} is required: slot store key must be >= 16 bytes"
            )
        try:
            object.__setattr__(self, "tenant_id", validate_tenant_id(self.tenant_id))
        except ValueError as exc:
            raise ProxyError(f"{ENV_TENANT_ID} is invalid: {exc}") from exc
        try:
            object.__setattr__(self, "agent_id", validate_principal_id(self.agent_id))
            kind, shared_id = parse_namespace(self.namespace)
            object.__setattr__(
                self, "namespace",
                "private" if kind == "private" else f"shared:{shared_id}",
            )
        except ValueError as exc:
            raise ProxyError(f"agent/namespace config is invalid: {exc}") from exc
        upstream_chat_completions_url(self.upstream_base_url)  # fail fast
        if int(self.port) < 0 or int(self.port) > 65535:
            raise ProxyError(f"port must be within 0..65535, got {self.port!r}")
        if int(self.extract_workers) < 1:
            raise ProxyError(f"{ENV_EXTRACT_WORKERS} must be >= 1, got {self.extract_workers!r}")
        if isinstance(self.tool_output_max_chars, bool) or not isinstance(
            self.tool_output_max_chars, int
        ):
            raise ProxyError(
                f"{ENV_TOOL_OUTPUT_MAX_CHARS} must be an int (0 = unlimited), "
                f"got {self.tool_output_max_chars!r}"
            )
        if self.tool_output_max_chars < 0:
            raise ProxyError(
                f"{ENV_TOOL_OUTPUT_MAX_CHARS} must be >= 0, got {self.tool_output_max_chars!r}"
            )
        if not isinstance(self.ledger_ingest_strict, bool):
            raise ProxyError(
                f"{ENV_LEDGER_INGEST_STRICT} must be a boolean flag, "
                f"got {self.ledger_ingest_strict!r}"
            )
        if float(self.upstream_timeout_s) <= 0:
            raise ProxyError(f"{ENV_UPSTREAM_TIMEOUT_S} must be > 0, got {self.upstream_timeout_s!r}")

    # ---- 路径 ----
    @property
    def ledger_path(self) -> str:
        return os.path.join(self.state_dir, "ledger.jsonl")

    @property
    def ingest_index_path(self) -> str:
        return os.path.join(self.state_dir, INGEST_INDEX_FILE)

    @property
    def slot_root(self) -> str:
        return os.path.join(self.state_dir, "slots")

    @property
    def extract_jobs_path(self) -> str:
        return os.path.join(self.state_dir, EXTRACT_JOBS_FILE)

    @property
    def request_log_path(self) -> str:
        return os.path.join(self.state_dir, "requests.jsonl")

    @property
    def upstream_url(self) -> str:
        return upstream_chat_completions_url(self.upstream_base_url)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ProxyConfig":
        """从 env 构建配置；缺少密钥 → `MissingKeyError`（fail-closed）。"""
        ledger_text = _env_get(env, ENV_LEDGER_KEY)
        if ledger_text is None:
            raise crypto.MissingKeyError(
                f"{ENV_LEDGER_KEY} is required (hex/base64/raw, >= 16 bytes); "
                "the proxy has no built-in default key"
            )
        ledger_key = crypto.master_key_from_text(ledger_text)
        slot_key = crypto.load_master_key(env, what="plan-z proxy slot store")
        ttl_raw = _env_get(env, "PLANZ_SLOT_TTL_DAYS")
        ttl: Optional[float]
        if ttl_raw is None:
            ttl = None
        else:
            try:
                ttl = float(ttl_raw)
            except ValueError as exc:
                raise ProxyError(f"PLANZ_SLOT_TTL_DAYS must be a number, got {ttl_raw!r}") from exc
        backend = crypto.configured_backend(env)
        previous_keys = parse_key_list(_env_get(env, ENV_SLOT_KEY_PREVIOUS))
        raw_pii = _env_get(env, ENV_PII_ATTRIBUTES)
        pii_attributes: tuple[str, ...] = ()
        if raw_pii:
            pii_attributes = tuple(
                item.strip() for item in raw_pii.replace(";", ",").split(",") if item.strip()
            )
        return cls(
            upstream_base_url=_env_get(env, ENV_UPSTREAM_BASE_URL) or DEFAULT_UPSTREAM_BASE_URL,
            upstream_api_key=_env_get(env, ENV_UPSTREAM_API_KEY),
            host=_env_get(env, ENV_PROXY_HOST) or DEFAULT_PROXY_HOST,
            port=_env_int(env, ENV_PROXY_PORT, DEFAULT_PROXY_PORT),
            state_dir=_env_get(env, ENV_STATE_DIR) or DEFAULT_STATE_DIR,
            ledger_key=ledger_key,
            slot_key=slot_key,
            slot_previous_keys=tuple(previous_keys),
            pii_attributes=pii_attributes,
            tenant_id=_env_get(env, ENV_TENANT_ID) or DEFAULT_TENANT,
            agent_id=_env_get(env, ENV_AGENT_ID),
            namespace=_env_get(env, ENV_NAMESPACE) or "private",
            extract_workers=_env_int(env, ENV_EXTRACT_WORKERS, 1),
            extract_min_interval_ms=_env_int(env, ENV_EXTRACT_MIN_INTERVAL_MS, 0),
            slot_ttl_days=ttl,
            crypto_backend=backend,
            upstream_timeout_s=_env_float(env, ENV_UPSTREAM_TIMEOUT_S, DEFAULT_UPSTREAM_TIMEOUT_S),
            identity_infer=_env_flag(env, ENV_IDENTITY_INFER, False),
            cors_enabled=_env_flag(env, ENV_PROXY_CORS, False),
            debug_dump_body=_env_flag(env, ENV_DEBUG_DUMP_BODY, False),
            user_skip_prefixes=_split_list(_env_get(env, ENV_USER_SKIP_PREFIXES)),
            tool_ingest=_env_flag(env, ENV_TOOL_INGEST, True),
            tool_output_max_chars=_env_int(env, ENV_TOOL_OUTPUT_MAX_CHARS, 0),
            ledger_ingest_strict=_env_flag(env, ENV_LEDGER_INGEST_STRICT, True),
            providers_dir=_env_get(env, ENV_PROVIDERS_DIR),
            vendor_routes_file=_env_get(env, routes.ENV_VENDOR_ROUTES),
        )


@dataclass
class ProxyDeps:
    """代理运行期依赖（可注入，便于离线测试）。"""

    config: ProxyConfig
    ledger: Any
    ingestor: LedgerIngestor
    slot_store: SlotStore
    extract_queue: Optional[ExtractQueue] = None
    observability: Optional[Observability] = None
    #: 厂商路由表（`PLANZ_PROVIDERS_DIR` 配置时才有；None/空 = v0 单上游）。
    providers: Optional[ProviderRegistry] = None
    #: BYOK 路径路由白名单（`PLANZ_VENDOR_ROUTES`）；None = 该入口关闭。
    vendor_routes: Optional[routes.VendorRoutes] = None

    def close(self) -> None:
        if self.extract_queue is not None:
            try:
                self.extract_queue.stop(drain=True, timeout=10.0)
            except Exception:
                pass


def build_dependencies(
    config: ProxyConfig,
    *,
    extractor: Optional[Callable[[str], list[dict]]] = None,
    clock: Optional[Callable[[], str]] = None,
) -> ProxyDeps:
    """按配置建账本 / 槽存储 / 抽取队列（测试可传 fake extractor）。"""
    os.makedirs(config.state_dir, exist_ok=True)
    ledger = AnchorLedger(config.ledger_path, config.ledger_key)
    ingestor = LedgerIngestor(
        ledger, index_path=config.ingest_index_path, clock=clock,
        tenant_id=config.tenant_id,
        tool_ingest=config.tool_ingest,
        tool_output_max_chars=config.tool_output_max_chars,
        strict=config.ledger_ingest_strict,
    )
    slot_store = SlotStore(
        config.slot_root,
        master_key=config.slot_key,
        tenant_id=config.tenant_id,
        principal_id=config.agent_id,
        namespace=config.namespace,
        previous_keys=config.slot_previous_keys,
        ttl_days=config.slot_ttl_days,
        backend=config.crypto_backend,
        env={},
        retention_policy=RetentionPolicy.from_env(
            {},
            attributes=config.pii_attributes or None,
            default_ttl_days=config.slot_ttl_days,
        ),
        warn=False,
    )
    extract_queue = ExtractQueue(
        store=slot_store,
        ledger=ledger,
        extractor=extractor,
        workers=config.extract_workers,
        min_interval_s=float(config.extract_min_interval_ms) / 1000.0,
        jobs_path=config.extract_jobs_path,
        clock=clock,
    )
    observability = Observability(
        request_logger=RequestLogger(config.request_log_path, clock=clock),
    )
    observability.predeclare()
    observability.register_runtime(
        store=slot_store, ledger=ledger, extract_queue=extract_queue,
    )
    # 请求日志自身的健康度（写失败/记录数）：磁盘满/权限问题必须可见，而不是静默丢日志
    observability.metrics.add_gauge(
        "planz_request_log_errors_total",
        lambda: float(observability.request_logger.write_errors),
        help_text="request log write failures (disk/permission); responses are unaffected",
    )
    observability.metrics.add_gauge(
        "planz_request_log_records_total",
        lambda: float(len(observability.request_logger.records())),
        help_text="in-memory request log records (count only, no payload)",
    )
    return ProxyDeps(
        config=config, ledger=ledger, ingestor=ingestor,
        slot_store=slot_store, extract_queue=extract_queue,
        observability=observability,
        providers=(
            ProviderRegistry(config.providers_dir) if config.providers_dir else None
        ),
        vendor_routes=(
            routes.VendorRoutes(config.vendor_routes_file)
            if config.vendor_routes_file
            else None
        ),
    )


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
class _UpstreamUnavailable(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _message_text(message: Mapping[str, Any]) -> Optional[str]:
    """取一条消息的纯文本（支持 string 与 content-parts 两种形态）。"""
    content = message.get("content")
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
    return "" if content is None else None


def parse_agent_session(
    raw: Optional[str], *, logger: Optional[logging.Logger] = None
) -> Optional[str]:
    """解析 `X-Agent-Session` 头：合法 → 会话 id；缺失/空/非法 → None（**不报错**）。

    校验规则：必须匹配 `s_<16 位小写 hex>`（与 宿主 `SessionStore` 生成一致）。
    非法头只记 warning（截断后 `repr`，不回显整段/不破日志行），对话照常进行——
    这个头是**可选的归属增强**，不是请求契约的一部分，旧客户端不该因此 4xx。
    """
    if raw is None:
        return None
    value = str(raw).strip()
    if not value:
        return None
    if _AGENT_SESSION_RE.match(value):
        return value
    log = logger if logger is not None else _LOG
    log.warning(
        "ignoring invalid %s header (expected s_<16 lowercase hex>): %r",
        HEADER_AGENT_SESSION, value[:64],
    )
    return None


def infer_episode_id(payload: Mapping[str, Any]) -> Optional[str]:
    """从请求体确定性推断会话 id（真实产品不认 `X-PlanZ-*` 头时用）。

    依据三个稳定量：OpenAI `user` 字段、首条 user 文本、system 提示指纹。
    同一会话内三者不变 → 同一 episode；换会话 / 换用户 / 换 agent 人设 → 不同 episode。
    零时钟、零网络、零随机：同输入必得同 id（可复算）。

    已知限制（如实登记，不静默兜底）：
    * 上游压缩/截断掉首条 user 消息时，会退化成新 episode（长会话 compaction）；
    * 两个会话的首条 user 文本一字不差且 system 相同 → 会被并成一个 episode。
    """
    messages = payload.get("messages")
    first_user: Optional[str] = None
    system_fp: Optional[str] = None
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            if role == "system" and system_fp is None:
                text = _message_text(message)
                if text:
                    system_fp = text[:2000]
            elif role == "user" and first_user is None:
                text = _message_text(message)
                if text:
                    first_user = text
    raw_user = payload.get("user")
    parts: list[str] = []
    if isinstance(raw_user, str) and raw_user.strip():
        parts.append("u=" + sha256_hex(raw_user.strip().encode("utf-8")))
    if first_user:
        parts.append("f=" + sha256_hex(first_user.encode("utf-8")))
    if system_fp:
        parts.append("s=" + sha256_hex(system_fp.encode("utf-8")))
    if not parts:
        return None
    digest = sha256_hex("|".join(parts).encode("utf-8"))[:16]
    return INFERRED_EPISODE_PREFIX + digest


def _extract_last_user_text(
    payload: Mapping[str, Any], skip_prefixes: tuple[str, ...] = ()
) -> Optional[str]:
    """请求里最后一条 user 消息的原始文本（支持 string 与 content-parts 两种形态）。"""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, Mapping):
            continue
        if message.get("role") != "user":
            continue
        _text_for_skip = _message_text(message)
        if (
            _text_for_skip is not None
            and skip_prefixes
            and any(_text_for_skip.lstrip().startswith(prefix) for prefix in skip_prefixes)
        ):
            continue
        content = message.get("content")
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
        return "" if content is None else None
    return None


def _extract_assistant_content(payload: Mapping[str, Any]) -> Optional[str]:
    """非流式响应里 assistant 的文本内容。"""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, Mapping):
        return None
    message = first.get("message")
    if isinstance(message, Mapping):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(part["text"]) for part in content
                if isinstance(part, Mapping) and isinstance(part.get("text"), str)
            ]
            return "".join(parts)
    return None


def _extract_finish_reason(payload: Mapping[str, Any]) -> Optional[str]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, Mapping):
        return None
    reason = first.get("finish_reason")
    return str(reason) if isinstance(reason, str) and reason else None


def make_handler(deps: ProxyDeps) -> type[BaseHTTPRequestHandler]:
    """构造 handler 类（绑定 deps；每个 server 一个）。"""

    class PlanZProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PlanZ-SlotStore/0.1"
        sys_version = ""
        logger = logging.getLogger("planz_slotstore.proxy")

        # ---------------------------------------------------------- 基础设施
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401 - 标准钩子
            self.logger.debug("%s - %s", self.address_string(), fmt % args)

        def _send_cors_headers(self) -> None:
            """`PLANZ_PROXY_CORS=1` 时才发 CORS 头（默认关：本地代理不默认对浏览器放开）。"""
            if not self.deps.config.cors_enabled:
                return
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, OpenAI-Beta, X-Request-Id, "
                + f"{HEADER_SOURCE_ID}, {HEADER_EPISODE_ID}, {HEADER_TURN_INDEX}, "
                + f"{HEADER_REQUEST_ID}, {HEADER_AGENT_SESSION}",
            )
            self.send_header("Access-Control-Max-Age", "600")

        def _send_json(self, status: int, obj: Mapping[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self._last_status = int(status)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        def _read_body(self) -> Optional[bytes]:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send_json(411, {"error": {"type": "missing_content_length"}})
                return None
            try:
                length = int(raw_length)
            except ValueError:
                self._send_json(400, {"error": {"type": "invalid_content_length"}})
                return None
            if length < 0 or length > 64 * 1024 * 1024:
                self._send_json(413, {"error": {"type": "payload_too_large"}})
                return None
            return self.rfile.read(length)

        def _client_identity(self, payload: Optional[Mapping[str, Any]] = None) -> dict:
            source_id = (self.headers.get(HEADER_SOURCE_ID) or "").strip() or DEFAULT_SOURCE_ID
            episode_header = (self.headers.get(HEADER_EPISODE_ID) or "").strip()
            episode_id = episode_header or DEFAULT_EPISODE_ID
            if not episode_header and payload is not None and self.deps.config.identity_infer:
                inferred = infer_episode_id(payload)
                if inferred:
                    episode_id = inferred
            request_id = (self.headers.get(HEADER_REQUEST_ID) or "").strip() or None
            raw_turn = (self.headers.get(HEADER_TURN_INDEX) or "").strip()
            turn: Optional[int] = None
            if raw_turn:
                try:
                    turn = int(raw_turn)
                except ValueError:
                    turn = None
            # 工作台会话归属（第 3 步）：非法/缺失 → None（本轮不写 session_id，不报错）。
            session_id = parse_agent_session(
                self.headers.get(HEADER_AGENT_SESSION), logger=self.logger,
            )
            return {
                "source_id": source_id,
                "episode_id": episode_id,
                "request_id": request_id,
                "turn_index": turn,
                "session_id": session_id,
            }

        # ---------------------------------------------------------- OPTIONS
        def do_OPTIONS(self) -> None:  # noqa: N802
            """浏览器直连的 CORS 预检；未开 `PLANZ_PROXY_CORS` 时显式 405（不假装支持）。"""
            if not self.deps.config.cors_enabled:
                self._send_json(405, {"error": {"type": "cors_disabled"}})
                return
            self._last_status = 204
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        # ---------------------------------------------------------- GET
        def _ledger_ingest_status(self) -> dict:
            """记账门槛状态（只读；观测接口故障绝不能拖垮 /health）。"""
            try:
                stats = self.deps.ingestor.ingest_stats()
            except Exception as exc:  # pragma: no cover - 防御式：统计是观测面，不是健康依赖
                return {
                    "strict": bool(getattr(self.deps.config, "ledger_ingest_strict", True)),
                    "error": type(exc).__name__,
                }
            return {
                "strict": bool(stats.get("strict")),
                "suppressed": dict(stats.get("suppressed") or {}),
                "totalSuppressed": int(stats.get("total_suppressed") or 0),
                # 门槛之前就被丢弃的用户轮（以前完全静默）与空 assistant 工具轮抑制
                "preIngestSkipped": dict(stats.get("pre_ingest_skipped") or {}),
                "preIngestSkippedTotal": int(stats.get("pre_ingest_skipped_total") or 0),
                "assistantEmptyToolRound": int(
                    stats.get("assistant_empty_tool_round") or 0
                ),
            }

        def _lookup_vendor(self, name: str) -> tuple[Optional[routes.VendorRoute], Optional[dict]]:
            registry = self.deps.vendor_routes
            if registry is None:
                return None, {"type": "vendor_routing_disabled"}
            registry.refresh()
            route = registry.lookup(name)
            if route is None:
                return None, {
                    "type": "unknown_vendor", "vendor": name,
                    "vendors": registry.status()["vendors"],
                }
            return route, None

        def do_GET(self) -> None:  # noqa: N802 - 标准钩子
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            parsed_vendor = routes.parse_vendor_path(path)
            if parsed_vendor is not None and parsed_vendor[1] == MODELS_PATH:
                vendor, error = self._lookup_vendor(parsed_vendor[0])
                if error is not None:
                    self._send_json(404, {"error": error})
                else:
                    self._proxy_models(vendor=vendor)
                return
            if path == MODELS_PATH:
                self._proxy_models()
                return
            if path == "/health":
                info = self.deps.slot_store.crypto_info()
                observability = self.deps.observability
                payload = {
                    "status": "ok",
                    "service": "planz_slotstore",
                    "crypto": {
                        "backend": info["backend"],
                        "standard_aead": info["standard_aead"],
                    },
                    # internal-task：让运维不必猜"工具轮入账到底开没开"（回退验证也看这里）
                    "toolIngest": {
                        "enabled": bool(self.deps.config.tool_ingest),
                        "maxChars": int(self.deps.config.tool_output_max_chars),
                    },
                    # 记账门槛（R1–R6）：开关状态 + 各原因累计拦截/改写计数（只读，不落盘）
                    "ledgerIngest": self._ledger_ingest_status(),
                }
                if self.deps.providers is not None:
                    payload["providers"] = self.deps.providers.status()
                if self.deps.vendor_routes is not None:
                    payload["vendorRoutes"] = self.deps.vendor_routes.status()
                if observability is not None:
                    slo = observability.slo_report()
                    payload["slo"] = {
                        "overall": slo["overall"],
                        "checks": {check["name"]: check["status"] for check in slo["checks"]},
                    }
                self._send_json(200, payload)
                return
            if path == "/metrics":
                observability = self.deps.observability
                if observability is None:  # pragma: no cover - 正常构造都会有
                    body = b"# metrics unavailable\n"
                else:
                    body = observability.render_metrics().encode("utf-8")
                self._last_status = 200
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(body)
                    self.wfile.flush()
                except OSError:
                    pass
                return
            self._send_json(404, {"error": {"type": "not_found", "path": path}})

        def _proxy_models(self, *, vendor: Optional[routes.VendorRoute] = None) -> None:
            """转发上游目录，或聚合默认路由的已声明模型。"""
            config = self.deps.config
            registry = self.deps.providers if vendor is None else None
            if registry is not None:
                registry.refresh()
                if registry.enabled:
                    # 有路由表时，/v1/models 由我们自己聚合（宿主据此展示可选模型）。
                    body = json.dumps(
                        registry.models_payload(), ensure_ascii=False, sort_keys=True
                    ).encode("utf-8")
                    self._last_status = 200
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self._send_cors_headers()
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    try:
                        self.wfile.write(body)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
            try:
                url = upstream_models_url(vendor.base_url if vendor else config.upstream_base_url)
            except ProxyError as exc:  # pragma: no cover - __post_init__ 已 fail fast
                self._send_json(500, {"error": {"type": "invalid_upstream", "message": str(exc)[:200]}})
                return
            headers = {"Accept": "application/json"}
            if vendor is None and config.upstream_api_key:
                headers["Authorization"] = f"Bearer {config.upstream_api_key}"
            elif self.headers.get("Authorization"):
                headers["Authorization"] = self.headers["Authorization"]
            request = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(
                    request, timeout=float(config.upstream_timeout_s)
                ) as response:
                    body = response.read()
                    status = int(getattr(response, "status", 200) or 200)
                    content_type = response.headers.get("Content-Type") or "application/json"
            except urllib.error.HTTPError as exc:
                self.logger.warning("upstream models failed: status=%s", exc.code)
                self._send_json(502, {"error": {
                    "type": "upstream_models_failed", "upstream_status": int(exc.code),
                }})
                return
            except Exception as exc:  # 网络/超时/解析失败：显式 502，不返回假列表
                self.logger.warning("upstream models unavailable: %s", type(exc).__name__)
                self._send_json(502, {"error": {
                    "type": "upstream_unavailable", "reason": type(exc).__name__,
                }})
                return
            self._last_status = status
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self._send_cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass

        # ---------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802 - 标准钩子
            observability = self.deps.observability
            ctx = observability.begin_request() if observability is not None else None
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            # S1 完整性接缝（internal-task）：轮末 / pre-compaction 补报工具输出。
            # 必须在协议识别之前拦截；用代理同一个 ingestor 实例写，保证单写者链。
            if path == flush_sink.FLUSH_PATH:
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
                status, out = flush_sink.handle_flush(self.deps.ingestor, payload)
                self._send_json(status, out)
                # 只记状态，不记正文；accepted/duplicates/rejected 不在请求日志白名单里
                # （observability.RequestLogger 会拒绝未知键），因此不进 outcome。
                self._finish(ctx)
                return
            # BYOK 入口：/r/<vendor>/v1/... —— 白名单决定去哪，key 由调用方自带（原样透传）。
            self._vendor = None
            parsed_vendor = routes.parse_vendor_path(path)
            if parsed_vendor is not None:
                vendor_name, path = parsed_vendor
                route, error = self._lookup_vendor(vendor_name)
                if error is not None:
                    self._send_json(404, {"error": error})
                    self._finish(ctx, error_code=error["type"])
                    return
                self._vendor = route
            # 入口协议由（内层）路径决定：/v1/chat/completions = openai，/v1/messages = anthropic。
            protocol = protocols.protocol_for_path(path)
            if protocol is None:
                self._send_json(404, {"error": {
                    "type": "not_found",
                    "path": path,
                    "expected": [protocols.CHAT_COMPLETIONS_PATH, protocols.MESSAGES_PATH],
                }})
                self._finish(ctx, error_code="not_found")
                return
            self._protocol = protocol
            self._sse = protocols.SseParser(protocol)
            body = self._read_body()
            if body is None:
                self._finish(ctx, error_code="invalid_request_envelope")
                return
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": {"type": "invalid_json_request"}})
                self._finish(ctx, error_code="invalid_json_request")
                return
            if not isinstance(payload, Mapping):
                self._send_json(400, {"error": {"type": "invalid_request_body"}})
                self._finish(ctx, error_code="invalid_request_body")
                return
            outcome = self._handle_chat(payload, body)
            self._finish(ctx, outcome=outcome)

        def _finish(self, ctx, *, error_code: Optional[str] = None,
                    outcome: Optional[Mapping[str, Any]] = None) -> None:
            """结束一次请求的可观测性记账（指标 + 请求日志）；失败不影响响应。"""
            observability = self.deps.observability
            if observability is None or ctx is None:
                return
            fields: dict[str, Any] = {
                "status": int(getattr(self, "_last_status", 200)),
                "error_code": error_code,
            }
            if outcome:
                fields.update({key: value for key, value in outcome.items() if value is not None})
            try:
                observability.finish_request(ctx, **fields)
            except Exception as exc:  # 监控/日志故障绝不能影响请求结果
                self.logger.error("observability finish failed: %s", type(exc).__name__)

        # ---------------------------------------------------------- 主流程
        def _handle_chat(self, payload: Mapping[str, Any], body: bytes) -> dict:
            if self.deps.config.debug_dump_body:
                try:
                    with open(
                        os.path.join(self.deps.config.state_dir, "last_request.json"), "wb"
                    ) as handle:
                        handle.write(body)
                except OSError as exc:  # 调试落盘失败不影响请求
                    self.logger.warning("debug dump failed: %s", type(exc).__name__)
            identity = self._client_identity(payload)
            now = utc_now_iso()
            stream_requested = bool(payload.get("stream"))
            model = payload.get("model")
            base: dict[str, Any] = {
                "model": str(model)[:128] if isinstance(model, str) else None,
                "stream": stream_requested,
                "source_id": identity["source_id"],
                "episode_id": identity["episode_id"],
                # 多租户：请求日志/指标/入账路径共用同一 tenant（local 时日志不写该字段）
                "tenant": self.deps.config.tenant_id,
            }
            # 厂商路由：只有配置了 providers.d 才生效；解析失败按 fail-closed 直接拒绝，
            # 绝不"路由到默认上游碰运气"（路由错了比报错危险得多）。
            self._route = None
            registry = self.deps.providers
            if registry is not None:
                registry.refresh()
                if registry.enabled:
                    try:
                        self._route = registry.resolve(
                            model if isinstance(model, str) else "",
                            getattr(self, "_protocol", protocols.OPENAI),
                        )
                    except ProtocolMismatch as exc:
                        # 同协议透传是硬约束：入口协议 ≠ 厂商协议，直接拒绝，绝不翻译。
                        self._send_json(502, {"error": {
                            "type": "protocol_mismatch",
                            "model": exc.model,
                            "provider": exc.provider_id,
                            "provider_protocol": exc.provider_protocol,
                            "request_protocol": exc.request_protocol,
                        }})
                        return {**base, "status": 502, "error_code": "protocol_mismatch"}
                    except UnknownModelRoute as exc:
                        self._send_json(502, {"error": {
                            "type": "unknown_model_route",
                            "model": exc.model,
                            "registered": list(exc.known),
                        }})
                        return {**base, "status": 502, "error_code": "unknown_model_route"}
                    except ProviderConfigError as exc:
                        self._send_json(500, {"error": {
                            "type": "provider_config_error",
                            "message": str(exc)[:500],
                        }})
                        return {**base, "status": 500, "error_code": "provider_config_error"}

            user_text = protocols.extract_user_text(
                payload,
                getattr(self, "_protocol", protocols.OPENAI),
                self.deps.config.user_skip_prefixes,
            )
            # 工作台会话归属（第 3 步）：同一请求写出的 user/assistant/tool 记录共用它；
            # None = 没带头（旧客户端）→ 记录不带该字段，字节与旧行为一致。
            agent_session = identity["session_id"]
            user_l0_id: Optional[str] = None
            turn_index: Optional[int] = identity["turn_index"]
            if user_text is None:
                # 可观测（2026-11-24 线上排查）：这条请求**没有可入账的用户轮**——
                # 它根本没到 clean 门槛，所以必须单独计数，否则"用户消息没入账"静默不可查。
                self._note_pre_ingest_skip()
            if user_text is not None:
                try:
                    result = self.deps.ingestor.record_user(
                        user_text,
                        source_id=identity["source_id"],
                        episode_id=identity["episode_id"],
                        turn_index=turn_index,
                        request_id=identity["request_id"],
                        emitted_at=now,
                        session_id=agent_session,
                    )
                except Exception as exc:  # 入账失败是显式错误：不静默继续
                    self.logger.error("user l0 ingest failed: %s", type(exc).__name__)
                    self._send_json(500, {"error": {
                        "type": "l0_ingest_failed",
                        "message": str(exc)[:500],
                    }})
                    return {**base, "status": 500, "error_code": "l0_ingest_failed"}
                user_l0_id = result.l0_id
                base["user_l0"] = user_l0_id
                if result.record is not None:
                    turn_index = int(getattr(result.record, "turn_index", 0) or 0)
                self.logger.debug(
                    "user l0 ingested: id=%s duplicate=%s", user_l0_id, result.duplicate,
                )
            # 工具轮（internal-task）：请求里带着**上一轮**的工具结果；按口径入账（幂等）。
            # 必须在转发上游前写完：上游失败也不该丢掉已经发生的工具输出。
            base.update(self._ingest_tool_outputs(
                payload,
                turn_index=turn_index,
                source_id=identity["source_id"],
                episode_id=identity["episode_id"],
                emitted_at=now,
                session_id=agent_session,
            ))
            try:
                if stream_requested:
                    outcome = self._proxy_stream(
                        body, user_l0_id=user_l0_id, turn_index=turn_index,
                        source_id=identity["source_id"],
                        episode_id=identity["episode_id"],
                        session_id=agent_session,
                    )
                else:
                    outcome = self._proxy_non_stream(
                        body, user_l0_id=user_l0_id, turn_index=turn_index,
                        source_id=identity["source_id"],
                        episode_id=identity["episode_id"],
                        session_id=agent_session,
                    )
            finally:
                if user_l0_id is not None:
                    self._enqueue_extraction(user_l0_id, now)
            return {**base, **outcome}

        # ---------------------------------------------------------- 转发
        def _build_upstream_request(self, body: bytes):
            config = self.deps.config
            target = getattr(self, "_route", None)
            headers = {"Content-Type": "application/json"}
            for name in _FORWARD_HEADERS:
                value = self.headers.get(name.title())
                if value:
                    headers[name.title()] = value
            protocol = getattr(self, "_protocol", protocols.OPENAI)
            vendor = getattr(self, "_vendor", None)
            if vendor is not None:
                # BYOK：只用调用方自己的鉴权头，服务器侧 key 一律不注入。
                for name in ("Authorization", "x-api-key"):
                    client_value = self.headers.get(name)
                    if client_value:
                        headers[name] = client_value
                base_url = vendor.base_url
            else:
                api_key = (target.api_key if target is not None else None) or config.upstream_api_key
                headers.update(protocols.auth_headers(protocol, api_key))
                if not api_key:
                    for name in ("Authorization", "x-api-key"):
                        client_value = self.headers.get(name)
                        if client_value:
                            headers[name] = client_value
                base_url = target.base_url if target is not None else config.upstream_base_url
            if protocol == protocols.ANTHROPIC and not headers.get("anthropic-version"):
                headers["anthropic-version"] = (
                    self.headers.get("anthropic-version") or protocols.DEFAULT_ANTHROPIC_VERSION
                )
            url = protocols.upstream_url(base_url, protocol)
            return urllib.request.Request(
                url, data=body, headers=headers, method="POST",
            )

        def _open_upstream(self, body: bytes):
            target = getattr(self, "_route", None)
            timeout = (
                float(target.timeout_s)
                if target is not None and target.timeout_s
                else float(self.deps.config.upstream_timeout_s)
            )
            try:
                return urllib.request.urlopen(
                    self._build_upstream_request(body),
                    timeout=timeout,
                )
            except urllib.error.HTTPError as exc:
                return exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise _UpstreamUnavailable(type(exc).__name__) from exc

        def _record_assistant(
            self,
            *,
            delivered_text: str,
            delivered_bytes: bytes,
            is_complete: bool,
            finish_reason: str,
            modality: str,
            turn_index: Optional[int],
            source_id: str,
            episode_id: str,
            session_id: Optional[str] = None,
            tool_round: bool = False,
        ) -> Optional[str]:
            try:
                record = self.deps.ingestor.record_assistant(
                    delivered_text,
                    source_id=source_id,
                    episode_id=episode_id,
                    turn_index=int(turn_index or 0),
                    is_complete=is_complete,
                    finish_reason=finish_reason,
                    delivered_sha256=sha256_hex(delivered_bytes),
                    modality=modality,
                    emitted_at=utc_now_iso(),
                    tool_round=tool_round,
                    session_id=session_id,
                )
            except Exception as exc:  # 账本写失败属于数据事故：显式记日志，不吞掉响应
                self.logger.error("assistant L0 ingest failed: %s", type(exc).__name__)
                self._metric_inc(
                    "planz_assistant_ingest_errors_total",
                    "assistant L0 ingest failures (ledger write errors)",
                )
                return None
            if record is None:
                # 空工具轮：按口径**不落空记录**（不是失败，是抑制）
                self._metric_inc(
                    "planz_empty_tool_round_skipped_total",
                    "empty assistant tool-call rounds not written to L0 (by design)",
                )
                return None
            return str(getattr(record, "id", "")) or None

        def _note_pre_ingest_skip(self) -> None:
            """记账"请求里没有可入账用户轮"（观测面故障不影响请求）。"""
            try:
                self.deps.ingestor.note_pre_ingest_skip("extract_none")
            except Exception as exc:  # pragma: no cover - 统计是观测面
                self.logger.error(
                    "pre-ingest skip accounting failed: %s", type(exc).__name__,
                )

        def _metric_inc(self, name: str, help_text: str) -> None:
            """指标自增（监控故障绝不影响请求结果）。"""
            observability = self.deps.observability
            if observability is None:
                return
            try:
                observability.metrics.inc(name, help_text=help_text)
            except Exception as exc:  # pragma: no cover - 指标实现故障
                self.logger.error("metric increment failed (%s): %s", name, type(exc).__name__)

        def _ingest_tool_outputs(
            self,
            payload: Mapping[str, Any],
            *,
            turn_index: Optional[int],
            source_id: str,
            episode_id: str,
            emitted_at: str,
            session_id: Optional[str] = None,
        ) -> dict:
            """把请求里的工具输出入账（internal-task）；返回请求日志字段（白名单内，零明文）。

            * `PLANZ_TOOL_INGEST=0` → 完全不碰（v0 行为）；
            * 逐条幂等（call id 优先）：长会话每个请求都会重发历史工具结果，只有新条目落账；
            * 单条失败 → 记日志 + 计数，**不打断对话**（工具 L0 是补充证据，不是主链路）；
            * 返回 `{"tool_l0_count": 本次请求里的工具输出条数}`（只给计数，不带内容）。
            """
            config = self.deps.config
            if not config.tool_ingest:
                return {}
            try:
                outputs = protocols.extract_tool_outputs(
                    payload, getattr(self, "_protocol", protocols.OPENAI),
                )
            except Exception as exc:  # 解析失败不应该打断对话，但要可见
                self.logger.error("tool output parse failed: %s", type(exc).__name__)
                self._metric_inc(
                    "planz_tool_output_errors_total",
                    "tool outputs that could not be parsed/ingested",
                )
                return {}
            if not outputs:
                return {}
            # R4：工具名从请求的 tool_calls/tool_use 映射回来（拿不到就是 None，不猜）
            try:
                tool_names = protocols.extract_tool_names(
                    payload, getattr(self, "_protocol", protocols.OPENAI),
                )
            except Exception as exc:  # 名字只影响指针可读性，不影响入账
                self.logger.error("tool name extraction failed: %s", type(exc).__name__)
                tool_names = {}
            ingested = duplicates = errors = truncated = 0
            # 工具轮归属：与 assistant 轮同一口径（请求里最后一条 user 消息所属 turn）；
            # 请求里没有 user 消息时退化为 0（与 `_record_assistant` 的 `int(turn_index or 0)` 一致）。
            tool_turn = int(turn_index or 0)
            for item in outputs:
                try:
                    result = self.deps.ingestor.record_tool_output(
                        item["content"],
                        source_id=source_id,
                        episode_id=episode_id,
                        turn_index=tool_turn,
                        tool_call_id=item.get("tool_call_id"),
                        emitted_at=emitted_at,
                        tool_name=tool_names.get(item.get("tool_call_id") or ""),
                        session_id=session_id,
                    )
                except Exception as exc:
                    errors += 1
                    self.logger.error("tool L0 ingest failed: %s", type(exc).__name__)
                    continue
                if result.duplicate:
                    duplicates += 1
                else:
                    ingested += 1
                    if getattr(result, "truncated", False):
                        truncated += 1
            if ingested:
                self._metric_inc(
                    "planz_tool_output_ingested_total",
                    "tool outputs written to L0 (speaker=tool)",
                )
            if duplicates:
                self._metric_inc(
                    "planz_tool_output_duplicate_total",
                    "tool outputs skipped by idempotency (already in L0)",
                )
            if errors:
                self._metric_inc(
                    "planz_tool_output_errors_total",
                    "tool outputs that could not be parsed/ingested",
                )
            if truncated:
                self._metric_inc(
                    "planz_tool_output_truncated_total",
                    "tool outputs truncated by PLANZ_TOOL_OUTPUT_MAX_CHARS",
                )
            self.logger.debug(
                "tool l0: seen=%d ingested=%d duplicate=%d errors=%d truncated=%d",
                len(outputs), ingested, duplicates, errors, truncated,
            )
            return {"tool_l0_count": len(outputs)}

        def _enqueue_extraction(self, l0_id: str, emitted_at: str) -> None:
            queue = self.deps.extract_queue
            if queue is None:
                return
            try:
                queue.enqueue(l0_id, emitted_at=emitted_at)
            except Exception as exc:  # 入队失败绝不影响已完成的响应
                self.logger.error("extract enqueue failed for %s: %s", l0_id, exc)

        # ---- 流式 ----
        def _proxy_stream(
            self,
            body: bytes,
            *,
            user_l0_id: Optional[str],
            turn_index: Optional[int],
            source_id: str,
            episode_id: str,
            session_id: Optional[str] = None,
        ) -> dict:
            try:
                upstream = self._open_upstream(body)
            except _UpstreamUnavailable as exc:
                self._send_json(502, {"error": {
                    "type": "upstream_unavailable", "reason": exc.reason,
                }})
                self._record_assistant(
                    delivered_text="", delivered_bytes=b"", is_complete=False,
                    finish_reason="upstream_error", modality=MODALITY_STREAM,
                    turn_index=turn_index, source_id=source_id, episode_id=episode_id,
                    session_id=session_id,
                )
                return {
                    "status": 502, "error_code": "upstream_unavailable",
                    "is_complete": False, "finish_reason": "upstream_error",
                }
            try:
                status = int(getattr(upstream, "status", getattr(upstream, "code", 502)))
                self._last_status = status
                headers = getattr(upstream, "headers", None)
                content_type = "text/event-stream"
                if headers is not None:
                    content_type = headers.get("Content-Type") or content_type
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                delivered = bytearray()
                finish_reason: Optional[str] = None
                saw_tool_calls = False
                saw_done = False
                write_ok = True
                while True:
                    try:
                        line = upstream.readline()
                    except (OSError, ValueError):
                        write_ok = False
                        break
                    if not line:
                        break
                    if not self._write_stream_chunk(line):
                        write_ok = False
                        break
                    parsed = self._parse_sse_line(line)
                    if parsed is None:
                        continue
                    if parsed.get("done"):
                        saw_done = True
                        continue
                    if parsed.get("finish_reason"):
                        finish_reason = str(parsed["finish_reason"])
                    if parsed.get("tool_calls"):
                        saw_tool_calls = True
                    delta = parsed.get("delta")
                    if delta:
                        encoded = str(delta).encode("utf-8")
                        delivered.extend(encoded)
                upstream_ok = status < 400
                normal_end = upstream_ok and (
                    saw_done or (finish_reason in NORMAL_FINISH_REASONS)
                )
                is_complete = bool(write_ok and normal_end)
                if not write_ok:
                    reason = "cancel"
                elif not upstream_ok:
                    reason = "upstream_error"
                elif not normal_end:
                    reason = "upstream_incomplete"
                else:
                    reason = finish_reason or "stop"
                assistant_id = self._record_assistant(
                    delivered_text=bytes(delivered).decode("utf-8", errors="replace"),
                    delivered_bytes=bytes(delivered),
                    is_complete=is_complete,
                    finish_reason=reason,
                    modality=MODALITY_STREAM,
                    turn_index=turn_index,
                    source_id=source_id,
                    episode_id=episode_id,
                    session_id=session_id,
                    tool_round=saw_tool_calls,
                )
                if not write_ok:
                    error_code = "client_disconnect"
                elif not upstream_ok:
                    error_code = "upstream_error"
                elif not normal_end:
                    error_code = "upstream_incomplete"
                else:
                    error_code = None
                return {
                    "status": status,
                    "is_complete": is_complete,
                    "finish_reason": reason,
                    "error_code": error_code,
                    "bytes_delivered": len(delivered),
                    "assistant_l0": assistant_id,
                }
            finally:
                try:
                    upstream.close()
                except Exception:
                    pass

        def _write_stream_chunk(self, data: bytes) -> bool:
            """写一块 SSE 字节；失败（客户端断连）→ False（C6：不完全）。"""
            observability = self.deps.observability
            try:
                self.wfile.write(data)
                self.wfile.flush()
                if observability is not None:
                    observability.metrics.inc(
                        "planz_sse_chunks_total",
                        help_text="SSE chunks successfully written to clients",
                    )
                return True
            except OSError:
                if observability is not None:
                    observability.metrics.inc(
                        "planz_sse_disconnects_total",
                        help_text="SSE writes aborted by client disconnect / socket error",
                    )
                return False

        def _parse_sse_line(self, line: bytes) -> Optional[dict]:
            # 协议差异（OpenAI delta / Anthropic content_block_delta）全部收敛在 protocols.SseParser。
            parser = getattr(self, "_sse", None)
            if parser is None:
                parser = protocols.SseParser(protocols.OPENAI)
            return parser.feed(line)

        # ---- 非流式 ----
        def _proxy_non_stream(
            self,
            body: bytes,
            *,
            user_l0_id: Optional[str],
            turn_index: Optional[int],
            source_id: str,
            episode_id: str,
            session_id: Optional[str] = None,
        ) -> dict:
            try:
                upstream = self._open_upstream(body)
            except _UpstreamUnavailable as exc:
                self._send_json(502, {"error": {
                    "type": "upstream_unavailable", "reason": exc.reason,
                }})
                self._record_assistant(
                    delivered_text="", delivered_bytes=b"", is_complete=False,
                    finish_reason="upstream_error", modality=MODALITY_TEXT,
                    turn_index=turn_index, source_id=source_id, episode_id=episode_id,
                    session_id=session_id,
                )
                return {
                    "status": 502, "error_code": "upstream_unavailable",
                    "is_complete": False, "finish_reason": "upstream_error",
                }
            try:
                status = int(getattr(upstream, "status", getattr(upstream, "code", 502)))
                self._last_status = status
                headers = getattr(upstream, "headers", None)
                try:
                    upstream_body = upstream.read()
                except OSError:
                    upstream_body = b""
                content_type = "application/json"
                if headers is not None:
                    content_type = headers.get("Content-Type") or content_type
                delivered_assistant: Optional[str] = None
                finish_reason: Optional[str] = None
                parsed: Optional[dict] = None
                try:
                    candidate = json.loads(upstream_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    candidate = None
                if isinstance(candidate, Mapping):
                    parsed = candidate
                    delivered_assistant, finish_reason = protocols.non_stream_result(
                        parsed, getattr(self, "_protocol", protocols.OPENAI)
                    )
                write_ok = self._write_full_response(status, content_type, upstream_body)
                upstream_ok = status < 400
                assistant_text = delivered_assistant or ""
                delivered_bytes = assistant_text.encode("utf-8")
                normal_end = upstream_ok and delivered_assistant is not None
                is_complete = bool(write_ok and normal_end)
                if not write_ok:
                    reason = "cancel"
                elif not upstream_ok:
                    reason = "upstream_error"
                elif not normal_end:
                    reason = "upstream_incomplete"
                else:
                    reason = finish_reason if finish_reason else "stop"
                assistant_id = self._record_assistant(
                    delivered_text=assistant_text,
                    delivered_bytes=delivered_bytes,
                    is_complete=is_complete,
                    finish_reason=reason,
                    modality=MODALITY_TEXT,
                    turn_index=turn_index,
                    source_id=source_id,
                    episode_id=episode_id,
                    session_id=session_id,
                    tool_round=bool(
                        parsed is not None
                        and protocols.response_has_tool_calls(
                            parsed, getattr(self, "_protocol", protocols.OPENAI)
                        )
                    ),
                )
                if not write_ok:
                    error_code = "client_disconnect"
                elif not upstream_ok:
                    error_code = "upstream_error"
                elif not normal_end:
                    error_code = "upstream_incomplete"
                else:
                    error_code = None
                return {
                    "status": status,
                    "is_complete": is_complete,
                    "finish_reason": reason,
                    "error_code": error_code,
                    "bytes_delivered": len(upstream_body),
                    "assistant_l0": assistant_id,
                }
            finally:
                try:
                    upstream.close()
                except Exception:
                    pass

        def _write_full_response(self, status: int, content_type: str, body: bytes) -> bool:
            self._last_status = int(status)
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(body)
                self.wfile.flush()
                return True
            except OSError:
                return False

    # 类体里 `deps = deps` 会因类作用域名字解析失败（NameError）；显式挂到类上。
    PlanZProxyHandler.deps = deps  # type: ignore[attr-defined]
    return PlanZProxyHandler


# --------------------------------------------------------------------------- #
# 服务器
# --------------------------------------------------------------------------- #
class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(
    config: ProxyConfig,
    *,
    deps: Optional[ProxyDeps] = None,
    extractor: Optional[Callable[[str], list[dict]]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> "_DaemonThreadingHTTPServer":
    """创建（未启动的）代理 HTTP server；`port=0` 由系统分配（测试用）。"""
    runtime = deps if deps is not None else build_dependencies(config, extractor=extractor)
    handler = make_handler(runtime)
    server = _DaemonThreadingHTTPServer(
        (host if host is not None else config.host,
         int(port if port is not None else config.port)),
        handler,
    )
    server.deps = runtime  # type: ignore[attr-defined]
    return server

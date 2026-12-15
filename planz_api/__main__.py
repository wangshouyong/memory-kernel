# SPDX-License-Identifier: Apache-2.0
"""`python -m planz_api`：serve / search / answer / forget / state / health。

环境变量（全部有默认值；服务端密钥缺失 fail-closed）：

| env | 默认 | 说明 |
|---|---|---|
| `PLANZ_API_HOST` / `PLANZ_API_PORT` | `127.0.0.1` / `3460` | serve 监听地址 |
| `PLANZ_API_STATE_DIR` | `data/planz-api` | forget tombstone 落盘目录 |
| `PLANZ_API_TOKEN` | 空 | 非空时 `/v1/*` 需要 Bearer token |
| `PLANZ_LEDGER_KEY` | **serve 必填** | 账本签名密钥（hex/base64/raw，≥16 字节） |
| `PLANZ_API_LEDGER_PATH` | 空 | 账本 JSONL 路径；空 = 进程内内存账本（demo） |
| `PLANZ_API_SLOT_DIR` / `PLANZ_SLOT_KEY` | 空 | 配置后注入 `planz_slotstore.SlotStore`（槽状态/forget 级联） |
| `PLANZ_API_SEARCHER` | **`bm25`** | 检索器选型：`bm25`（生产 bigram BM25）/ `demo`（词面重合基线，仅对照）/ `hybrid`（dense 条件默认开，需私有向量）；非法值 → 退出码 2 |
| `PLANZ_API_REPAIR_ENABLED` | **`true`（开）** | SPEC §3.4 修复链开关：`0/false/no/off` 关闭；非法值 → 退出码 2（fail-closed） |
| `PLANZ_SUPERSEDE_HINT` | **`0`（关）** | 「可能已被更正」提示开关：`1/true/yes/on` 时 `search()` 命中结果额外带 `superseded_hint`（只是提示，不改 `state`/`answer_cited`）；非法值 → 退出码 2（fail-closed） |
| `PLANZ_FACT_VIEW` | **`0`（关）** | 事实视图层（V）开关：`1/true/yes/on` 时 `search()` 隐藏已被取代的记录（按同一规则回填 top_k）并带 `view` 元数据；**不改 `answer_cited`**（被取代的记录照样可逐字引用核验）；非法值 → 退出码 2（fail-closed） |
| `PLANZ_FACT_VIEW_DECISIONS` | 空 | 视图输入：`planz_dedup` 决策事件 JSONL 路径；`PLANZ_FACT_VIEW=1` 时**必填**，读不了/解析失败 → 启动失败（不静默当作没有视图） |
| `PLANZ_API_BASE_URL` | `http://127.0.0.1:3460` | CLI 客户端目标 |

示例：

    python -m planz_api serve --port 3460
    python -m planz_api search --query "蓝色雨伞" --top-k 5
    python -m planz_api state
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence, TextIO

from .ledger_view import RefreshingLedger
from .sdk import DEFAULT_BASE_URL, PlanzApiError, PlanzClient
from .server import create_server
from .service import ApiConfig, ApiError, MemoryService


# --------------------------------------------------------------------------- #
# 密钥解析 / service 构建
# --------------------------------------------------------------------------- #
def _parse_key(raw: str) -> bytes:
    """hex / base64 / 原始 UTF-8 三种形式 ≥16 字节；全部失败显式报错（无默认密钥）。"""

    def _b64(text: str) -> bytes:
        import base64
        import binascii

        try:
            return base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            return b""

    for candidate in (_hex(raw), _b64(raw), raw.encode("utf-8")):
        if candidate and len(candidate) >= 16:
            return candidate
    raise ValueError("key must be >=16 bytes (hex/base64/raw)")


def _hex(text: str) -> bytes:
    import binascii

    try:
        return binascii.unhexlify(text)
    except (binascii.Error, ValueError):
        return b""


def build_service(env: Optional[dict] = None) -> MemoryService:
    """按 env 构建 service（服务端入口）。缺账本密钥 → ValueError（CLI 退出码 2）。"""
    e = os.environ if env is None else env
    config = ApiConfig.from_env(e)
    raw_key = (e.get("PLANZ_LEDGER_KEY") or "").strip()
    if not raw_key:
        raise ValueError("PLANZ_LEDGER_KEY is required to run the memory service")
    from memory_kernel import AnchorLedger, EngineCache

    key = _parse_key(raw_key)
    ledger_path = (e.get("PLANZ_API_LEDGER_PATH") or "").strip() or None
    # internal-task（D1）：落盘账本用**可刷新**视图——proxy 分进程持续追加，API 不能只看启动快照。
    ledger = (RefreshingLedger(ledger_path, key) if ledger_path is not None
              else AnchorLedger(None, key))
    slot_store = _build_slot_store(e)
    searcher_factory = _build_searcher_factory(config.searcher_mode, e)
    # 修复链（SPEC §3.4）由 config.repair_enabled 派生（默认开）；无模型绑定 → 只走收窄腿，
    # 重生成腿需注入 repair_regenerator（产品裁决前置，见 docs/REPAIR-CHAIN-IMPL.md §6.1）。
    return MemoryService(ledger, searcher_factory=searcher_factory, slot_store=slot_store,
                         engine_cache=EngineCache(), config=config)


def _build_searcher_factory(searcher_mode: str, env: Optional[dict] = None):
    """按 `PLANZ_API_SEARCHER` 造检索器工厂（账本版本变化时由 service 重建）。

    * `demo`：返回 None → 用 service 内置的词面重合基线（只作对照，响应 `note` 自证 demo）；
    * `bm25`：`planz_retrieval` 的 bigram BM25（生产词面腿，无模型/无私有语料依赖）；
    * `hybrid`：`planz_retrieval.build_searcher`（dense 条件默认开；需要私有 dense 配置与
      与文档数对齐的向量文件，缺一个就在**启动期**失败——不把错误推迟到第一句查询）。
    """
    if searcher_mode == "demo":
        return None
    if searcher_mode == "bm25":
        def factory(ledger):
            from planz_retrieval.corpus import DocsFromRecords
            from planz_retrieval.retriever import LexicalSearcher as ProductionLexicalSearcher

            adapted = DocsFromRecords(ledger)
            return ProductionLexicalSearcher(adapted.docs, record_lookup=adapted.lookup)
        return factory
    if searcher_mode == "hybrid":
        e = env if env is not None else os.environ
        config_path = (e.get("PLANZ_DENSE_CONFIG") or "").strip() or None
        raw_dense = (e.get("PLANZ_DENSE") or "").strip().lower()

        def factory(ledger):
            from planz_retrieval import build_searcher

            return build_searcher(
                ledger,
                config_path=config_path,
                # 与 `planz_retrieval.config.dense_flag_default_on()` 同一词表（默认开）
                dense_enabled=raw_dense not in ("off", "0", "false", "no", "disabled"),
            )
        return factory
    raise ValueError(f"unknown searcher mode: {searcher_mode!r}")


def _build_slot_store(env: dict):
    """可选注入 `planz_slotstore.SlotStore`；env 指定但构建失败 → 显式失败（不静默降级）。"""
    slot_dir = (env.get("PLANZ_API_SLOT_DIR") or "").strip()
    slot_key = (env.get("PLANZ_SLOT_KEY") or "").strip()
    if not slot_dir and not slot_key:
        return None
    if not slot_dir or not slot_key:
        raise ValueError("PLANZ_API_SLOT_DIR and PLANZ_SLOT_KEY must be set together")
    from planz_slotstore.slot_store import SlotStore

    return SlotStore(slot_dir, master_key=_parse_key(slot_key))


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _print_json(obj, stream: Optional[TextIO] = None) -> None:
    out = sys.stdout if stream is None else stream
    out.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _client(args) -> PlanzClient:
    return PlanzClient(args.base_url, token=args.token,
                       timeout=float(args.timeout))


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #
def _cmd_serve(args) -> int:
    try:
        service = build_service()
    except (ValueError, ImportError) as exc:
        sys.stderr.write(f"planz_api: {exc}\n")
        return 2
    server = create_server(service.config, service=service,
                           host=args.host, port=args.port)
    host, port = server.server_address[:2]
    sys.stderr.write(f"planz_api listening on http://{host}:{port} "
                     f"(searcher={service.config.searcher_mode}, "
                     f"demo: http://{host}:{port}/, openapi: /openapi.json)\n")
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        sys.stderr.write("planz_api: interrupted, shutting down\n")
    finally:
        server.shutdown()
        server.server_close()
    return 0


def _cmd_search(args) -> int:
    return _run_client(args, lambda c: c.search(args.query, top_k=args.top_k))


def _cmd_answer(args) -> int:
    try:
        segments = _load_json_arg(args.segments_file, what="segments")
        context = (_load_json_arg(args.context_file, what="context")
                   if args.context_file else None)
    except ApiError as exc:
        sys.stderr.write(f"planz_api: {exc}\n")
        return 1
    if not isinstance(segments, list):
        sys.stderr.write("planz_api: segments file must contain a JSON array\n")
        return 1
    return _run_client(args, lambda c: c.answer(segments, context=context,
                                                policy=args.policy,
                                                claim_mode=args.claim_mode))


def _cmd_forget(args) -> int:
    if not args.emitted_at:
        sys.stderr.write("planz_api: --emitted-at is required (caller owns the clock; "
                         "keeping the API deterministic)\n")
        return 1
    return _run_client(args, lambda c: c.forget(args.l0_id, emitted_at=args.emitted_at,
                                                reason=args.reason))


def _cmd_state(args) -> int:
    return _run_client(args, lambda c: c.state())


def _cmd_health(args) -> int:
    return _run_client(args, lambda c: c.health())


def _run_client(args, call) -> int:
    try:
        result = call(_client(args))
    except PlanzApiError as exc:
        sys.stderr.write(f"planz_api: {exc}\n")
        return 1
    _print_json(result)
    return 0


def _load_json_arg(path: str, *, what: str):
    if path == "-":
        return json.load(sys.stdin)
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except OSError as exc:
        raise ApiError(400, f"invalid_{what}_file", str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise ApiError(400, f"invalid_{what}_json", str(exc)) from exc


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m planz_api",
                                     description="Plan Z memory product surface")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start the REST API + static demo")
    serve.add_argument("--host", default=os.environ.get("PLANZ_API_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("PLANZ_API_PORT", "3460")))
    serve.set_defaults(func=_cmd_serve)

    def _client_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--base-url", default=os.environ.get("PLANZ_API_BASE_URL", DEFAULT_BASE_URL))
        p.add_argument("--token", default=(os.environ.get("PLANZ_API_TOKEN") or "") or None)
        p.add_argument("--timeout", type=float, default=10.0)

    search = sub.add_parser("search", help="POST /v1/memory/search")
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=None)
    _client_args(search)
    search.set_defaults(func=_cmd_search)

    answer = sub.add_parser("answer", help="POST /v1/memory/answer (gated)")
    answer.add_argument("--segments-file", required=True, help="JSON file or '-' for stdin")
    answer.add_argument("--context-file", default=None)
    answer.add_argument("--policy", default=None,
                        choices=sorted(("default", "v2", "v3", "v3_c3", "v4")))
    answer.add_argument("--claim-mode", default=None,
                        choices=("unspecified", "current_basis", "historical_recall"))
    _client_args(answer)
    answer.set_defaults(func=_cmd_answer)

    forget = sub.add_parser("forget", help="POST /v1/memory/forget")
    forget.add_argument("--l0-id", required=True)
    forget.add_argument("--emitted-at", required=True)
    forget.add_argument("--reason", default="user_request")
    _client_args(forget)
    forget.set_defaults(func=_cmd_forget)

    state = sub.add_parser("state", help="GET /v1/memory/state")
    _client_args(state)
    state.set_defaults(func=_cmd_state)

    health = sub.add_parser("health", help="GET /health")
    _client_args(health)
    health.set_defaults(func=_cmd_health)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover - 手工启动路径
    raise SystemExit(main(sys.argv[1:]))

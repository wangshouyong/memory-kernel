# SPDX-License-Identifier: Apache-2.0
"""`python -m planz_slotstore`：按 env 启动 OpenAI 兼容代理。

示例（PowerShell）::

    $env:PLANZ_UPSTREAM_BASE_URL = "http://127.0.0.1:3425"
    $env:PLANZ_UPSTREAM_API_KEY  = "sk-..."
    $env:PLANZ_LEDGER_KEY        = "00112233445566778899aabbccddeeff"   # hex, >=16 bytes
    $env:PLANZ_SLOT_KEY          = "ffeeddccbbaa99887766554433221100"   # hex, >=16 bytes
    $env:PLANZ_STATE_DIR         = "data/planz-v0"
    python -m planz_slotstore

代理不做记忆抽取：本批没有真实 extractor（`extract_queue` 只记 `skipped`）。
"""

from __future__ import annotations

import sys

from .crypto import MissingKeyError
from .proxy import ProxyConfig, build_dependencies, create_server


def main(argv: list[str] | None = None) -> int:
    _ = argv  # v0 只读 env；不接受位置参数（避免两套配置来源）
    try:
        config = ProxyConfig.from_env()
    except MissingKeyError as exc:
        sys.stderr.write(f"plan-z proxy: {exc}\n")
        return 2
    deps = build_dependencies(config, extractor=None)
    server = create_server(config, deps=deps, host=config.host, port=config.port)
    host, port = server.server_address[:2]
    info = deps.slot_store.crypto_info()
    sys.stderr.write(
        f"plan-z proxy listening on http://{host}:{port} -> {config.upstream_url} "
        f"(crypto={info['backend']}, standard_aead={info['standard_aead']}, "
        f"state_dir={config.state_dir})\n"
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        sys.stderr.write("plan-z proxy: interrupted, shutting down\n")
    finally:
        server.shutdown()
        server.server_close()
        deps.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - 手工启动路径
    raise SystemExit(main(sys.argv[1:]))

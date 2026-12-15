# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0（独立顶层包）。

用户裁决 D-PZ-13：代理层归属 = 独立顶层包 `planz_slotstore/`；`memory_kernel/` 保持纯净，
只做哈希与确定性执法。Proxy / 网络 / SSE / API 拦截全部在本包内。
用户裁决 D-PZ-14（最高优先级）：生命周期（PII/TTL/加密/forget）在本包落地，
`forget(l0_id)` 级联失效并 crypto-shred 引用该 L0 的槽。

包内模块
────────
* `crypto`        —— 落盘加密（AES-256-GCM；无 cryptography 时降级为**明确标注的非标准** HMAC 构造）
* `verify`        —— 槽提案的确定性校验（无模型、无时钟、无 I/O）
* `slot_store`    —— append-only + hash 链的槽事件流、生命周期（forget / TTL / crypto-shred）
* `ledger_ingest` —— L0 入账（C6 三元组、user 幂等键、**工具轮** `speaker="tool"` 入账）
* `extract_queue` —— 异步抽取队列（注入 extractor；失败记录错误事件，不阻塞响应）
* `proxy`         —— OpenAI 兼容 `POST /v1/chat/completions`（SSE 逐块透传）

启动
────
``python -m planz_slotstore``（env 见 `PLANZ-SLOTSTORE.md`）。
"""

from __future__ import annotations

from .crypto import (
    AES_GCM_ALG,
    CRYPTO_BACKENDS,
    HMAC_CTR_ALG,
    CryptoError,
    MissingKeyError,
    NonStandardCryptoWarning,
    SealedBlob,
    crypto_info,
    load_master_key,
    master_key_from_text,
)
from .extract_queue import ExtractJob, ExtractQueue
from .ledger_ingest import (
    ENV_LEDGER_INGEST_STRICT,
    IngestResult,
    LedgerIngestor,
    MODALITY_TOOL,
    SUPPRESS_REASONS,
    TOOL_CALL_FINISH_REASONS,
    clean_user_content,
    clean_user_content_with_reason,
    idempotency_key,
    tool_idempotency_key,
    tool_output_summary,
)
from .observability import (
    ALLOWED_REQUEST_LOG_FIELDS,
    DEFAULT_SLO_THRESHOLDS,
    LatencyTracker,
    Metrics,
    Observability,
    RequestLogger,
    SloThresholds,
    availability_slo,
    compute_slo_report,
    extract_success_slo,
    latency_slo,
    quantile,
)
from .tenant import (
    DEFAULT_TENANT,
    TENANTS_DIR,
    TenantAccessDenied,
    TenantMigrationError,
    list_tenants,
    migrate_local_to_tenant,
    rollback_tenant_migration,
    tenant_storage_root,
    validate_tenant_id,
)
from .proxy import (
    CHAT_COMPLETIONS_PATH,
    ProxyConfig,
    ProxyDeps,
    build_dependencies,
    create_server,
    make_handler,
    upstream_chat_completions_url,
)
from .security import (
    DEFAULT_PII_ATTRIBUTES,
    SECURITY_AUDIT_FILE,
    AuditLog,
    DeletionReceipt,
    DeletionScanner,
    DeletionVerificationError,
    ExportResult,
    KeyRing,
    KeyRotationError,
    RetentionPolicy,
    RotationResult,
    SecurityError,
    export_audit,
    export_slots_redacted,
    redact_payload,
)
from .namespace import (
    ACL_FILE,
    AGENTS_DIR,
    DEFAULT_NAMESPACE,
    SHARED_DIR,
    NamespaceAccessDenied,
    NamespaceContext,
    NamespaceError,
    SharedAclRegistry,
    SharedNamespaceNotConfigured,
    SharedSlotView,
    namespace_key,
    namespace_storage_root,
    parse_namespace,
    resolve_namespace,
    validate_principal_id,
    validate_shared_id,
)
from .slot_store import (
    EventChainBroken,
    ForgetResult,
    ProposalResult,
    SlotStore,
    SlotStoreError,
    SlotUnreadable,
    derive_slot_id,
    iso_after_days,
    parse_ts,
    utc_now_iso,
)
from .verify import (
    OK,
    REJECTED,
    adoption_cue,
    resolve_adoption_target,
    verify_proposal,
)

__version__ = "0.1.0"

#: 契约版本（与文档/事件 schema 一起写；升级必须同步 docs）
SLOTSTORE_CONTRACT_VERSION = "planz-slotstore-v0.1"

__all__ = [
    "AES_GCM_ALG",
    "ALLOWED_REQUEST_LOG_FIELDS",
    "AuditLog",
    "CHAT_COMPLETIONS_PATH",
    "CRYPTO_BACKENDS",
    "CryptoError",
    "DEFAULT_PII_ATTRIBUTES",
    "DEFAULT_SLO_THRESHOLDS",
    "DEFAULT_TENANT",
    "DEFAULT_NAMESPACE",
    "ENV_LEDGER_INGEST_STRICT",
    "DeletionReceipt",
    "DeletionScanner",
    "DeletionVerificationError",
    "EventChainBroken",
    "ExportResult",
    "ExtractJob",
    "ExtractQueue",
    "ForgetResult",
    "HMAC_CTR_ALG",
    "IngestResult",
    "KeyRing",
    "KeyRotationError",
    "LatencyTracker",
    "LedgerIngestor",
    "Metrics",
    "MissingKeyError",
    "MODALITY_TOOL",
    "NamespaceAccessDenied",
    "NamespaceContext",
    "NamespaceError",
    "NonStandardCryptoWarning",
    "OK",
    "Observability",
    "ProposalResult",
    "ProxyConfig",
    "ProxyDeps",
    "REJECTED",
    "RequestLogger",
    "RetentionPolicy",
    "RotationResult",
    "SECURITY_AUDIT_FILE",
    "SHARED_DIR",
    "SLOTSTORE_CONTRACT_VERSION",
    "SUPPRESS_REASONS",
    "SealedBlob",
    "SecurityError",
    "SharedAclRegistry",
    "SharedNamespaceNotConfigured",
    "SharedSlotView",
    "SloThresholds",
    "SlotStore",
    "SlotStoreError",
    "SlotUnreadable",
    "TENANTS_DIR",
    "TOOL_CALL_FINISH_REASONS",
    "TenantAccessDenied",
    "TenantMigrationError",
    "adoption_cue",
    "availability_slo",
    "build_dependencies",
    "compute_slo_report",
    "clean_user_content",
    "clean_user_content_with_reason",
    "create_server",
    "crypto_info",
    "derive_slot_id",
    "export_audit",
    "export_slots_redacted",
    "extract_success_slo",
    "idempotency_key",
    "iso_after_days",
    "latency_slo",
    "list_tenants",
    "load_master_key",
    "make_handler",
    "master_key_from_text",
    "migrate_local_to_tenant",
    "namespace_key",
    "namespace_storage_root",
    "parse_namespace",
    "parse_ts",
    "quantile",
    "redact_payload",
    "resolve_adoption_target",
    "resolve_namespace",
    "rollback_tenant_migration",
    "tenant_storage_root",
    "tool_idempotency_key",
    "tool_output_summary",
    "upstream_chat_completions_url",
    "utc_now_iso",
    "validate_principal_id",
    "validate_shared_id",
    "validate_tenant_id",
    "verify_proposal",
    "__version__",
]

# SPDX-License-Identifier: Apache-2.0
"""`planz_retention/` —— 保留策略引擎（TTL → expire 事件 → 槽 sweep/forget 级联）。

边界（与本包唯一契约一致）：
* **不删除 L0**：L0 账本按公理 1 只追加；L0 物理删除权属 SPEC §2.5.3 / U14，**未裁决、未实现**。
  本包只做「访问层遗忘标记 + 审计事件 + 槽级联动（invalidated + crypto-shred）」。
* **不 import core**：仅依赖标准库；对槽存储通过 `SlotStorePort` 协议注入（生产用
  `planz_slotstore` 适配器，测试用 fake）。不触碰 `memory_kernel/`。
* **不读时钟**：所有 `now/at` 由调用方注入；同输入同输出（可复现）。

文档：`docs/RETENTION.md`。契约版本：`RETENTION_CONTRACT_VERSION`。
"""

from __future__ import annotations

from .policy import (  # noqa: F401
    RETENTION_POLICY_VERSION,
    RetentionRule,
    RetentionRuleSet,
)
from .engine import (  # noqa: F401
    EVENT_KINDS,
    L0_DELETION_STATUS,
    RetentionChainBroken,
    RetentionEngine,
    RetentionError,
    canonical_event,
)
from .adapter import (  # noqa: F401
    ReceiptView,
    SlotStoreAdapter,
    SlotStorePort,
)

RETENTION_CONTRACT_VERSION = "planz-retention-v0.1"

#: 对外能力边界（不得弱化）：L0 物理删除未实现，等 U14 裁决。
L0_PHYSICAL_DELETE = "not_implemented (U14 open)"

__all__ = [
    "RETENTION_CONTRACT_VERSION",
    "RETENTION_POLICY_VERSION",
    "EVENT_KINDS",
    "L0_DELETION_STATUS",
    "L0_PHYSICAL_DELETE",
    "RetentionChainBroken",
    "RetentionEngine",
    "RetentionError",
    "RetentionRule",
    "RetentionRuleSet",
    "ReceiptView",
    "SlotStoreAdapter",
    "SlotStorePort",
    "canonical_event",
]

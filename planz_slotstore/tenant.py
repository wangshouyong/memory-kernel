# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：多租户隔离（tenant namespace / ACL / 迁移）。

范围（internal-task，限代理/槽存储层，**不碰 core**）
────────────────────────────────────────────────────────────────────────────
* 每个 `SlotStore` 绑定一个 `tenant_id`（默认 `"local"`）；租户的存储命名空间是
  **目录级隔离**：`local` 用现有布局（root 下三个文件，**与引入租户前逐字节一致**），
  其他租户用 `root/tenants/<tenant_id>/` 下的同名文件。
* 事件链、密钥清单、forget 日志、安全审计、删除扫描都限定在该租户目录内；
  跨租户的读/写/forget 一律 ACL 拒绝（`TenantAccessDenied`）并写审计。
* 非 local 租户的 slot_id 带 `"<tenant>:"` 前缀（索引键命名空间），事件行/清单里
  也带 `tenant` 字段；**local 不加任何字段**，因此默认行为与旧版本逐字节一致。
* 迁移：现有数据即 `local` 布局（就地默认，不重写任何哈希）。
  把一套安装转成某租户时，提供 `migrate_local_to_tenant()`（逐字节移动 + sha256 清单）
  与 `rollback_tenant_migration()`（校验后移回）。
* **core 账本的 tenant 字段是后续任务**（本批不改 `memory_kernel/ledger.py`）：
  本层只在槽存储/索引/日志/审计/导出侧贯穿租户；L0 记录仍按原字段写入。

威胁/边界
────────
* 租户 id 只允许 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`（拒绝路径穿越/分隔符）；
* 目录隔离 + 事件行 `tenant` 标记 + 加载期校验，三者同时生效（越权/混写显式失败）；
* 本层不做进程级身份认证：租户 id 由调用方（代理配置）注入，属于可信配置；
  多进程/多租户 SaaS 的鉴权在更上层（见文档"限制"）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

__all__ = [
    "DEFAULT_TENANT",
    "LEGACY_LOCAL_MARKER",
    "MIGRATION_MANIFEST",
    "TENANTS_DIR",
    "TenantAccessDenied",
    "TenantMigrationError",
    "list_tenants",
    "migrate_local_to_tenant",
    "rollback_tenant_migration",
    "tenant_storage_root",
    "validate_tenant_id",
]

#: 默认租户（也是旧数据的归属）
DEFAULT_TENANT = "local"

#: 非 local 租户的目录前缀：`<root>/tenants/<tenant_id>/`
TENANTS_DIR = "tenants"

#: 迁移清单文件名（放在租户目录内；记录逐字节 sha256 以便回滚校验）
MIGRATION_MANIFEST = "migration.json"

#: 迁移标记：把 legacy local 数据认领给某租户（加载期只对"该租户 + 无 tenant 标记的历史行"放行）
LEGACY_LOCAL_MARKER = "legacy_local.json"

#: 租户目录里会出现的文件（迁移/列举用；与 slot_store 的常量保持一致，
#: 但不 import slot_store，避免循环依赖）
_LOCAL_STORE_FILES = (
    "slot_events.jsonl",
    "slot_keys.json",
    "forgotten.jsonl",
    "security_audit.jsonl",
)

_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class TenantAccessDenied(Exception):
    """跨租户读/写/forget 被 ACL 拒绝（fail-closed）。"""

    def __init__(self, op: str, store_tenant: str, requested_tenant: str) -> None:
        super().__init__(
            f"tenant access denied for op={op!r}: store tenant={store_tenant!r}, "
            f"requested tenant={requested_tenant!r}"
        )
        self.op = op
        self.store_tenant = store_tenant
        self.requested_tenant = requested_tenant


class TenantMigrationError(Exception):
    """迁移/回滚失败（不产生半完成状态）。"""


def validate_tenant_id(tenant_id: Optional[str]) -> str:
    """校验并归一 tenant_id；`None`/空串 → 默认租户 `local`。非法 → ValueError。"""
    if tenant_id is None:
        return DEFAULT_TENANT
    if not isinstance(tenant_id, str):
        raise ValueError(f"tenant_id must be str, got {type(tenant_id).__name__}")
    value = tenant_id.strip()
    if not value:
        return DEFAULT_TENANT
    if value != tenant_id:
        raise ValueError(f"tenant_id must not have surrounding whitespace, got {tenant_id!r}")
    if not _TENANT_RE.match(value):
        raise ValueError(
            "tenant_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63} "
            f"(no path separators), got {tenant_id!r}"
        )
    return value


def tenant_storage_root(root: os.PathLike | str, tenant_id: Optional[str] = None) -> Path:
    """租户存储根：local = `<root>`（旧布局不变）；其他 = `<root>/tenants/<id>`。"""
    tid = validate_tenant_id(tenant_id)
    base = Path(root)
    if tid == DEFAULT_TENANT:
        return base
    return base / TENANTS_DIR / tid


def list_tenants(root: os.PathLike | str) -> tuple[str, ...]:
    """列举 root 下已知租户（local 若存在旧布局文件则算；另加 tenants/ 下的目录）。"""
    base = Path(root)
    tenants: list[str] = []
    if any((base / name).exists() for name in _LOCAL_STORE_FILES):
        tenants.append(DEFAULT_TENANT)
    tenants_dir = base / TENANTS_DIR
    if tenants_dir.is_dir():
        for child in sorted(tenants_dir.iterdir(), key=lambda path: path.name):
            if child.is_dir() and _TENANT_RE.match(child.name):
                tenants.append(child.name)
    return tuple(tenants)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:  # pragma: no cover - 目录 fsync 在 Windows 上无操作
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def migrate_local_to_tenant(
    root: os.PathLike | str,
    tenant_id: str,
    *,
    at: str,
    dry_run: bool = False,
) -> dict:
    """把现有 `local` 布局**逐字节移动**到 `<root>/tenants/<tenant_id>/`。

    * 不重写任何内容/哈希：只做文件复制（`shutil.copy2`）→ 校验 sha256 → 删除源文件；
    * 目标目录必须不存在或为空；失败 → `TenantMigrationError`（不产出半完成状态）；
    * 成功后写 `<tenant>/migration.json`：`{tenant_id, at, files:[{name, sha256}]}` 供回滚校验；
    * `dry_run=True` 只计算报告，不动文件。
    """
    if not isinstance(at, str) or not at:
        raise ValueError("migration needs an explicit timestamp")
    tid = validate_tenant_id(tenant_id)
    if tid == DEFAULT_TENANT:
        raise TenantMigrationError("migration target must be a non-local tenant")
    base = Path(root)
    target = tenant_storage_root(base, tid)
    present = [name for name in _LOCAL_STORE_FILES if (base / name).exists()]
    if not present:
        raise TenantMigrationError(f"no local store files under {base}")
    if target.exists() and any(target.iterdir()):
        raise TenantMigrationError(f"target tenant directory is not empty: {target}")
    files: list[dict] = []
    for name in present:
        source = base / name
        files.append({
            "name": name,
            "sha256": _sha256_file(source),
            "bytes": source.stat().st_size,
        })
    report = {
        "tenant_id": tid,
        "at": at,
        "source_root": str(base),
        "target": str(target),
        "files": files,
        "dry_run": bool(dry_run),
        "moved": [] if dry_run else [item["name"] for item in files],
        "note": "byte-for-byte move; no hash/content rewrite",
    }
    if dry_run:
        return report
    target.mkdir(parents=True, exist_ok=True)
    try:
        for item in files:
            source = base / item["name"]
            destination = target / item["name"]
            shutil.copy2(source, destination)
            if _sha256_file(destination) != item["sha256"]:
                raise TenantMigrationError(
                    f"sha256 mismatch after copying {item['name']!r}; aborting"
                )
        manifest = {
            "version": 1,
            "tenant_id": tid,
            "at": at,
            "files": files,
            "note": "rollback with rollback_tenant_migration(); hashes are authoritative",
        }
        (target / MIGRATION_MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        # legacy 标记：这些文件原本是 local 布局（事件行没有 tenant 字段）；
        # 只有本租户 + 该标记同时存在时，加载期才放行"无 tenant 标记的历史行"。
        (target / LEGACY_LOCAL_MARKER).write_text(
            json.dumps({
                "tenant_id": tid,
                "at": at,
                "note": "legacy local data adopted into this tenant; remove via rollback",
            }, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _fsync_dir(target)
        for item in files:  # 全部复制+校验成功后才删源（失败可重试）
            (base / item["name"]).unlink()
    except OSError as exc:  # pragma: no cover - 权限/磁盘异常
        raise TenantMigrationError(f"migration failed: {exc}") from exc
    return report


def rollback_tenant_migration(root: os.PathLike | str, tenant_id: str) -> dict:
    """回滚迁移：校验 `migration.json` 的 sha256 后把文件移回 `<root>`。

    * 任何哈希不符 → `TenantMigrationError`（拒绝静默回滚损坏数据）；
    * 目标位置已有同名文件 → 拒绝覆盖（避免丢数据）。
    """
    tid = validate_tenant_id(tenant_id)
    if tid == DEFAULT_TENANT:
        raise TenantMigrationError("cannot rollback to the local tenant itself")
    base = Path(root)
    target = tenant_storage_root(base, tid)
    manifest_path = target / MIGRATION_MANIFEST
    if not manifest_path.exists():
        raise TenantMigrationError(f"no migration manifest at {manifest_path}; nothing to rollback")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("tenant_id") != tid:
        raise TenantMigrationError(
            f"migration manifest tenant mismatch: {manifest.get('tenant_id')!r} != {tid!r}"
        )
    restored: list[str] = []
    for item in manifest.get("files", []):
        name = item["name"]
        source = target / name
        destination = base / name
        if not source.exists():
            raise TenantMigrationError(f"migrated file is missing: {source}")
        if destination.exists():
            raise TenantMigrationError(f"refusing to overwrite existing file: {destination}")
        if _sha256_file(source) != item["sha256"]:
            raise TenantMigrationError(f"sha256 mismatch for {name!r}; refusing rollback")
    for item in manifest.get("files", []):
        name = item["name"]
        shutil.move(str(target / name), str(base / name))
        restored.append(name)
    manifest_path.unlink()
    marker_path = target / LEGACY_LOCAL_MARKER
    if marker_path.exists():
        marker_path.unlink()
    try:
        target.rmdir()
    except OSError:  # pragma: no cover - 目标目录还有别的文件
        pass
    return {"tenant_id": tid, "restored": restored, "note": "files moved back byte-for-byte"}

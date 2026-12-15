# SPDX-License-Identifier: Apache-2.0
"""L0/L1：只追加哈希链 + 全载荷签名。

与 SPEC 的对应：
  content_hash   —— 只回答"内容是否被改"
  record_hash    —— 回答"这条记录是否被改"（含 prev_hash / seq）
  signature      —— 覆盖**全载荷**，包括 speaker 等谓词会读取的字段（修正 N1）
唯一写接口是 append()；没有 update / delete。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator, Optional

from .canon import (
    DOMAIN_PAYLOAD,
    DOMAIN_RECORD,
    DOMAIN_SIG,
    NORMALIZATION,
    digest,
    normalize,
    sha256_hex,
    sign,
    verify_sign,
)

ZERO_HASH = "0" * 64

logger = logging.getLogger("memory_kernel.ledger")


class LedgerError(Exception):
    pass


class RecordVerificationError(LedgerError):
    def __init__(self, anchor_id: str, reason: str) -> None:
        super().__init__(f"record {anchor_id!r} rejected: {reason}")
        self.anchor_id = anchor_id
        self.reason = reason


class ChainBroken(LedgerError):
    def __init__(self, seq: int, anchor_id: str, reason: str) -> None:
        super().__init__(f"hash chain broken at seq={seq} id={anchor_id!r}: {reason}")
        self.seq = seq
        self.anchor_id = anchor_id
        self.reason = reason


_HEX_DIGITS = frozenset("0123456789abcdef")


def _has_completeness(rec: "AnchorRecord") -> bool:
    """三元组是否被使用（存在性区分：全缺 = 旧形态，全有 = C1 新形态）。"""
    return (
        rec.is_complete is not None
        or rec.finish_reason is not None
        or rec.delivered_sha256 is not None
    )


def check_completeness_triple(
    is_complete: Optional[bool],
    finish_reason: Optional[str],
    delivered_sha256: Optional[str],
) -> None:
    """C1 原子性与类型校验：全缺或全有；半套 / 类型不符 → ValueError（拒绝写入）。

    单侧性：这里只拒绝"不可审计"的输入，不替调用方推断缺省值；缺省就是"没有完整性证据"。
    """
    present = (
        is_complete is not None,
        finish_reason is not None,
        delivered_sha256 is not None,
    )
    if any(present) and not all(present):
        raise ValueError(
            "completeness evidence is atomic: is_complete + finish_reason + "
            "delivered_sha256 must be given together (got "
            f"is_complete={is_complete!r}, finish_reason={finish_reason!r}, "
            f"delivered_sha256={delivered_sha256!r})"
        )
    if not any(present):
        return
    if not isinstance(is_complete, bool):
        raise ValueError(f"is_complete must be bool, got {type(is_complete).__name__}")
    if not isinstance(finish_reason, str) or not finish_reason:
        raise ValueError(f"finish_reason must be a non-empty str, got {finish_reason!r}")
    if not isinstance(delivered_sha256, str) or len(delivered_sha256) != 64 \
            or any(ch not in _HEX_DIGITS for ch in delivered_sha256.lower()):
        raise ValueError(
            "delivered_sha256 must be a 64-char hex sha256 digest, "
            f"got {delivered_sha256!r}"
        )


@dataclass(frozen=True)
class AnchorRecord:
    seq: int
    id: str
    content: str
    content_hash: str
    char_span: tuple[int, int]
    source_id: str
    episode_id: str
    turn_index: int
    speaker: Optional[str]
    modality: str
    record_hash: str
    prev_hash: str
    signature: str
    # ---- A1：写入者身份/签名的 schema 槽位（默认 None/0，不改变既有哈希与序列化） ----
    # A2 才接 Ed25519 双签名/密钥注册/外锚；A1 只保证"以后接不用改账本格式"。
    writer_id: Optional[str] = None
    key_epoch: int = 0
    writer_seq: Optional[int] = None
    submission_hash: Optional[str] = None
    # ---- Plan Z C1：streaming 完整性证据的三元组（默认全缺，不改变既有哈希与序列化） ----
    # 原子性：三者要么全缺（用户轮 / 旧记录 / 非流式记录），要么同时存在（代理写入的 assistant 轮）。
    # 存在时纳入 payload → 参与 payload_hash / signature / record_hash（篡改任一项 → 验签失败）；
    # 全缺时与 C1 之前逐字节一致。**不升全局 schema 版本**（存在性区分 v1/v2 形态）。
    # C6 语义：`is_complete=True` 仅当上游正常结束**且**全部 SSE 增量写成功；
    # `delivered_sha256` 是用户实际看到的**原始字节**（NFC 前）的哈希——「已送达」判定在代理层，
    # core 只存字段、不判定、不重算。
    is_complete: Optional[bool] = None
    finish_reason: Optional[str] = None
    delivered_sha256: Optional[str] = None
    # ---- internal-task（2026-11-20）：记录发生时间（ISO-8601 UTC，`Z` 结尾；默认 None = 旧记录/未提供） ----
    # 语义：**这条记录对应的对话发生在什么时候**（代理收到请求的时点），不是落盘时间。
    # 存在时纳入 payload → 参与 payload_hash/signature/record_hash（改时间戳 = 验签失败）；
    # 缺省时与之前逐字节一致（旧账本/冻结指纹不变）。跨会话排序（"昨天/上次"）靠它。
    occurred_at: Optional[str] = None
    # ---- 记账门槛（docs/LEDGER-AUDIT-2026-11-24.md R5，2026-11-24） ----
    # 语义：该记录能否作为**检索证据**。只由代理层对 assistant 最终答复写 False
    # （会话历史仍可读，但不能当作"用户断言/事实证据"召回）。
    # 缺省 None = 旧记录 / user / tool 记录（不写字段、不改变既有哈希与序列化字节）；
    # 存在时纳入 payload → 参与 payload_hash/signature/record_hash（篡改 = 验签失败）。
    evidence_eligible: Optional[bool] = None
    # ---- 会话归属（第 3 步：检索分层 + 来源标注，2026-11-24） ----
    # 语义：这条记录由**哪个工作台会话**的那次模型调用产生（宿主的 `s_<16hex>`，
    # 经代理请求头 `X-Agent-Session` 传入；不是 `source_id`/`episode_id` 那套代理侧身份）。
    # 缺省 None = 旧记录 / 调用方没带头（历史数据不回填 → 检索侧归入"来源未知"）；
    # 存在时纳入 payload → 参与 payload_hash/signature/record_hash（篡改 = 验签失败）；
    # 缺省时与加该字段前**逐字节一致**（旧账本可读、链校验不变）。
    session_id: Optional[str] = None

    def __post_init__(self) -> None:
        # 原子性校验放在记录构造处：任何构造路径（append / append_batch / _load / 直接构造）
        # 都不可能产生"半套完整性证据"这种不可审计状态。
        check_completeness_triple(self.is_complete, self.finish_reason, self.delivered_sha256)
        # 会话归属（第 3 步）：只接受非空字符串或 None（None = 旧记录/未提供）。
        # 校验放在构造处 → 非法输入在任何写路径（append / append_batch / 读盘）都被拒绝，
        # 不会先写盘再报错（append 构造记录时尚未产生文件副作用）。
        if self.session_id is not None and (
            not isinstance(self.session_id, str) or not self.session_id
        ):
            raise ValueError(
                "session_id must be a non-empty str or None, "
                f"got {self.session_id!r}"
            )

    @property
    def length(self) -> int:
        return len(self.content)

    @property
    def attributed(self) -> bool:
        """是否带写入者归属（A1 槽位是否被使用）。"""
        return self.writer_id is not None

    @property
    def has_completeness(self) -> bool:
        """是否带 Plan Z C1 完整性三元组（旧记录 / 用户轮为 False）。"""
        return _has_completeness(self)


def _has_attribution(rec: AnchorRecord) -> bool:
    return (
        rec.writer_id is not None
        or rec.key_epoch != 0
        or rec.writer_seq is not None
        or rec.submission_hash is not None
    )


def _payload_fields(rec: AnchorRecord) -> tuple[str, ...]:
    """参与 payload 哈希与签名的全部字段（顺序固定）。

    **默认记录（无归属、无完整性三元组）与 C1/A1 之前逐字节一致**：不附加任何新字段，
    保证已发布指纹与冻结产物不变。带归属的记录（A2 起启用）把归属字段纳入 payload——
    签名覆盖"谁写的"，符合 SPEC N1；带完整性三元组的记录（C1）把三元组纳入 payload——
    签名覆盖"这条回答是否完整送达"，篡改任一项都会验签失败。
    """
    base = (
        rec.id,
        str(rec.char_span[0]),
        str(rec.char_span[1]),
        rec.content_hash,
        rec.source_id,
        rec.episode_id,
        str(rec.turn_index),
        rec.speaker or "",
        rec.modality,
        rec.content,
    )
    if _has_attribution(rec):
        base = base + (
            rec.writer_id or "",
            str(rec.key_epoch),
            "" if rec.writer_seq is None else str(rec.writer_seq),
            rec.submission_hash or "",
        )
    if _has_completeness(rec):
        base = base + (
            "true" if rec.is_complete else "false",
            rec.finish_reason or "",
            rec.delivered_sha256 or "",
        )
    if rec.occurred_at is not None:
        base = base + (rec.occurred_at,)
    if rec.evidence_eligible is not None:
        base = base + (
            "evidence_eligible=" + ("true" if rec.evidence_eligible else "false"),
        )
    # 会话归属（第 3 步）：只在存在时纳入 payload（旧记录逐字节不变）。
    # 域名内前缀避免与其它字段的值混淆（例如 session_id 恰好等于证据文本）。
    if rec.session_id is not None:
        base = base + ("session_id=" + rec.session_id,)
    return base


def payload_hash(rec: AnchorRecord) -> str:
    return digest(DOMAIN_PAYLOAD, *_payload_fields(rec))


def record_hash(rec: AnchorRecord) -> str:
    return digest(DOMAIN_RECORD, rec.prev_hash, str(rec.seq), payload_hash(rec))


def signature(rec: AnchorRecord, key: bytes) -> str:
    return sign(key, DOMAIN_SIG, payload_hash(rec))


class AnchorLedger:
    """JSONL 只追加账本。构造时校验整条链。

    读取审计（A 模式：不删不加密，但要留痕，见 `docs/MEMORY-FORGET-CONTRACT.md` §6）：
    `audit` 是**可选**回调 `Callable[[dict], None]`，默认 `None`（行为与之前完全一致、
    不产生任何 I/O）。传入时，**每次真正读盘**（构造期加载 / 后续任何 `_load`）
    回调**恰好一次**，参数是本次读盘的事实：

    ```python
    {"path": "data/ledger.jsonl", "records": 548,
     "seq_range": [0, 547], "bytes": 582744, "verify_chain": True}
    ```

    * `reason`/`ts`/`actor` 不在这里补：core 不知道"为什么读"，也不读时钟——
      由产品面（`planz_api.audit`）补成完整审计行；
    * 回调抛任何异常都**只 warning**，读取照常成功（审计是观测面，不是读取路径的依赖）；
    * 纯内存读（`records` / `get` / `__iter__` / `__len__` / `tip_hash`）**不回调**——
      重复访问同一实例不会刷屏；
    * 读盘事实另存 `last_read_report()`：`planz_api` 在账本实例先于 service 构造时
      （CLI 的 `RefreshingLedger` 路径）用它补 `service_start` 一条，不重复读盘。
    """

    def __init__(
        self,
        path: os.PathLike | str | None,
        key: bytes,
        *,
        verify_chain: bool = True,
        audit: Optional[Callable[[dict], None]] = None,
    ) -> None:
        if len(key) < 16:
            raise ValueError("store key must be >= 16 bytes")
        self._key = bytes(key)
        self._path = Path(path) if path is not None else None
        self._records: list[AnchorRecord] = []
        self._by_id: dict[str, AnchorRecord] = {}
        # ---- 读取审计状态（默认全空 = 与加审计前完全一致） ------------------ #
        self._verify_chain_enabled = bool(verify_chain)
        self._audit: Optional[Callable[[dict], None]] = None
        self._audit_reported = False          # 最近一次读盘是否已经报告过
        self._last_read_report: Optional[dict] = None
        self.set_audit(audit)
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.exists():
                self._load(verify_chain=verify_chain)

    # ---- 读取审计（A 模式：不删不加密，但要留痕） ------------------------ #
    def set_audit(self, audit: Optional[Callable[[dict], None]]) -> None:
        """绑定/替换读盘审计回调（`None` = 关闭；非法类型 → `TypeError`）。

        `planz_api.MemoryService` 用它在**已构造**的账本上注入审计（账本实例可能由 CLI
        先建好）。绑定前已经发生过的读盘不会自动补报——调用方可用
        `last_read_report()` + `mark_read_audited()` 决定是否补一条 `service_start`。
        """
        if audit is not None and not callable(audit):
            raise TypeError(f"audit must be callable, got {type(audit).__name__}")
        self._audit = audit

    @property
    def path(self) -> Optional[Path]:
        """账本文件路径（纯内存账本为 `None`）。读取审计/运维定位用。"""
        return self._path

    @property
    def verify_chain_enabled(self) -> bool:
        """本实例读盘时是否做整链校验。

        子类自读盘时通常把该开关放在自己的属性里（如 `RefreshingLedger._verify_chain`），
        这里优先读子类值，保证审计行写的 `verify_chain` 是**实际生效值**。
        """
        return bool(getattr(self, "_verify_chain", self._verify_chain_enabled))

    @property
    def audit_reported(self) -> bool:
        """最近一次读盘是否已经产生过审计（`False` = 还没人报告过）。"""
        return self._audit_reported

    def mark_read_audited(self) -> None:
        """标记"最近一次读盘已报告"（服务层补 `service_start` 后用，避免重复补报）。"""
        self._audit_reported = True

    def last_read_report(self) -> Optional[dict]:
        """最近一次**真正读盘**的审计事实（副本；未读盘 → `None`）。"""
        return None if self._last_read_report is None else dict(self._last_read_report)

    def _record_read(self, *, records: int, seq_range: Optional[tuple[int, int]],
                     bytes_read: int) -> None:
        """记录一次成功读盘的事实；有回调则回调一次（异常只 warning）。"""
        report: dict = {
            "path": str(self._path),
            "records": int(records),
            "bytes": int(bytes_read),
            "verify_chain": bool(self._verify_chain_enabled),
        }
        # 空账本没有 seq 可报：不写 `seq_range`（不编 [0,-1] 这种假区间）
        if seq_range is not None:
            report["seq_range"] = [int(seq_range[0]), int(seq_range[1])]
        self._last_read_report = report
        callback = self._audit
        if callback is None:
            return
        self._audit_reported = True
        try:
            callback(dict(report))
        except Exception as exc:  # 审计写入失败绝不影响账本读取：只 warning
            logger.warning("ledger read audit callback failed (read continues): %s: %s",
                           type(exc).__name__, exc)

    # ---- 读 ----
    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[AnchorRecord]:
        return iter(self._records)

    @property
    def records(self) -> tuple[AnchorRecord, ...]:
        return tuple(self._records)

    @property
    def tip_hash(self) -> Optional[str]:
        """链尖哈希 = 最后一条记录的 `record_hash`；空账本 → None。

        纯内存读（O(1)），无 I/O、无时钟。internal-task 用它派生审计抽样 seed：
        账本一变（append/加载新链）seed 就变，不允许离线预计算抽样结果。
        """
        return self._records[-1].record_hash if self._records else None

    def get(self, anchor_id: str) -> AnchorRecord:
        rec = self._by_id.get(anchor_id)
        if rec is None:
            raise RecordVerificationError(anchor_id, "not found")
        self._verify(rec)
        return rec

    def try_get(self, anchor_id: str) -> Optional[AnchorRecord]:
        try:
            return self.get(anchor_id)
        except RecordVerificationError:
            return None

    # ---- 写（唯一写路径） ----
    def append(
        self,
        content: str,
        *,
        source_id: str,
        episode_id: str,
        turn_index: int = 0,
        speaker: Optional[str] = None,
        modality: str = "text",
        char_span: Optional[tuple[int, int]] = None,
        writer_id: Optional[str] = None,
        key_epoch: int = 0,
        writer_seq: Optional[int] = None,
        submission_hash: Optional[str] = None,
        is_complete: Optional[bool] = None,
        finish_reason: Optional[str] = None,
        delivered_sha256: Optional[str] = None,
        occurred_at: Optional[str] = None,
        evidence_eligible: Optional[bool] = None,
        session_id: Optional[str] = None,
    ) -> AnchorRecord:
        """追加一条记录。

        A1 归属槽位（均可省略，省略时行为与 A1 之前逐字节一致）：
        `writer_id / key_epoch / writer_seq / submission_hash`。
        校验框架：**要么全不填，要么 writer_id + writer_seq + submission_hash 同时给**
        （key_epoch 可有默认 0）——避免"半个归属"这种不可审计状态。A2 才校验签名本身。

        Plan Z C1 完整性三元组（均可省略，省略时与 C1 之前逐字节一致）：
        `is_complete / finish_reason / delivered_sha256`——**原子**（全缺或全有，半套 ValueError），
        存在时纳入 payload（参与 payload_hash / signature / record_hash）。

        记账门槛（R5）：`evidence_eligible` 省略（None）时与加该字段前逐字节一致；
        传 False 表示"这条记录不作为检索证据"，仅在存在时写盘/参与签名。

        会话归属（第 3 步）：`session_id` 省略（None）时与加该字段前逐字节一致；
        传入时写入 L0 并纳入 payload/签名（供检索侧区分"本会话 / 跨会话 / 来源未知"）。
        """
        attribution = (writer_id, key_epoch, writer_seq, submission_hash)
        if any(v is not None for v in (writer_id, writer_seq, submission_hash)) or key_epoch != 0:
            if not (writer_id and writer_seq is not None and submission_hash):
                raise ValueError(
                    "attribution requires writer_id + writer_seq + submission_hash together "
                    "(key_epoch optional, default 0)"
                )
            if key_epoch < 0:
                raise ValueError("key_epoch must be >= 0")
        elif attribution != (None, 0, None, None):  # pragma: no cover - defensive
            raise ValueError("invalid attribution combination")
        # 写入前先校验三元组原子性：拒绝路径不产生任何副作用（不写文件、不进内存链）
        check_completeness_triple(is_complete, finish_reason, delivered_sha256)
        body = normalize(content)
        seq = len(self._records)
        anchor_id = f"a_{seq:06d}"
        prev = self._records[-1].record_hash if self._records else ZERO_HASH
        base = AnchorRecord(
            seq=seq,
            id=anchor_id,
            content=body,
            content_hash=sha256_hex(body.encode("utf-8")),
            char_span=(0, len(body)) if char_span is None else char_span,
            source_id=source_id,
            episode_id=episode_id,
            turn_index=turn_index,
            speaker=speaker,
            modality=modality,
            record_hash="",
            prev_hash=prev,
            signature="",
            writer_id=writer_id,
            key_epoch=key_epoch,
            writer_seq=writer_seq,
            submission_hash=submission_hash,
            is_complete=is_complete,
            finish_reason=finish_reason,
            delivered_sha256=delivered_sha256,
            occurred_at=occurred_at,
            evidence_eligible=evidence_eligible,
            session_id=session_id,
        )
        rec = replace(base, record_hash=record_hash(base), signature=signature(base, self._key))
        if self._path is not None:
            line = json.dumps(record_to_json(rec), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            with self._path.open("ab") as fh:
                fh.write(line.encode("utf-8") + b"\n")
                fh.flush()
                os.fsync(fh.fileno())
        self._records.append(rec)
        self._by_id[rec.id] = rec
        return rec

    # ---- 批量写（group commit：一次 fsync 提交多条） ----
    def append_batch(self, items: list[dict]) -> list[AnchorRecord]:
        """批量追加，只做一次 fsync。items 的字段同 append()（含 C1 三元组，同样原子校验）。"""
        built: list[AnchorRecord] = []
        lines: list[bytes] = []
        for item in items:
            is_complete = item.get("is_complete")
            finish_reason = item.get("finish_reason")
            delivered_sha256 = item.get("delivered_sha256")
            # 先校验三元组：半套 → ValueError，且此时尚未写任何字节（原子拒绝）
            check_completeness_triple(is_complete, finish_reason, delivered_sha256)
            body = normalize(item["content"])
            seq = len(self._records) + len(built)
            prev = (built[-1].record_hash if built else (self._records[-1].record_hash if self._records else ZERO_HASH))
            base = AnchorRecord(
                seq=seq,
                id=f"a_{seq:06d}",
                content=body,
                content_hash=sha256_hex(body.encode("utf-8")),
                char_span=(0, len(body)),
                source_id=item["source_id"],
                episode_id=item["episode_id"],
                turn_index=int(item.get("turn_index", 0)),
                speaker=item.get("speaker"),
                modality=item.get("modality", "text"),
                record_hash="",
                prev_hash=prev,
                signature="",
                writer_id=item.get("writer_id"),
                key_epoch=int(item.get("key_epoch", 0)),
                writer_seq=item.get("writer_seq"),
                submission_hash=item.get("submission_hash"),
                is_complete=is_complete,
                finish_reason=finish_reason,
                delivered_sha256=delivered_sha256,
                occurred_at=item.get("occurred_at"),
                evidence_eligible=item.get("evidence_eligible"),
                session_id=item.get("session_id"),
            )
            rec = replace(base, record_hash=record_hash(base), signature=signature(base, self._key))
            built.append(rec)
            lines.append(
                json.dumps(record_to_json(rec), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                + b"\n"
            )
        if self._path is not None and lines:
            with self._path.open("ab") as fh:
                fh.write(b"".join(lines))
                fh.flush()
                os.fsync(fh.fileno())
        self._records.extend(built)
        for rec in built:
            self._by_id[rec.id] = rec
        return built

    # ---- 校验 ----
    def verify(self, rec: AnchorRecord) -> None:
        """校验任意一条记录（含 C1 完整性三元组）的内容哈希 + 全载荷签名 + record_hash。

        公开入口给 Plan Z C4 的冷归档 resolver 用：外部解析回来的记录必须先过与本地记录
        完全相同的校验，才允许进入执法路径。**不读取/不修改账本状态**。
        """
        self._verify(rec)

    def _verify(self, rec: AnchorRecord) -> None:
        if sha256_hex(rec.content.encode("utf-8")) != rec.content_hash:
            raise RecordVerificationError(rec.id, "content_hash mismatch")
        if not verify_sign(self._key, rec.signature, DOMAIN_SIG, payload_hash(rec)):
            raise RecordVerificationError(rec.id, "signature mismatch")
        if record_hash(rec) != rec.record_hash:
            raise RecordVerificationError(rec.id, "record_hash mismatch")

    def verify_chain(self) -> tuple[bool, Optional[int]]:
        prev = ZERO_HASH
        for idx, rec in enumerate(self._records):
            try:
                self._verify(rec)
            except RecordVerificationError:
                return False, rec.seq
            if rec.seq != idx or rec.prev_hash != prev:
                return False, rec.seq
            prev = rec.record_hash
        return True, None

    def _load(self, *, verify_chain: bool) -> None:
        prev = ZERO_HASH
        bytes_read = 0
        first_seq: Optional[int] = None
        last_seq: Optional[int] = None
        with self._path.open("rb") as fh:
            for idx, raw in enumerate(fh):
                # 读盘字节按**实际消费的原始行**计（含空行/换行）：与文件大小一致
                bytes_read += len(raw)
                stripped = raw.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                try:
                    rec = AnchorRecord(
                        seq=int(obj["seq"]),
                        id=str(obj["id"]),
                        content=str(obj["content"]),
                        content_hash=str(obj["content_hash"]),
                        char_span=(int(obj["char_span"][0]), int(obj["char_span"][1])),
                        source_id=str(obj["source_id"]),
                        episode_id=str(obj["episode_id"]),
                        turn_index=int(obj["turn_index"]),
                        speaker=obj.get("speaker"),
                        modality=str(obj["modality"]),
                        record_hash=str(obj["record_hash"]),
                        prev_hash=str(obj["prev_hash"]),
                        signature=str(obj["signature"]),
                        writer_id=obj.get("writer_id"),
                        key_epoch=int(obj.get("key_epoch", 0)),
                        writer_seq=obj.get("writer_seq"),
                        submission_hash=obj.get("submission_hash"),
                        # C1：旧文件缺这三个键 → None（旧账本可读、链校验不变）
                        is_complete=obj.get("is_complete"),
                        finish_reason=obj.get("finish_reason"),
                        delivered_sha256=obj.get("delivered_sha256"),
                        # internal-task：旧文件缺该键 → None（旧账本可读、链校验不变）
                        occurred_at=obj.get("occurred_at"),
                        # 记账门槛 R5：旧文件缺该键 → None（旧账本可读、链校验不变）
                        evidence_eligible=obj.get("evidence_eligible"),
                        # 会话归属（第 3 步）：旧文件缺该键 → None（旧账本可读、链校验不变）
                        session_id=obj.get("session_id"),
                    )
                except ValueError as exc:
                    # 文件里出现"半套完整性证据"或非法可选字段 = 账本损坏，
                    # 按链断裂显式报错，不静默修补。
                    raise ChainBroken(int(obj.get("seq", idx)), str(obj.get("id", "")),
                                      f"invalid record: {exc}") from exc
                if verify_chain:
                    if rec.seq != idx:
                        raise ChainBroken(rec.seq, rec.id, "non-contiguous seq")
                    try:
                        self._verify(rec)
                    except RecordVerificationError as exc:
                        raise ChainBroken(rec.seq, rec.id, exc.reason) from exc
                    if rec.prev_hash != prev:
                        raise ChainBroken(rec.seq, rec.id, "prev_hash mismatch")
                    prev = rec.record_hash
                if first_seq is None:
                    first_seq = rec.seq
                last_seq = rec.seq
                self._records.append(rec)
                self._by_id[rec.id] = rec
        # 一次成功读盘 → 一次审计回调（失败/半途抛 ChainBroken 时不报：那不是"读到了什么"）
        self._record_read(
            records=len(self._records),
            seq_range=(first_seq, last_seq) if first_seq is not None else None,
            bytes_read=bytes_read,
        )


def record_to_json(rec: AnchorRecord) -> dict:
    out = {
        "seq": rec.seq,
        "id": rec.id,
        "content": rec.content,
        "content_hash": rec.content_hash,
        "char_span": list(rec.char_span),
        "source_id": rec.source_id,
        "episode_id": rec.episode_id,
        "turn_index": rec.turn_index,
        "speaker": rec.speaker,
        "modality": rec.modality,
        "record_hash": rec.record_hash,
        "prev_hash": rec.prev_hash,
        "signature": rec.signature,
    }
    # 默认记录（无归属）不输出新字段：序列化与 A1 之前逐字节一致（旧文件/指纹不受影响）。
    if _has_attribution(rec):
        out["writer_id"] = rec.writer_id
        out["key_epoch"] = rec.key_epoch
        out["writer_seq"] = rec.writer_seq
        out["submission_hash"] = rec.submission_hash
    # Plan Z C1：三元组只在存在时输出（旧记录 / 用户轮 JSON 逐字节不变）
    if _has_completeness(rec):
        out["is_complete"] = rec.is_complete
        out["finish_reason"] = rec.finish_reason
        out["delivered_sha256"] = rec.delivered_sha256
    # internal-task：发生时间只在存在时输出（旧记录逐字节不变）
    if rec.occurred_at is not None:
        out["occurred_at"] = rec.occurred_at
    # 记账门槛 R5：证据资格只在显式给出时输出（旧记录逐字节不变）
    if rec.evidence_eligible is not None:
        out["evidence_eligible"] = rec.evidence_eligible
    # 会话归属（第 3 步）：只在显式给出时输出（旧记录逐字节不变）
    if rec.session_id is not None:
        out["session_id"] = rec.session_id
    return out

# SPDX-License-Identifier: Apache-2.0
"""internal-task：账本 checkpoint 根 + 离线复核（A2 的廉价替代，不引入 Ed25519、不加依赖）。

契约（字节级算法、复现步骤、能力边界）见 `docs/ANCHOR-VERIFY.md`。三个纯函数：

  * `checkpoint_root(records_or_ledger)` —— 把有序的 `record_hash` 压成一个 sha256 根；
  * `make_checkpoint(ledger, prev_root=..., seq_range=...)` —— 产出不可变 dataclass 快照；
  * `verify_checkpoint(records, checkpoint, prev=...)` —— 重算哈希链 + 根并比对，返回结论。

设计约束：
  * 无 I/O、无时钟、无随机、只用标准库（不引入任何新依赖）；
  * 不修改 `AnchorLedger`：只读它的公开 `records` / 迭代协议；
  * 能力边界（D-PB-1，硬门）：本模块只证明「某时刻之后账本没被整体重写」
    （tamper-evident），**不证明「谁写的」**。签名仍是 HMAC 对称密钥——持有密钥者
    可伪造整条链并重算全部 `record_hash`；没有外部持有的 checkpoint 时，本模块
    防不住整链重写。双签名/外锚/吊销/可信时间（A2）按 D-PB-1 后置。

为什么 `verify_checkpoint` 必须重算 `content_hash` / `record_hash`，而不只比根：
根只覆盖 `record_hash` 串，改 `content` 而不改 `record_hash` 时根不变——只有把
每条记录的内容哈希与链式 `record_hash` 全部重算，才能定位到具体断裂的 seq。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from .canon import DOMAIN_CHECKPOINT, digest, sha256_hex
from .ledger import ZERO_HASH, AnchorRecord, record_hash

#: checkpoint 序列化 schema 版本（字段/算法变动才升；旧 checkpoint 必须仍可复核）。
CHECKPOINT_VERSION = 1

#: 序列化字段全集（顺序即 `to_dict` 的输出顺序；JSON 另按 key 排序）。
CHECKPOINT_FIELDS = (
    "version",
    "root",
    "count",
    "seq_start",
    "seq_end",
    "last_seq",
    "last_hash",
    "prev_root",
)

_HEX_DIGITS = frozenset("0123456789abcdef")


def _is_hex64(value: object) -> bool:
    """是否是 64 位十六进制 sha256 摘要（大小写不敏感）。"""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_DIGITS for ch in value.lower())


def _iter_records(records_or_ledger: object) -> tuple:
    """把 `AnchorLedger` / 序列 / 迭代器归一成 tuple，不改动来源。"""
    if isinstance(records_or_ledger, (str, bytes)):
        raise TypeError("expected AnchorLedger or an iterable of records, got a string")
    internal = getattr(records_or_ledger, "records", None)
    if internal is not None:
        return tuple(internal)
    try:
        return tuple(records_or_ledger)  # type: ignore[arg-type]
    except TypeError as exc:  # pragma: no cover - defensive
        raise TypeError("expected AnchorLedger or an iterable of records") from exc


def _require_records(records_or_ledger: object) -> tuple[AnchorRecord, ...]:
    """同 `_iter_records`，但要求元素是真记录（不是裸哈希串）——`make_checkpoint` 用。"""
    out = _iter_records(records_or_ledger)
    for item in out:
        if isinstance(item, str) or not isinstance(getattr(item, "record_hash", None), str) \
                or not isinstance(getattr(item, "seq", None), int):
            raise TypeError(
                "make_checkpoint requires AnchorRecord objects, "
                f"got {type(item).__name__}"
            )
    return out  # type: ignore[return-value]


def _hash_of(item: object) -> str:
    """取一条记录的 `record_hash`（也接受裸哈希串，方便外部方只拿哈希列表复核）。"""
    if isinstance(item, str):
        if not _is_hex64(item):
            raise ValueError(f"not a 64-char hex sha256 digest: {item!r}")
        return item.lower()
    value = getattr(item, "record_hash", None)
    if isinstance(value, str):
        if not _is_hex64(value):
            raise ValueError(f"record_hash is not a 64-char hex digest: {value!r}")
        return value.lower()
    raise TypeError(f"expected a record with record_hash or a hex hash, got {type(item).__name__}")


def checkpoint_root(records_or_ledger: object) -> str:
    """账本（或某段记录）的确定性根。

    算法（与 `docs/ANCHOR-VERIFY.md` §2 一致，逐字节可复现）：:

        root = sha256( frame( b"MEM/CHECKPOINT/v1", h_0, h_1, ..., h_{n-1} ) )

    其中 `h_i` = 第 i 条记录的 `record_hash`（小写 hex，按账本顺序），
    `frame` = 对每个 part 先写 4 字节大端长度、再写 UTF-8 字节（同 `canon.frame`）。
    记录数 n 由 part 个数绑定；顺序由拼接顺序绑定；`seq` 与 `prev_hash` 已被
    `record_hash` 覆盖。空账本 → `sha256(frame(DOMAIN_CHECKPOINT))`（固定常量）。
    """
    return digest(DOMAIN_CHECKPOINT, *[_hash_of(item) for item in _iter_records(records_or_ledger)])


@dataclass(frozen=True)
class Checkpoint:
    """账本某一时刻的可外发快照（纯数据，无 I/O、不可变）。

    字段语义：
      * `root` —— 覆盖区间 `[seq_start, seq_end)` 的 `checkpoint_root`；
      * `count` —— 覆盖条数，恒等于 `seq_end - seq_start`（构造期强校验）；
      * `seq_end` —— **半开**上界，冻结在创建时刻：之后 append 不会让旧 checkpoint 失效；
      * `last_seq` / `last_hash` —— 区间最后一条的 seq / `record_hash`（空区间为 None）；
      * `prev_root` —— 上一个 checkpoint 的 `root`，形成「不可改写的前缀链」；
      * `version` —— schema 版本，必须是 `CHECKPOINT_VERSION`。
    """

    root: str
    count: int
    last_seq: Optional[int]
    last_hash: Optional[str]
    prev_root: Optional[str] = None
    seq_start: int = 0
    seq_end: Optional[int] = None
    version: int = CHECKPOINT_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or self.version != CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported checkpoint version {self.version!r} (expect {CHECKPOINT_VERSION})"
            )
        if not _is_hex64(self.root):
            raise ValueError(f"root must be a 64-char hex sha256 digest, got {self.root!r}")
        object.__setattr__(self, "root", self.root.lower())
        if self.prev_root is not None:
            if not _is_hex64(self.prev_root):
                raise ValueError(f"prev_root must be a 64-char hex digest, got {self.prev_root!r}")
            object.__setattr__(self, "prev_root", self.prev_root.lower())

        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError(f"count must be a non-negative int, got {self.count!r}")
        if isinstance(self.seq_start, bool) or not isinstance(self.seq_start, int) or self.seq_start < 0:
            raise ValueError(f"seq_start must be a non-negative int, got {self.seq_start!r}")
        if self.seq_end is None:
            raise ValueError("seq_end is required: a checkpoint always covers a fixed window")
        if isinstance(self.seq_end, bool) or not isinstance(self.seq_end, int):
            raise ValueError(f"seq_end must be an int, got {self.seq_end!r}")
        if self.seq_end < self.seq_start:
            raise ValueError(f"seq_end ({self.seq_end}) must be >= seq_start ({self.seq_start})")
        if self.seq_end - self.seq_start != self.count:
            raise ValueError(
                f"count ({self.count}) must equal seq_end - seq_start "
                f"({self.seq_end - self.seq_start})"
            )
        if self.count == 0:
            if self.last_seq is not None or self.last_hash is not None:
                raise ValueError("empty checkpoint must have last_seq=None and last_hash=None")
        else:
            if isinstance(self.last_seq, bool) or not isinstance(self.last_seq, int):
                raise ValueError(f"last_seq must be an int, got {self.last_seq!r}")
            if self.last_seq != self.seq_end - 1:
                raise ValueError(
                    f"last_seq ({self.last_seq}) must equal seq_end - 1 ({self.seq_end - 1})"
                )
            if not _is_hex64(self.last_hash):
                raise ValueError(f"last_hash must be a 64-char hex digest, got {self.last_hash!r}")
            object.__setattr__(self, "last_hash", self.last_hash.lower())

    # ---- 序列化（纯内存；CLI 侧有一份独立实现，见 scripts/verify_ledger.py） ----
    def to_dict(self) -> dict:
        return {field: getattr(self, field) for field in CHECKPOINT_FIELDS}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, obj: dict) -> "Checkpoint":
        if not isinstance(obj, dict):
            raise TypeError(f"checkpoint must be a JSON object, got {type(obj).__name__}")
        unknown = sorted(set(obj) - set(CHECKPOINT_FIELDS))
        if unknown:
            raise ValueError(f"unknown checkpoint field(s): {unknown}")
        missing = sorted(set(CHECKPOINT_FIELDS) - set(obj))
        if missing:
            raise ValueError(f"missing checkpoint field(s): {missing}")
        return cls(**{field: obj[field] for field in CHECKPOINT_FIELDS})

    @classmethod
    def from_json(cls, text: str) -> "Checkpoint":
        return cls.from_dict(json.loads(text))


def make_checkpoint(
    ledger: object,
    *,
    prev_root: Optional[str] = None,
    seq_range: Optional[tuple[int, int]] = None,
) -> Checkpoint:
    """为账本当前状态（或 `seq_range` 指定的半开区间）生成 checkpoint。

    `seq_range=None` → 覆盖 `[0, len(records))`，并把 `seq_end` **冻结**为当前长度；
    `seq_range=(a, b)` → 覆盖 `[a, b)`（`0 <= a <= b <= len(records)`，越界 ValueError）。
    本函数只做确定性计算，不校验链（判断交给 `verify_checkpoint`），也不读写文件。
    """
    records = _require_records(ledger)
    if seq_range is None:
        start, end = 0, len(records)
    else:
        try:
            start, end = seq_range
        except (TypeError, ValueError) as exc:
            raise TypeError("seq_range must be a (start, end) pair of ints") from exc
        for name, value in (("start", start), ("end", end)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"seq_range {name} must be int, got {type(value).__name__}")
        if start < 0 or end < start or end > len(records):
            raise ValueError(
                f"seq_range {seq_range!r} outside ledger [0, {len(records)}]"
            )
    for offset in range(end - start):
        actual = records[start + offset].seq
        if actual != start + offset:
            raise ValueError(
                f"non-contiguous seq in window: expected {start + offset}, got {actual}"
            )
    window = records[start:end]
    last = window[-1] if window else None
    return Checkpoint(
        root=digest(DOMAIN_CHECKPOINT, *[rec.record_hash for rec in window]),
        count=len(window),
        last_seq=last.seq if last is not None else None,
        last_hash=last.record_hash if last is not None else None,
        prev_root=prev_root,
        seq_start=start,
        seq_end=end,
    )


@dataclass(frozen=True)
class CheckpointVerification:
    """`verify_checkpoint` 的结构化结论（不抛异常表示账本问题，不静默 pass）。

    `reason` 取值（FAIL 时）：`truncated` / `count_mismatch` / `seq_mismatch` /
    `content_hash_mismatch` / `record_hash_mismatch` / `prev_hash_mismatch` /
    `root_mismatch` / `tip_seq_mismatch` / `tip_hash_mismatch` /
    `prev_root_mismatch` / `prev_coverage_reversal` / `prev_coverage_gap` /
    `prev_invalid:<内层 reason>`。
    `expected` / `actual` 是十六进制哈希或十进制序号的字符串形式，便于直接打印。
    """

    ok: bool
    reason: Optional[str] = None
    seq: Optional[int] = None
    expected: Optional[str] = None
    actual: Optional[str] = None

    def __bool__(self) -> bool:
        return self.ok

    def describe(self) -> str:
        if self.ok:
            return "PASS"
        parts = [f"FAIL {self.reason}"]
        if self.seq is not None:
            parts.append(f"seq={self.seq}")
        if self.expected is not None:
            parts.append(f"expected={self.expected}")
        if self.actual is not None:
            parts.append(f"actual={self.actual}")
        return " ".join(parts)


def _fail(reason: str, *, seq: Optional[int] = None,
          expected: Optional[object] = None, actual: Optional[object] = None) -> CheckpointVerification:
    return CheckpointVerification(
        ok=False,
        reason=reason,
        seq=seq,
        expected=None if expected is None else str(expected),
        actual=None if actual is None else str(actual),
    )


def verify_checkpoint(
    records_or_ledger: object,
    checkpoint: Checkpoint,
    *,
    prev: Optional[Checkpoint] = None,
) -> CheckpointVerification:
    """重算哈希链 + 根 + 覆盖区间，并与 checkpoint 逐项比对。

    检查顺序（命中即返回，`seq` 指向断裂位置）：
      1. 覆盖区间可满足：`len(records) >= seq_end`，否则 `truncated`；
      2. 区间内每条记录：`seq` 连续 → `content_hash` 重算 → `record_hash` 重算
         → `prev_hash` 链接（首条连接 `seq_start-1` 的真实哈希，或 `ZERO_HASH`）；
      3. `root` 重算比对 → `last_seq` / `last_hash` 比对（`count` 由区间长度并账）；
      4. 若给 `prev`：`prev_root == prev.root`；覆盖不允许倒退（`seq_end >= prev.seq_end`）；
         新窗口必须"包含"或"紧接"前一个窗口（`seq_start <= prev.seq_start` 或
         `seq_start == prev.seq_end`）；并且 `prev` 自身必须对同一账本成立（递归校验，
         只降一层——`prev` 的 `prev_root` 不参与本层判定）。

    账本尾部的合法 append 不会让旧 checkpoint 失败（`seq_end` 是冻结的半开上界）。
    """
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError(f"checkpoint must be a Checkpoint, got {type(checkpoint).__name__}")
    if prev is not None and not isinstance(prev, Checkpoint):
        raise TypeError(f"prev must be a Checkpoint, got {type(prev).__name__}")
    records = _iter_records(records_or_ledger)

    start = checkpoint.seq_start
    end = checkpoint.seq_end
    assert end is not None  # Checkpoint.__post_init__ 已强制
    if len(records) < end:
        return _fail("truncated", seq=len(records), expected=end, actual=len(records))

    window = records[start:end]
    # count：构造期已强制 count == seq_end - seq_start；这里对账实际窗口长度，
    # 防将来出现绕过 __post_init__ 的构造路径（正常 Checkpoint 上恒真）。
    if len(window) != checkpoint.count:
        return _fail("count_mismatch", seq=start, expected=checkpoint.count, actual=len(window))

    if start == 0:
        prev_hash = ZERO_HASH
    else:
        anchor = records[start - 1]
        anchor_seq = getattr(anchor, "seq", None)
        if anchor_seq != start - 1:
            return _fail("seq_mismatch", seq=start - 1, expected=start - 1, actual=anchor_seq)
        prev_hash = _hash_of(anchor)

    for offset in range(checkpoint.count):
        rec = window[offset]
        seq = start + offset
        if getattr(rec, "seq", None) != seq:
            return _fail("seq_mismatch", seq=seq, expected=seq, actual=getattr(rec, "seq", None))
        computed_content = sha256_hex(rec.content.encode("utf-8"))
        if computed_content != rec.content_hash:
            return _fail("content_hash_mismatch", seq=seq,
                         expected=computed_content, actual=rec.content_hash)
        computed_record = record_hash(rec)
        if computed_record != rec.record_hash:
            return _fail("record_hash_mismatch", seq=seq,
                         expected=computed_record, actual=rec.record_hash)
        if rec.prev_hash != prev_hash:
            return _fail("prev_hash_mismatch", seq=seq,
                         expected=prev_hash, actual=rec.prev_hash)
        prev_hash = rec.record_hash

    computed_root = digest(DOMAIN_CHECKPOINT, *[rec.record_hash for rec in window])
    if computed_root != checkpoint.root:
        return _fail("root_mismatch", seq=start, expected=checkpoint.root, actual=computed_root)

    last = window[-1] if window else None
    last_seq = last.seq if last is not None else None
    if last_seq != checkpoint.last_seq:
        return _fail("tip_seq_mismatch", seq=last_seq, expected=checkpoint.last_seq, actual=last_seq)
    last_hash = last.record_hash if last is not None else None
    if last_hash != checkpoint.last_hash:
        return _fail("tip_hash_mismatch", seq=last_seq, expected=checkpoint.last_hash, actual=last_hash)

    if prev is not None:
        if checkpoint.prev_root != prev.root:
            return _fail("prev_root_mismatch", seq=start,
                         expected=prev.root, actual=checkpoint.prev_root)
        prev_end = prev.seq_end
        assert prev_end is not None  # Checkpoint.__post_init__ 已强制
        if end < prev_end:
            return _fail("prev_coverage_reversal", seq=end,
                         expected=f">= {prev_end}", actual=end)
        if not (start <= prev.seq_start or start == prev_end):
            return _fail("prev_coverage_gap", seq=start,
                         expected=f"<= {prev.seq_start} or == {prev_end}", actual=start)
        inherited = verify_checkpoint(records, prev)
        if not inherited.ok:
            return _fail(f"prev_invalid:{inherited.reason}", seq=inherited.seq,
                         expected=inherited.expected, actual=inherited.actual)

    return CheckpointVerification(ok=True)

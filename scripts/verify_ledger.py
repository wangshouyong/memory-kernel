#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""离线复核账本导出（internal-task）：重算哈希链 + checkpoint 根，输出 PASS / FAIL。

**独立实现**：只用标准库，不 import 本仓库任何模块。外部方不需要信任本系统，
按 `docs/ANCHOR-VERIFY.md` §2 手算的哈希与这里逐字节一致。

用法：:

    python scripts/verify_ledger.py --ledger export.jsonl --root <64-hex>
    python scripts/verify_ledger.py --ledger export.json --checkpoint cp.json
    python scripts/verify_ledger.py --ledger export.json --checkpoint cp2.json --prev-checkpoint cp1.json

  * `--ledger`：账本导出。JSONL（每行一条记录）/ JSON 数组 / `{"records": [...]}` / 单条记录均可。
  * `--root`：外部持有的根，按**整份导出**重算比对（导出必须恰好冻结在那一时刻）。
  * `--checkpoint`：外部持有的 checkpoint（含 `seq_start/seq_end` 半开窗口），
    允许导出比 checkpoint 更长（之后的合法 append 不影响 PASS）。
  * `--prev-checkpoint`（可选）：校验 `prev_root` 链接（上一个 checkpoint 的 root）。

能力边界：只回答「这份导出是否仍是 checkpoint 那一刻的账本（未被整体改写）」，
**不回答「谁写的」**：签名是 HMAC 对称密钥，本工具无密钥、不验签；无外部
checkpoint 时，拥有写权限者可重算整条链，本工具无法发现。A2（双签名/外锚/吊销）
按 D-PB-1 后置。详见 `docs/ANCHOR-VERIFY.md`。

退出码：0 = PASS；1 = FAIL（含输入不可解析）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

DOMAIN_PAYLOAD = b"MEM/PAYLOAD/v1"
DOMAIN_RECORD = b"MEM/RECORD/v1"
DOMAIN_CHECKPOINT = b"MEM/CHECKPOINT/v1"
CHECKPOINT_VERSION = 1
ZERO_HASH = "0" * 64
HEX_DIGITS = frozenset("0123456789abcdef")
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
REQUIRED_RECORD_FIELDS = (
    "seq",
    "id",
    "content",
    "content_hash",
    "char_span",
    "source_id",
    "episode_id",
    "turn_index",
    "speaker",
    "modality",
    "record_hash",
    "prev_hash",
)


class LedgerFormatError(Exception):
    """输入不可解析 / 不满足格式契约（一律 FAIL，不猜）。"""


# --------------------------------------------------------------------------- #
# 字节级原语（与 memory_kernel/canon.py 同一算法，独立重写）
# --------------------------------------------------------------------------- #
def frame(*parts: bytes | str) -> bytes:
    """长度前缀封装：每个 part 先 4 字节大端长度，再 UTF-8 字节。"""
    out = bytearray()
    for part in parts:
        raw = part.encode("utf-8") if isinstance(part, str) else bytes(part)
        out += struct.pack(">I", len(raw))
        out += raw
    return bytes(out)


def digest(domain: bytes, *parts: bytes | str) -> str:
    return hashlib.sha256(frame(domain, *parts)).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in HEX_DIGITS for ch in value.lower())


# --------------------------------------------------------------------------- #
# 记录 → 哈希（与 memory_kernel/ledger.py 的 payload 字段顺序、门控规则一致）
# --------------------------------------------------------------------------- #
def payload_fields(rec: dict) -> tuple[str, ...]:
    base = (
        str(rec["id"]),
        str(rec["char_span"][0]),
        str(rec["char_span"][1]),
        str(rec["content_hash"]),
        str(rec["source_id"]),
        str(rec["episode_id"]),
        str(rec["turn_index"]),
        "" if rec["speaker"] is None else str(rec["speaker"]),
        str(rec["modality"]),
        str(rec["content"]),
    )
    if _has_attribution(rec):
        base = base + (
            "" if rec.get("writer_id") is None else str(rec["writer_id"]),
            str(rec.get("key_epoch", 0)),
            "" if rec.get("writer_seq") is None else str(rec["writer_seq"]),
            "" if rec.get("submission_hash") is None else str(rec["submission_hash"]),
        )
    if _has_completeness(rec):
        base = base + (
            "true" if rec.get("is_complete") else "false",
            "" if rec.get("finish_reason") is None else str(rec["finish_reason"]),
            "" if rec.get("delivered_sha256") is None else str(rec["delivered_sha256"]),
        )
    return base


def _has_attribution(rec: dict) -> bool:
    return (
        rec.get("writer_id") is not None
        or rec.get("key_epoch", 0) != 0
        or rec.get("writer_seq") is not None
        or rec.get("submission_hash") is not None
    )


def _has_completeness(rec: dict) -> bool:
    return (
        rec.get("is_complete") is not None
        or rec.get("finish_reason") is not None
        or rec.get("delivered_sha256") is not None
    )


def payload_hash(rec: dict) -> str:
    return digest(DOMAIN_PAYLOAD, *payload_fields(rec))


def record_hash(rec: dict) -> str:
    return digest(DOMAIN_RECORD, rec["prev_hash"], str(rec["seq"]), payload_hash(rec))


def checkpoint_root(records: list[dict]) -> str:
    return digest(DOMAIN_CHECKPOINT, *[rec["record_hash"] for rec in records])


# --------------------------------------------------------------------------- #
# 输入加载（严格校验，缺字段/类型不符 = FAIL）
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _validate_record(row: object, where: str) -> dict:
    if not isinstance(row, dict):
        raise LedgerFormatError(f"{where}: not a JSON object")
    missing = [name for name in REQUIRED_RECORD_FIELDS if name not in row]
    if missing:
        raise LedgerFormatError(f"{where}: missing field(s): {', '.join(missing)}")
    seq = row["seq"]
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise LedgerFormatError(f"{where}: seq must be an int, got {type(seq).__name__}")
    span = row["char_span"]
    if (
        not isinstance(span, (list, tuple))
        or len(span) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) for x in span)
    ):
        raise LedgerFormatError(f"{where}: char_span must be [int, int], got {span!r}")
    if not isinstance(row["content"], str):
        raise LedgerFormatError(f"{where}: content must be a string")
    for name in ("content_hash", "record_hash", "prev_hash"):
        if not is_hex64(row[name]):
            raise LedgerFormatError(f"{where}: {name} must be a 64-char hex digest, got {row[name]!r}")
    if not isinstance(row["speaker"], (str, type(None))):
        raise LedgerFormatError(f"{where}: speaker must be a string or null")
    return row


def _records_from(rows: object, where: str) -> list[dict]:
    if not isinstance(rows, list):
        raise LedgerFormatError(f"{where}: expected a JSON array of records")
    return [_validate_record(row, f"{where}[{index}]") for index, row in enumerate(rows)]


def load_ledger(path: str) -> list[dict]:
    text = _read_text(path)
    stripped = text.lstrip()
    if not stripped:
        return []
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    if obj is not None:
        if isinstance(obj, list):
            return _records_from(obj, "ledger")
        if isinstance(obj, dict):
            if isinstance(obj.get("records"), list):
                return _records_from(obj["records"], "ledger.records")
            if "record_hash" in obj:
                return [_validate_record(obj, "ledger[0]")]
            raise LedgerFormatError(
                "ledger: JSON object is neither a record nor {\"records\": [...]}"
            )
        raise LedgerFormatError(f"ledger: unsupported JSON top-level {type(obj).__name__}")
    rows: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerFormatError(f"ledger line {lineno}: invalid JSON ({exc.msg})") from exc
        rows.append(_validate_record(row, f"ledger line {lineno}"))
    return rows


def load_checkpoint(path: str) -> dict:
    try:
        obj = json.loads(_read_text(path))
    except json.JSONDecodeError as exc:
        raise LedgerFormatError(f"checkpoint: invalid JSON ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise LedgerFormatError("checkpoint: not a JSON object")
    unknown = sorted(set(obj) - set(CHECKPOINT_FIELDS))
    if unknown:
        raise LedgerFormatError(f"checkpoint: unknown field(s): {', '.join(unknown)}")
    missing = sorted(set(CHECKPOINT_FIELDS) - set(obj))
    if missing:
        raise LedgerFormatError(f"checkpoint: missing field(s): {', '.join(missing)}")
    if isinstance(obj["version"], bool) or obj["version"] != CHECKPOINT_VERSION:
        raise LedgerFormatError(
            f"checkpoint: unsupported version {obj['version']!r} (expect {CHECKPOINT_VERSION})"
        )
    for name in ("count", "seq_start", "seq_end"):
        value = obj[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise LedgerFormatError(f"checkpoint: {name} must be a non-negative int, got {value!r}")
    if obj["seq_end"] < obj["seq_start"]:
        raise LedgerFormatError("checkpoint: seq_end must be >= seq_start")
    if obj["seq_end"] - obj["seq_start"] != obj["count"]:
        raise LedgerFormatError(
            f"checkpoint: count ({obj['count']}) must equal seq_end - seq_start "
            f"({obj['seq_end'] - obj['seq_start']})"
        )
    if not is_hex64(obj["root"]):
        raise LedgerFormatError(f"checkpoint: root must be a 64-char hex digest, got {obj['root']!r}")
    obj["root"] = obj["root"].lower()
    if obj["prev_root"] is not None:
        if not is_hex64(obj["prev_root"]):
            raise LedgerFormatError(
                f"checkpoint: prev_root must be a 64-char hex digest or null, got {obj['prev_root']!r}"
            )
        obj["prev_root"] = obj["prev_root"].lower()
    if obj["count"] == 0:
        if obj["last_seq"] is not None or obj["last_hash"] is not None:
            raise LedgerFormatError("checkpoint: empty checkpoint must have null last_seq/last_hash")
    else:
        if isinstance(obj["last_seq"], bool) or not isinstance(obj["last_seq"], int):
            raise LedgerFormatError(
                f"checkpoint: last_seq must be an int, got {obj['last_seq']!r}"
            )
        if obj["last_seq"] != obj["seq_end"] - 1:
            raise LedgerFormatError(
                f"checkpoint: last_seq ({obj['last_seq']!r}) must equal seq_end - 1 ({obj['seq_end'] - 1})"
            )
        if not is_hex64(obj["last_hash"]):
            raise LedgerFormatError(
                f"checkpoint: last_hash must be a 64-char hex digest, got {obj['last_hash']!r}"
            )
        obj["last_hash"] = obj["last_hash"].lower()
    return obj


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def verify_chain(records: list[dict]) -> tuple[bool, tuple | None]:
    """重算整份导出的哈希链。返回 (ok, failure=(reason, seq, expected, actual))。"""
    prev = ZERO_HASH
    for index, rec in enumerate(records):
        seq = rec["seq"]
        if seq != index:
            return False, ("seq_mismatch", index, index, seq)
        computed_content = sha256_hex(rec["content"].encode("utf-8"))
        if computed_content != rec["content_hash"]:
            return False, ("content_hash_mismatch", seq, computed_content, rec["content_hash"])
        computed_record = record_hash(rec)
        if computed_record != rec["record_hash"]:
            return False, ("record_hash_mismatch", seq, computed_record, rec["record_hash"])
        if rec["prev_hash"] != prev:
            return False, ("prev_hash_mismatch", seq, prev, rec["prev_hash"])
        prev = rec["record_hash"]
    return True, None


def _fail_chain(name: str, failure: tuple) -> int:
    reason, seq, expected, actual = failure
    print(f"FAIL chain: ledger={name} {reason} seq={seq} expected={expected} actual={actual}")
    return 1


def verify_with_root(records: list[dict], name: str, expected_root: str) -> int:
    expected = expected_root.strip().lower()
    if not is_hex64(expected):
        print(f"FAIL input: --root must be a 64-char hex sha256 digest, got {expected_root!r}")
        return 1
    ok, failure = verify_chain(records)
    if not ok:
        return _fail_chain(name, failure)
    actual = checkpoint_root(records)
    if actual != expected:
        print(
            f"FAIL root mismatch: ledger={name} records={len(records)} "
            f"expected={expected} actual={actual}"
        )
        return 1
    last_seq = records[-1]["seq"] if records else None
    print(f"PASS chain: ledger={name} records={len(records)} last_seq={last_seq}")
    print(f"PASS root: records={len(records)} root={actual}")
    return 0


def _window_failure(records: list[dict], cp: dict, name: str, label: str) -> str | None:
    """校验一个 checkpoint 窗口；返回 FAIL 行（不含前缀）或 None。"""
    start = cp["seq_start"]
    end = cp["seq_end"]
    if len(records) < end:
        return (
            f"{label} truncated: ledger={name} seq={len(records)} "
            f"expected>={end} actual={len(records)}"
        )
    window = records[start:end]
    if len(window) != cp["count"]:
        return (
            f"{label} count mismatch: ledger={name} seq={start} "
            f"expected={cp['count']} actual={len(window)}"
        )
    actual_root = checkpoint_root(window)
    if actual_root != cp["root"]:
        return (
            f"{label} root mismatch: ledger={name} window=[{start},{end}) "
            f"expected={cp['root']} actual={actual_root}"
        )
    last_seq = window[-1]["seq"] if window else None
    last_hash = window[-1]["record_hash"] if window else None
    if last_seq != cp["last_seq"]:
        return (
            f"{label} tip seq mismatch: ledger={name} seq={last_seq} "
            f"expected={cp['last_seq']} actual={last_seq}"
        )
    if last_hash != cp["last_hash"]:
        return (
            f"{label} tip hash mismatch: ledger={name} seq={last_seq} "
            f"expected={cp['last_hash']} actual={last_hash}"
        )
    return None


def verify_with_checkpoint(
    records: list[dict],
    name: str,
    checkpoint: dict,
    prev: dict | None = None,
) -> int:
    ok, failure = verify_chain(records)
    if not ok:
        return _fail_chain(name, failure)

    start = checkpoint["seq_start"]
    end = checkpoint["seq_end"]
    if prev is not None:
        if checkpoint["prev_root"] != prev["root"]:
            print(
                f"FAIL prev_root mismatch: ledger={name} seq={start} "
                f"expected={prev['root']} actual={checkpoint['prev_root']}"
            )
            return 1
        if end < prev["seq_end"]:
            print(
                f"FAIL prev coverage reversal: ledger={name} seq={end} "
                f"expected=>={prev['seq_end']} actual={end}"
            )
            return 1
        if not (start <= prev["seq_start"] or start == prev["seq_end"]):
            print(
                f"FAIL prev coverage gap: ledger={name} seq={start} "
                f"expected=<={prev['seq_start']} or =={prev['seq_end']} actual={start}"
            )
            return 1
        failure = _window_failure(records, prev, name, "prev checkpoint")
        if failure is not None:
            print(f"FAIL {failure}")
            return 1

    failure = _window_failure(records, checkpoint, name, "checkpoint")
    if failure is not None:
        print(f"FAIL {failure}")
        return 1

    actual_root = checkpoint_root(records[start:end])
    prev_root = checkpoint["prev_root"] if checkpoint["prev_root"] is not None else "null"
    print(f"PASS chain: ledger={name} records={len(records)} last_seq={records[-1]['seq'] if records else None}")
    print(
        f"PASS checkpoint: window=[{start},{end}) count={checkpoint['count']} "
        f"last_seq={checkpoint['last_seq']} root={actual_root} prev_root={prev_root}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="离线复核账本导出（哈希链 + checkpoint 根），输出 PASS/FAIL，退出码 0/1。",
    )
    parser.add_argument("--ledger", required=True, help="账本导出：JSONL / JSON 数组 / {records:[...]}")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--root", help="外部持有的根（按整份导出重算比对）")
    group.add_argument("--checkpoint", help="外部持有的 checkpoint JSON 文件")
    parser.add_argument("--prev-checkpoint", help="可选：上一个 checkpoint JSON，用于校验 prev_root 链接")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    name = os.path.basename(args.ledger)
    try:
        records = load_ledger(args.ledger)
    except OSError as exc:
        print(f"FAIL input: ledger={name} unreadable ({exc.strerror or exc})")
        return 1
    except LedgerFormatError as exc:
        print(f"FAIL input: ledger={name} {exc}")
        return 1

    if args.root is not None:
        if args.prev_checkpoint is not None:
            print("FAIL input: --prev-checkpoint requires --checkpoint")
            return 1
        return verify_with_root(records, name, args.root)

    try:
        checkpoint = load_checkpoint(args.checkpoint)
        prev = load_checkpoint(args.prev_checkpoint) if args.prev_checkpoint else None
    except OSError as exc:
        print(f"FAIL input: checkpoint unreadable ({exc.strerror or exc})")
        return 1
    except LedgerFormatError as exc:
        print(f"FAIL input: {exc}")
        return 1
    return verify_with_checkpoint(records, name, checkpoint, prev)


if __name__ == "__main__":
    sys.exit(main())

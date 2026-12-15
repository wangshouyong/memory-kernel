# SPDX-License-Identifier: Apache-2.0
"""T0 不可逆的编码决策：规范化、长度前缀封装、域分隔标签。

这三样在 SPEC 里被列为"写第一条记录前必须定死"，因为事后修改会让历史签名全部失效。
本模块就是那份决策的可执行形式。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
import unicodedata

NORMALIZATION = "NFC"

# 域分隔标签：每个签名/哈希用途一个，防止跨协议重放与签名混淆（§2.5 技术细节）
DOMAIN_PAYLOAD = b"MEM/PAYLOAD/v1"
DOMAIN_RECORD = b"MEM/RECORD/v1"
DOMAIN_SIG = b"MEM/SIGNATURE/v1"
# 修复链 P5（SPEC §5「义务不替换」，internal-task）：义务集签名。新增常量不影响任何既有签名。
DOMAIN_OBLIGATION_SET = b"MEM/OBLIGATION-SET/v1"
# internal-task：账本 checkpoint 根（tamper-evident 外锚替代，见 docs/ANCHOR-VERIFY.md）。
DOMAIN_CHECKPOINT = b"MEM/CHECKPOINT/v1"
# 发射锁定快照（SPEC §3.3「锁定时刻」，internal-task；契约 `docs/EMISSION-CONTRACT.md` §3.3）：
# verdicts / coverage / snapshot 三个哈希各用一个域，完整性事件另起一个——跨用途复用域会让
# "把 coverage 摘要冒充 verdicts 摘要"这类重放无法检出。新增常量不影响任何既有签名。
DOMAIN_SNAPSHOT_VERDICTS = b"MEM/EMISSION-SNAPSHOT/VERDICTS/v1"
DOMAIN_SNAPSHOT_COVERAGE = b"MEM/EMISSION-SNAPSHOT/COVERAGE/v1"
DOMAIN_EMISSION_SNAPSHOT = b"MEM/EMISSION-SNAPSHOT/v1"
DOMAIN_INTEGRITY_EVENT = b"MEM/INTEGRITY-EVENT/v1"
# SPEC §4.3 负证据（internal-task）：query 与候选集各用一个域（禁跨用途复用；值不得改，
# 已产生的 `query_digest` / `candidate_digest` 由它们决定）。
DOMAIN_QUERY = b"MEM/NEGATIVE-EVIDENCE/QUERY/v1"
DOMAIN_CANDIDATES = b"MEM/NEGATIVE-EVIDENCE/CANDIDATES/v1"


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"content must be str, got {type(text)!r}")
    return unicodedata.normalize(NORMALIZATION, text)


def frame(*parts: bytes | str) -> bytes:
    """长度前缀封装：禁止 a|b|c 字符串拼接（分隔符注入）。"""
    out = bytearray()
    for part in parts:
        b = part.encode("utf-8") if isinstance(part, str) else bytes(part)
        out += struct.pack(">I", len(b))
        out += b
    return bytes(out)


def digest(domain: bytes, *parts: bytes | str) -> str:
    return hashlib.sha256(frame(domain, *parts)).hexdigest()


def canonical_json(obj) -> str:
    """规范 JSON（键排序、无空白、非 ASCII 原样）——哈希/内容寻址的唯一序列化口径。

    修复重放、槽契约与槽存储共用此编码。键排序使结果与 dict 插入顺序无关，
    同一输入产生同一字节串和哈希（契约 §3.3.3）。
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sign(key: bytes, domain: bytes, *parts: bytes | str) -> str:
    return hmac.new(key, frame(domain, *parts), hashlib.sha256).hexdigest()


def verify_sign(key: bytes, signature: str, domain: bytes, *parts: bytes | str) -> bool:
    return hmac.compare_digest(sign(key, domain, *parts), signature)


def find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    spans, start = [], 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            return spans
        spans.append(idx)
        start = idx + 1

# SPDX-License-Identifier: Apache-2.0
"""Plan Z 代理层 v0：slot store 的落盘加密与 crypto-shredding。

设计边界（用户裁决 D-PZ-13/14）
────────────────────────────────────────────────────────────────────────────
* 本模块属于 **`planz_slotstore/` 代理层**，不在 `memory_kernel/` 里；core 不得 import 它。
* slot 落盘字段（槽内容、被否决的提案）必须**加密**；`forget()` / TTL sweep 通过
  **丢弃每个槽的 DEK** 实现 crypto-shredding——manifest/tombstone 与 hash 链保留，
  但载荷不可再解密，即"不留可读残留"。

密码学口径（如实标注，不许冒充）
────────────────────────────────────────────────────────────────────────────
1. 首选 **AES-256-GCM**（`cryptography` 包）。安装命令见 `docs/PLANZ-SLOTSTORE.md`。
2. 若环境里没有 `cryptography`，自动降级为 **stdlib HMAC-SHA256 构造**
   （HMAC 计数器模式 keystream + HMAC 认证标签）。该构造**不是 AES-GCM、不是标准 AEAD**，
   只用于"离线测试/无依赖演示"，每一条密文都标注 `alg="hmac-sha256-ctr-v1"`，
   触发 `NonStandardCryptoWarning`，并在 store 的 `crypto_info()` 里显式暴露。
   生产必须使用 AES-GCM 后端（`PLANZ_CRYPTO_BACKEND=aes-256-gcm` 可强制要求，缺失即失败）。
3. 密钥只从环境变量 `PLANZ_SLOT_KEY`（或显式注入）读取，**代码里没有任何默认密钥**；
   缺失即 fail-closed（`MissingKeyError`），不生成、不猜测。

密文封装格式（两种后端一致）
────────────────────────────────────────────────────────────────────────────
``{"alg": str, "nonce": b64, "ct": b64, "kid": str}``
其中 `ct` 含认证标签；`kid` 是主密钥指纹（用于"密钥不匹配"的显式报错，
不当成秘密——它不可逆出密钥）。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import struct
import warnings
from typing import Callable, Mapping, Optional

__all__ = [
    "AES_GCM_ALG",
    "HMAC_CTR_ALG",
    "CRYPTO_BACKENDS",
    "CryptoError",
    "MissingKeyError",
    "NonStandardCryptoWarning",
    "SealedBlob",
    "backend_available",
    "configured_backend",
    "cryptography_available",
    "decrypt",
    "encrypt",
    "key_fingerprint",
    "load_master_key",
    "master_key_from_text",
    "resolve_backend",
]

#: 首选后端：真 AES-256-GCM（`cryptography`）
AES_GCM_ALG = "aes-256-gcm"
#: 降级后端：stdlib HMAC 构造（**非标准**，不是 AES）
HMAC_CTR_ALG = "hmac-sha256-ctr-v1"

#: 封闭集合：只允许这两个标签；未知标签一律拒绝解密
CRYPTO_BACKENDS: tuple[str, ...] = (AES_GCM_ALG, HMAC_CTR_ALG)

#: 只有这一个后端是标准 AEAD；其余必须在 UI/日志/文档里标成"非标准"
STANDARD_BACKENDS = frozenset({AES_GCM_ALG})

#: 强制后端选择（缺失 = 自动：有 cryptography 用 AES，否则降级）
ENV_BACKEND = "PLANZ_CRYPTO_BACKEND"
#: 主密钥（hex / base64 / 原始 UTF-8，长度 >= 16 字节）
ENV_SLOT_KEY = "PLANZ_SLOT_KEY"

_DOMAIN_ENC = b"MEM/SLOTSTORE/ENC/v1"
_DOMAIN_MAC = b"MEM/SLOTSTORE/MAC/v1"
_DOMAIN_KID = b"MEM/SLOTSTORE/KEY-ID/v1"
_DOMAIN_FALLBACK_ENC = b"MEM/SLOTSTORE/HMAC-CTR/ENC/v1"
_DOMAIN_FALLBACK_MAC = b"MEM/SLOTSTORE/HMAC-CTR/MAC/v1"
_DOMAIN_FALLBACK_TAG = b"MEM/SLOTSTORE/HMAC-CTR/TAG/v1"


def _try_import_aesgcm():
    try:  # pragma: no cover - 取决于运行环境
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM
    except Exception:  # ImportError 或二进制损坏都按"不可用"处理
        return None


_AESGCM = _try_import_aesgcm()


class CryptoError(Exception):
    """加解密失败的基类（显式失败，不静默返回明文/空值）。"""


class MissingKeyError(CryptoError):
    """没有主密钥（fail-closed，绝不使用内置默认密钥）。"""


class NonStandardCryptoWarning(UserWarning):
    """降级到非标准 HMAC 构造时发出的警告。"""


class SealedBlob:
    """一条密文记录（不可变）。`to_dict` / `from_dict` 都是纯函数。"""

    __slots__ = ("alg", "nonce", "ct", "kid")

    def __init__(self, alg: str, nonce: str, ct: str, kid: str) -> None:
        if alg not in CRYPTO_BACKENDS:
            raise CryptoError(f"unknown cipher {alg!r}; expected one of {CRYPTO_BACKENDS}")
        for name, value in (("nonce", nonce), ("ct", ct), ("kid", kid)):
            if not isinstance(value, str) or not value:
                raise CryptoError(f"sealed blob field {name!r} must be a non-empty str")
        self.alg = alg
        self.nonce = nonce
        self.ct = ct
        self.kid = kid

    @property
    def is_standard(self) -> bool:
        return self.alg in STANDARD_BACKENDS

    def to_dict(self) -> dict:
        return {"alg": self.alg, "nonce": self.nonce, "ct": self.ct, "kid": self.kid}

    @classmethod
    def from_dict(cls, obj: Mapping) -> "SealedBlob":
        if not isinstance(obj, Mapping):
            raise CryptoError(f"SealedBlob.from_dict expects a mapping, got {type(obj).__name__}")
        try:
            return cls(
                alg=str(obj["alg"]),
                nonce=str(obj["nonce"]),
                ct=str(obj["ct"]),
                kid=str(obj["kid"]),
            )
        except KeyError as exc:
            raise CryptoError(f"sealed blob missing field {exc}") from exc

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SealedBlob) and self.to_dict() == other.to_dict()

    def __repr__(self) -> str:  # pragma: no cover - 便于调试
        return f"SealedBlob(alg={self.alg!r}, kid={self.kid!r}, ct_len={len(self.ct)})"


def cryptography_available() -> bool:
    """是否可用真 AES-GCM 后端。"""
    return _AESGCM is not None


def backend_available(backend: str) -> bool:
    if backend == AES_GCM_ALG:
        return cryptography_available()
    if backend == HMAC_CTR_ALG:
        return True
    raise CryptoError(f"unknown cipher {backend!r}; expected one of {CRYPTO_BACKENDS}")


def configured_backend(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """返回 env 显式要求的后端（可能不存在）；未设置返回 None。"""
    source = os.environ if env is None else env
    raw = (source.get(ENV_BACKEND) or "").strip()
    if not raw:
        return None
    if raw not in CRYPTO_BACKENDS:
        raise CryptoError(
            f"{ENV_BACKEND}={raw!r} is not one of {CRYPTO_BACKENDS}"
        )
    return raw


def resolve_backend(
    backend: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    warn: bool = True,
) -> str:
    """确定本次使用的后端：显式参数 > env > 自动（AES 优先，缺失降级并警告）。"""
    requested = backend if backend is not None else configured_backend(env)
    if requested is not None:
        if not backend_available(requested):
            raise CryptoError(
                f"crypto backend {requested!r} is unavailable in this environment; "
                "install 'cryptography' (pip install cryptography) or choose "
                f"{HMAC_CTR_ALG!r} explicitly"
            )
        if requested not in STANDARD_BACKENDS and warn:
            warnings.warn(
                "plan-z slot store: 使用非标准 crypto 后端 "
                f"{requested!r}（stdlib HMAC 构造，**不是 AES-GCM**）。"
                "生产环境必须使用 aes-256-gcm。",
                NonStandardCryptoWarning,
                stacklevel=2,
            )
        return requested
    if cryptography_available():
        return AES_GCM_ALG
    if warn:
        warnings.warn(
            "plan-z slot store: 'cryptography' 不可用，降级到非标准 crypto 后端 "
            f"{HMAC_CTR_ALG!r}（stdlib HMAC 构造，**不是 AES-GCM**）。"
            "生产环境必须安装 'cryptography' 并使用 aes-256-gcm。",
            NonStandardCryptoWarning,
            stacklevel=2,
        )
    return HMAC_CTR_ALG


def master_key_from_text(text: str) -> bytes:
    """把 env 里的密钥文本解析成 >=16 字节的原始密钥。

    接受：hex（32/64 字符）、base64、或长度 >= 16 的原始 UTF-8。
    任何歧义/过短都显式报错（不做"猜一个"）。
    """
    if not isinstance(text, str):
        raise MissingKeyError(f"slot key must be str, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        raise MissingKeyError(f"{ENV_SLOT_KEY} is empty")
    # hex 优先：长度偶数且全 hex
    if len(raw) >= 32 and len(raw) % 2 == 0:
        try:
            decoded = bytes.fromhex(raw)
        except ValueError:
            decoded = None
        if decoded is not None and len(decoded) >= 16:
            return decoded
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        decoded = None
    if decoded is not None and len(decoded) >= 16:
        return decoded
    encoded = raw.encode("utf-8")
    if len(encoded) >= 16:
        return encoded
    raise MissingKeyError(
        f"{ENV_SLOT_KEY} must decode to >= 16 bytes (hex/base64/raw UTF-8), got {len(encoded)} bytes"
    )


def load_master_key(
    env: Optional[Mapping[str, str]] = None,
    *,
    what: str = "slot store",
) -> bytes:
    """从 env 读取主密钥；缺失即 fail-closed，绝不生成默认密钥。"""
    source = os.environ if env is None else env
    text = source.get(ENV_SLOT_KEY)
    if not text:
        raise MissingKeyError(
            f"missing {ENV_SLOT_KEY}: {what} refuses to start without an explicit key "
            "(no built-in default key by design)"
        )
    return master_key_from_text(text)


def key_fingerprint(master_key: bytes) -> str:
    """主密钥指纹（不可逆；用于检测"换了密钥"而不是当成秘密）。"""
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) < 16:
        raise MissingKeyError("master key must be bytes with length >= 16")
    return hmac.new(bytes(master_key), _DOMAIN_KID, hashlib.sha256).hexdigest()[:16]


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str, *, what: str) -> bytes:
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise CryptoError(f"{what}: invalid base64 payload") from exc


def _default_rng(n: int) -> bytes:
    return os.urandom(n)


def _aad_bytes(aad: bytes | str) -> bytes:
    if isinstance(aad, str):
        return aad.encode("utf-8")
    return bytes(aad)


# --------------------------------------------------------------------------- #
# 后端 1：真 AES-256-GCM
# --------------------------------------------------------------------------- #
def _aes_encrypt(key: bytes, plaintext: bytes, *, aad: bytes, rng: Callable[[int], bytes]) -> tuple[bytes, bytes]:
    if _AESGCM is None:  # pragma: no cover - resolve_backend 已保证
        raise CryptoError("aes-256-gcm backend unavailable")
    nonce = rng(12)
    if not isinstance(nonce, bytes) or len(nonce) != 12:
        raise CryptoError("rng must return 12 bytes for aes-256-gcm nonce")
    return nonce, _AESGCM(key).encrypt(nonce, plaintext, aad)


def _aes_decrypt(key: bytes, nonce: bytes, ct: bytes, *, aad: bytes) -> bytes:
    if _AESGCM is None:  # pragma: no cover
        raise CryptoError("aes-256-gcm backend unavailable")
    try:
        return _AESGCM(key).decrypt(nonce, ct, aad)
    except Exception as exc:  # cryptography 的 InvalidTag 等
        raise CryptoError("aes-256-gcm authentication failed (wrong key or tampered payload)") from exc


# --------------------------------------------------------------------------- #
# 后端 2：stdlib HMAC 构造（非标准；明确标注，绝不冒充 AES-GCM）
# --------------------------------------------------------------------------- #
def _hmac_ctr_crypt(key: bytes, nonce: bytes, data: bytes) -> bytes:
    enc_key = hmac.new(key, _DOMAIN_FALLBACK_ENC + nonce, hashlib.sha256).digest()
    out = bytearray(len(data))
    counter = 0
    offset = 0
    while offset < len(data):
        block = hmac.new(enc_key, struct.pack(">I", counter), hashlib.sha256).digest()
        chunk = data[offset:offset + len(block)]
        for idx, byte in enumerate(chunk):
            out[offset + idx] = byte ^ block[idx]
        offset += len(chunk)
        counter += 1
    return bytes(out)


def _hmac_tag(key: bytes, nonce: bytes, aad: bytes, ct: bytes) -> bytes:
    mac_key = hmac.new(key, _DOMAIN_FALLBACK_MAC + nonce, hashlib.sha256).digest()
    return hmac.new(mac_key, _DOMAIN_FALLBACK_TAG + aad + nonce + ct, hashlib.sha256).digest()


def _hmac_encrypt(key: bytes, plaintext: bytes, *, aad: bytes, rng: Callable[[int], bytes]) -> tuple[bytes, bytes]:
    nonce = rng(16)
    if not isinstance(nonce, bytes) or len(nonce) != 16:
        raise CryptoError("rng must return 16 bytes for hmac-sha256-ctr-v1 nonce")
    ct = _hmac_ctr_crypt(key, nonce, plaintext)
    return nonce, ct + _hmac_tag(key, nonce, aad, ct)


def _hmac_decrypt(key: bytes, nonce: bytes, ct_and_tag: bytes, *, aad: bytes) -> bytes:
    if len(nonce) != 16 or len(ct_and_tag) < 32:
        raise CryptoError("hmac-sha256-ctr-v1 payload is malformed")
    ct, tag = ct_and_tag[:-32], ct_and_tag[-32:]
    expected = _hmac_tag(key, nonce, aad, ct)
    if not hmac.compare_digest(expected, tag):
        raise CryptoError("hmac-sha256-ctr-v1 authentication failed (wrong key or tampered payload)")
    return _hmac_ctr_crypt(key, nonce, ct)


# --------------------------------------------------------------------------- #
# 公共 API
# --------------------------------------------------------------------------- #
def encrypt(
    master_key: bytes,
    plaintext: bytes,
    *,
    aad: bytes | str = b"",
    backend: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    rng: Optional[Callable[[int], bytes]] = None,
    warn: bool = True,
) -> SealedBlob:
    """加密一段字节，返回带后端的 `SealedBlob`（`alg` 字段如实标注）。"""
    if not isinstance(plaintext, (bytes, bytearray)):
        raise TypeError(f"plaintext must be bytes, got {type(plaintext).__name__}")
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) < 16:
        raise MissingKeyError("master key must be bytes with length >= 16")
    chosen = resolve_backend(backend, env=env, warn=warn)
    aad_b = _aad_bytes(aad)
    generator = rng or _default_rng
    if chosen == AES_GCM_ALG:
        nonce, ct = _aes_encrypt(bytes(master_key), bytes(plaintext), aad=aad_b, rng=generator)
    else:  # HMAC_CTR_ALG
        nonce, ct = _hmac_encrypt(bytes(master_key), bytes(plaintext), aad=aad_b, rng=generator)
    return SealedBlob(
        alg=chosen,
        nonce=_b64e(nonce),
        ct=_b64e(ct),
        kid=key_fingerprint(bytes(master_key)),
    )


def decrypt(
    master_key: bytes,
    sealed: SealedBlob | Mapping,
    *,
    aad: bytes | str = b"",
) -> bytes:
    """解密；密钥不匹配/被篡改/后端不可用 → `CryptoError`（显式失败）。"""
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) < 16:
        raise MissingKeyError("master key must be bytes with length >= 16")
    blob = sealed if isinstance(sealed, SealedBlob) else SealedBlob.from_dict(sealed)
    if blob.kid != key_fingerprint(bytes(master_key)):
        raise CryptoError(
            "key mismatch: ciphertext was sealed with a different master key "
            f"(blob kid={blob.kid!r})"
        )
    if not backend_available(blob.alg):
        raise CryptoError(
            f"cipher {blob.alg!r} is unavailable in this environment; cannot decrypt"
        )
    aad_b = _aad_bytes(aad)
    nonce = _b64d(blob.nonce, what="nonce")
    ct = _b64d(blob.ct, what="ct")
    if blob.alg == AES_GCM_ALG:
        return _aes_decrypt(bytes(master_key), nonce, ct, aad=aad_b)
    return _hmac_decrypt(bytes(master_key), nonce, ct, aad=aad_b)


def crypto_info(backend: Optional[str] = None, *, env: Optional[Mapping[str, str]] = None) -> dict:
    """给文档/诊断用的后端信息（含"是否标准 AEAD"的如实标注）。"""
    chosen = resolve_backend(backend, env=env, warn=False)
    return {
        "backend": chosen,
        "standard_aead": chosen in STANDARD_BACKENDS,
        "cryptography_available": cryptography_available(),
        "non_standard_warning": (
            None
            if chosen in STANDARD_BACKENDS
            else "stdlib HMAC-SHA256 construction (NOT AES-GCM); demo/test only"
        ),
    }

# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""动态 IDF（防静态陷阱）—— internal-task / SPEC §13 D-IDF-1。

设计要点（与 `docs/IDF-DYNAMIC-v1.md` 对应）：

1. **增量 df**：`add()/remove()` 直接维护 `df` 与 `n_docs`；增删与全量重算**同构**（纯整数计数，
   没有浮点累加，因此不存在浮点漂移；权重仍在读取时按同一公式现算）。
2. **版本号**：`idf-<yyyymmddHHMM>-<sha8>`，sha8 = 语料（排序 df + n_docs）+ 参数
   `(stem_ok, stop_mode, zh)` 的 sha256 前 8 位；同语料同参数同 epoch → 同版本号。
3. **双缓冲原子切换**：`prebuild()` 在锁外构建新快照，`commit()` 在锁内一次性替换；
   构建期间旧快照继续服务，切换后旧快照对象仍可被已持有它的调用方使用（不会被改写）。
4. **定期全量重算入口**：`maintenance_due()` + `full_recompute()`；时钟由调用方注入
   （core 不读时钟，沿用 D-PZ-4 的"预算/时钟归调用方"原则）。
5. **历史版本不静默删除**：所有提交过的快照进 `history()`，`get(version)` 可取回。
6. **默认零变化**：本模块不被 `skeleton/enforce/pipeline` 默认路径 import；只有显式注入
   `idf_provider` 才启用（见各注入点的 `None` 默认值）。
7. **监控与告警层**（SPEC §13 D-IDF-1 第 6 条，契约见 `docs/IDF-DYNAMIC-v1.md` §7）：
   `df_drift / df_ratio_surge / latency_percentiles / evaluate_alerts` 是**纯函数**，
   不读时钟、不做 I/O、不改本类状态、不自动重建 IDF；测不到就报 unmeasured（`actual=None`），
   不把缺测量写成 0。`IdfAlert` 是 frozen 数据对象，接日志/告警通道是调用方的事。
8. **语料身份**（internal-task，契约见 `docs/IDF-DYNAMIC-v1.md` §11）：`CorpusRef`（frozen：
   `corpus_id/version/sha256`）可**可选**绑定到 `DynamicIDF` 与 `IDFSnapshot`，回答 D-IDF-1
   的"这个 IDF 由哪一版语料构建"。默认 `None` → 快照/元数据/历史输出与绑定前**逐字节一致**。
   本层只做纯校验（**不读文件、不算语料哈希、不写注册表**）；版本号里的 `sha8` 与
   `CorpusRef.sha256` **不同源**，不得互相反推或混用。

core 隔离：仅 stdlib + 包内导入（`test_core_isolation.py` 会检查）。**不 import `planz_ingest`**：
语料注册表在上层，由 `planz_ingest.corpus_registry.link_idf_snapshot()` 反向桥接（§11.6）。
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Optional

from .skeleton import IDFModel, norm_tokens

__all__ = [
    "DynamicIDF",
    "IDFSnapshot",
    "IDF_VERSION_PREFIX",
    "IDF_VERSION_RE",
    "corpus_digest",
    "is_valid_idf_version",
    "make_idf_version",
    # 语料身份（§11）
    "CorpusRef",
    "CorpusRefError",
    "CORPUS_ID_RE",
    "SHA256_HEX_RE",
    "E_CORPUS_ID",
    "E_VERSION",
    "E_SHA256",
    "corpus_ref_of",
    # 监控与告警层（§7）
    "DfView",
    "as_df_view",
    "DfTokenDrift",
    "DfDriftReport",
    "df_drift",
    "DfSurge",
    "DfSurgeReport",
    "df_ratio_surge",
    "LatencyStats",
    "latency_percentiles",
    "IdfAlert",
    "IdfThresholds",
    "DEFAULT_THRESHOLDS",
    "evaluate_alerts",
    "update_failure_alert",
    "SEVERITY_INFO",
    "SEVERITY_WARNING",
    "SEVERITY_CRITICAL",
    "ALERT_DF_UNMEASURED",
    "ALERT_DF_SURGE_UNMEASURED",
    "ALERT_DF_PARAMS_MISMATCH",
    "ALERT_DF_DRIFT",
    "ALERT_DF_DRIFT_TOKEN",
    "ALERT_DF_RATIO_SURGE",
    "ALERT_VOCAB_SHIFT",
    "ALERT_LATENCY_UNMEASURED",
    "ALERT_LATENCY_LOW_SAMPLES",
    "ALERT_LATENCY_P50",
    "ALERT_LATENCY_P95",
    "ALERT_UPDATE_FAILED",
    "REASON_NO_PREV",
    "REASON_NO_CURR",
    "REASON_NO_N_DOCS",
    "REASON_NO_SAMPLES",
]

IDF_VERSION_PREFIX = "idf-"
IDF_VERSION_RE = re.compile(r"^idf-\d{12}-[0-9a-f]{8}$")
_EPOCH_RE = re.compile(r"^\d{12}$")
_DIGEST_LEN = 8

# 语料身份的形状校验（与 planz_ingest/corpus_registry.py 的同名正则/错误码保持同值；
# tests/test_idf_corpus_link.py 断两处一致。core 不 import planz_ingest —— 只共用"规则"）。
CORPUS_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

E_CORPUS_ID = "E_CORPUS_ID"
E_VERSION = "E_VERSION"
E_SHA256 = "E_SHA256"


def _digest8(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_DIGEST_LEN]


def is_valid_idf_version(version: object) -> bool:
    return isinstance(version, str) and bool(IDF_VERSION_RE.match(version))


def make_idf_version(epoch: str, sha8: str) -> str:
    """`epoch` 必须是调用方给的 `yyyymmddHHMM`（12 位数字）；本函数不读时钟。"""
    if not isinstance(epoch, str) or not _EPOCH_RE.match(epoch):
        raise ValueError(f"epoch must be yyyyMMddHHMM (12 digits), got {epoch!r}")
    if not isinstance(sha8, str) or not re.match(r"^[0-9a-f]{8}$", sha8):
        raise ValueError(f"sha8 must be 8 lowercase hex chars, got {sha8!r}")
    return f"{IDF_VERSION_PREFIX}{epoch}-{sha8}"


def corpus_digest(token_sets: Iterable[set[str]], *, stem_ok: bool = True,
                  stop_mode: str = "v2", zh: bool = False) -> str:
    """语料 + 参数的确定性摘要（与文档顺序无关：df 按键排序后再哈希）。"""
    df: dict[str, int] = {}
    n_docs = 0
    for toks in token_sets:
        n_docs += 1
        for t in toks:
            df[t] = df.get(t, 0) + 1
    h = hashlib.sha256()
    h.update(f"idf-dynamic|{int(bool(stem_ok))}|{stop_mode}|{int(bool(zh))}|{n_docs}".encode("utf-8"))
    for token in sorted(df):
        h.update(f"|{token}:{df[token]}".encode("utf-8"))
    return h.hexdigest()


class CorpusRefError(ValueError):
    """`CorpusRef` 契约违规。`code` 与 `planz_ingest.corpus_registry.CorpusRegistryError` 同值。"""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _check_corpus_id(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRefError(E_CORPUS_ID, f"corpus_id must be a str, got {type(value).__name__}")
    if not CORPUS_ID_RE.fullmatch(value):
        raise CorpusRefError(
            E_CORPUS_ID,
            f"corpus_id must match {CORPUS_ID_RE.pattern} (lowercase, 1-64 chars), got {value!r}")
    return value


def _check_corpus_version(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CorpusRefError(E_VERSION, f"version must be an int >= 1, got {value!r}")
    return value


def _check_corpus_sha256(value: object) -> str:
    if not isinstance(value, str):
        raise CorpusRefError(E_SHA256, f"sha256 must be a str, got {type(value).__name__}")
    if not SHA256_HEX_RE.fullmatch(value):
        raise CorpusRefError(
            E_SHA256, f"sha256 must be 64 lowercase hex chars, got {value!r}")
    return value


@dataclass(frozen=True)
class CorpusRef:
    """语料身份（不可变引用）：`corpus_id@version` + 该版文件**原始字节**的 sha256。

    只存引用，**不读文件、不算哈希、不证明数据合法**（合法性口径见
    `docs/CORPUS-REGISTRY.md` §6）。校验规则与注册表的 `CorpusEntry` 同源：id 小写 1-64、
    `version >= 1`、sha256 64 位小写 hex —— 因此"注册表能登记的语料版本"才能成为 `CorpusRef`。

    不接受自由 dict：`DynamicIDF(corpus_ref=...)` / `prebuild(corpus_ref=...)` 以及
    `IDFSnapshot(corpus_ref=...)` 传 dict 一律 `TypeError`（不做字段猜测/静默转换）。
    """

    corpus_id: str
    version: int
    sha256: str

    def __post_init__(self) -> None:
        _check_corpus_id(self.corpus_id)
        _check_corpus_version(self.version)
        _check_corpus_sha256(self.sha256)

    def as_dict(self) -> dict[str, Any]:
        """只读投影（每次返回新 dict；不改写自身）。"""
        return {"corpus_id": self.corpus_id, "version": self.version, "sha256": self.sha256}


def _coerce_corpus_ref(value: Any, *, where: str) -> Optional[CorpusRef]:
    """只接受 `CorpusRef` 或 `None`；dict/str/其它类型一律 `TypeError`（不猜字段）。"""
    if value is None:
        return None
    if isinstance(value, CorpusRef):
        return value
    raise TypeError(
        f"{where}: corpus_ref must be a CorpusRef or None, got {type(value).__name__};"
        " free-form dicts are rejected"
        " (use CorpusRef(corpus_id=..., version=..., sha256=...))")


@dataclass(frozen=True)
class IDFSnapshot:
    """不可变 IDF 快照。`model` 可直接注入 `enforce(idf_model=...)` / `skeleton_check`。"""

    version: str
    model: IDFModel
    n_docs: int
    epoch: str
    sha8: str
    reason: str
    params: tuple[bool, str, bool]
    corpus_ref: Optional[CorpusRef] = None

    def __post_init__(self) -> None:
        # 只接受 CorpusRef/None：dict 或其它对象在这里就被拒（不静默转成"未绑定"）。
        if self.corpus_ref is not None and not isinstance(self.corpus_ref, CorpusRef):
            raise TypeError(
                "IDFSnapshot.corpus_ref must be a CorpusRef or None, got"
                f" {type(self.corpus_ref).__name__}")

    @property
    def vocab(self) -> int:
        return len(self.model._df)  # noqa: SLF001 - 快照自身审计用

    def meta(self) -> dict[str, Any]:
        """检索结果元数据（D-IDF-1 第 3 条：结果必须携带实际使用的版本）。

        未绑定语料（`corpus_ref is None`）时**不新增键** → 与绑定前逐字节一致；
        绑定后多一个 `corpus_ref` 子字典（`corpus_id/version/sha256`，只读投影）。
        判断"是否绑定"请用 `corpus_ref_of(snapshot)` 或 `snapshot.corpus_ref`，不要看键是否缺。
        """
        meta = {
            "idf_version": self.version,
            "idf_n_docs": self.n_docs,
            "idf_vocab": self.vocab,
            "idf_epoch": self.epoch,
        }
        if self.corpus_ref is not None:
            meta["corpus_ref"] = self.corpus_ref.as_dict()
        return meta


class DynamicIDF:
    """增量维护 + 双缓冲切换的 IDF 提供者。

    线程模型：所有可变状态（`_df/_n_docs/_active/_history`）都在 `_lock` 内；快照是
    不可变对象，读路径无锁（`snapshot()` 只在需要构建时加锁）。构建（`prebuild()`）在锁外，
    因此不会阻塞读；`commit()` 只做指针替换。

    语料身份（§11）：构造时给 `corpus_ref=` 即把本 provider 绑定到某个语料版本，之后每个
    快照都带它；也可在单次 `prebuild/rebuild/rebuild_from_ledger/load_token_sets/full_recompute`
    上用 `corpus_ref=` 覆盖（`None` = 沿用 provider 默认，语义同 `epoch=None`）。
    """

    def __init__(self, *, stem_ok: bool = True, stop_mode: str = "v2", zh: bool = False,
                 max_age_minutes: Optional[int] = None,
                 max_pending_docs: Optional[int] = None,
                 epoch_fn: Optional[Callable[[], str]] = None,
                 corpus_ref: Optional[CorpusRef] = None) -> None:
        self._stem_ok = bool(stem_ok)
        self._stop_mode = str(stop_mode)
        self._zh = bool(zh)
        self._max_age_minutes = max_age_minutes
        self._max_pending_docs = max_pending_docs
        self._epoch_fn = epoch_fn
        self._corpus_ref = _coerce_corpus_ref(corpus_ref, where="DynamicIDF(corpus_ref=...)")
        self._lock = threading.Lock()
        self._df: dict[str, int] = {}
        self._n_docs = 0
        self._revision = 0
        self._active: Optional[IDFSnapshot] = None
        self._history: dict[str, IDFSnapshot] = {}
        self._stats = {"appends": 0, "removals": 0, "swaps": 0, "pending_docs": 0,
                       "last_reason": None}
        self._last_epoch: Optional[str] = None

    # ---- 参数 ---------------------------------------------------------- #
    @property
    def params(self) -> tuple[bool, str, bool]:
        return (self._stem_ok, self._stop_mode, self._zh)

    @property
    def corpus_ref(self) -> Optional[CorpusRef]:
        """本 provider 的默认语料绑定（只读；`None` = 未绑定）。"""
        return self._corpus_ref

    def _tokens(self, text: str) -> set[str]:
        return norm_tokens(text or "", stem_ok=self._stem_ok,
                           stop_mode=self._stop_mode, zh=self._zh)

    # ---- 增量维护 ------------------------------------------------------ #
    def add(self, text: str) -> int:
        """追加一条文档：df+1 / n_docs+1。返回新 revision。"""
        toks = self._tokens(text)
        with self._lock:
            for t in toks:
                self._df[t] = self._df.get(t, 0) + 1
            self._n_docs += 1
            self._revision += 1
            self._stats["appends"] += 1
            self._stats["pending_docs"] += 1
            return self._revision

    def add_record(self, record) -> int:
        return self.add(getattr(record, "content", ""))

    def remove(self, text: str) -> int:
        """删除/遗忘一条文档：df-1 / n_docs-1；token 未出现是逻辑错误，直接报错（确定性）。"""
        toks = self._tokens(text)
        with self._lock:
            if self._n_docs <= 0:
                raise ValueError("remove() on empty DynamicIDF")
            missing = [t for t in toks if self._df.get(t, 0) <= 0]
            if missing:
                raise ValueError(f"remove() token(s) not present: {sorted(missing)[:5]}")
            for t in toks:
                self._df[t] -= 1
                if self._df[t] == 0:
                    del self._df[t]
            self._n_docs -= 1
            self._revision += 1
            self._stats["removals"] += 1
            if self._stats["pending_docs"] > 0:
                self._stats["pending_docs"] -= 1
            return self._revision

    def remove_record(self, record) -> int:
        return self.remove(getattr(record, "content", ""))

    # ---- 双缓冲：构建/提交 --------------------------------------------- #
    def _resolve_epoch(self, epoch: Optional[str]) -> str:
        if epoch is None:
            epoch = self._epoch_fn() if self._epoch_fn is not None else None
        if epoch is None:
            raise ValueError("epoch is required (caller owns the clock; no clock is read in core)")
        if not isinstance(epoch, str) or not _EPOCH_RE.match(epoch):
            raise ValueError(f"epoch must be yyyyMMddHHMM (12 digits), got {epoch!r}")
        return epoch

    def prebuild(self, *, epoch: Optional[str] = None, reason: str = "manual",
                 corpus_ref: Optional[CorpusRef] = None) -> IDFSnapshot:
        """锁外构建新快照（旧快照继续服务）。校验：快照参数必须与本实例一致。

        `corpus_ref=None`（默认）→ 沿用 provider 的绑定（未绑定即 None）；给 `CorpusRef` 则
        **本次构建**用它（不改变 provider 的默认绑定）。自由 dict/其它类型 → `TypeError`。
        """
        ep = self._resolve_epoch(epoch)
        ref = (self._corpus_ref if corpus_ref is None
               else _coerce_corpus_ref(corpus_ref, where="prebuild(corpus_ref=...)"))
        with self._lock:
            df = dict(self._df)
            n_docs = self._n_docs
        sha8 = _digest8(f"idf-dynamic|{int(self._stem_ok)}|{self._stop_mode}|"
                        f"{int(self._zh)}|{n_docs}|" +
                        "|".join(f"{t}:{df[t]}" for t in sorted(df)))
        version = make_idf_version(ep, sha8)
        model = IDFModel(version=version, n_docs=max(1, n_docs), df=df)
        return IDFSnapshot(version=version, model=model, n_docs=n_docs, epoch=ep,
                           sha8=sha8, reason=reason, params=self.params, corpus_ref=ref)

    def commit(self, snapshot: IDFSnapshot) -> IDFSnapshot:
        """锁内一次性切换（双缓冲）。旧版本进 history，不删除。"""
        if not isinstance(snapshot, IDFSnapshot):
            raise TypeError("commit() expects IDFSnapshot")
        if snapshot.params != self.params:
            raise ValueError(f"snapshot params {snapshot.params} != provider params {self.params}")
        if not is_valid_idf_version(snapshot.version):
            raise ValueError(f"invalid idf version {snapshot.version!r}")
        with self._lock:
            previous = self._active
            self._active = snapshot
            self._history[snapshot.version] = snapshot
            self._stats["swaps"] += 1
            self._stats["pending_docs"] = 0
            self._stats["last_reason"] = snapshot.reason
            self._last_epoch = snapshot.epoch
        return previous if previous is not None else snapshot

    def rebuild(self, *, epoch: Optional[str] = None, reason: str = "manual",
                corpus_ref: Optional[CorpusRef] = None) -> IDFSnapshot:
        """增量状态 → 新快照 → 原子切换。返回**当前生效**快照。"""
        snap = self.prebuild(epoch=epoch, reason=reason, corpus_ref=corpus_ref)
        self.commit(snap)
        return snap

    def rebuild_from_ledger(self, ledger, *, epoch: Optional[str] = None,
                            reason: str = "full_recompute",
                            corpus_ref: Optional[CorpusRef] = None) -> IDFSnapshot:
        """用全量账本做一次全量重算（与增量路径同构：同样按 token 集计 df）。"""
        counts: dict[str, int] = {}
        n_docs = 0
        for rec in ledger:
            toks = self._tokens(getattr(rec, "content", ""))
            n_docs += 1
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
        with self._lock:
            self._df = counts
            self._n_docs = n_docs
            self._revision += 1
            self._stats["pending_docs"] = 0
        return self.rebuild(epoch=epoch, reason=reason, corpus_ref=corpus_ref)

    def load_token_sets(self, token_sets: Iterable[set[str]], *,
                        epoch: Optional[str] = None, reason: str = "load",
                        corpus_ref: Optional[CorpusRef] = None) -> IDFSnapshot:
        """直接装载（离线/重放用）：与增量维护后的状态必须逐位一致。"""
        counts: dict[str, int] = {}
        n_docs = 0
        for toks in token_sets:
            n_docs += 1
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
        with self._lock:
            self._df = counts
            self._n_docs = n_docs
            self._revision += 1
        return self.rebuild(epoch=epoch, reason=reason, corpus_ref=corpus_ref)

    # ---- 读路径 -------------------------------------------------------- #
    def snapshot(self, *, epoch: Optional[str] = None) -> IDFSnapshot:
        """返回当前生效快照；尚未构建时按当前增量状态构建一次（仅首建）。"""
        with self._lock:
            active = self._active
        if active is not None:
            return active
        return self.rebuild(epoch=epoch, reason="initial")

    @property
    def active_version(self) -> Optional[str]:
        with self._lock:
            return self._active.version if self._active is not None else None

    def meta(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
        return active.meta() if active is not None else {"idf_version": None,
                                                         "idf_n_docs": 0, "idf_vocab": 0}

    def history(self) -> tuple[dict[str, Any], ...]:
        """已提交版本（只追加，不删除）——审计可回答"历史结果当时用的哪个版本"。

        与 `meta()` 同口径：未绑定语料时不新增 `corpus_ref` 键（默认输出逐字节不变）；
        绑定后每条历史带 `corpus_ref` 子字典（每个历史版本记的是**它自己**构建时的绑定，
        不会被后续切换改写）。
        """
        with self._lock:
            items = list(self._history.values())
        out = []
        for s in items:
            row = {"version": s.version, "epoch": s.epoch, "sha8": s.sha8,
                   "n_docs": s.n_docs, "vocab": s.vocab, "reason": s.reason}
            if s.corpus_ref is not None:
                row["corpus_ref"] = s.corpus_ref.as_dict()
            out.append(row)
        return tuple(out)

    def get(self, version: str) -> IDFSnapshot:
        with self._lock:
            snap = self._history.get(version)
        if snap is None:
            raise KeyError(f"unknown idf version {version!r}")
        return snap

    # ---- 定期全量重算 / 监控 ------------------------------------------- #
    def maintenance_due(self, *, now_epoch: str) -> bool:
        """低峰期触发全量重算：按版本年龄或未合并的增量文档数判定（时钟由调用方给）。"""
        ep = self._resolve_epoch(now_epoch)
        with self._lock:
            active = self._active
            pending = self._stats["pending_docs"]
            last = self._last_epoch
        if active is None:
            return True
        if self._max_pending_docs is not None and pending >= self._max_pending_docs:
            return True
        if self._max_age_minutes is not None and last is not None:
            if _epoch_minutes(ep) - _epoch_minutes(last) >= self._max_age_minutes:
                return True
        return False

    def full_recompute(self, ledger, *, now_epoch: str,
                       reason: str = "scheduled",
                       corpus_ref: Optional[CorpusRef] = None) -> IDFSnapshot:
        """定期全量重算入口（低峰期调用；调用方保证不阻塞查询）。"""
        return self.rebuild_from_ledger(ledger, epoch=now_epoch, reason=reason,
                                        corpus_ref=corpus_ref)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active = self._active
            snap = dict(self._stats)
            snap.update({
                "n_docs_incremental": self._n_docs,
                "vocab_incremental": len(self._df),
                "revision": self._revision,
                "versions": len(self._history),
                "active_version": active.version if active else None,
                "active_epoch": self._last_epoch,
                "active_n_docs": active.n_docs if active else 0,
            })
        return snap


def corpus_ref_of(snapshot: Any) -> Optional[CorpusRef]:
    """只读取得快照绑定的语料引用（纯函数）；未绑定返回 `None`。

    只认 `IDFSnapshot` / `CorpusRef` / `None`（`TypeError` 拒绝其它类型，**不接受 dict**），
    且**从不**从 `version` 字符串里"反推"语料：`sha8` 与语料文件 sha256 不同源（§11.4）。
    """
    if snapshot is None:
        return None
    if isinstance(snapshot, CorpusRef):
        return snapshot
    if not isinstance(snapshot, IDFSnapshot):
        raise TypeError("corpus_ref_of() accepts IDFSnapshot/CorpusRef/None, "
                        f"got {type(snapshot).__name__}")
    return snapshot.corpus_ref


def _epoch_minutes(epoch: str) -> int:
    """`yyyymmddHHMM` -> 绝对分钟数（仅用于年龄比较；不读时钟）。"""
    y, mo, d, h, mi = (int(epoch[0:4]), int(epoch[4:6]), int(epoch[6:8]),
                       int(epoch[8:10]), int(epoch[10:12]))
    return ((y * 32 + mo) * 32 + d) * 24 * 60 + h * 60 + mi


# ========================================================================== #
# 监控与告警层（SPEC §13 D-IDF-1 第 6 条；契约 docs/IDF-DYNAMIC-v1.md §7）
#
# 纯函数：不读时钟、不做 I/O、不写日志、不改 DynamicIDF 状态、不触发重建。
# 本层只回答"测到了什么 / 没测到什么"；接通道与决定是否重算是调用方的事（§7.8）。
# 测不到时 measured=False + reason，actual 恒为 None —— 绝不把缺测量写成 0。
# ========================================================================== #

SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"
_SEVERITY_RANK = {SEVERITY_INFO: 0, SEVERITY_WARNING: 1, SEVERITY_CRITICAL: 2}

ALERT_DF_UNMEASURED = "df_unmeasured"
ALERT_DF_SURGE_UNMEASURED = "df_ratio_surge_unmeasured"
ALERT_DF_PARAMS_MISMATCH = "df_params_mismatch"
ALERT_DF_DRIFT = "df_drift"
ALERT_DF_DRIFT_TOKEN = "df_drift_token"
ALERT_DF_RATIO_SURGE = "df_ratio_surge"
ALERT_VOCAB_SHIFT = "vocab_shift"
ALERT_LATENCY_UNMEASURED = "latency_unmeasured"
ALERT_LATENCY_LOW_SAMPLES = "latency_low_samples"
ALERT_LATENCY_P50 = "latency_p50"
ALERT_LATENCY_P95 = "latency_p95"
ALERT_UPDATE_FAILED = "idf_update_failed"

# 告警排序的固定 kind 顺序（同输入同输出；与 dict 插入顺序无关）
_ALERT_ORDER = {kind: idx for idx, kind in enumerate((
    ALERT_DF_UNMEASURED,
    ALERT_DF_SURGE_UNMEASURED,
    ALERT_DF_PARAMS_MISMATCH,
    ALERT_DF_DRIFT,
    ALERT_DF_DRIFT_TOKEN,
    ALERT_DF_RATIO_SURGE,
    ALERT_VOCAB_SHIFT,
    ALERT_LATENCY_UNMEASURED,
    ALERT_LATENCY_LOW_SAMPLES,
    ALERT_LATENCY_P50,
    ALERT_LATENCY_P95,
    ALERT_UPDATE_FAILED,
))}

REASON_NO_PREV = "unmeasured:no_prev_snapshot"
REASON_NO_CURR = "unmeasured:no_curr_snapshot"
REASON_NO_N_DOCS = "unmeasured:no_n_docs"
REASON_NO_SAMPLES = "unmeasured:no_samples"


@dataclass(frozen=True)
class IdfThresholds:
    """监控阈值（默认值即契约，见 docs/IDF-DYNAMIC-v1.md §7.3；未做线上标定）。"""

    df_drift_abs: int = 3
    df_drift_rel: float = 0.25
    df_drift_critical_rel: float = 0.5
    df_drift_token_limit: int = 20
    df_drift_tokens_warn: int = 25
    df_surge_ratio: float = 0.10
    df_surge_rel: float = 0.50
    df_surge_critical_ratio: float = 0.20
    df_surge_min_df_delta: int = 3
    df_surge_min_n_docs: int = 20
    vocab_shift_rel: float = 0.20
    vocab_shift_critical_rel: float = 0.50
    latency_p50_ms: float = 50.0
    latency_p95_ms: float = 200.0
    latency_critical_factor: float = 2.0
    latency_min_samples: int = 20

    def __post_init__(self) -> None:
        for name, value in (("df_drift_abs", self.df_drift_abs),
                            ("df_drift_token_limit", self.df_drift_token_limit),
                            ("df_drift_tokens_warn", self.df_drift_tokens_warn),
                            ("df_surge_min_df_delta", self.df_surge_min_df_delta),
                            ("df_surge_min_n_docs", self.df_surge_min_n_docs),
                            ("latency_min_samples", self.latency_min_samples)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"threshold {name} must be a non-negative int, got {value!r}")
        for name, value in (("df_drift_rel", self.df_drift_rel),
                            ("df_drift_critical_rel", self.df_drift_critical_rel),
                            ("df_surge_ratio", self.df_surge_ratio),
                            ("df_surge_rel", self.df_surge_rel),
                            ("df_surge_critical_ratio", self.df_surge_critical_ratio),
                            ("vocab_shift_rel", self.vocab_shift_rel),
                            ("vocab_shift_critical_rel", self.vocab_shift_critical_rel),
                            ("latency_p50_ms", self.latency_p50_ms),
                            ("latency_p95_ms", self.latency_p95_ms),
                            ("latency_critical_factor", self.latency_critical_factor)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"threshold {name} must be a number, got {value!r}")
            if value < 0 or not math.isfinite(float(value)):
                raise ValueError(f"threshold {name} must be finite and >= 0, got {value!r}")


DEFAULT_THRESHOLDS = IdfThresholds()


def _coerce_df(df: Any, *, where: str) -> Mapping[str, int]:
    """校验并冻结 df 表（只接受 `str -> 非负 int`；不做静默取整/转换）。"""
    if isinstance(df, MappingProxyType):
        return df
    if not isinstance(df, Mapping):
        raise TypeError(f"{where}: df must be a Mapping[str, int], got {type(df).__name__}")
    out: dict[str, int] = {}
    for token, count in df.items():
        if not isinstance(token, str):
            raise TypeError(f"{where}: token must be str, got {type(token).__name__}")
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"{where}: df[{token!r}] must be int, got {type(count).__name__}")
        if count < 0:
            raise ValueError(f"{where}: df[{token!r}] must be >= 0, got {count}")
        out[token] = count
    return MappingProxyType(out)


def _coerce_n_docs(n_docs: Any, *, where: str) -> Optional[int]:
    if n_docs is None:
        return None
    if isinstance(n_docs, bool) or not isinstance(n_docs, int):
        raise TypeError(f"{where}: n_docs must be int or None, got {type(n_docs).__name__}")
    if n_docs < 0:
        raise ValueError(f"{where}: n_docs must be >= 0, got {n_docs}")
    return n_docs


def _coerce_params(params: Any) -> Optional[tuple[bool, str, bool]]:
    if isinstance(params, tuple) and len(params) == 3:
        stem_ok, stop_mode, zh = params
        if isinstance(stem_ok, bool) and isinstance(stop_mode, str) and isinstance(zh, bool):
            return (stem_ok, stop_mode, zh)
    return None


@dataclass(frozen=True)
class DfView:
    """监控输入视图：df 表 + 语料规模 + 版本/参数（不可比时 `n_docs=None`）。

    `df` 已冻结为只读映射（`MappingProxyType`），因此本视图不会被调用方改写；
    手工传入 df 映射时 `n_docs` 必须另给（否则 `df/N` 指标 unmeasured，`df` 漂移仍可算）。
    """

    df: Mapping[str, int]
    n_docs: Optional[int] = None
    version: Optional[str] = None
    params: Optional[tuple[bool, str, bool]] = None

    @property
    def vocab(self) -> int:
        return len(self.df)

    @property
    def ratio_measured(self) -> bool:
        return self.n_docs is not None and self.n_docs > 0

    def ratio(self, token: str) -> Optional[float]:
        """`df/N`；语料为空或缺 n_docs 时返回 None（不假装 0）。"""
        if not self.ratio_measured:
            return None
        count = self.df.get(token)
        if count is None:
            return 0.0 if self.n_docs else None
        return count / float(self.n_docs)


def as_df_view(snapshot: Any, *, n_docs: Optional[int] = None) -> Optional[DfView]:
    """把 `IDFSnapshot` / `DfView` / `Mapping[str, int]` 归一成 `DfView`；`None` 原样返回。

    接受 `IDFSnapshot`（取 `model._df` 与 `n_docs/version/params`，只读拷贝）或手工 df 映射。
    类型/取值非法时抛 `TypeError/ValueError`（监控层不猜、不静默纠正）。
    """
    if snapshot is None:
        return None
    if isinstance(snapshot, DfView):
        if n_docs is None:
            return snapshot
        return DfView(df=snapshot.df, n_docs=_coerce_n_docs(n_docs, where="as_df_view"),
                      version=snapshot.version, params=snapshot.params)
    if isinstance(snapshot, Mapping):
        return DfView(df=_coerce_df(snapshot, where="as_df_view"),
                      n_docs=_coerce_n_docs(n_docs, where="as_df_view"),
                      version=None, params=None)
    model = getattr(snapshot, "model", None)
    if model is not None and hasattr(model, "_df"):
        raw_n = getattr(snapshot, "n_docs", None)
        resolved = (_coerce_n_docs(raw_n, where="as_df_view") if raw_n is not None
                    else _coerce_n_docs(n_docs, where="as_df_view"))
        return DfView(df=_coerce_df(model._df, where="as_df_view"),  # noqa: SLF001 - 只读拷贝
                      n_docs=resolved,
                      version=getattr(snapshot, "version", None),
                      params=_coerce_params(getattr(snapshot, "params", None)))
    raise TypeError("as_df_view() accepts IDFSnapshot/DfView/Mapping/None, "
                    f"got {type(snapshot).__name__}")


def _params_match(prev: Optional[DfView], curr: Optional[DfView]) -> Optional[bool]:
    if prev is None or curr is None:
        return None
    if prev.params is None or curr.params is None:
        return None
    return prev.params == curr.params


@dataclass(frozen=True)
class DfTokenDrift:
    """单个 token 的 df 漂移明细（只在两侧都存在的 token 上产生）。"""

    token: str
    df_prev: int
    df_curr: int
    delta: int
    rel_change: float

    def as_dict(self) -> dict[str, Any]:
        return {"token": self.token, "df_prev": self.df_prev, "df_curr": self.df_curr,
                "delta": self.delta, "rel_change": self.rel_change}


@dataclass(frozen=True)
class DfDriftReport:
    """df 漂移测量结果（`measured=False` 时数值字段一律为 None，不是 0）。"""

    measured: bool
    reason: Optional[str]
    prev_version: Optional[str]
    curr_version: Optional[str]
    n_docs_prev: Optional[int]
    n_docs_curr: Optional[int]
    vocab_prev: int
    vocab_curr: int
    tokens_compared: int
    tokens_added: int
    tokens_removed: int
    changed: int
    drifted: tuple[DfTokenDrift, ...]
    drifted_total: int
    truncated: bool
    max_abs_delta: Optional[int]
    max_rel_change: Optional[float]
    max_token: Optional[str]
    vocab_shift_rel: Optional[float]
    params_match: Optional[bool]
    thresholds: IdfThresholds

    def as_dict(self) -> dict[str, Any]:
        return {
            "measured": self.measured,
            "reason": self.reason,
            "prev_version": self.prev_version,
            "curr_version": self.curr_version,
            "n_docs_prev": self.n_docs_prev,
            "n_docs_curr": self.n_docs_curr,
            "vocab_prev": self.vocab_prev,
            "vocab_curr": self.vocab_curr,
            "tokens_compared": self.tokens_compared,
            "tokens_added": self.tokens_added,
            "tokens_removed": self.tokens_removed,
            "changed": self.changed,
            "drifted_total": self.drifted_total,
            "truncated": self.truncated,
            "max_abs_delta": self.max_abs_delta,
            "max_rel_change": self.max_rel_change,
            "max_token": self.max_token,
            "vocab_shift_rel": self.vocab_shift_rel,
            "params_match": self.params_match,
            "drifted": [item.as_dict() for item in self.drifted],
        }


def df_drift(prev: Any, curr: Any, *, thresholds: IdfThresholds = DEFAULT_THRESHOLDS,
             limit: Optional[int] = None) -> DfDriftReport:
    """每 token 的 df 变化与相对变化率 + 汇总（纯函数，不改任何 IDF 状态）。

    漂移判定：`abs(Δdf) >= thresholds.df_drift_abs` 且
    `abs(Δdf)/max(df_prev, df_curr) >= thresholds.df_drift_rel`。
    新增/消失 token 不算漂移，单列计数（词表 churn 不混入 drift）。
    `prev`/`curr` 任一为 None → `measured=False` + `reason`（不产数值）。
    """
    th = thresholds
    cap = th.df_drift_token_limit if limit is None else max(0, int(limit))
    p = as_df_view(prev)
    c = as_df_view(curr)
    if p is None or c is None:
        if p is None:
            reason = REASON_NO_PREV
        else:
            reason = REASON_NO_CURR
        return DfDriftReport(
            measured=False, reason=reason,
            prev_version=p.version if p is not None else None,
            curr_version=c.version if c is not None else None,
            n_docs_prev=p.n_docs if p is not None else None,
            n_docs_curr=c.n_docs if c is not None else None,
            vocab_prev=p.vocab if p is not None else 0,
            vocab_curr=c.vocab if c is not None else 0,
            tokens_compared=0, tokens_added=0, tokens_removed=0, changed=0,
            drifted=(), drifted_total=0, truncated=False,
            max_abs_delta=None, max_rel_change=None, max_token=None,
            vocab_shift_rel=None, params_match=_params_match(p, c), thresholds=th)

    prev_tokens = set(p.df)
    curr_tokens = set(c.df)
    common = sorted(prev_tokens & curr_tokens)
    drifted_all: list[DfTokenDrift] = []
    max_abs_delta: Optional[int] = None
    max_rel_change: Optional[float] = None
    max_token: Optional[str] = None
    changed = 0
    for token in common:
        a = p.df[token]
        b = c.df[token]
        delta = b - a
        if delta == 0:
            continue
        changed += 1
        denom = max(a, b)
        rel = abs(delta) / float(denom) if denom else 0.0
        if (max_abs_delta is None or abs(delta) > max_abs_delta
                or (abs(delta) == max_abs_delta and (max_rel_change is None
                                                     or rel > max_rel_change))):
            max_abs_delta = abs(delta)
            max_rel_change = rel
            max_token = token
        if abs(delta) >= th.df_drift_abs and rel >= th.df_drift_rel:
            drifted_all.append(DfTokenDrift(token=token, df_prev=a, df_curr=b,
                                            delta=delta, rel_change=rel))
    drifted_all.sort(key=lambda item: (-abs(item.delta), -item.rel_change, item.token))
    vocab_shift: Optional[float] = None
    if p.vocab > 0:
        vocab_shift = abs(c.vocab - p.vocab) / float(p.vocab)
    return DfDriftReport(
        measured=True, reason=None,
        prev_version=p.version, curr_version=c.version,
        n_docs_prev=p.n_docs, n_docs_curr=c.n_docs,
        vocab_prev=p.vocab, vocab_curr=c.vocab,
        tokens_compared=len(common),
        tokens_added=len(curr_tokens - prev_tokens),
        tokens_removed=len(prev_tokens - curr_tokens),
        changed=changed,
        drifted=tuple(drifted_all[:cap]),
        drifted_total=len(drifted_all),
        truncated=len(drifted_all) > cap,
        max_abs_delta=max_abs_delta, max_rel_change=max_rel_change, max_token=max_token,
        vocab_shift_rel=vocab_shift, params_match=_params_match(p, c), thresholds=th)


@dataclass(frozen=True)
class DfSurge:
    """单个 token 的 `df/N` 突变明细。"""

    token: str
    df_prev: int
    df_curr: int
    delta_df: int
    ratio_prev: float
    ratio_curr: float
    delta_ratio: float
    rel_change: float

    def as_dict(self) -> dict[str, Any]:
        return {"token": self.token, "df_prev": self.df_prev, "df_curr": self.df_curr,
                "delta_df": self.delta_df, "ratio_prev": self.ratio_prev,
                "ratio_curr": self.ratio_curr, "delta_ratio": self.delta_ratio,
                "rel_change": self.rel_change}


@dataclass(frozen=True)
class DfSurgeReport:
    """`df/N` 突变测量结果；小 N 抑制数量写在 `small_n_suppressed`（不静默丢弃）。"""

    measured: bool
    reason: Optional[str]
    prev_version: Optional[str]
    curr_version: Optional[str]
    n_docs_prev: Optional[int]
    n_docs_curr: Optional[int]
    tokens_compared: int
    surges: tuple[DfSurge, ...]
    surge_total: int
    truncated: bool
    small_n_suppressed: int
    params_match: Optional[bool]
    thresholds: IdfThresholds

    def as_dict(self) -> dict[str, Any]:
        return {
            "measured": self.measured,
            "reason": self.reason,
            "prev_version": self.prev_version,
            "curr_version": self.curr_version,
            "n_docs_prev": self.n_docs_prev,
            "n_docs_curr": self.n_docs_curr,
            "tokens_compared": self.tokens_compared,
            "surge_total": self.surge_total,
            "truncated": self.truncated,
            "small_n_suppressed": self.small_n_suppressed,
            "params_match": self.params_match,
            "surges": [item.as_dict() for item in self.surges],
        }


def df_ratio_surge(prev: Any, curr: Any, *, threshold: Optional[float] = None,
                   thresholds: IdfThresholds = DEFAULT_THRESHOLDS,
                   limit: Optional[int] = None) -> DfSurgeReport:
    """检测单 token `df/N` 突变：相对 + 绝对双阈值，并对小语料做假阳性抑制。

    突变需同时成立：`abs(Δratio) >= 绝对阈值`（`threshold` 覆盖 `df_surge_ratio`）、
    `rel = abs(Δratio)/max(ratio_prev, ratio_curr) >= df_surge_rel`、
    `abs(Δdf) >= df_surge_min_df_delta`、`min(n_docs_prev, n_docs_curr) >= df_surge_min_n_docs`。
    后两道专治小 N：N=4 时 1 条文档即可让 `df/N` 跳 0.25，不设门必误报。
    前三道通过但被小 N 挡下的候选数 → `small_n_suppressed`（不静默丢弃）。
    """
    th = thresholds
    abs_threshold = th.df_surge_ratio if threshold is None else float(threshold)
    if not math.isfinite(abs_threshold) or abs_threshold < 0:
        raise ValueError(f"threshold must be finite and >= 0, got {threshold!r}")
    cap = th.df_drift_token_limit if limit is None else max(0, int(limit))
    p = as_df_view(prev)
    c = as_df_view(curr)
    if p is None or c is None:
        reason = REASON_NO_PREV if p is None else REASON_NO_CURR
        return DfSurgeReport(measured=False, reason=reason,
                             prev_version=p.version if p is not None else None,
                             curr_version=c.version if c is not None else None,
                             n_docs_prev=p.n_docs if p is not None else None,
                             n_docs_curr=c.n_docs if c is not None else None,
                             tokens_compared=0, surges=(), surge_total=0, truncated=False,
                             small_n_suppressed=0, params_match=_params_match(p, c), thresholds=th)
    if not p.ratio_measured or not c.ratio_measured:
        return DfSurgeReport(measured=False, reason=REASON_NO_N_DOCS,
                             prev_version=p.version, curr_version=c.version,
                             n_docs_prev=p.n_docs, n_docs_curr=c.n_docs,
                             tokens_compared=0, surges=(), surge_total=0, truncated=False,
                             small_n_suppressed=0, params_match=_params_match(p, c), thresholds=th)

    n_prev = float(p.n_docs)  # 已由 ratio_measured 保证 > 0
    n_curr = float(c.n_docs)
    small_n = min(p.n_docs, c.n_docs) < th.df_surge_min_n_docs
    tokens = sorted(set(p.df) | set(c.df))
    surges: list[DfSurge] = []
    small_n_suppressed = 0
    for token in tokens:
        a = p.df.get(token, 0)
        b = c.df.get(token, 0)
        delta_df = b - a
        ratio_prev = a / n_prev
        ratio_curr = b / n_curr
        delta_ratio = ratio_curr - ratio_prev
        denom = max(ratio_prev, ratio_curr)
        rel = abs(delta_ratio) / denom if denom > 0 else 0.0
        if (abs(delta_ratio) < abs_threshold or rel < th.df_surge_rel
                or abs(delta_df) < th.df_surge_min_df_delta):
            continue
        if small_n:
            small_n_suppressed += 1
            continue
        surges.append(DfSurge(token=token, df_prev=a, df_curr=b, delta_df=delta_df,
                              ratio_prev=ratio_prev, ratio_curr=ratio_curr,
                              delta_ratio=delta_ratio, rel_change=rel))
    surges.sort(key=lambda item: (-abs(item.delta_ratio), -abs(item.delta_df), item.token))
    return DfSurgeReport(measured=True, reason=None,
                         prev_version=p.version, curr_version=c.version,
                         n_docs_prev=p.n_docs, n_docs_curr=c.n_docs,
                         tokens_compared=len(tokens),
                         surges=tuple(surges[:cap]), surge_total=len(surges),
                         truncated=len(surges) > cap,
                         small_n_suppressed=small_n_suppressed,
                         params_match=_params_match(p, c), thresholds=th)


@dataclass(frozen=True)
class LatencyStats:
    """检索延迟统计（毫秒）；空样本 → `measured=False` 且 p50/p95 为 None。"""

    measured: bool
    reason: Optional[str]
    count: int
    p50: Optional[float]
    p95: Optional[float]
    min_ms: Optional[float]
    max_ms: Optional[float]
    mean_ms: Optional[float]

    def as_dict(self) -> dict[str, Any]:
        return {"measured": self.measured, "reason": self.reason, "count": self.count,
                "p50": self.p50, "p95": self.p95, "min_ms": self.min_ms,
                "max_ms": self.max_ms, "mean_ms": self.mean_ms}


def _coerce_latency_samples(samples_ms: Any) -> list[float]:
    if samples_ms is None:
        return []
    if isinstance(samples_ms, (str, bytes)):
        raise TypeError("latency samples must be an iterable of numbers, not a string")
    try:
        raw = list(samples_ms)
    except TypeError as exc:
        raise TypeError(f"latency samples must be iterable, got {type(samples_ms).__name__}") from exc
    out: list[float] = []
    for idx, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"latency sample[{idx}] must be a number, got {type(value).__name__}")
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"latency sample[{idx}] must be finite, got {value!r}")
        if v < 0:
            raise ValueError(f"latency sample[{idx}] must be >= 0, got {value!r}")
        out.append(v)
    return out


def _nearest_rank(sorted_values: list[float], q: float) -> Optional[float]:
    n = len(sorted_values)
    if n == 0:
        return None
    idx = math.ceil(q * n) - 1
    return sorted_values[min(max(idx, 0), n - 1)]


def latency_percentiles(samples_ms: Any) -> LatencyStats:
    """p50/p95（nearest-rank，无插值；确定性、可复算，不依赖 numpy）。

    空/`None` 样本 → `measured=False` + `reason=REASON_NO_SAMPLES`，p50/p95 为 None。
    负数/NaN/非数值 → `ValueError/TypeError`（不静默剔除样本）。
    """
    values = _coerce_latency_samples(samples_ms)
    if not values:
        return LatencyStats(measured=False, reason=REASON_NO_SAMPLES, count=0,
                            p50=None, p95=None, min_ms=None, max_ms=None, mean_ms=None)
    ordered = sorted(values)
    return LatencyStats(measured=True, reason=None, count=len(ordered),
                        p50=_nearest_rank(ordered, 0.50), p95=_nearest_rank(ordered, 0.95),
                        min_ms=ordered[0], max_ms=ordered[-1],
                        mean_ms=sum(ordered) / float(len(ordered)))


@dataclass(frozen=True)
class IdfAlert:
    """一条告警（frozen 数据对象，不做 I/O）。`measured=False` 时 `actual` 必须为 None。"""

    kind: str
    severity: str
    detail: str
    threshold: Optional[float]
    actual: Optional[float]
    token: Optional[str] = None
    measured: bool = True

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(f"severity must be one of {sorted(_SEVERITY_RANK)}, "
                             f"got {self.severity!r}")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("alert kind must be a non-empty str")
        if not isinstance(self.detail, str) or not self.detail:
            raise ValueError("alert detail must be a non-empty str")
        if not self.measured and self.actual is not None:
            raise ValueError("unmeasured alert must not carry an actual value")
        for name, value in (("threshold", self.threshold), ("actual", self.actual)):
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))):
                raise TypeError(f"alert {name} must be a number or None, got {type(value).__name__}")

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "severity": self.severity, "detail": self.detail,
                "threshold": self.threshold, "actual": self.actual,
                "token": self.token, "measured": self.measured}


def _alert_key(alert: IdfAlert) -> tuple:
    return (_ALERT_ORDER.get(alert.kind, len(_ALERT_ORDER)),
            -_SEVERITY_RANK[alert.severity],
            alert.token or "",
            alert.detail,
            "" if alert.actual is None else repr(float(alert.actual)))


def _escalate(value: float, warn: float, factor: float) -> str:
    return SEVERITY_CRITICAL if value >= warn * factor else SEVERITY_WARNING


def update_failure_alert(reason: str, *, detail: Optional[str] = None) -> IdfAlert:
    """IDF 更新失败的显式告警（第 6 条：更新失败必须可见，不得静默吞掉）。

    纯构造：调用方在 `prebuild/commit/rebuild` 抛错时把原因传进来；本函数不 catch、不重试、
    不写日志。空 `reason` → `ValueError`（失败必须带原因，否则不可审计）。
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("update_failure_alert() requires a non-empty reason")
    text = f"IDF 更新失败：{reason.strip()}"
    if detail is not None and detail.strip():
        text = f"{text}（{detail.strip()}）"
    return IdfAlert(kind=ALERT_UPDATE_FAILED, severity=SEVERITY_CRITICAL, detail=text,
                    threshold=None, actual=None)


def evaluate_alerts(prev: Any, curr: Any, latency_samples: Any = None, *,
                    thresholds: IdfThresholds = DEFAULT_THRESHOLDS) -> tuple[IdfAlert, ...]:
    """把一对快照 + 延迟样本评估成告警元组（纯函数、确定性、只读）。

    - 缺 `prev`/`curr` → `df_unmeasured`（warning，`measured=False`），不产数值告警；
    - 缺 `n_docs` → `df_ratio_surge_unmeasured`（`df` 漂移仍可算）；
    - 参数不同（不同分词口径）→ `df_params_mismatch`，并**跳过** df 数值告警（不可比）；
    - 空延迟样本 → `latency_unmeasured`；
    - `small_n_suppressed > 0` 时由报告承载（不产额外告警，但数值可用于看板）。
    排序：kind 固定顺序 → severity 高→低 → token → detail（同输入同输出）。
    """
    th = thresholds
    drift = df_drift(prev, curr, thresholds=th)
    surge = df_ratio_surge(prev, curr, thresholds=th)
    lat = latency_percentiles(latency_samples)
    alerts: list[IdfAlert] = []

    if not drift.measured:
        alerts.append(IdfAlert(
            kind=ALERT_DF_UNMEASURED, severity=SEVERITY_WARNING, measured=False,
            detail=f"df 漂移未测量（{drift.reason}）：不按 0 判定，按未测量上报",
            threshold=None, actual=None))
    if not surge.measured and surge.reason != REASON_NO_PREV and surge.reason != REASON_NO_CURR:
        alerts.append(IdfAlert(
            kind=ALERT_DF_SURGE_UNMEASURED, severity=SEVERITY_WARNING, measured=False,
            detail=f"单 token df/N 突变未测量（{surge.reason}）：不按 0 判定，按未测量上报",
            threshold=None, actual=None))

    if drift.params_match is False:
        alerts.append(IdfAlert(
            kind=ALERT_DF_PARAMS_MISMATCH, severity=SEVERITY_WARNING,
            detail=(f"两快照分词参数不同，df 指标不可比："
                    f"{drift.prev_version or 'prev'} vs {drift.curr_version or 'curr'}；"
                    f"本对快照不产数值告警"),
            threshold=None, actual=None))

    if drift.measured and drift.params_match is not False:
        if drift.drifted_total >= th.df_drift_tokens_warn:
            severity = (SEVERITY_CRITICAL if drift.drifted_total >= 2 * th.df_drift_tokens_warn
                        else SEVERITY_WARNING)
            alerts.append(IdfAlert(
                kind=ALERT_DF_DRIFT, severity=severity,
                detail=(f"df 漂移 token 数 {drift.drifted_total} ≥ 阈值 {th.df_drift_tokens_warn}"
                        f"（最大漂移 {drift.max_token}：Δdf={drift.max_abs_delta}, "
                        f"rel={drift.max_rel_change:.3f}）"),
                threshold=float(th.df_drift_tokens_warn), actual=float(drift.drifted_total)))
        for item in drift.drifted[:th.df_drift_token_limit]:
            severity = (SEVERITY_CRITICAL if item.rel_change >= th.df_drift_critical_rel
                        else SEVERITY_WARNING)
            alerts.append(IdfAlert(
                kind=ALERT_DF_DRIFT_TOKEN, severity=severity, token=item.token,
                detail=(f"token {item.token!r} df {item.df_prev}→{item.df_curr}"
                        f"（Δdf={item.delta}, rel={item.rel_change:.3f}）"),
                threshold=float(th.df_drift_rel), actual=item.rel_change))
        if (drift.vocab_shift_rel is not None
                and drift.vocab_shift_rel >= th.vocab_shift_rel):
            severity = (SEVERITY_CRITICAL if drift.vocab_shift_rel >= th.vocab_shift_critical_rel
                        else SEVERITY_WARNING)
            alerts.append(IdfAlert(
                kind=ALERT_VOCAB_SHIFT, severity=severity,
                detail=(f"词表规模 {drift.vocab_prev}→{drift.vocab_curr}，"
                        f"相对变化 {drift.vocab_shift_rel:.3f}：需人工确认词典/分词变更"),
                threshold=float(th.vocab_shift_rel), actual=drift.vocab_shift_rel))

    if surge.measured and surge.params_match is not False:
        for item in surge.surges[:th.df_drift_token_limit]:
            severity = (SEVERITY_CRITICAL if abs(item.delta_ratio) >= th.df_surge_critical_ratio
                        else SEVERITY_WARNING)
            alerts.append(IdfAlert(
                kind=ALERT_DF_RATIO_SURGE, severity=severity, token=item.token,
                detail=(f"token {item.token!r} df/N {item.ratio_prev:.3f}→{item.ratio_curr:.3f}"
                        f"（Δ={item.delta_ratio:+.3f}, Δdf={item.delta_df}）"
                        f"，N {surge.n_docs_prev}→{surge.n_docs_curr}"),
                threshold=float(th.df_surge_ratio), actual=item.delta_ratio))

    if not lat.measured:
        alerts.append(IdfAlert(
            kind=ALERT_LATENCY_UNMEASURED, severity=SEVERITY_WARNING, measured=False,
            detail=f"检索延迟未测量（{lat.reason}）：不按 0 判定，按未测量上报",
            threshold=None, actual=None))
    else:
        if lat.count < th.latency_min_samples:
            alerts.append(IdfAlert(
                kind=ALERT_LATENCY_LOW_SAMPLES, severity=SEVERITY_INFO,
                detail=(f"延迟样本数 {lat.count} < {th.latency_min_samples}："
                        f"p95 统计意义弱（只提示，不压制告警）"),
                threshold=float(th.latency_min_samples), actual=float(lat.count)))
        if lat.p50 is not None and lat.p50 > th.latency_p50_ms:
            alerts.append(IdfAlert(
                kind=ALERT_LATENCY_P50,
                severity=_escalate(lat.p50, th.latency_p50_ms, th.latency_critical_factor),
                detail=f"检索延迟 p50 {lat.p50:.2f}ms > {th.latency_p50_ms}ms（n={lat.count}）",
                threshold=float(th.latency_p50_ms), actual=lat.p50))
        if lat.p95 is not None and lat.p95 > th.latency_p95_ms:
            alerts.append(IdfAlert(
                kind=ALERT_LATENCY_P95,
                severity=_escalate(lat.p95, th.latency_p95_ms, th.latency_critical_factor),
                detail=f"检索延迟 p95 {lat.p95:.2f}ms > {th.latency_p95_ms}ms（n={lat.count}）",
                threshold=float(th.latency_p95_ms), actual=lat.p95))

    return tuple(sorted(alerts, key=_alert_key))

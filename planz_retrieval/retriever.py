# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""生产检索器：bigram-only BM25 + 本地 BGE-small dense + rank-RRF + 偏好守卫。

- `LexicalSearcher`：纯词面（bigram BM25），可直接作为 `planz_api.MemoryService(searcher=...)` 注入；
  也用于 `PLANZ_DENSE=off` 回退。
- `Retriever`：dense 条件默认开（配置 `dense-default-v3`）；命中偏好守卫 → w_dense=0.25，未命中 → 1.0；
  词面与 dense 通道均用原问（Query Rewrite 已于 2026-11-16 退役，见 `docs/ALGO-CEILING.md` §6）。
- 任意 dense 异常（模型/向量不可用）→ 显式降级为纯词面并在 meta 标记原因（不静默、不编造）。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .bm25 import BigramBM25, compute_idf_version, tok_lex
from .config import (ConfigError, config_sha256, dense_flag_default_on, dense_model_version,
                     guard_version, load_config, verify_model)
from .dense import DenseEmbedder, DenseError, load_vectors_from_config
from .guard import guard_hit, guard_meta


def _argsort_desc(values: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(values, dtype=np.float64), kind="stable")


def _ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    order = _argsort_desc(scores)
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


class LexicalSearcher:
    """纯词面检索器（bigram BM25）。可作为 planz_api `searcher` 注入。"""

    mode = "lexical"

    def __init__(self, docs, *, config: dict | None = None, record_lookup=None,
                 now_ts_provider=None) -> None:
        self._docs = [{"doc_id": str(d["doc_id"]), "content": d.get("content", "")} for d in docs]
        self._index = {d["doc_id"]: i for i, d in enumerate(self._docs)}
        self._bm25 = BigramBM25().fit([d["content"] for d in self._docs])
        self._idf_version = compute_idf_version([d["content"] for d in self._docs])
        self._config = config or {}
        self._record_lookup = record_lookup
        self._now_ts_provider = now_ts_provider
        self._config_sha = None
        self._guard_version = guard_version(config) if config else None
        self._dense_model_version = dense_model_version(config) if config else None

    # ---- 元数据 ---------------------------------------------------------- #
    def _base_meta(self) -> dict:
        return {
            "mode": self.mode,
            "dense_enabled": False,
            "dense_fallback_reason": None,
            "dense_model_version": self._dense_model_version,
            "guard_version": self._guard_version,
            "idf_version": self._idf_version,
            "config_version": self._config.get("config_version"),
            "config_sha256": self._config_sha,
            "corpus_size": len(self._docs),
        }

    @property
    def idf_version(self) -> str:
        return self._idf_version

    def prewarm(self) -> dict:
        return {"mode": self.mode, "dense_enabled": False, "prewarm_ms": 0.0,
                "idf_version": self._idf_version}

    # ---- 检索 ------------------------------------------------------------ #
    def _lexical(self, question: str):
        scores = np.asarray(self._bm25.scores(tok_lex(question)), dtype=np.float64)
        return scores, _ranks_from_scores(scores)

    def search(self, question: str, k: int = 10, *, context=None, now_ts=None) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        t0 = time.perf_counter()
        scores, ranks = self._lexical(question)
        t_lex = (time.perf_counter() - t0) * 1000
        order = _argsort_desc(scores)[:k]
        docs = [{"doc_id": self._docs[i]["doc_id"], "content": self._docs[i]["content"],
                 "rank": pos + 1, "score": round(float(scores[i]), 6),
                 "lexical_rank": int(ranks[i]), "dense_rank": None}
                for pos, i in enumerate(order)]
        ranks_out = [{"doc_id": d["doc_id"], "rank": d["rank"], "fused_score": d["score"],
                      "lexical_rank": d["lexical_rank"], "dense_rank": None} for d in docs]
        meta = self._base_meta()
        meta.update({"k": k, "latency_ms": {"lexical": round(t_lex, 3),
                                            "total": round((time.perf_counter() - t0) * 1000, 3)},
                     "guard_hit": None, "w_dense": 0.0, "rrf_k": None})
        return {"docs": docs, "ranks": ranks_out, "meta": meta}

    # ---- planz_api 兼容（替换 demo LexicalSearcher 的注入接口） ---------- #
    def __call__(self, query: str, top_k: int) -> list[dict]:
        if self._record_lookup is None:
            raise TypeError("this searcher has no record_lookup; build it via build_searcher(records)")
        res = self.search(query, top_k)
        return [{"anchor": d["doc_id"], "score": float(d["score"]),
                 "record": self._record_lookup[d["doc_id"]]} for d in res["docs"]
                if d["doc_id"] in self._record_lookup]

    # ---- 增量更新（internal-task 延迟改造） ---------------------------------- #
    def describe(self) -> dict:
        """只读元数据（给服务层拼 `note` 用；不含记录内容）。"""
        return {"searcher": "bm25", "mode": self.mode, "corpus_size": len(self._docs),
                "idf_version": self._idf_version, "dense_enabled": False}

    def add_records(self, records) -> int:
        """把新记录增量加入索引（O(新增)，不重建整库）。返回加入条数。"""
        docs = [{"doc_id": str(r.id), "content": getattr(r, "content", "") or ""}
                for r in records]
        if not docs:
            return 0
        for d in docs:
            self._docs.append({"doc_id": d["doc_id"], "content": d["content"]})
            self._index[d["doc_id"]] = len(self._docs) - 1
        self._bm25.add([d["content"] for d in docs])
        if self._record_lookup is not None:
            for r in records:
                self._record_lookup[str(r.id)] = r
        # IDF 版本随语料变化（重新摘要；8k 语料实测 ~2ms，可接受）
        self._idf_version = compute_idf_version([d["content"] for d in self._docs])
        return len(docs)


class Retriever(LexicalSearcher):
    """bigram BM25 + dense 条件默认开（rank-RRF + 偏好守卫）。"""

    mode = "hybrid"

    def __init__(self, docs, config: dict, *, doc_vectors=None, embedder=None,
                 dense_enabled: bool | None = None, record_lookup=None,
                 now_ts_provider=None, config_file: str | os.PathLike | None = None) -> None:
        super().__init__(docs, config=config, record_lookup=record_lookup,
                         now_ts_provider=now_ts_provider)
        self._cfg = config
        self._config_sha = config_sha256(config_file) if config_file else None
        fusion = config["fusion"]
        self._rrf_k = int(fusion["rrf_k"])
        self._w_default = float(fusion.get("w_dense_default", 1.0))
        self._w_guard = float(fusion.get("w_dense_guard_hit",
                                         config["preference_guard"]["action"].get("w_dense", 0.25)))
        self._dense_requested = dense_flag_default_on() if dense_enabled is None else bool(dense_enabled)
        self._doc_vectors = np.asarray(doc_vectors, dtype=np.float32) if doc_vectors is not None else None
        self._embedder = embedder if embedder is not None else DenseEmbedder(config)
        self._prewarmed = False
        self._dense_ready = False
        self._dense_fallback_reason = None
        self._prewarm_ms = None
        self._guard_meta = guard_meta(config)

    # ---- 预加载 ---------------------------------------------------------- #
    def prewarm(self) -> dict:
        if self._prewarmed:
            return self._prewarm_meta()
        t0 = time.perf_counter()
        if not self._dense_requested:
            self._dense_fallback_reason = "flag_off"
        else:
            try:
                verify_model(self._cfg["model"])
                if self._doc_vectors is None:
                    self._doc_vectors = load_vectors_from_config(self._cfg, expected_n=len(self._docs))
                if self._doc_vectors.shape[0] != len(self._docs):
                    raise DenseError("doc vector count mismatch: vectors=%d docs=%d"
                                     % (self._doc_vectors.shape[0], len(self._docs)))
                if hasattr(self._embedder, "prewarm"):
                    self._embedder.prewarm()
                self._dense_ready = True
            except Exception as exc:  # noqa: BLE001
                self._dense_ready = False
                self._dense_fallback_reason = "%s: %s" % (type(exc).__name__, exc)
        self._prewarmed = True
        self._prewarm_ms = round((time.perf_counter() - t0) * 1000, 3)
        return self._prewarm_meta()

    def _prewarm_meta(self) -> dict:
        return {"mode": self.mode, "dense_enabled": self._dense_ready,
                "dense_fallback_reason": self._dense_fallback_reason,
                "prewarm_ms": self._prewarm_ms, "corpus_size": len(self._docs),
                "idf_version": self._idf_version,
                "dense_model_version": self._dense_model_version,
                "guard_version": self._guard_version,
                "config_version": self._cfg.get("config_version")}

    # ---- 检索 ------------------------------------------------------------ #
    def _dense_vectors(self) -> np.ndarray:
        if self._doc_vectors is None:
            raise DenseError("dense vectors not prewarmed")
        return self._doc_vectors

    def search(self, question: str, k: int = 10, *, context=None, now_ts=None) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if not self._prewarmed:
            self.prewarm()
        t0 = time.perf_counter()
        lex_scores, lex_ranks = self._lexical(question)
        t_lex = (time.perf_counter() - t0) * 1000
        if not self._dense_ready:
            res = super().search(question, k, context=context, now_ts=now_ts)
            meta = res["meta"]
            meta.update({"mode": "lexical_fallback", "dense_requested": self._dense_requested,
                         "dense_fallback_reason": self._dense_fallback_reason,
                         "dense_model_version": self._dense_model_version,
                         "guard_version": self._guard_version,
                         "config_sha256": self._config_sha})
            meta["latency_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 3)
            return res
        # 词面与 dense 通道均使用原问（Query Rewrite 已于 2026-11-16 退役）。
        # context / now_ts 保留在签名中仅为兼容既有调用方，不参与检索。
        hit = guard_hit(question, self._cfg)
        w = self._w_guard if hit else self._w_default
        t = time.perf_counter()
        qv = self._embedder.encode(question)
        t_enc = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        cos = self._dense_vectors() @ qv
        t_cos = (time.perf_counter() - t) * 1000
        dense_ranks = _ranks_from_scores(cos)
        t = time.perf_counter()
        fused = (1.0 / (self._rrf_k + lex_ranks)) + w * (1.0 / (self._rrf_k + dense_ranks))
        order = _argsort_desc(fused)[:k]
        t_fuse = (time.perf_counter() - t) * 1000
        docs = [{"doc_id": self._docs[i]["doc_id"], "content": self._docs[i]["content"],
                 "rank": pos + 1, "score": round(float(fused[i]), 8),
                 "lexical_rank": int(lex_ranks[i]), "dense_rank": int(dense_ranks[i])}
                for pos, i in enumerate(order)]
        ranks_out = [{"doc_id": d["doc_id"], "rank": d["rank"], "fused_score": d["score"],
                      "lexical_rank": d["lexical_rank"], "dense_rank": d["dense_rank"]}
                     for d in docs]
        meta = self._base_meta()
        meta.update({
            "mode": "hybrid", "dense_enabled": True, "k": k,
            "dense_requested": True,
            "guard_hit": hit, "guard": self._guard_meta, "w_dense": w,
            "rrf_k": self._rrf_k,
            "latency_ms": {"lexical": round(t_lex, 3), "dense_encode": round(t_enc, 3),
                           "dense_cosine": round(t_cos, 3), "fusion": round(t_fuse, 3),
                           "total": round((time.perf_counter() - t0) * 1000, 3)},
            "config_sha256": self._config_sha,
        })
        return {"docs": docs, "ranks": ranks_out, "meta": meta}

    def add_records(self, records) -> int:
        """hybrid 的文档向量与语料强绑定，不能增量追加 → 明确拒绝（服务层会退回重建）。"""
        raise NotImplementedError(
            "hybrid retriever cannot add documents incrementally: dense vectors are corpus-bound"
        )


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def build_retriever(docs, *, config_path: str | os.PathLike | None = None,
                    dense_enabled: bool | None = None, doc_vectors=None, embedder=None,
                    record_lookup=None, now_ts_provider=None,
                    verify_sha: bool = True, prewarm: bool = True):
    cfg = load_config(config_path, verify_model_sha=verify_sha)
    enabled = dense_flag_default_on() if dense_enabled is None else bool(dense_enabled)
    if enabled:
        retriever = Retriever(docs, cfg, doc_vectors=doc_vectors, embedder=embedder,
                              dense_enabled=True, record_lookup=record_lookup,
                              now_ts_provider=now_ts_provider, config_file=config_path)
        if prewarm:
            retriever.prewarm()
        return retriever
    lex = LexicalSearcher(docs, config=cfg, record_lookup=record_lookup,
                          now_ts_provider=now_ts_provider)
    lex._config_sha = config_sha256(config_path) if verify_sha else None  # noqa: SLF001
    return lex


def build_searcher(records, *, config_path: str | os.PathLike | None = None,
                   dense_enabled: bool | None = None, doc_vectors=None, embedder=None,
                   prewarm: bool = True):
    """planz_api 注入用：`MemoryService(ledger, searcher=build_searcher(ledger))`。

    records 需有 `.id` / `.content`（`memory_kernel.AnchorRecord` 满足）。
    """
    from .corpus import DocsFromRecords

    adapted = DocsFromRecords(records)
    return build_retriever(adapted.docs, config_path=config_path, dense_enabled=dense_enabled,
                           doc_vectors=doc_vectors, embedder=embedder,
                           record_lookup=adapted.lookup, prewarm=prewarm)

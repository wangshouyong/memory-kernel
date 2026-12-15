# SPDX-License-Identifier: Apache-2.0
# -*- coding: utf-8 -*-
"""`planz_retrieval` —— 生产检索器（dense 条件默认开，配置 `dense-default-v3`）。

顶层包（与 `planz_api/` 同级）；**不改 core**、不联网、模型本地 ONNX。
接入：`planz_api.MemoryService(ledger, searcher=build_searcher(ledger))`。
Query Rewrite 已于 2026-11-16 退役（见 `docs/ALGO-CEILING.md` §6），词面与 dense 通道均用原问。
"""
from __future__ import annotations

from .bm25 import BigramBM25, compute_idf_version, tok_lex
from .config import (ConfigError, DEFAULT_CONFIG, config_sha256, dense_flag_default_on,
                     dense_model_version, guard_version, load_config)
from .corpus import DocsFromRecords, load_private_corpus, load_private_corpus_with_vectors
from .dense import DenseEmbedder, DenseError, build_doc_vectors, load_vectors_from_config
from .guard import guard_hit, guard_meta
from .retriever import LexicalSearcher, Retriever, build_retriever, build_searcher

__all__ = [
    "BigramBM25", "ConfigError", "DEFAULT_CONFIG", "DenseEmbedder", "DenseError",
    "DocsFromRecords", "LexicalSearcher", "Retriever",
    "build_doc_vectors", "build_retriever", "build_searcher", "compute_idf_version",
    "config_sha256", "dense_flag_default_on", "dense_model_version", "guard_hit",
    "guard_meta", "guard_version", "load_config", "load_private_corpus",
    "load_private_corpus_with_vectors", "load_vectors_from_config", "tok_lex",
]
